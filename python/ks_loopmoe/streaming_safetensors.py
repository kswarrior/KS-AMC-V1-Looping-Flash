"""Streaming writer for standard safetensors files with bounded RAM.

The converted Gemma-4-derived LoopMoE checkpoint is larger than this
project's 12 GB RAM budget, so it cannot be assembled as an in-memory
``state_dict`` before calling ``safetensors.torch.save_file``.  This module
writes a spec-compliant single-file ``model.safetensors`` in two phases:

1. ``plan``/``seal``: every tensor's name/shape/dtype is registered up front;
   the JSON header (with ``data_offsets`` relative to the start of the data
   section, space-padded so ``8 + header_len`` is 8-byte aligned, exactly like
   the Rust ``safetensors`` writer) is emitted first.
2. ``write_tensor`` / ``write_tensor_chunked`` / ``write_raw_bytes``: tensor
   bytes are streamed to the file in plan order.  Chunked writes let a huge
   tensor (for example the 262144 x 10752 per-layer embedding table) be copied
   in row blocks, and raw-byte writes let an identity-mapped tensor be copied
   straight from a memory-mapped source file without materialising it.

The output is an ordinary safetensors file: ``safetensors.safe_open`` reads it
back, and the project's integrity manifests / checkpoint loaders work
unchanged.  A round-trip test against ``safetensors.torch.save_file`` lives in
``tests/test_gemma4_loopmoe.py``.

Format reference (verified against the real source checkpoint header on
2026-12-20, see docs/gemma4_maq_architecture.md):

- bytes [0, 8): little-endian u64 header length (includes space padding)
- bytes [8, 8+header_len): compact JSON ``{name: {"dtype", "shape",
  "data_offsets"}, ..., "__metadata__": {str: str}}``
- data section: tensor bytes concatenated in offset order; ``data_offsets``
  are relative to the first data byte.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple  # noqa: F401 (Optional used below)

import torch

_DTYPE_TO_SAFETENSORS = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}

_SAFETENSORS_TO_TORCH = {v: k for k, v in _DTYPE_TO_SAFETENSORS.items()}


def safetensors_dtype(torch_dtype: torch.dtype) -> str:
    try:
        return _DTYPE_TO_SAFETENSORS[torch_dtype]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"Unsupported dtype for streaming safetensors: {torch_dtype}") from exc


def torch_dtype(name: str) -> torch.dtype:
    return _SAFETENSORS_TO_TORCH[name]


def _numel(shape: Iterable[int]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


class StreamingSafetensorsWriter:
    """Two-phase streaming writer for one safetensors file.

    Usage::

        with StreamingSafetensorsWriter(path) as w:
            w.plan("tok_emb.weight", (262144, 2560), torch.bfloat16)
            w.plan("norm.weight", (2560,), torch.bfloat16)
            w.seal(metadata={"format": "ks_amc_v1_loopmoe"})
            w.write_tensor("tok_emb.weight", emb_tensor)      # in memory
            w.write_tensor_chunked("norm.weight", [norm])      # streamed
            # or identity-copy raw bytes from a source file:
            w.write_raw_bytes("big.weight", src_bytes_iterable)
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.path.with_name(self.path.name + ".tmp")
        self._plan: List[Dict[str, Any]] = []
        self._names: set = set()
        self._sealed = False
        self._write_index = 0
        self._fh = None
        self._cursor = 0  # bytes written into the data section
        self.bytes_written = 0

    # -- phase 1: layout ---------------------------------------------------
    def plan(self, name: str, shape: Tuple[int, ...], dtype: torch.dtype) -> None:
        if self._sealed:
            raise RuntimeError("Cannot plan tensors after seal()")
        if name in self._names:
            raise ValueError(f"Duplicate tensor name: {name}")
        self._names.add(name)
        shape = tuple(int(s) for s in shape)
        self._plan.append(
            {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "st_dtype": safetensors_dtype(dtype),
                "numel": _numel(shape),
                "nbytes": _numel(shape) * torch.empty(0, dtype=dtype).element_size(),
            }
        )

    def seal(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self._sealed:
            raise RuntimeError("Writer already sealed")
        header: Dict[str, Any] = {}
        offset = 0
        for entry in self._plan:
            nbytes = entry["nbytes"]
            header[entry["name"]] = {
                "dtype": entry["st_dtype"],
                "shape": list(entry["shape"]),
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Space-pad so that 8 + header_len is 8-byte aligned (Rust writer behaviour).
        while (8 + len(header_json)) % 8 != 0:
            header_json += b" "
        self._fh = open(self.tmp_path, "wb")
        self._fh.write(struct.pack("<Q", len(header_json)))
        self._fh.write(header_json)
        self._cursor = 0
        self._sealed = True
        self._write_index = 0

    # -- phase 2: data ------------------------------------------------------
    def _next_entry(self, name: str) -> Dict[str, Any]:
        if not self._sealed:
            raise RuntimeError("Call seal() before writing tensors")
        if self._write_index >= len(self._plan):
            raise RuntimeError("No more planned tensors")
        entry = self._plan[self._write_index]
        if entry["name"] != name:
            raise ValueError(
                f"Tensor {name!r} written out of order: expected {entry['name']!r}"
            )
        return entry

    def _advance(self, name: str, nbytes: int) -> None:
        entry = self._plan[self._write_index]
        if nbytes != entry["nbytes"]:
            raise ValueError(
                f"Byte count mismatch for {name}: wrote {nbytes}, planned {entry['nbytes']}"
            )
        self._write_index += 1
        self.bytes_written += nbytes

    def write_tensor(self, name: str, tensor: torch.Tensor) -> None:
        entry = self._next_entry(name)
        tensor = tensor.detach().cpu()
        if tuple(tensor.shape) != tuple(entry["shape"]):
            raise ValueError(
                f"Shape mismatch for {name}: {tuple(tensor.shape)} != {tuple(entry['shape'])}"
            )
        if tensor.dtype != entry["dtype"]:
            raise ValueError(f"Dtype mismatch for {name}: {tensor.dtype} != {entry['dtype']}")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self._fh.write(tensor.numpy().tobytes() if tensor.dtype != torch.bfloat16 else tensor.view(torch.uint8).numpy().tobytes())
        self._advance(name, entry["nbytes"])

    def write_tensor_chunked(self, name: str, chunks: Iterable[torch.Tensor]) -> None:
        """Write a planned tensor as a sequence of contiguous chunks.

        Chunks must appear in row-major order and together cover exactly the
        planned shape/dtype.  This keeps peak RAM at one chunk regardless of
        the full tensor size.
        """
        entry = self._next_entry(name)
        written = 0
        for chunk in chunks:
            chunk = chunk.detach().cpu()
            if chunk.dtype != entry["dtype"]:
                raise ValueError(f"Dtype mismatch for {name}: {chunk.dtype} != {entry['dtype']}")
            if not chunk.is_contiguous():
                chunk = chunk.contiguous()
            raw = chunk.numpy().tobytes() if chunk.dtype != torch.bfloat16 else chunk.view(torch.uint8).numpy().tobytes()
            self._fh.write(raw)
            written += len(raw)
        if written != entry["nbytes"]:
            raise ValueError(
                f"Chunked write for {name} produced {written} bytes, planned {entry['nbytes']}"
            )
        self._advance(name, entry["nbytes"])

    def write_raw_bytes(self, name: str, data: Any) -> None:
        """Write exactly the planned number of bytes for ``name``.

        ``data`` may be ``bytes``, a ``memoryview``, or an iterable of
        ``bytes``/``memoryview`` chunks (used to stream identity copies from a
        memory-mapped source file without materialising the tensor).
        """
        entry = self._next_entry(name)
        target = entry["nbytes"]
        written = 0
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = [data]
        for chunk in data:
            view = memoryview(chunk)
            self._fh.write(view)
            written += view.nbytes
            if written > target:
                raise ValueError(f"Raw write for {name} exceeded planned {target} bytes")
        if written != target:
            raise ValueError(f"Raw write for {name} produced {written} bytes, planned {target}")
        self._advance(name, target)

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            self._fh = None
        if self._sealed and self._write_index != len(self._plan):
            missing = [e["name"] for e in self._plan[self._write_index:]]
            raise RuntimeError(f"Streaming write incomplete; missing tensors: {missing[:10]}")
            # Note: the .tmp file is intentionally left behind for inspection
            # on failure; a complete file is only ever renamed into place.

    def finish(self) -> Path:
        """Close and atomically move the temporary file into place."""
        self.close()
        os.replace(self.tmp_path, self.path)
        return self.path

    def abort(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self.tmp_path.exists():
            self.tmp_path.unlink()

    def __enter__(self) -> "StreamingSafetensorsWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()


def read_safetensors_header(path: str | os.PathLike[str]) -> Tuple[Dict[str, Any], int]:
    """Return ``(header_dict, data_start)`` without loading any tensor data."""
    path = Path(path)
    with open(path, "rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header_bytes = fh.read(header_len)
    header = json.loads(header_bytes.rstrip(b" "))
    return header, 8 + header_len


def iter_source_tensor_bytes(
    src_path: str | os.PathLike[str],
    header: Dict[str, Any],
    data_start: int,
    name: str,
    chunk_bytes: int = 64 * 1024 * 1024,
    byte_limit: Optional[int] = None,
):
    """Yield raw byte chunks of one tensor from a safetensors file.

    Used for identity (untransformed) tensor copies so a multi-GB tensor can
    be streamed without being materialised as a torch tensor.  ``byte_limit``
    streams only the first N bytes (used for contiguous row-prefix slices of
    row-major tensors).
    """
    info = header[name]
    begin, end = info["data_offsets"]
    length = end - begin
    if byte_limit is not None:
        length = min(length, int(byte_limit))
    with open(src_path, "rb") as fh:
        fh.seek(data_start + begin)
        remaining = length
        while remaining > 0:
            block = fh.read(min(chunk_bytes, remaining))
            if not block:
                raise IOError(f"Short read on {src_path} at tensor {name}")
            remaining -= len(block)
            yield memoryview(block)


def iter_sliced_column_bytes(
    src_path: str | os.PathLike[str],
    header: Dict[str, Any],
    data_start: int,
    name: str,
    column_count: int,
    chunk_rows: int = 4096,
):
    """Yield the first ``column_count`` columns of a 2-D row-major tensor.

    Reads the source region in row chunks (bounded RAM), slices the columns
    in memory and yields the resulting bytes.  Used for truncated builds
    whose packed per-layer embedding table is a column prefix of the source
    table (``[vocab, num_layers * ple_dim]`` with fewer layers).
    """
    import numpy as np

    info = header[name]
    shape = info["shape"]
    if len(shape) != 2:
        raise ValueError("iter_sliced_column_bytes expects a 2-D tensor")
    rows, width = int(shape[0]), int(shape[1])
    if column_count > width:
        raise ValueError("column_count exceeds source width")
    element_bytes = 2 if info["dtype"] == "BF16" else 4
    row_bytes = width * element_bytes
    begin = info["data_offsets"][0]
    with open(src_path, "rb") as fh:
        for row0 in range(0, rows, chunk_rows):
            row1 = min(row0 + chunk_rows, rows)
            n_rows = row1 - row0
            fh.seek(data_start + begin + row0 * row_bytes)
            block = fh.read(n_rows * row_bytes)
            if len(block) != n_rows * row_bytes:
                raise IOError(f"Short read on {src_path} at tensor {name}")
            arr = np.frombuffer(block, dtype=np.uint8).reshape(n_rows, row_bytes)
            sliced = arr[:, : column_count * element_bytes]
            yield memoryview(np.ascontiguousarray(sliced).tobytes())
