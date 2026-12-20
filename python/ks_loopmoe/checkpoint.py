"""Safetensors checkpoint I/O with memory-mapped, layer-by-layer loading.

This module avoids materialising a full Python ``state_dict`` when loading a
converted model: the safetensors file is opened through its memory map and each
parameter is copied into the target model one tensor at a time.  It also
provides atomic saves, integrity manifests (SHA-256 per tensor and per file),
and a small generic packer that stores nested optimizer/scaler state in
safetensors alongside a JSON skeleton.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .config import KSAMCV1Config
from .model import KSAMCV1Model

SAFETENSORS_NAME = "model.safetensors"
LEGACY_PT_NAME = "model.pt"
META_EMBED_KEY = "ks_amc_meta"
CHECKPOINT_META_NAME = "checkpoint_meta.json"
INTEGRITY_NAME = "integrity.json"


# ---------------------------------------------------------------------------
# Paths and metadata
# ---------------------------------------------------------------------------
def resolve_checkpoint_path(path: str | os.PathLike[str]) -> Path:
    """Resolve a checkpoint file or a converted-checkpoint directory."""
    p = Path(path)
    if p.is_dir():
        for name in (SAFETENSORS_NAME, LEGACY_PT_NAME):
            candidate = p / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f"No {SAFETENSORS_NAME} or {LEGACY_PT_NAME} found in checkpoint directory: {p}"
        )
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_safetensors_metadata(checkpoint_path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Read embedded ``ks_amc_meta`` from a safetensors header (no tensor load)."""
    path = Path(checkpoint_path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
    raw = header.get(META_EMBED_KEY)
    if raw:
        return json.loads(raw)
    for candidate in (
        path.parent / CHECKPOINT_META_NAME,
        path.with_suffix(path.suffix + ".meta.json"),
        path.with_suffix(".meta.json"),
    ):
        if candidate.exists():
            with open(candidate, "r", encoding="utf-8") as fh:
                return json.load(fh)
    return {}


def write_checkpoint_metadata(
    checkpoint_path: Path,
    metadata: Dict[str, Any],
) -> Path:
    """Write a human-readable metadata sidecar next to a model safetensors file."""
    if checkpoint_path.name == SAFETENSORS_NAME:
        sidecar = checkpoint_path.parent / CHECKPOINT_META_NAME
    else:
        sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")
    _atomic_write_json(sidecar, metadata)
    return sidecar


# ---------------------------------------------------------------------------
# Weight hashing / integrity manifests
# ---------------------------------------------------------------------------
def compute_file_sha256(path: str | os.PathLike[str], chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash tensor bytes in a deterministic, element-layout-stable way."""
    t = tensor.detach().cpu().contiguous()
    if t.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    try:
        import numpy as np

        if t.dtype == torch.bfloat16:
            arr = t.view(torch.uint8).numpy()
        else:
            arr = t.numpy()
        arr = np.ascontiguousarray(arr)
        h = hashlib.sha256()
        h.update(arr.view(np.uint8))
        return h.hexdigest()
    except Exception:
        # Generic fallback (e.g. exotic dtypes): byte view of raw storage.
        h = hashlib.sha256()
        raw = bytes(t.untyped_storage())
        h.update(raw)
        return h.hexdigest()


# Tensors larger than this are hashed straight from their contiguous file
# byte range instead of being materialised as torch tensors.  For safetensors
# the stored bytes of a tensor are exactly its contiguous in-memory layout,
# so both paths produce identical SHA-256 digests; the file-range path keeps
# multi-GB tables (e.g. the 262144 x 10752 per-layer embedding) out of RAM.
LARGE_TENSOR_HASH_THRESHOLD = 256 * 1024 * 1024

_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "U64": 8, "I32": 4, "U32": 4,
    "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}

_DTYPE_NAMES = {
    "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I64": "int64", "U64": "uint64", "I32": "int32", "U32": "uint32",
    "I16": "int16", "U16": "uint16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
}


def _numel_from_shape(shape: List[int]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def sha256_file_range(
    path: str | os.PathLike[str],
    begin: int,
    length: int,
    chunk_size: int = 64 * 1024 * 1024,
) -> str:
    """Stream-hash ``length`` bytes starting at ``begin`` in the file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        fh.seek(begin)
        remaining = length
        while remaining > 0:
            block = fh.read(min(chunk_size, remaining))
            if not block:
                raise IOError(f"Short read hashing {path} at offset {begin}")
            h.update(block)
            remaining -= len(block)
    return h.hexdigest()


def _tensor_file_bytes(info: Dict[str, Any]) -> int:
    numel = 1
    for dim in info.get("shape", []):
        numel *= int(dim)
    return numel * _DTYPE_BYTES.get(info.get("dtype", "F32"), 4)


def _hash_tensor_entry(
    path: Path,
    header: Dict[str, Any],
    data_start: int,
    key: str,
    handle=None,
) -> str:
    """SHA-256 of one tensor, streaming large tensors from file bytes."""
    info = header[key]
    nbytes = _tensor_file_bytes(info)
    if nbytes > LARGE_TENSOR_HASH_THRESHOLD:
        begin, end = info["data_offsets"]
        return sha256_file_range(path, data_start + begin, end - begin)
    if handle is None:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
            digest = tensor_sha256(tensor)
            del tensor
        return digest
    tensor = handle.get_tensor(key)
    digest = tensor_sha256(tensor)
    del tensor
    return digest


def build_integrity_manifest(
    checkpoint_path: str | os.PathLike[str],
    *,
    source_info: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a SHA-256 manifest for the safetensors file and every tensor.

    Large tensors are hashed from their contiguous file byte range so multi-GB
    tables never need to be materialised in RAM.
    """
    from .streaming_safetensors import read_safetensors_header

    path = Path(checkpoint_path)
    header, data_start = read_safetensors_header(path)
    tensor_hashes: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if k != "__metadata__"]
        for key in keys:
            info = header[key]
            size = _tensor_file_bytes(info)
            total_bytes += size
            tensor_hashes[key] = {
                "sha256": _hash_tensor_entry(path, header, data_start, key, handle=f),
                "shape": list(info["shape"]),
                "dtype": _DTYPE_NAMES.get(info["dtype"], info["dtype"]),
                "numel": int(_numel_from_shape(info["shape"])),
                "bytes": int(size),
            }
    manifest = {
        "format": "ks_amc_v1_safetensors_integrity_v1",
        "checkpoint_file": path.name,
        "checkpoint_size_bytes": path.stat().st_size,
        "checkpoint_sha256": compute_file_sha256(path),
        "tensor_count": len(tensor_hashes),
        "total_tensor_bytes": int(total_bytes),
        "tensor_hashes": tensor_hashes,
    }
    if source_info is not None:
        manifest["source"] = source_info
    if extra:
        manifest["extra"] = extra
    return manifest


def write_integrity_manifest(
    checkpoint_path: str | os.PathLike[str],
    manifest: Dict[str, Any],
    output_path: Optional[str | os.PathLike[str]] = None,
) -> Path:
    path = Path(checkpoint_path)
    target = Path(output_path) if output_path else path.parent / INTEGRITY_NAME
    _atomic_write_json(target, manifest)
    return target


def verify_checkpoint_integrity(
    checkpoint_path: str | os.PathLike[str],
    *,
    manifest_path: Optional[str | os.PathLike[str]] = None,
    deep: bool = True,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Verify file checksum and (optionally) every tensor checksum/shape."""
    path = Path(checkpoint_path)
    manifest_file = Path(manifest_path) if manifest_path else path.parent / INTEGRITY_NAME
    if not manifest_file.exists():
        msg = f"Integrity manifest not found: {manifest_file}"
        if raise_on_error:
            raise FileNotFoundError(msg)
        return {"passed": False, "error": msg}
    with open(manifest_file, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    errors: List[str] = []
    file_size_ok = path.stat().st_size == manifest.get("checkpoint_size_bytes")
    if not file_size_ok:
        errors.append(
            f"file size mismatch: {path.stat().st_size} != {manifest.get('checkpoint_size_bytes')}"
        )
    file_sha_ok = compute_file_sha256(path) == manifest.get("checkpoint_sha256")
    if not file_sha_ok:
        errors.append("checkpoint file SHA-256 mismatch")

    from .streaming_safetensors import read_safetensors_header

    header, data_start = read_safetensors_header(path)
    tensor_errors: List[str] = []
    checked = 0
    with safe_open(str(path), framework="pt", device="cpu") as f:
        file_keys = set(f.keys())
        expected = manifest.get("tensor_hashes", {})
        missing = sorted(set(expected) - file_keys)
        unexpected = sorted(file_keys - set(expected))
        if missing:
            tensor_errors.append(f"missing tensors: {missing}")
        if unexpected:
            tensor_errors.append(f"unexpected tensors: {unexpected}")
        if deep:
            for key, info in expected.items():
                if key not in file_keys:
                    continue
                if key not in header:
                    tensor_errors.append(f"tensor {key} missing from file header")
                    continue
                if list(header[key]["shape"]) != info.get("shape"):
                    tensor_errors.append(
                        f"shape mismatch for {key}: {list(header[key]['shape'])} != {info.get('shape')}"
                    )
                    continue
                if _hash_tensor_entry(path, header, data_start, key, handle=f) != info.get("sha256"):
                    tensor_errors.append(f"tensor SHA-256 mismatch for {key}")
                checked += 1
    errors.extend(tensor_errors)
    passed = not errors
    report = {
        "checkpoint": str(path),
        "manifest": str(manifest_file),
        "file_size_ok": file_size_ok,
        "file_sha256_ok": file_sha_ok,
        "tensors_checked": checked,
        "expected_tensor_count": len(manifest.get("tensor_hashes", {})),
        "errors": errors,
        "passed": passed,
    }
    if not passed and raise_on_error:
        raise RuntimeError(f"Checkpoint integrity verification failed: {report}")
    return report


# ---------------------------------------------------------------------------
# Model safetensors saving / loading
# ---------------------------------------------------------------------------
def _state_dict_for_save(model: torch.nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Return tensors to save, dropping shared-storage aliases such as tied lm_head.

    Safetensors cannot store two keys backed by the same memory.  The alias map
    is persisted in metadata so loaders can verify/recreate ties.
    """
    sd = model.state_dict()
    canonical: Dict[str, torch.Tensor] = {}
    aliases: Dict[str, str] = {}
    seen_ptrs: Dict[Tuple[int, int, int], str] = {}
    for key, value in sd.items():
        if not torch.is_tensor(value):
            # Quantized/extra state is not supported for model weights saving.
            raise TypeError(f"State dict entry {key!r} is not a tensor: {type(value)}")
        t = value.detach().cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        ptr_key = (t.data_ptr(), t.numel(), t.element_size())
        if t.numel() > 0 and ptr_key in seen_ptrs:
            aliases[key] = seen_ptrs[ptr_key]
            continue
        if t.numel() > 0:
            seen_ptrs[ptr_key] = key
        canonical[key] = t
    return canonical, aliases


def save_model_safetensors(
    model: torch.nn.Module,
    path: str | os.PathLike[str],
    *,
    metadata: Optional[Dict[str, Any]] = None,
    metadata_path: Optional[str | os.PathLike[str]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Atomically save model weights in safetensors format.

    The save streams tensors from the model's existing storage (no full float
    copy is created) and removes shared-storage aliases before writing.  The
    returned metadata payload includes ``shared_aliases``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors, aliases = _state_dict_for_save(model)
    payload = dict(metadata or {})
    payload["shared_aliases"] = aliases
    payload.setdefault("format", "ks_amc_v1_loopmoe")

    header_meta = {
        "format": str(payload.get("format", "ks_amc_v1_loopmoe")),
        META_EMBED_KEY: json.dumps(payload, separators=(",", ":")),
    }
    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        save_file(tensors, str(tmp), metadata=header_meta)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    if metadata_path is not None:
        write_checkpoint_metadata(out_path, payload)
    return out_path, payload


def _canonical_expected_state(
    model: torch.nn.Module,
    aliases: Optional[Dict[str, str]] = None,
) -> Tuple[List[Tuple[str, torch.Tensor]], Dict[str, str]]:
    """Ordered list of (canonical_name, tensor) and alias->canonical map.

    Uses ``state_dict(keep_vars=True)`` so entries are the live Parameters or
    buffers.  Duplicate storage aliases are skipped (ties are restored by the
    caller before loading a meta-initialised model).
    """
    state = model.state_dict(keep_vars=True)
    ordered: List[Tuple[str, torch.Tensor]] = []
    aliases_out: Dict[str, str] = dict(aliases or {})
    seen_ptrs: Dict[Tuple[int, int, int], str] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        ptr_key = (value.data_ptr(), value.numel(), value.element_size())
        if value.numel() > 0 and ptr_key in seen_ptrs:
            aliases_out.setdefault(key, seen_ptrs[ptr_key])
            continue
        if value.numel() > 0:
            seen_ptrs[ptr_key] = key
        ordered.append((key, value))
    return ordered, aliases_out


def load_model_state_safetensors(
    model: torch.nn.Module,
    checkpoint_path: str | os.PathLike[str],
    *,
    verify_keys: bool = True,
    progress_callback=None,
) -> Dict[str, Any]:
    """Load weights into an existing model tensor-by-tensor through mmap.

    Only one tensor from the safetensors file is held at a time.  The file is
    never converted into a full Python ``state_dict`` and no parameters are
    randomly initialised.
    """
    path = Path(checkpoint_path)
    ordered, aliases = _canonical_expected_state(model)
    canonical_names = [name for name, _ in ordered]
    canonical_set = set(canonical_names)
    alias_targets = {alias: target for alias, target in aliases.items() if target in canonical_set}

    loaded: List[str] = []
    total_bytes = 0
    layer_groups: List[Dict[str, Any]] = []
    current_group = None

    with safe_open(str(path), framework="pt", device="cpu") as f:
        file_keys = set(f.keys())
        if verify_keys:
            accepted_file = canonical_set | set(alias_targets)
            missing = sorted(canonical_set - file_keys - set(alias_targets))
            unexpected = sorted(file_keys - accepted_file - set(alias_targets))
            # If an alias key is present in the file, treat it as a valid
            # source for the canonical parameter (after checking shape).
            if missing:
                for missing_key in list(missing):
                    if missing_key in alias_targets and alias_targets[missing_key] in file_keys:
                        missing.remove(missing_key)
            if missing:
                raise RuntimeError(f"Missing tensors in {path}: {missing}")
            if unexpected:
                raise RuntimeError(f"Unexpected tensors in {path}: {unexpected}")

        # Load canonical entries in architectural order: embeddings/norm,
        # prefix blocks, recurrent blocks, suffix blocks, final norm, head.
        for name, target in ordered:
            source_name = name
            if source_name not in file_keys:
                if name in alias_targets and alias_targets[name] in file_keys:
                    source_name = alias_targets[name]
                else:
                    # Alias key in file for a canonical parameter.
                    candidates = [a for a, c in alias_targets.items() if c == name and a in file_keys]
                    if candidates:
                        source_name = candidates[0]
                    else:
                        if verify_keys:
                            raise RuntimeError(f"Missing tensor {name} in {path}")
                        continue
            tensor = f.get_tensor(source_name)
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: checkpoint {tuple(tensor.shape)}, model {tuple(target.shape)}"
                )
            with torch.no_grad():
                if tensor.dtype != target.dtype:
                    target.copy_(tensor.to(dtype=target.dtype))
                else:
                    target.copy_(tensor)
            nbytes = int(tensor.numel() * tensor.element_size())
            total_bytes += nbytes
            loaded.append(name)

            group = ".".join(name.split(".")[:2]) if name.startswith(
                ("prefix_blocks.", "recurrent_blocks.", "suffix_blocks.")
            ) else name.split(".")[0]
            if current_group is None or current_group["name"] != group:
                current_group = {"name": group, "tensors": 0, "bytes": 0}
                layer_groups.append(current_group)
            current_group["tensors"] += 1
            current_group["bytes"] += nbytes
            del tensor
            if progress_callback is not None:
                progress_callback(name, nbytes)

    return {
        "checkpoint": str(path),
        "tensors_loaded": len(loaded),
        "bytes_loaded": int(total_bytes),
        "aliases": aliases,
        "layer_groups": layer_groups,
        "loading": "memory_mapped_tensor_by_tensor",
    }


def build_model_for_config(config: KSAMCV1Config) -> torch.nn.Module:
    """Build the model architecture selected by the config.

    ``config.gemma4`` selects the Gemma-4-compatible LoopMoE architecture
    (per-layer head dims, dual RoPE, sliding windows, KV sharing, per-layer
    embeddings, logit softcapping); otherwise the original KS AMC V1 model is
    used.
    """
    if getattr(config, "gemma4", None):
        from .gemma4 import KSAMCGemma4LoopMoE

        return KSAMCGemma4LoopMoE(config)
    return KSAMCV1Model(config)


def load_safetensors_model(
    checkpoint_path: str | os.PathLike[str],
    config: KSAMCV1Config,
    *,
    device: str = "cpu",
    metadata: Optional[Dict[str, Any]] = None,
    progress_callback=None,
) -> Tuple[KSAMCV1Model, Dict[str, Any]]:
    """Construct a meta model, materialise once, then load mmap tensor-by-tensor."""
    path = Path(checkpoint_path)
    if metadata is None:
        metadata = read_safetensors_metadata(path)
    aliases = dict(metadata.get("shared_aliases", {}))

    # Build on meta so no random weight initialisation or full state_dict is
    # needed before loading.
    with torch.device("meta"):
        model = build_model_for_config(config)
    model = model.to_empty(device="cpu")
    if config.tie_word_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    elif "lm_head.weight" in aliases and aliases["lm_head.weight"] == "tok_emb.weight":
        model.lm_head.weight = model.tok_emb.weight
    # Non-persistent buffers (RoPE cos/sin, causal masks, router counters) are
    # not in the checkpoint and must be recomputed after meta materialisation.
    if hasattr(model, "reinitialize_non_persistent_buffers"):
        model.reinitialize_non_persistent_buffers()

    load_report = load_model_state_safetensors(
        model,
        path,
        verify_keys=True,
        progress_callback=progress_callback,
    )
    # Verify ties post-load when configured.
    if config.tie_word_embeddings and not (
        model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    ):
        raise RuntimeError("Tied lm_head/tok_emb storage was not preserved after load")
    if device != "cpu":
        model = model.to(device)
    model.eval()
    return model, load_report


# ---------------------------------------------------------------------------
# Generic nested-state safetensors packing (optimizer / scaler / RNG)
# ---------------------------------------------------------------------------
def pack_state_to_safetensors(obj: Any, path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Save a nested Python/tensor structure to safetensors + return skeleton.

    Tensor leaves become keys ``tensor_000000`` in the safetensors file and
    are referenced by the returned JSON-serialisable skeleton.  The file is
    written atomically.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}

    def pack(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            key = f"tensor_{len(tensors):06d}"
            tensors[key] = value.detach().cpu().contiguous()
            return {
                "__tensor__": key,
                "shape": list(value.shape),
                "dtype": str(value.dtype).replace("torch.", ""),
            }
        if isinstance(value, dict):
            return {"__dict__": [[pack(k), pack(v)] for k, v in value.items()]}
        if isinstance(value, list):
            return {"__list__": [pack(v) for v in value]}
        if isinstance(value, tuple):
            return {"__tuple__": [pack(v) for v in value]}
        if isinstance(value, torch.dtype):
            return {"__dtype__": str(value).replace("torch.", "")}
        if isinstance(value, torch.device):
            return {"__device__": str(value)}
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    skeleton = pack(obj)
    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        save_file(tensors, str(tmp), metadata={"format": "ks_amc_nested_state_v1"})
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return skeleton


def unpack_state_from_safetensors(
    path: str | os.PathLike[str],
    skeleton: Any,
) -> Any:
    """Reconstruct a nested structure produced by ``pack_state_to_safetensors``."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        def unpack(value: Any) -> Any:
            if isinstance(value, dict):
                if "__tensor__" in value:
                    # Clone so tensors do not depend on the mmap lifetime.
                    return f.get_tensor(value["__tensor__"]).clone()
                if "__dtype__" in value:
                    return getattr(torch, value["__dtype__"])
                if "__device__" in value:
                    return torch.device(value["__device__"])
                if "__dict__" in value:
                    return {unpack(k): unpack(v) for k, v in value["__dict__"]}
                if "__list__" in value:
                    return [unpack(v) for v in value["__list__"]]
                if "__tuple__" in value:
                    return tuple(unpack(v) for v in value["__tuple__"])
            return value

        return unpack(skeleton)


# ---------------------------------------------------------------------------
# Conversion metadata helpers
# ---------------------------------------------------------------------------
def metadata_from_checkpoint_dict(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Return the non-weight metadata payload stored in a safetensors header."""
    meta = {k: v for k, v in checkpoint.items() if k != "model"}
    return meta
