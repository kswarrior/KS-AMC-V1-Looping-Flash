"""Memory-bounded runtime for the full Gemma-4-derived LoopMoE checkpoint.

The converted 42-layer model is ~9.8B parameters (~18.4 GB BF16) and cannot
be resident on a 12 GB CPU machine.  This engine runs it anyway:

* **Resident**: token embedding (needed every step for the tied LM head),
  PLE context projection + norm, final norm, small per-block tensors (norms,
  q/k norms, PLE gate/projection, layer_scalar) and the trainable components
  (routers, recurrent loop gates, optional expert-LoRA deltas) in fp32.
* **Streamed**: every other frozen weight (attention projections, expert
  FFNs) is fetched tensor-by-tensor from the memory-mapped checkpoint at each
  block execution and injected into a freshly materialised block module.
  With gradient checkpointing the block is re-materialised and re-injected
  during backward (deterministic), so peak frozen-weight memory is one block,
  never the model.
* **PLE table** (262144 x 10752, 5.6 GB): rows are gathered directly from
  the file (only the requested token rows are touched), never materialised.

The block computation itself is the exact reference-validated ``Gemma4Block``
from :mod:`ks_loopmoe.gemma4`, so the engine cannot drift from the validated
math.  Trainable components are fp32 ``nn.Parameter`` objects shared into the
per-execution blocks; frozen weights stay bf16.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor

from .checkpoint import (
    compute_file_sha256,
    read_safetensors_metadata,
    unpack_state_from_safetensors,
)
from .config import KSAMCV1Config
from .gemma4 import (
    Gemma4Block,
    Gemma4BlockSpec,
    Gemma4Spec,
    KSAMCGemma4LoopMoE,
    build_gemma4_attention_mask,
)
from .streaming_safetensors import read_safetensors_header


class RowGatherEmbedding:
    """Gather embedding rows straight from a safetensors file region.

    Avoids materialising multi-GB embedding tables; only the requested rows
    are read (the OS page cache makes repeated small reads cheap).
    """

    def __init__(
        self,
        path: Path,
        key: str,
        header: Dict[str, Any],
        data_start: int,
        lock: Optional[threading.Lock] = None,
    ):
        info = header[key]
        if info["dtype"] != "BF16":
            raise ValueError("RowGatherEmbedding supports BF16 tables only")
        self.path = Path(path)
        self.shape = tuple(int(s) for s in info["shape"])
        self.width = self.shape[1]
        self.row_bytes = self.width * 2
        self.begin = data_start + info["data_offsets"][0]
        self._fh = open(self.path, "rb", buffering=0)
        self._lock = lock

    def gather(self, ids: Tensor) -> Tensor:
        """Return ``[len(ids), width]`` BF16 rows for the given flat ids."""
        ids_list = [int(i) for i in ids.reshape(-1).tolist()]
        if not ids_list:
            return torch.empty((0, self.width), dtype=torch.bfloat16)
        if min(ids_list) < 0 or max(ids_list) >= self.shape[0]:
            raise IndexError("token id out of range for embedding table")
        raw = bytearray(len(ids_list) * self.row_bytes)
        view = memoryview(raw)
        for i, tok_id in enumerate(ids_list):
            if self._lock is not None:
                with self._lock:
                    self._fh.seek(self.begin + tok_id * self.row_bytes)
                    chunk = self._fh.readinto(
                        view[i * self.row_bytes : (i + 1) * self.row_bytes]
                    )
            else:
                self._fh.seek(self.begin + tok_id * self.row_bytes)
                chunk = self._fh.readinto(
                    view[i * self.row_bytes : (i + 1) * self.row_bytes]
                )
            if chunk != self.row_bytes:
                raise IOError(f"Short read gathering row {tok_id}")
        out = torch.frombuffer(raw, dtype=torch.uint16)
        return out.view(torch.bfloat16).reshape(len(ids_list), self.width).clone()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


@dataclass
class TrainableState:
    """The small, genuinely-new trainable components of the model.

    ``routers``/``loop_gates`` are keyed by recurrent-block index; LoRA
    matrices are keyed by ``(recurrent_block_index, expert_index)``.  Values
    are fp32 ``nn.Parameter`` objects shared with the execution blocks.
    """

    routers: Dict[int, nn.Parameter] = field(default_factory=dict)
    loop_gates: Dict[int, nn.Parameter] = field(default_factory=dict)
    lora_A: Dict[Tuple[int, int], nn.Parameter] = field(default_factory=dict)
    lora_B: Dict[Tuple[int, int], nn.Parameter] = field(default_factory=dict)

    def named_tensors(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        for idx, t in sorted(self.routers.items()):
            out[f"routers.{idx}"] = t
        for idx, t in sorted(self.loop_gates.items()):
            out[f"loop_gates.{idx}"] = t
        for (b, e), t in sorted(self.lora_A.items()):
            out[f"lora_A.{b}.{e}"] = t
        for (b, e), t in sorted(self.lora_B.items()):
            out[f"lora_B.{b}.{e}"] = t
        return out

    def total_params(self) -> int:
        return sum(int(t.numel()) for t in self.named_tensors().values())

    def clone(self) -> "TrainableState":
        return TrainableState(
            routers={k: v.detach().clone() for k, v in self.routers.items()},
            loop_gates={k: v.detach().clone() for k, v in self.loop_gates.items()},
            lora_A={k: v.detach().clone() for k, v in self.lora_A.items()},
            lora_B={k: v.detach().clone() for k, v in self.lora_B.items()},
        )

    @classmethod
    def from_payload(cls, payload: Dict[str, Tensor]) -> "TrainableState":
        """Build a state from ``named_tensors()`` keys (training state payload)."""
        state = cls()
        for name, tensor in payload.items():
            if not isinstance(tensor, Tensor):
                raise ValueError(f"Trainable tensor {name!r} is not a tensor")
            if name.startswith("routers."):
                state.routers[int(name.split(".")[1])] = nn.Parameter(
                    tensor.detach().clone().float()
                )
            elif name.startswith("loop_gates."):
                state.loop_gates[int(name.split(".")[1])] = nn.Parameter(
                    tensor.detach().clone().float()
                )
            elif name.startswith("lora_A."):
                _, block_idx, expert_idx = name.split(".")
                state.lora_A[(int(block_idx), int(expert_idx))] = nn.Parameter(
                    tensor.detach().clone().float()
                )
            elif name.startswith("lora_B."):
                _, block_idx, expert_idx = name.split(".")
                state.lora_B[(int(block_idx), int(expert_idx))] = nn.Parameter(
                    tensor.detach().clone().float()
                )
            else:
                raise ValueError(f"Unexpected trainable tensor name: {name!r}")
        return state


class OffloadedGemma4Engine:
    """Bounded-RAM forward/generate/train engine for the full checkpoint."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        lora_rank: Optional[int] = None,
        seed: int = 42,
        trainable_state_path: Optional[str | Path] = None,
        overlay_dir: Optional[str | Path] = None,
        cache_recurrent_blocks: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.dtype = dtype
        self.seed = int(seed)
        self.training = False
        self.cache_recurrent_blocks = bool(cache_recurrent_blocks)
        self._recurrent_block_cache: Dict[str, Gemma4Block] = {}
        self._io_lock = threading.Lock()
        self.weights_path = self.checkpoint_dir / "model.safetensors"
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Missing weights: {self.weights_path}")

        meta = read_safetensors_metadata(self.weights_path)
        config_dict = meta.get("model_config")
        if config_dict is None:
            with open(self.checkpoint_dir / "config.json", "r", encoding="utf-8") as fh:
                config_dict = json.load(fh)
        self.config = KSAMCV1Config(**config_dict)
        self.metadata = meta
        self.conversion = meta.get("conversion") or {}
        self.training_metadata: Dict[str, Any] = {}
        self.overlay_meta: Optional[Dict[str, Any]] = None
        self.trainable_state_meta: Optional[Dict[str, Any]] = None

        # Optional serving overlay (trained routers/loop-gates/LoRA).  The
        # 19 GB frozen weights are never rewritten: the overlay points at the
        # small trainable state file saved by the training loop.
        overlay_base = self.checkpoint_dir
        overlay_path = self.checkpoint_dir / "serving_overlay.json"
        if overlay_dir is not None:
            overlay_base = Path(overlay_dir)
            overlay_path = overlay_base / "serving_overlay.json"
            if not overlay_path.exists():
                raise FileNotFoundError(
                    f"Missing overlay manifest: {overlay_path} (expected --overlay-dir)"
                )
        state_path = (
            Path(trainable_state_path) if trainable_state_path is not None else None
        )
        skeleton_path: Optional[Path] = None
        meta_path: Optional[Path] = None
        overlay_rank: Optional[int] = None
        payload: Optional[Dict[str, Tensor]] = None
        if overlay_path.exists():
            with open(overlay_path, "r", encoding="utf-8") as fh:
                overlay = json.load(fh)
            if not isinstance(overlay, dict):
                raise ValueError(f"Invalid overlay manifest: {overlay_path}")
            expected_format = overlay.get("format")
            if expected_format not in (None, "ks_amc_v1_gemma4_overlay_v1"):
                raise ValueError(f"Unsupported overlay format: {expected_format!r}")
            self.overlay_meta = overlay
            if state_path is None:
                state_path = overlay_base / overlay.get(
                    "trainable_state_file", "training_state.safetensors"
                )
            skeleton_path = overlay_base / overlay.get(
                "training_state_skeleton_file", "training_state_skeleton.json"
            )
            meta_path = overlay_base / overlay.get(
                "trainable_state_meta_file", "training_state_meta.json"
            )
            if overlay.get("trainable_state_meta_sha256"):
                if not meta_path.exists():
                    raise FileNotFoundError(
                        f"Missing trainable state metadata: {meta_path}"
                    )
                actual_meta_sha = compute_file_sha256(meta_path)
                if actual_meta_sha != overlay["trainable_state_meta_sha256"]:
                    raise ValueError(
                        "Trainable state metadata SHA-256 mismatch: "
                        f"expected {overlay['trainable_state_meta_sha256']}, got {actual_meta_sha}"
                    )
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as fh:
                    self.trainable_state_meta = json.load(fh)
            if overlay.get("training_report_sha256"):
                report_path = overlay_base / overlay.get(
                    "training_report_file", "training_report.json"
                )
                if not report_path.exists():
                    raise FileNotFoundError(
                        f"Missing training report referenced by overlay: {report_path}"
                    )
                actual_report_sha = compute_file_sha256(report_path)
                if actual_report_sha != overlay["training_report_sha256"]:
                    raise ValueError(
                        "Training report SHA-256 mismatch: "
                        f"expected {overlay['training_report_sha256']}, got {actual_report_sha}"
                    )
            if overlay.get("lora_rank") is not None:
                overlay_rank = int(overlay["lora_rank"])
                if lora_rank is not None and int(lora_rank) != overlay_rank:
                    raise ValueError(
                        f"lora_rank={lora_rank} conflicts with overlay lora_rank={overlay_rank}"
                    )
            self.training_metadata = dict(overlay.get("training") or {})
            expected_base_sha = overlay.get("base_checkpoint_sha256")
            if expected_base_sha:
                # Compare against the sidecar integrity manifest / conversion
                # report when present; the 19 GB file itself is verified by
                # scripts/verify_checkpoint.py.
                observed_base_sha = None
                integrity_path = self.checkpoint_dir / "integrity.json"
                if integrity_path.exists():
                    try:
                        observed_base_sha = json.loads(
                            integrity_path.read_text(encoding="utf-8")
                        ).get("checkpoint_sha256")
                    except Exception:
                        observed_base_sha = None
                if observed_base_sha is not None and observed_base_sha != expected_base_sha:
                    raise ValueError(
                        "Overlay base checkpoint SHA-256 mismatch: "
                        f"overlay expects {expected_base_sha}, base manifest has {observed_base_sha}"
                    )
            if state_path is not None and state_path.exists():
                expected_sha = overlay.get("trainable_state_sha256")
                if expected_sha:
                    actual_sha = compute_file_sha256(state_path)
                    if actual_sha != expected_sha:
                        raise ValueError(
                            "Trainable overlay SHA-256 mismatch: "
                            f"expected {expected_sha}, got {actual_sha}"
                        )
        if state_path is not None:
            if not state_path.exists():
                raise FileNotFoundError(f"Missing trainable state: {state_path}")
            if skeleton_path is None:
                for candidate in (
                    state_path.parent / "training_state_skeleton.json",
                    state_path.with_suffix(".skeleton.json"),
                ):
                    if candidate.exists():
                        skeleton_path = candidate
                        break
            if skeleton_path is None or not skeleton_path.exists():
                raise FileNotFoundError(
                    f"Missing training state skeleton next to {state_path}"
                )
            if (
                self.overlay_meta is not None
                and self.overlay_meta.get("training_state_skeleton_sha256")
            ):
                actual_skeleton_sha = compute_file_sha256(skeleton_path)
                expected_skeleton_sha = self.overlay_meta[
                    "training_state_skeleton_sha256"
                ]
                if actual_skeleton_sha != expected_skeleton_sha:
                    raise ValueError(
                        "Training state skeleton SHA-256 mismatch: "
                        f"expected {expected_skeleton_sha}, got {actual_skeleton_sha}"
                    )
            with open(skeleton_path, "r", encoding="utf-8") as fh:
                skeleton = json.load(fh)
            restored = unpack_state_from_safetensors(state_path, skeleton)
            payload = restored.get("trainable") if isinstance(restored, dict) else None
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Trainable state payload missing in {state_path}"
                )

        if lora_rank is None:
            if overlay_rank is not None:
                lora_rank = overlay_rank
            elif payload is not None:
                ranks = sorted(
                    {
                        int(t.shape[0])
                        for k, t in payload.items()
                        if k.startswith("lora_A.") and t.ndim == 2
                    }
                )
                if len(ranks) > 1:
                    raise ValueError(f"Inconsistent LoRA ranks in state: {ranks}")
                lora_rank = ranks[0] if ranks else 0
            else:
                lora_rank = int((config_dict.get("gemma4") or {}).get("expert_lora_rank", 0))
        self.lora_rank = int(lora_rank)
        self._trainable_state_path = state_path
        self.trainable_state_path = state_path

        # LoRA rank override for training builds (step-0 checkpoints store 0).
        if self.lora_rank > 0:
            self.config.gemma4 = dict(self.config.gemma4)
            self.config.gemma4["expert_lora_rank"] = self.lora_rank
        self.spec = Gemma4Spec.from_config(self.config)

        self.header, self.data_start = read_safetensors_header(self.weights_path)
        self.source_keys = {k for k in self.header if k != "__metadata__"}

        # Direct file reads (no mmap): the OS page cache still accelerates
        # repeated reads, but touched file pages never accumulate in the
        # process RSS the way they do through a memory-mapped safetensors
        # handle.  This keeps the 19.3 GB checkpoint bounded on small machines.
        self._raw_fh = open(self.weights_path, "rb", buffering=0)

        # --- Resident tensors (small) ------------------------------------
        # Checkpoint tensors use KS AMC target naming (tok_emb.weight,
        # {block_path}.*, ...), not the source HuggingFace naming.
        self.tok_emb = self._load_tensor("tok_emb.weight").to(dtype)
        self.per_layer_model_projection = self._load_tensor(
            "per_layer_model_projection.weight"
        ).to(dtype)
        self.per_layer_projection_norm_weight = self._load_tensor(
            "per_layer_projection_norm.weight"
        ).to(dtype)
        self.final_norm_weight = self._load_tensor("final_norm.weight").to(dtype)
        self.ple_embed = RowGatherEmbedding(
            self.weights_path,
            "per_layer_tok_emb.weight",
            self.header,
            self.data_start,
            lock=self._io_lock,
        )

        # Per-block resident small tensors (tiny; avoid re-fetching per exec).
        self.block_small: Dict[str, Dict[str, Tensor]] = {}
        for block in self.spec.blocks:
            path = block.block_path
            small = {
                "input_layernorm.weight": self._load_tensor(f"{path}.input_layernorm.weight").to(dtype),
                "post_attention_layernorm.weight": self._load_tensor(f"{path}.post_attention_layernorm.weight").to(dtype),
                "pre_feedforward_layernorm.weight": self._load_tensor(f"{path}.pre_feedforward_layernorm.weight").to(dtype),
                "post_feedforward_layernorm.weight": self._load_tensor(f"{path}.post_feedforward_layernorm.weight").to(dtype),
                "attention.q_norm.weight": self._load_tensor(f"{path}.attention.q_norm.weight").to(dtype),
                "per_layer_input_gate.weight": self._load_tensor(f"{path}.per_layer_input_gate.weight").to(dtype),
                "per_layer_projection.weight": self._load_tensor(f"{path}.per_layer_projection.weight").to(dtype),
                "post_per_layer_input_norm.weight": self._load_tensor(f"{path}.post_per_layer_input_norm.weight").to(dtype),
                "layer_scalar": self._load_tensor(f"{path}.layer_scalar").to(dtype),
            }
            if not block.is_kv_shared:
                small["attention.k_norm.weight"] = self._load_tensor(f"{path}.attention.k_norm.weight").to(dtype)
            self.block_small[block.block_path] = small

        self._cos_sin_cache: Dict[Tuple[str, int, int], Tuple[Tensor, Tensor]] = {}

        # --- Trainable components -----------------------------------------
        self.trainable: Optional[nn.Module] = None
        self._trainable_state: Optional[TrainableState] = None
        self._build_trainable(self.lora_rank)
        self._sync_trainable_from_checkpoint()
        if payload is not None:
            self.load_trainable_state(TrainableState.from_payload(payload))
        self.parameter_count = self._compute_parameter_count()

    # -- loading helpers ------------------------------------------------------
    _RAW_DTYPE_MAP = {
        "BF16": (torch.uint16, torch.bfloat16),
        "F32": (torch.float32, torch.float32),
        "F16": (torch.uint16, torch.float16),
    }

    def _load_tensor(self, key: str) -> Tensor:
        """Read one tensor directly from the checkpoint file (no mmap)."""
        if key not in self.source_keys:
            raise KeyError(f"Missing tensor in checkpoint: {key}")
        info = self.header[key]
        begin, end = info["data_offsets"]
        length = int(end - begin)
        if info["dtype"] not in self._RAW_DTYPE_MAP:
            raise ValueError(f"Unsupported dtype for direct read: {info['dtype']}")
        base_dtype, target_dtype = self._RAW_DTYPE_MAP[info["dtype"]]
        buf = bytearray(length)
        view = memoryview(buf)
        offset = 0
        with self._io_lock:
            self._raw_fh.seek(self.data_start + begin)
            while offset < length:
                chunk = self._raw_fh.readinto(view[offset:])
                if not chunk:
                    raise IOError(f"Short read for tensor {key}")
                offset += chunk
        flat = torch.frombuffer(buf, dtype=base_dtype)
        if base_dtype != target_dtype:
            flat = flat.view(target_dtype)
        return flat.view([int(s) for s in info["shape"]])

    def check_all_tensors_finite(self) -> Dict[str, Any]:
        """Stream every checkpoint tensor and check for NaN/Inf (bounded RAM)."""
        import numpy as np

        nonfinite: List[str] = []
        tensors_checked = 0
        float_tensors = 0
        bytes_checked = 0
        dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4}
        exponent_masks = {
            "BF16": (np.uint16, np.uint16(0x7F80)),
            "F16": (np.uint16, np.uint16(0x7C00)),
            "F32": (np.uint32, np.uint32(0x7F800000)),
        }
        chunk_bytes = 64 * 1024 * 1024
        with open(self.weights_path, "rb", buffering=0) as fh:
            for key, info in self.header.items():
                if key == "__metadata__":
                    continue
                tensors_checked += 1
                begin, end = info["data_offsets"]
                length = int(end - begin)
                bytes_checked += length
                dtype = info["dtype"]
                if dtype not in exponent_masks:
                    continue
                float_tensors += 1
                np_type, mask = exponent_masks[dtype]
                elem = dtype_bytes[dtype]
                fh.seek(self.data_start + begin)
                remaining = length
                bad = False
                carry = b""
                while remaining > 0:
                    chunk = fh.read(min(chunk_bytes, remaining))
                    if not chunk:
                        raise IOError(f"Short read checking tensor {key}")
                    remaining -= len(chunk)
                    data = carry + chunk
                    usable = (len(data) // elem) * elem
                    carry = data[usable:]
                    if usable:
                        arr = np.frombuffer(data[:usable], dtype=np_type)
                        if bool(((arr & mask) == mask).any()):
                            bad = True
                            break
                if bad:
                    nonfinite.append(key)
        return {
            "passed": not nonfinite,
            "tensors_checked": tensors_checked,
            "float_tensors_checked": float_tensors,
            "bytes_checked": bytes_checked,
            "nonfinite_tensors": nonfinite,
        }

    def _build_trainable(self, lora_rank: int) -> None:
        spec = self.spec
        hidden = spec.hidden_size
        inter = spec.intermediate_size
        generator = torch.Generator().manual_seed(self.seed)
        state = TrainableState()
        rec_idx = 0
        for block in spec.blocks:
            if block.section != "recurrent":
                continue
            if block.num_routed_experts > 0:
                w = torch.empty(block.num_routed_experts, hidden)
                nn.init.normal_(w, 0.0, self.config.initializer_range, generator=generator)
                state.routers[rec_idx] = nn.Parameter(w)
            state.loop_gates[rec_idx] = nn.Parameter(
                torch.ones(self.config.num_recurrent_iterations)
            )
            if lora_rank > 0:
                for e in range(block.num_routed_experts):
                    a = torch.empty(lora_rank, inter)
                    nn.init.normal_(a, 0.0, 1.0 / math.sqrt(max(lora_rank, 1)), generator=generator)
                    b = torch.zeros(hidden, lora_rank)
                    state.lora_A[(rec_idx, e)] = nn.Parameter(a)
                    state.lora_B[(rec_idx, e)] = nn.Parameter(b)
            rec_idx += 1
        module = nn.Module()
        for name, param in state.named_tensors().items():
            module.register_parameter(name.replace(".", "_"), param)
        self.trainable = module
        self._trainable_state = state

    def _sync_trainable_from_checkpoint(self) -> None:
        """Load checkpoint router/loop_gate values into the trainable state.

        Step-0 checkpoints contain seeded router weights and ones loop gates;
        trained exports contain the trained values.  LoRA deltas are absent
        from step-0 checkpoints (B stays zero => exact preservation).
        """
        spec = self.spec
        state = self._trainable_state
        if state is None:
            return
        rec_idx = 0
        with torch.no_grad():
            for block in spec.blocks:
                if block.section != "recurrent":
                    continue
                router_key = f"{block.block_path}.moe.router.router.weight"
                if rec_idx in state.routers and router_key in self.source_keys:
                    ckpt_w = self._load_tensor(router_key)
                    state.routers[rec_idx].copy_(ckpt_w.to(state.routers[rec_idx].dtype))
                gate_key = f"{block.block_path}.loop_gate"
                if gate_key in self.source_keys:
                    ckpt_g = self._load_tensor(gate_key)
                    state.loop_gates[rec_idx].copy_(ckpt_g.to(state.loop_gates[rec_idx].dtype))
                rec_idx += 1

    def load_trainable_state(self, state: TrainableState) -> None:
        """Overwrite trainable components with values loaded from disk.

        The loaded state must match the engine's trainable parameter set
        exactly (routers, loop gates and, when configured, every expert LoRA
        pair) so a truncated/partial state file cannot be silently served.
        """
        ts = self._trainable_state
        if ts is None:
            raise RuntimeError("Engine has no trainable state")
        if set(state.routers) != set(ts.routers):
            raise ValueError(
                "Router state key mismatch: "
                f"expected {sorted(ts.routers)}, got {sorted(state.routers)}"
            )
        if set(state.loop_gates) != set(ts.loop_gates):
            raise ValueError(
                "Loop gate state key mismatch: "
                f"expected {sorted(ts.loop_gates)}, got {sorted(state.loop_gates)}"
            )
        if set(state.lora_A) != set(ts.lora_A) or set(state.lora_B) != set(ts.lora_B):
            raise ValueError(
                "LoRA state key mismatch: "
                f"expected {len(ts.lora_A)} pairs (rank={self.lora_rank}), "
                f"got A={len(state.lora_A)} B={len(state.lora_B)}"
            )
        with torch.no_grad():
            for idx, t in state.routers.items():
                if tuple(ts.routers[idx].shape) != tuple(t.shape):
                    raise ValueError(f"Router {idx} shape mismatch: {tuple(t.shape)}")
                ts.routers[idx].copy_(t.to(ts.routers[idx].dtype))
            for idx, t in state.loop_gates.items():
                if tuple(ts.loop_gates[idx].shape) != tuple(t.shape):
                    raise ValueError(f"Loop gate {idx} shape mismatch: {tuple(t.shape)}")
                ts.loop_gates[idx].copy_(t.to(ts.loop_gates[idx].dtype))
            for key, t in state.lora_A.items():
                if tuple(ts.lora_A[key].shape) != tuple(t.shape):
                    raise ValueError(f"LoRA A {key} shape mismatch: {tuple(t.shape)}")
                ts.lora_A[key].copy_(t.to(ts.lora_A[key].dtype))
            for key, t in state.lora_B.items():
                if tuple(ts.lora_B[key].shape) != tuple(t.shape):
                    raise ValueError(f"LoRA B {key} shape mismatch: {tuple(t.shape)}")
                ts.lora_B[key].copy_(t.to(ts.lora_B[key].dtype))

    def trainable_state(self) -> TrainableState:
        assert self._trainable_state is not None
        return self._trainable_state

    def trainable_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        if self.trainable is None:
            return []
        return list(self.trainable.named_parameters())

    def parameters(self):
        """Minimal ``nn.Module``-style parameter iterator for chat helpers.

        Chat helpers only need a parameter to resolve the target device; the
        trainable components are always resident fp32 CPU parameters.
        """
        if self.trainable is not None:
            return self.trainable.parameters()
        return iter([torch.empty(0)])

    def train(self, mode: bool = True) -> "OffloadedGemma4Engine":
        self.training = bool(mode)
        if self.trainable is not None:
            self.trainable.train(self.training)
        return self

    def eval(self) -> "OffloadedGemma4Engine":
        return self.train(False)

    def _compute_parameter_count(self) -> int:
        """Count parameters of the architecture without allocating weights."""
        prev_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            with torch.device("meta"):
                meta = KSAMCGemma4LoopMoE(self.config)
            return int(meta.num_parameters())
        finally:
            torch.set_default_dtype(prev_default)

    def num_parameters(self, count_embeddings: bool = True) -> int:
        if count_embeddings:
            return int(self.parameter_count)
        return int(self.parameter_count - 2 * self.config.vocab_size * self.spec.hidden_size)

    # -- block materialisation ---------------------------------------------------
    def _fetch_block_weights(self, block: Gemma4BlockSpec) -> Dict[str, Tensor]:
        """Stream one block's frozen weights from the checkpoint."""
        path = block.block_path
        weights: Dict[str, Tensor] = dict(self.block_small[path])
        weights["attention.q_proj.weight"] = self._load_tensor(f"{path}.attention.q_proj.weight")
        weights["attention.o_proj.weight"] = self._load_tensor(f"{path}.attention.o_proj.weight")
        if not block.is_kv_shared:
            weights["attention.k_proj.weight"] = self._load_tensor(f"{path}.attention.k_proj.weight")
            weights["attention.v_proj.weight"] = self._load_tensor(f"{path}.attention.v_proj.weight")
        expert_kinds = [("shared_experts", j) for j in range(self.spec.num_shared_experts)]
        expert_kinds += [("routed_experts", j) for j in range(block.num_routed_experts)]
        for kind, j in expert_kinds:
            base = f"{path}.moe.{kind}.{j}"
            weights[f"{base}.gate_proj.weight"] = self._load_tensor(f"{base}.gate_proj.weight")
            weights[f"{base}.up_proj.weight"] = self._load_tensor(f"{base}.up_proj.weight")
            weights[f"{base}.down_proj.weight"] = self._load_tensor(f"{base}.down_proj.weight")
        return weights

    def _materialise_block(
        self, block: Gemma4BlockSpec, weights: Dict[str, Tensor]
    ) -> Gemma4Block:
        # Materialised blocks may be cached and later reused for training
        # after an inference-mode evaluation pass.  Construct their buffers
        # as ordinary tensors so backward/checkpointing can touch them later.
        with torch.inference_mode(False):
            return self._materialise_block_impl(block, weights)

    def _materialise_block_impl(
        self, block: Gemma4BlockSpec, weights: Dict[str, Tensor]
    ) -> Gemma4Block:
        prev_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            with torch.device("meta"):
                blk = Gemma4Block(self.config, self.spec, block)
            blk = blk.to_empty(device="cpu")
        finally:
            torch.set_default_dtype(prev_default)

        mapping: Dict[str, Tensor] = {
            "input_layernorm.weight": blk.input_layernorm.weight,
            "post_attention_layernorm.weight": blk.post_attention_layernorm.weight,
            "pre_feedforward_layernorm.weight": blk.pre_feedforward_layernorm.weight,
            "post_feedforward_layernorm.weight": blk.post_feedforward_layernorm.weight,
            "attention.q_proj.weight": blk.attention.q_proj.weight,
            "attention.o_proj.weight": blk.attention.o_proj.weight,
            "attention.q_norm.weight": blk.attention.q_norm.weight,
            "per_layer_input_gate.weight": blk.per_layer_input_gate.weight,
            "per_layer_projection.weight": blk.per_layer_projection.weight,
            "post_per_layer_input_norm.weight": blk.post_per_layer_input_norm.weight,
        }
        if not block.is_kv_shared:
            mapping["attention.k_proj.weight"] = blk.attention.k_proj.weight
            mapping["attention.v_proj.weight"] = blk.attention.v_proj.weight
            mapping["attention.k_norm.weight"] = blk.attention.k_norm.weight
        for kind in ("shared_experts", "routed_experts"):
            experts = getattr(blk.moe, kind)
            for j, expert in enumerate(experts):
                base = f"{block.block_path}.moe.{kind}.{j}"
                if f"{base}.gate_proj.weight" in weights:
                    mapping[f"{base}.gate_proj.weight"] = expert.gate_proj.weight
                    mapping[f"{base}.up_proj.weight"] = expert.up_proj.weight
                    mapping[f"{base}.down_proj.weight"] = expert.down_proj.weight
        with torch.no_grad():
            for name, param in mapping.items():
                tensor = weights[name]
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"Shape mismatch injecting {name}: "
                        f"{tuple(tensor.shape)} vs {tuple(param.shape)}"
                    )
                param.copy_(tensor.to(dtype=param.dtype))
        blk.layer_scalar.copy_(weights["layer_scalar"].to(blk.layer_scalar.dtype))
        if blk.moe.router is not None:
            blk.moe.router.reset_counters()
            # Offloaded training recomputes checkpointed blocks during
            # backward; stochastic router jitter would make recomputation
            # differ from the forward pass.  The new routers are trained with
            # deterministic top-k logic + load-balancing aux loss instead.
            blk.moe.router.jitter_noise = 0.0
        return blk

    def _get_cached_recurrent_block(
        self, block: Gemma4BlockSpec, rec_idx: int
    ) -> Gemma4Block:
        """Lazily materialise and cache one recurrent block in RAM.

        The full unique recurrent section is 7.0 GB (BF16) while the total
        checkpoint is 19.3 GB; caching only these repeatedly executed blocks
        keeps peak RSS well inside the 12 GB budget while removing most of
        the per-call file reads (recurrent blocks execute twice per forward
        and are re-fetched again by gradient-checkpoint backward).
        """
        cached = self._recurrent_block_cache.get(block.block_path)
        if cached is not None:
            return cached
        weights = self._fetch_block_weights(block)
        blk = self._materialise_block(block, weights)
        self._attach_trainable(blk, rec_idx, int(self.spec.expert_lora_rank))
        del weights
        self._recurrent_block_cache[block.block_path] = blk
        return blk

    def _attach_trainable(
        self, blk: Gemma4Block, rec_idx: Optional[int], lora_rank: int
    ) -> None:
        state = self._trainable_state
        if state is None or rec_idx is None:
            return
        if rec_idx in state.routers and blk.moe.router is not None:
            blk.moe.router.router.weight = state.routers[rec_idx]
        if lora_rank > 0:
            for e, expert in enumerate(blk.moe.routed_experts):
                if (rec_idx, e) in state.lora_A:
                    expert.lora_A = state.lora_A[(rec_idx, e)]
                    expert.lora_B = state.lora_B[(rec_idx, e)]

    # -- PLE / RoPE -----------------------------------------------------------------
    def _compute_ple(self, input_ids: Tensor, x_emb: Tensor) -> Tensor:
        spec = self.spec
        batch, seq_len = input_ids.shape
        # The PLE table is stored BF16 in the checkpoint; rows are gathered
        # from file and cast to the engine compute dtype.
        ple_id = self.ple_embed.gather(input_ids.reshape(-1)).to(self.dtype)
        ple_id = ple_id.view(batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim)
        ple_id = ple_id * spec.per_layer_embed_scale
        ple_ctx = F.linear(x_emb, self.per_layer_model_projection)
        ple_ctx = ple_ctx * spec.per_layer_model_projection_scale
        ple_ctx = ple_ctx.view(batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim)
        ple_ctx = ple_ctx.float()
        rms = torch.sqrt(ple_ctx.pow(2).mean(-1, keepdim=True) + spec.rms_norm_eps)
        ple_ctx = (ple_ctx / rms * self.per_layer_projection_norm_weight.float()).to(x_emb.dtype)
        return (ple_ctx + ple_id) * spec.per_layer_input_scale

    def _cos_sin(self, layer_type: str, offset: int, seq_len: int) -> Tuple[Tensor, Tensor]:
        # Tensors created under torch.inference_mode() are "inference tensors"
        # and cannot be saved for backward; never read or populate the cache
        # from inference-mode forwards.
        inference = torch.is_inference_mode_enabled()
        key = (layer_type, offset, seq_len)
        if not inference:
            cached = self._cos_sin_cache.get(key)
            if cached is not None:
                return cached
        spec = self.spec
        head_dim = spec.head_dim_for_type(layer_type)
        params = spec.rope_parameters[layer_type]
        rope_type = str(params.get("rope_type", "default"))
        theta = float(params["rope_theta"])
        if rope_type == "default":
            inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        elif rope_type == "proportional":
            proportion = float(params.get("partial_rotary_factor", 1.0))
            rope_angles = int(proportion * head_dim // 2)
            inv_rot = 1.0 / (
                theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
            )
            inv_freq = torch.cat([inv_rot, torch.zeros(head_dim // 2 - rope_angles)])
        else:
            raise ValueError(f"Unsupported Gemma-4 RoPE type: {rope_type}")
        positions = torch.arange(offset, offset + seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        # Keep cos/sin in fp32: apply_rotary_emb upcasts activations and
        # rotates in fp32, exactly like the reference-validated module path.
        out = (freqs.cos(), freqs.sin())
        if not inference and len(self._cos_sin_cache) < 512:
            self._cos_sin_cache[key] = out
        return out

    # -- forward --------------------------------------------------------------------
    def _plan(self) -> List[Tuple[Gemma4BlockSpec, Optional[int], int]]:
        plan: List[Tuple[Gemma4BlockSpec, Optional[int], int]] = []
        rec_idx = 0
        rec_blocks = [b for b in self.spec.blocks if b.section == "recurrent"]
        for block in self.spec.blocks:
            if block.section == "prefix":
                plan.append((block, None, 0))
        for iteration in range(self.config.num_recurrent_iterations):
            for j, block in enumerate(rec_blocks):
                plan.append((block, j, iteration))
        for block in self.spec.blocks:
            if block.section == "suffix":
                plan.append((block, None, 0))
        del rec_idx
        return plan

    def _run_one(
        self,
        x: Tensor,
        block: Gemma4BlockSpec,
        rec_idx: Optional[int],
        iteration: int,
        ple: Tensor,
        shared_kv: Dict[str, Tuple[Tensor, Tensor]],
        q_positions: Tensor,
        position_offset: int,
        seq_len: int,
        attention_mask: Optional[Tensor],
        kv_cache: Optional[List[Optional[Tuple[Tensor, Tensor]]]],
        layer_idx: int,
        use_cache: bool,
        training: bool,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tuple[Tensor, Tensor]]]:
        cached_block = None
        if (
            self.cache_recurrent_blocks
            and block.section == "recurrent"
            and rec_idx is not None
        ):
            blk = self._get_cached_recurrent_block(block, rec_idx)
            cached_block = blk
        else:
            weights = self._fetch_block_weights(block)
            blk = self._materialise_block(block, weights)
            self._attach_trainable(blk, rec_idx, int(self.spec.expert_lora_rank))
            del weights
        blk.train(training)
        if blk.moe.router is not None:
            blk.moe.router.reset_counters()

        ple_slice = ple[:, :, block.source_layer, :]
        cos, sin = self._cos_sin(block.layer_type, position_offset, seq_len)
        attn_mask = build_gemma4_attention_mask(
            self.spec, block.layer_type, q_positions,
            position_offset + seq_len, attention_mask,
        )
        cache_slot = None if block.is_kv_shared else (kv_cache[layer_idx] if kv_cache is not None else None)

        block_input = x
        out, new_kv, router_logits, aux = blk(
            x, ple_slice, cos, sin, attn_mask, cache_slot, shared_kv
        )
        if rec_idx is not None and self._trainable_state is not None:
            gate = self._trainable_state.loop_gates[rec_idx][iteration]
            if gate.dtype != out.dtype:
                gate = gate.to(out.dtype)
            out = block_input + gate * (out - block_input)
        if cached_block is None:
            del blk
        return out, aux, router_logits, new_kv

    def forward(
        self,
        input_ids: Tensor,
        *,
        training: bool = False,
        use_cache: bool = False,
        kv_cache: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None,
        position_offset: int = 0,
        return_aux_loss: bool = True,
        attention_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, List[Tensor]]:
        """Run the full looped model.  Returns (logits, aux_loss, router_logits).

        In training mode the frozen prefix blocks are run without building a
        graph (they contain no trainable components), and every recurrent /
        suffix block is wrapped in non-reentrant gradient checkpointing with
        explicit shared-KV tensor arguments (providers return their K/V as
        outputs) so gradient recomputation uses the exact forward-time K/V.
        """
        spec = self.spec
        config = self.config
        batch, seq_len = input_ids.shape

        x = self.tok_emb[input_ids] * spec.embed_scale
        ple = self._compute_ple(input_ids, x)
        if training and torch.is_grad_enabled() and not x.requires_grad:
            # Prefix blocks are frozen source weights and cannot contribute
            # parameter gradients; detach so checkpointing starts from a
            # clean leaf at the first trainable block.
            x = x.detach()

        q_positions = torch.arange(position_offset, position_offset + seq_len)
        shared_kv: Dict[str, Tuple[Tensor, Tensor]] = {}
        aux_total = torch.zeros((), dtype=torch.float32)
        router_logits_list: List[Tensor] = []

        num_effective = (
            config.num_prefix_blocks
            + config.num_recurrent_blocks * config.num_recurrent_iterations
            + config.num_suffix_blocks
        )
        if kv_cache is None:
            kv_cache = [None] * num_effective

        layer_idx = 0
        use_checkpoint = training and torch.is_grad_enabled()
        for block, rec_idx, iteration in self._plan():
            kv_snapshot = dict(shared_kv) if shared_kv else {}
            has_router = block.num_routed_experts > 0

            if use_checkpoint and block.section == "prefix":
                # Frozen prefix: no trainable parameters, no graph needed.
                with torch.no_grad():
                    out, aux, router_logits, new_kv = self._run_one(
                        x, block, rec_idx, iteration, ple, kv_snapshot,
                        q_positions, position_offset, seq_len, attention_mask,
                        kv_cache, layer_idx, use_cache, False,
                    )
            elif use_checkpoint:
                if not x.requires_grad:
                    x = x.detach().requires_grad_(True)

                if block.is_kv_provider:
                    def fn(
                        x_in: Tensor,
                        _b=block, _r=rec_idx, _it=iteration, _li=layer_idx,
                        _skv=kv_snapshot,
                    ):
                        out_, aux_, rl_, nkv_ = self._run_one(
                            x_in, _b, _r, _it, ple, _skv, q_positions,
                            position_offset, seq_len, attention_mask, kv_cache,
                            _li, False, True,
                        )
                        if nkv_ is None:
                            raise RuntimeError("KV provider block returned no K/V")
                        if _b.num_routed_experts > 0:
                            return out_, aux_, rl_, nkv_[0], nkv_[1]
                        return out_, aux_, nkv_[0], nkv_[1]

                    outputs = torch.utils.checkpoint.checkpoint(
                        fn, x, use_reentrant=False
                    )
                    if has_router:
                        out, aux, router_logits, k_new, v_new = outputs
                    else:
                        out, aux, k_new, v_new = outputs
                        router_logits = None
                    new_kv = (k_new, v_new)
                elif block.is_kv_shared:
                    if block.layer_type not in kv_snapshot:
                        raise RuntimeError(
                            f"KV-shared block {block.block_path} has no provider K/V "
                            f"for layer type {block.layer_type!r}"
                        )
                    shared_provider_kv = kv_snapshot[block.layer_type]

                    def fn(
                        x_in: Tensor, k_in: Tensor, v_in: Tensor,
                        _b=block, _r=rec_idx, _it=iteration, _li=layer_idx,
                    ):
                        skv = {_b.layer_type: (k_in, v_in)}
                        out_, aux_, rl_, _ = self._run_one(
                            x_in, _b, _r, _it, ple, skv, q_positions,
                            position_offset, seq_len, attention_mask, kv_cache,
                            _li, False, True,
                        )
                        if _b.num_routed_experts > 0:
                            return out_, aux_, rl_
                        return out_, aux_

                    outputs = torch.utils.checkpoint.checkpoint(
                        fn, x, shared_provider_kv[0], shared_provider_kv[1],
                        use_reentrant=False,
                    )
                    if has_router:
                        out, aux, router_logits = outputs
                    else:
                        out, aux = outputs
                        router_logits = None
                    new_kv = None
                else:
                    def fn(
                        x_in: Tensor,
                        _b=block, _r=rec_idx, _it=iteration, _li=layer_idx,
                        _skv=kv_snapshot,
                    ):
                        out_, aux_, rl_, _ = self._run_one(
                            x_in, _b, _r, _it, ple, _skv, q_positions,
                            position_offset, seq_len, attention_mask, kv_cache,
                            _li, False, True,
                        )
                        if _b.num_routed_experts > 0:
                            return out_, aux_, rl_
                        return out_, aux_

                    outputs = torch.utils.checkpoint.checkpoint(
                        fn, x, use_reentrant=False
                    )
                    if has_router:
                        out, aux, router_logits = outputs
                    else:
                        out, aux = outputs
                        router_logits = None
                    new_kv = None
            else:
                out, aux, router_logits, new_kv = self._run_one(
                    x, block, rec_idx, iteration, ple, kv_snapshot,
                    q_positions, position_offset, seq_len, attention_mask,
                    kv_cache, layer_idx, use_cache, training,
                )

            if block.is_kv_provider and new_kv is not None:
                shared_kv[block.layer_type] = new_kv
            if (
                use_cache
                and new_kv is not None
                and not block.is_kv_shared
                and kv_cache is not None
            ):
                kv_cache[layer_idx] = new_kv

            x = out
            if router_logits is not None:
                router_logits_list.append(router_logits)
            if return_aux_loss:
                aux_total = aux_total + (
                    aux.detach().float() if not training else aux
                )
            layer_idx += 1

        # Final norm + tied head + softcap.
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + spec.rms_norm_eps)
        x = x / rms * self.final_norm_weight.float()
        x = x.to(self.dtype)
        logits = F.linear(x, self.tok_emb)
        if spec.final_logit_softcapping is not None:
            cap = spec.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits, aux_total, router_logits_list

    # -- generation -------------------------------------------------------------------
    def _sample_next_token(
        self,
        logits: Tensor,
        temperature: float,
        top_k: Optional[int],
        top_p: float,
    ) -> Tensor:
        if temperature is not None and temperature > 0:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float("inf")
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumprobs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = 0
                logits[remove.scatter(1, sorted_indices, remove)] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            return torch.multinomial(probs, num_samples=1)
        return torch.argmax(logits, dim=-1, keepdim=True)

    def _generate_token_tensors(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: float,
        eos_token_id: Optional[Any],
    ):
        config = self.config
        max_len = config.max_sequence_length
        if input_ids.shape[1] >= max_len:
            raise ValueError("Prompt too long for max_sequence_length")
        num_effective = (
            config.num_prefix_blocks
            + config.num_recurrent_blocks * config.num_recurrent_iterations
            + config.num_suffix_blocks
        )
        kv_cache: List[Optional[Tuple[Tensor, Tensor]]] = [None] * num_effective
        if eos_token_id is None:
            eos_ids: List[int] = []
        elif isinstance(eos_token_id, (list, tuple)):
            eos_ids = [int(e) for e in eos_token_id]
        else:
            eos_ids = [int(eos_token_id)]
        eos_tensor = (
            torch.tensor(eos_ids, dtype=torch.long, device=input_ids.device)
            if eos_ids
            else None
        )

        next_input = input_ids
        past_length = 0
        max_new_tokens = min(int(max_new_tokens), max_len - input_ids.shape[1])
        for _ in range(max_new_tokens):
            with torch.inference_mode():
                logits, _, _ = self.forward(
                    next_input,
                    training=False,
                    use_cache=True,
                    kv_cache=kv_cache,
                    position_offset=past_length,
                    return_aux_loss=False,
                )
                past_length += next_input.shape[1]
                logits = logits[:, -1, :]
                next_token = self._sample_next_token(
                    logits, temperature, top_k, top_p
                )
                if eos_tensor is not None:
                    stop = bool(
                        (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1).all().item()
                    )
                else:
                    stop = False
            yield next_token
            if stop:
                break
            next_input = next_token

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        eos_token_id: Optional[Any] = None,
    ) -> Tensor:
        generated = input_ids
        for next_token in self._generate_token_tensors(
            input_ids, max_new_tokens, temperature, top_k, top_p, eos_token_id
        ):
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    def generate_stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        eos_token_id: Optional[Any] = None,
    ):
        """Yield generated token ids one at a time (batch size 1)."""
        if input_ids.shape[0] != 1:
            raise ValueError("generate_stream supports batch size 1 only")
        for next_token in self._generate_token_tensors(
            input_ids, max_new_tokens, temperature, top_k, top_p, eos_token_id
        ):
            yield int(next_token[0, 0].item())

    # -- lifecycle ------------------------------------------------------------------------
    def close(self) -> None:
        self._recurrent_block_cache.clear()
        self.ple_embed.close()
        try:
            self._raw_fh.close()
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
