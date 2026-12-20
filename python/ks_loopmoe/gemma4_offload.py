"""Memory-bounded runtime for the full Gemma-4-derived LoopMoE checkpoint.

The converted 42-layer model is ~9.8B parameters (~19.5 GB BF16) and cannot
be resident on a 12 GB CPU machine.  This engine runs it anyway:

* **Resident**: token embedding (needed every step for the tied LM head),
  PLE context projection + norm, final norm, and the trainable components
  (routers, recurrent loop gates, optional expert-LoRA deltas) in fp32.
* **Streamed**: every other frozen weight (attention projections, expert
  FFNs, per-block norms/PLE tensors/layer_scalar) is fetched tensor-by-tensor
  from the memory-mapped checkpoint at each block execution and injected into
  a freshly materialised block module.  With gradient checkpointing the block
  is re-materialised and re-injected during backward (deterministic), so peak
  weight memory is one block, never the model.
* **PLE table** (262144 x 10752, 5.6 GB): rows are gathered directly from
  the file (only the requested token rows are touched), never materialised.

The block computation itself is the exact ``Gemma4Block`` from
``ks_loopmoe.gemma4`` (reference-validated against the official
transformers implementation), so the engine cannot drift from the validated
math.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor

from .checkpoint import (
    pack_state_to_safetensors,
    read_safetensors_metadata,
    unpack_state_from_safetensors,
)
from .config import KSAMCV1Config
from .gemma4 import (
    Gemma4Block,
    Gemma4BlockSpec,
    Gemma4Spec,
    build_gemma4_attention_mask,
)
from .streaming_safetensors import read_safetensors_header


class RowGatherEmbedding:
    """Gather embedding rows straight from a safetensors file region.

    Avoids materialising multi-GB embedding tables; only the requested rows
    are read (OS page cache makes repeated small reads cheap).
    """

    def __init__(self, path: Path, key: str, header: Dict[str, Any], data_start: int):
        info = header[key]
        if info["dtype"] != "BF16":
            raise ValueError("RowGatherEmbedding supports BF16 tables only")
        self.path = Path(path)
        self.shape = tuple(int(s) for s in info["shape"])
        self.width = self.shape[1]
        self.row_bytes = self.width * 2
        self.begin = data_start + info["data_offsets"][0]
        self._fh = open(self.path, "rb", buffering=0)

    def gather(self, ids: Tensor) -> Tensor:
        """Return ``[len(ids), width]`` BF16 rows for the given flat ids."""
        ids_list = ids.reshape(-1).tolist()
        out = torch.empty((len(ids_list), self.width), dtype=torch.bfloat16)
        if not ids_list:
            return out
        ids_t = torch.tensor(ids_list, dtype=torch.long)
        if int(ids_t.max().item()) >= self.shape[0] or int(ids_t.min().item()) < 0:
            raise IndexError("token id out of range for embedding table")
        buf = torch.empty((len(ids_list), self.width), dtype=torch.uint16)
        for i, tok_id in enumerate(ids_list):
            self._fh.seek(self.begin + tok_id * self.row_bytes)
            chunk = self._fh.readinto(buf[i].numpy().view("uint8") if False else _as_u8(buf, i))
            if chunk != self.row_bytes:
                raise IOError(f"Short read gathering row {tok_id}")
        return buf.view(torch.bfloat16)

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def _as_u8(buf: torch.Tensor, row: int) -> memoryview:
    """Memoryview of one uint16 row reinterpreted as bytes (for readinto)."""
    flat = buf.view(-1)
    start = row * buf.shape[-1]
    end = start + buf.shape[-1]
    return flat[start:end].untyped_storage().memory_view()[: 0] if False else memoryview(
        flat.numpy()[start:end].data
    )


@dataclass
class TrainableState:
    """The small, genuinely-new trainable components of the model."""

    routers: Dict[int, Tensor]  # recurrent block index -> [num_routed, hidden]
    loop_gates: Dict[int, Tensor]  # recurrent block index -> [iterations]
    lora_A: Dict[Tuple[int, int], Tensor]  # (block, expert) -> [r, intermediate]
    lora_B: Dict[Tuple[int, int], Tensor]  # (block, expert) -> [hidden, r]

    def named_tensors(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        for idx, t in self.routers.items():
            out[f"routers.{idx}"] = t
        for idx, t in self.loop_gates.items():
            out[f"loop_gates.{idx}"] = t
        for (b, e), t in self.lora_A.items():
            out[f"lora_A.{b}.{e}"] = t
        for (b, e), t in self.lora_B.items():
            out[f"lora_B.{b}.{e}"] = t
        return out

    def total_params(self) -> int:
        return sum(int(t.numel()) for t in self.named_tensors().values())


class OffloadedGemma4Engine:
    """Bounded-RAM forward/generate/train engine for the full checkpoint."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        lora_rank: int = 0,
        seed: int = 42,
        threads: int = 4,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.dtype = dtype
        self.seed = int(seed)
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

        # LoRA rank override for training builds (checkpoint stores rank 0).
        if lora_rank > 0:
            self.config.gemma4 = dict(self.config.gemma4)
            self.config.gemma4["expert_lora_rank"] = int(lora_rank)
        self.spec = Gemma4Spec.from_config(self.config)
        spec = self.spec

        self.header, self.data_start = read_safetensors_header(self.weights_path)
        self.source_keys = {k for k in self.header if k != "__metadata__"}

        from safetensors import safe_open

        self._st_handle = safe_open(str(self.weights_path), framework="pt", device="cpu")

        # --- Resident small tensors -------------------------------------
        lm = "model.language_model."
        self.tok_emb = self._load_tensor(lm + "embed_tokens.weight").to(dtype)
        self.per_layer_model_projection = self._load_tensor(
            lm + "per_layer_model_projection.weight"
        ).to(dtype)
        self.per_layer_projection_norm_weight = self._load_tensor(
            lm + "per_layer_projection_norm.weight"
        ).to(dtype)
        self.final_norm_weight = self._load_tensor(lm + "norm.weight").to(dtype)

        self.ple_embed = RowGatherEmbedding(
            self.weights_path, lm + "embed_tokens_per_layer.weight", self.header, self.data_start
        )

        # Per-block resident scalars (tiny): norms, q/k norms, PLE gate/proj,
        # layer_scalar.  Keyed by block path.
        self.block_small: Dict[str, Dict[str, Tensor]] = {}
        for block in spec.blocks:
            src = f"{lm}layers.{block.source_layer}."
            small = {
                "input_layernorm.weight": self._load_tensor(src + "input_layernorm.weight").to(dtype),
                "post_attention_layernorm.weight": self._load_tensor(src + "post_attention_layernorm.weight").to(dtype),
                "pre_feedforward_layernorm.weight": self._load_tensor(src + "pre_feedforward_layernorm.weight").to(dtype),
                "post_feedforward_layernorm.weight": self._load_tensor(src + "post_feedforward_layernorm.weight").to(dtype),
                "attention.q_norm.weight": self._load_tensor(src + "self_attn.q_norm.weight").to(dtype),
                "per_layer_input_gate.weight": self._load_tensor(src + "per_layer_input_gate.weight").to(dtype),
                "per_layer_projection.weight": self._load_tensor(src + "per_layer_projection.weight").to(dtype),
                "post_per_layer_input_norm.weight": self._load_tensor(src + "post_per_layer_input_norm.weight").to(dtype),
                "layer_scalar": self._load_tensor(src + "layer_scalar").to(dtype),
            }
            if not block.is_kv_shared:
                small["attention.k_norm.weight"] = self._load_tensor(src + "self_attn.k_norm.weight").to(dtype)
            self.block_small[block.block_path] = small

        # --- RoPE tables (computed, not stored) --------------------------
        self._cos_sin_cache: Dict[Tuple[str, int, int], Tuple[Tensor, Tensor]] = {}

        # --- Trainable components ---------------------------------------
        torch.manual_seed(seed)
        self.trainable: Optional[nn.Module] = None
        if lora_rank >= 0 and self._wants_trainable():
            self.trainable = self._build_trainable(lora_rank)

    # -- loading helpers ---------------------------------------------------
    def _wants_trainable(self) -> bool:
        return True

    def _build_trainable(self, lora_rank: int) -> nn.Module:
        spec = self.spec
        hidden = spec.hidden_size
        inter = spec.intermediate_size
        module = nn.Module()
        state = TrainableState(routers={}, loop_gates={}, lora_A={}, lora_B={})
        rec_idx = 0
        for block in spec.blocks:
            if block.section != "recurrent":
                continue
            if block.num_routed_experts > 0:
                w = torch.empty(block.num_routed_experts, hidden)
                nn.init.normal_(w, 0.0, self.config.initializer_range)
                state.routers[rec_idx] = nn.Parameter(w)
            state.loop_gates[rec_idx] = nn.Parameter(torch.ones(self.config.num_recurrent_iterations))
            if lora_rank > 0:
                for e in range(block.num_routed_experts):
                    a = torch.empty(lora_rank, inter)
                    nn.init.normal_(a, 0.0, 1.0 / math.sqrt(max(lora_rank, 1)))
                    b = torch.zeros(hidden, lora_rank)
                    state.lora_A[(rec_idx, e)] = nn.Parameter(a)
                    state.lora_B[(rec_idx, e)] = nn.Parameter(b)
            rec_idx += 1
        for name, param in state.named_parameters():
            module.register_parameter(name.replace(".", "_"), param)
        module._ks_state = state  # typed accessor
        module.train()
        return module

    def load_trainable_state(self, state: TrainableState) -> None:
        """Overwrite trainable components with values loaded from disk."""
        if self.trainable is None:
            self.trainable = self._build_trainable(
                int(self.config.gemma4.get("expert_lora_rank", 0))
            )
        ts = self.trainable._ks_state
        with torch.no_grad():
            for idx, t in state.routers.items():
                if idx in ts.routers and ts.routers[idx].shape == t.shape:
                    ts.routers[idx].copy_(t.to(ts.routers[idx].dtype))
            for idx, t in state.loop_gates.items():
                if idx in ts.loop_gates:
                    ts.loop_gates[idx].copy_(t.to(ts.loop_gates[idx].dtype))
            for key, t in state.lora_A.items():
                if key in ts.lora_A:
                    ts.lora_A[key].copy_(t.to(ts.lora_A[key].dtype))
            for key, t in state.lora_B.items():
                if key in ts.lora_B:
                    ts.lora_B[key].copy_(t.to(ts.lora_B[key].dtype))

    def trainable_state(self) -> TrainableState:
        return self.trainable._ks_state

    def trainable_parameters(self) -> List[Tuple[str, Tensor]]:
        if self.trainable is None:
            return []
        return [(name, p) for name, p in self.trainable.named_parameters()]

    def _load_tensor(self, key: str) -> Tensor:
        if key not in self.source_keys:
            raise KeyError(f"Missing tensor in checkpoint: {key}")
        return self._st_handle.get_tensor(key)

    # -- block materialisation ---------------------------------------------
    def _fetch_block_weights(self, block: Gemma4BlockSpec) -> Dict[str, Tensor]:
        """Stream one block's frozen weights from the checkpoint."""
        lm = "model.language_model."
        src = f"{lm}layers.{block.source_layer}."
        path = block.block_path
        small = self.block_small[path]
        weights: Dict[str, Tensor] = {
            f"{k}": v for k, v in small.items()
        }
        weights["attention.q_proj.weight"] = self._load_tensor(src + "self_attn.q_proj.weight")
        weights["attention.o_proj.weight"] = self._load_tensor(src + "self_attn.o_proj.weight")
        if not block.is_kv_shared:
            weights["attention.k_proj.weight"] = self._load_tensor(src + "self_attn.k_proj.weight")
            weights["attention.v_proj.weight"] = self._load_tensor(src + "self_attn.v_proj.weight")
        expert_kinds = [("shared_experts", j) for j in range(self.spec.num_shared_experts)]
        expert_kinds += [("routed_experts", j) for j in range(block.num_routed_experts)]
        for kind, j in expert_kinds:
            base = f"{path}.moe.{kind}.{j}"
            weights[f"{base}.gate_proj.weight"] = self._load_tensor(src + "mlp.gate_proj.weight")
            weights[f"{base}.up_proj.weight"] = self._load_tensor(src + "mlp.up_proj.weight")
            weights[f"{base}.down_proj.weight"] = self._load_tensor(src + "mlp.down_proj.weight")
        return weights

    def _materialise_block(
        self, block: Gemma4BlockSpec, weights: Dict[str, Tensor]
    ) -> Gemma4Block:
        with torch.device("meta"):
            blk = Gemma4Block(self.config, self.spec, block)
        blk = blk.to_empty(device="cpu")
        blk = blk.to(self.dtype)
        # Inject streamed weights (names mirror the module attribute paths).
        mapping = {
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
                base = f"{blk.moe.block.block_path}.moe.{kind}.{j}"
                if f"{base}.gate_proj.weight" in weights:
                    mapping[f"{base}.gate_proj.weight"] = expert.gate_proj.weight
                    mapping[f"{base}.up_proj.weight"] = expert.up_proj.weight
                    mapping[f"{base}.down_proj.weight"] = expert.down_proj.weight
        with torch.no_grad():
            for name, param in mapping.items():
                tensor = weights[name]
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"Shape mismatch injecting {name}: {tuple(tensor.shape)} vs {tuple(param.shape)}"
                    )
                param.copy_(tensor.to(dtype=param.dtype))
        blk.layer_scalar.copy_(weights["layer_scalar"].to(blk.layer_scalar.dtype))
        if blk.moe.router is not None:
            blk.moe.router.reset_counters()
        return blk

    def _attach_trainable(self, blk: Gemma4Block, rec_idx: Optional[int], lora_rank: int) -> None:
        if self.trainable is None or rec_idx is None:
            return
        ts = self.trainable._ks_state
        if rec_idx in ts.routers and blk.moe.router is not None:
            blk.moe.router.router.weight = ts.routers[rec_idx]
        if lora_rank > 0:
            for e, expert in enumerate(blk.moe.routed_experts):
                if (rec_idx, e) in ts.lora_A:
                    expert.lora_A = ts.lora_A[(rec_idx, e)]
                    expert.lora_B = ts.lora_B[(rec_idx, e)]

    # -- PLE ----------------------------------------------------------------
    def _compute_ple(self, input_ids: Tensor, x_emb: Tensor) -> Tensor:
        spec = self.spec
        batch, seq_len = input_ids.shape
        ple_id = self.ple_embed.gather(input_ids.reshape(-1))
        ple_id = ple_id.view(batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim)
        ple_id = ple_id * spec.per_layer_embed_scale
        ple_ctx = self.per_layer_model_projection(x_emb)
        ple_ctx = ple_ctx * spec.per_layer_model_projection_scale
        ple_ctx = ple_ctx.view(batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim)
        # per_layer_projection_norm: RMSNorm over the last dim (with scale).
        ple_ctx = ple_ctx.float()
        rms = torch.sqrt(ple_ctx.pow(2).mean(-1, keepdim=True) + self.spec.rms_norm_eps)
        ple_ctx = (ple_ctx / rms * self.per_layer_projection_norm_weight.float()).to(x_emb.dtype)
        return (ple_ctx + ple_id) * spec.per_layer_input_scale

    # -- RoPE ----------------------------------------------------------------
    def _cos_sin(self, layer_type: str, offset: int, seq_len: int) -> Tuple[Tensor, Tensor]:
        key = (layer_type, offset, seq_len)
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
        else:
            proportion = float(params.get("partial_rotary_factor", 1.0))
            rope_angles = int(proportion * head_dim // 2)
            inv_rot = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
            inv_freq = torch.cat([inv_rot, torch.zeros(head_dim // 2 - rope_angles)])
        positions = torch.arange(offset, offset + seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        out = (freqs.cos().to(self.dtype), freqs.sin().to(self.dtype))
        if len(self._cos_sin_cache) < 512:
            self._cos_sin_cache[key] = out
        return out

    # -- forward ---------------------------------------------------------------
    def _execution_order(self) -> List[Tuple[Gemma4BlockSpec, Optional[int]]]:
        """(block, recurrent_index) pairs in execution order with iteration gates."""
        order: List[Tuple[Gemma4BlockSpec, Optional[int]]] = []
        rec_idx = 0
        for block in self.spec.blocks:
            if block.section == "recurrent":
                order.append((block, rec_idx))
                rec_idx += 1
            else:
                order.append((block, None))
        return order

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
        """Run the full looped model.  Returns (logits, aux_loss, router_logits)."""
        spec = self.spec
        config = self.config
        batch, seq_len = input_ids.shape
        lora_rank = int(spec.expert_lora_rank)

        x = self.tok_emb(input_ids) * spec.embed_scale
        ple = self._compute_ple(input_ids, x)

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

        # Execution plan: prefix once, recurrent x iterations, suffix once.
        plan: List[Tuple[Gemma4BlockSpec, Optional[int], int]] = []
        for block in spec.blocks:
            if block.section == "prefix":
                plan.append((block, None, 0))
        rec_blocks = [b for b in spec.blocks if b.section == "recurrent"]
        for iteration in range(config.num_recurrent_iterations):
            for j, block in enumerate(rec_blocks):
                plan.append((block, j, iteration))
        for block in spec.blocks:
            if block.section == "suffix":
                plan.append((block, None, 0))

        layer_idx = 0

        def run_block(block: Gemma4BlockSpec, rec_idx: Optional[int], iteration: int):
            nonlocal x, layer_idx, aux_total
            weights = self._fetch_block_weights(block)
            blk = self._materialise_block(block, weights)
            self._attach_trainable(blk, rec_idx, lora_rank)
            if training:
                blk.train()
            else:
                blk.eval()

            ple_slice = ple[:, :, block.source_layer, :]
            cos, sin = self._cos_sin(block.layer_type, position_offset, seq_len)
            attn_mask = build_gemma4_attention_mask(
                spec, block.layer_type, q_positions, position_offset + seq_len, attention_mask
            )
            cache_slot = kv_cache[layer_idx]
            if block.is_kv_shared:
                cache_slot = None

            block_input = x
            out, new_kv, router_logits, aux = blk(
                x, ple_slice, cos, sin, attn_mask, cache_slot, shared_kv
            )
            if rec_idx is not None and self.trainable is not None:
                gate = self.trainable._ks_state.loop_gates[rec_idx][iteration]
                out = block_input + gate * (out - block_input)
            if use_cache and new_kv is not None and not block.is_kv_shared:
                kv_cache[layer_idx] = new_kv
            if router_logits is not None:
                router_logits_list.append(router_logits)
            if return_aux_loss:
                aux_total = aux_total + aux.detach().float() if not training else aux_total + aux
            x = out
            layer_idx += 1
            del weights, blk

        for block, rec_idx, iteration in plan:
            if training and torch.is_grad_enabled():
                # Gradient checkpointing: the block (and its injected weights)
                # are re-materialised deterministically during backward.
                def _ckpt_fn(x_in: Tensor, _b=block, _r=rec_idx, _it=iteration):
                    return run_block_capture(x_in, _b, _r, _it)

                # run_block mutates `x` via nonlocal; for checkpointing we use
                # a functional wrapper instead.
                x, aux_total, router_logits_list = self._run_block_checkpointed(
                    x, block, rec_idx, iteration, ple, shared_kv,
                    q_positions, position_offset, seq_len, attention_mask,
                    kv_cache, layer_idx, use_cache, training,
                    aux_total, router_logits_list,
                )
            else:
                run_block(block, rec_idx, iteration)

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

    def _run_block_checkpointed(
        self, x, block, rec_idx, iteration, ple, shared_kv, q_positions,
        position_offset, seq_len, attention_mask, kv_cache, layer_idx,
        use_cache, training, aux_total, router_logits_list,
    ):
        spec = self.spec
        config = self.config
        lora_rank = int(spec.expert_lora_rank)

        def fn(x_in: Tensor):
            weights = self._fetch_block_weights(block)
            blk = self._materialise_block(block, weights)
            self._attach_trainable(blk, rec_idx, lora_rank)
            blk.train()
            ple_slice = ple[:, :, block.source_layer, :]
            cos, sin = self._cos_sin(block.layer_type, position_offset, seq_len)
            attn_mask = build_gemma4_attention_mask(
                spec, block.layer_type, q_positions,
                position_offset + seq_len, attention_mask,
            )
            cache_slot = kv_cache[layer_idx]
            if block.is_kv_shared:
                cache_slot = None
            block_input = x_in
            out, new_kv, router_logits, aux = blk(
                x_in, ple_slice, cos, sin, attn_mask, cache_slot, shared_kv
            )
            if rec_idx is not None and self.trainable is not None:
                gate = self.trainable._ks_state.loop_gates[rec_idx][iteration]
                out = block_input + gate * (out - block_input)
            if use_cache and new_kv is not None and not block.is_kv_shared:
                kv_cache[layer_idx] = new_kv
            del weights, blk
            return out, aux, router_logits

        out, aux, router_logits = torch.utils.checkpoint.checkpoint(
            fn, x, use_reentrant=False
        )
        router_logits_list.append(router_logits)
        return out, aux_total + aux, router_logits_list

    # -- generation ------------------------------------------------------------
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
            torch.tensor(eos_ids, dtype=torch.long) if eos_ids else None
        )

        generated = input_ids
        next_input = input_ids
        past_length = 0
        max_new_tokens = min(int(max_new_tokens), max_len - input_ids.shape[1])
        for _ in range(max_new_tokens):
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
            if temperature is not None and temperature > 0:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cumprobs > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = 0
                    logits[remove.scatter(1, sorted_indices, remove)] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if eos_tensor is not None:
                if (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1).all():
                    break
            next_input = next_token
        return generated

    # -- lifecycle ---------------------------------------------------------------
    def close(self) -> None:
        self.ple_embed.close()
        try:
            self._st_handle.__exit__(None, None, None)
        except Exception:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
