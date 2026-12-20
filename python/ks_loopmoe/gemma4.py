"""Gemma-4 compatible LoopMoE components for KS AMC V1 Looping Flash.

This module implements the Gemma-4 text-backbone semantics documented in
``docs/gemma4_maq_architecture.md`` (inspected from the real
``WaylonJBrown/Maq-1.0-4B-SWE`` checkpoint header and the transformers
``modeling_gemma4.py`` reference) inside the KS AMC V1 Looping Flash
architecture:

* per-layer attention geometry (head_dim 256 sliding / 512 full-attention)
* dual RoPE regimes: default RoPE (theta 1e4) for sliding layers and
  "proportional" RoPE (theta 1e6, partial_rotary_factor 0.25 -> 64 real
  frequencies + 192 zero NoPE frequencies for head_dim 512) for full layers
* sliding-window (512) causal attention vs full causal attention
* KV sharing: the last non-shared sliding/full layer (22/23 for the 42-layer
  source) publishes full-length K/V per layer type; the 18 KV-shared layers
  consume it while keeping their own Q/O projections
* per-layer RMSNorms (q/k norm with scale, v norm without scale), GELU-tanh
  gated MLPs, 30.0 final logit softcapping, runtime embedding scales
* Per-Layer Embeddings (PLE): packed ``embed_tokens_per_layer`` table,
  context projection, per-layer gate/projection injection and per-layer
  ``layer_scalar`` (preserved with the checkpoint's real trained values)

LoopMoE structure: all source layers map to unique prefix/recurrent/suffix
blocks; recurrent blocks are looped with shared weights (real recurrence) and
carry routed + shared experts initialized from the pretrained FFN with the
0.5 down-projection split, so shared + top-k weighted routed experts exactly
reconstruct the source MLP at step 0.  Routers and recurrent ``loop_gate``
scalars are the only new step-0 parameters; optional low-rank expert deltas
(``expert_lora_rank`` > 0) are new trainable components used by training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import KSAMCV1Config
from .model import KSAMCV1Output, RMSNorm, TopKRouter, apply_rotary_emb

GELU_TANH = "gelu_pytorch_tanh"


class ScalelessRMSNorm(nn.Module):
    """RMSNorm without a learned scale (Gemma-4 ``v_norm``)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        mean_squared = x.pow(2).mean(-1, keepdim=True) + self.eps
        return (x * torch.pow(mean_squared, -0.5)).to(dtype)


@dataclass
class Gemma4BlockSpec:
    """Per-unique-block Gemma-4 geometry derived from the source config."""

    block_path: str
    source_layer: int
    section: str  # "prefix" | "recurrent" | "suffix"
    layer_type: str
    head_dim: int
    is_kv_shared: bool
    is_kv_provider: bool
    num_routed_experts: int
    ple_column_start: int  # first column of this source layer's PLE slice


@dataclass
class Gemma4Spec:
    """Parsed + validated ``config.gemma4`` specification."""

    version: int
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_key_value_groups: int
    intermediate_size: int
    per_layer_dim: int
    per_layer_num_layers: int
    layer_types: List[str]
    head_dims: List[int]
    sliding_window: int
    num_kv_shared_layers: int
    first_kv_shared_layer: int
    kv_providers: Dict[str, int]
    rope_parameters: Dict[str, dict]
    rms_norm_eps: float
    final_logit_softcapping: Optional[float]
    hidden_activation: str
    num_shared_experts: int
    num_routed_experts_recurrent: int
    expert_lora_rank: int
    top_k: int
    max_sequence_length: int
    embed_scale: float
    per_layer_embed_scale: float
    per_layer_model_projection_scale: float
    per_layer_input_scale: float
    blocks: List[Gemma4BlockSpec]
    source_repo: Optional[str] = None
    excluded_source_components: Optional[List[str]] = None

    @classmethod
    def from_config(cls, config: KSAMCV1Config) -> "Gemma4Spec":
        g = config.gemma4
        if not isinstance(g, dict):
            raise ValueError("config.gemma4 must be a dict for the Gemma-4 architecture")

        layer_types = list(g["layer_types"])
        head_dims = [int(h) for h in g["head_dims"]]
        num_layers = len(layer_types)
        if len(head_dims) != num_layers:
            raise ValueError("layer_types and head_dims must have equal length")
        if any(lt not in ("sliding_attention", "full_attention") for lt in layer_types):
            raise ValueError(f"Unsupported Gemma-4 layer types: {set(layer_types)}")

        num_prefix = config.num_prefix_blocks
        num_recurrent = config.num_recurrent_blocks
        num_suffix = config.num_suffix_blocks
        if num_prefix + num_recurrent + num_suffix != num_layers:
            raise ValueError(
                "LoopMoE unique block count must match the source layer count to preserve "
                f"all weights: {num_prefix}+{num_recurrent}+{num_suffix} != {num_layers}"
            )

        num_kv_shared = int(g.get("num_kv_shared_layers", 0))
        first_shared = num_layers - num_kv_shared
        if num_kv_shared and first_shared <= 0:
            raise ValueError("num_kv_shared_layers leaves no KV-owning layers")
        kv_providers: Dict[str, int] = {}
        if num_kv_shared:
            for layer_type in sorted(set(layer_types[:first_shared])):
                idxs = [i for i in range(first_shared) if layer_types[i] == layer_type]
                if not idxs:
                    raise ValueError(
                        f"Layer type {layer_type!r} has no non-shared provider layer"
                    )
                kv_providers[layer_type] = idxs[-1]
            for layer_type in set(layer_types[first_shared:]):
                if layer_type not in kv_providers:
                    raise ValueError(
                        f"KV-shared layer type {layer_type!r} has no provider among "
                        "non-shared layers"
                    )

        per_layer_dim = int(g["per_layer_dim"])
        per_layer_num_layers = int(g["per_layer_num_layers"])
        if per_layer_num_layers != num_layers:
            raise ValueError("per_layer_num_layers must equal the source layer count")

        hidden = int(config.hidden_size)
        num_heads = int(g["num_attention_heads"])
        num_kv_heads = int(g["num_key_value_heads"])
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        num_routed_recurrent = int(g.get("num_routed_experts_recurrent", 0))
        blocks: List[Gemma4BlockSpec] = []
        for source_layer in range(num_layers):
            if source_layer < num_prefix:
                section, index = "prefix", source_layer
            elif source_layer < num_prefix + num_recurrent:
                section, index = "recurrent", source_layer - num_prefix
            else:
                section, index = "suffix", source_layer - num_prefix - num_recurrent
            block_path = f"{section}_blocks.{index}"
            layer_type = layer_types[source_layer]
            is_kv_shared = bool(num_kv_shared) and source_layer >= first_shared
            is_kv_provider = (
                (not is_kv_shared)
                and num_kv_shared > 0
                and kv_providers.get(layer_type) == source_layer
            )
            blocks.append(
                Gemma4BlockSpec(
                    block_path=block_path,
                    source_layer=source_layer,
                    section=section,
                    layer_type=layer_type,
                    head_dim=head_dims[source_layer],
                    is_kv_shared=is_kv_shared,
                    is_kv_provider=is_kv_provider,
                    num_routed_experts=num_routed_recurrent if section == "recurrent" else 0,
                    ple_column_start=source_layer * per_layer_dim,
                )
            )

        spec = cls(
            version=int(g.get("version", 1)),
            hidden_size=hidden,
            vocab_size=int(config.vocab_size),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            num_key_value_groups=num_heads // num_kv_heads,
            intermediate_size=int(g["intermediate_size"]),
            per_layer_dim=per_layer_dim,
            per_layer_num_layers=per_layer_num_layers,
            layer_types=layer_types,
            head_dims=head_dims,
            sliding_window=int(g.get("sliding_window", 0)),
            num_kv_shared_layers=num_kv_shared,
            first_kv_shared_layer=first_shared,
            kv_providers=kv_providers,
            rope_parameters=dict(g["rope_parameters"]),
            rms_norm_eps=float(g.get("rms_norm_eps", config.norm_eps)),
            final_logit_softcapping=(
                None
                if g.get("final_logit_softcapping") is None
                else float(g["final_logit_softcapping"])
            ),
            hidden_activation=str(g.get("hidden_activation", GELU_TANH)),
            num_shared_experts=int(config.num_shared_experts),
            num_routed_experts_recurrent=num_routed_recurrent,
            expert_lora_rank=int(g.get("expert_lora_rank", 0)),
            top_k=int(config.top_k),
            max_sequence_length=int(config.max_sequence_length),
            embed_scale=hidden**0.5,
            per_layer_embed_scale=per_layer_dim**0.5,
            per_layer_model_projection_scale=hidden**-0.5,
            per_layer_input_scale=2.0**-0.5,
            blocks=blocks,
            source_repo=g.get("source_repo"),
            excluded_source_components=g.get("excluded_source_components"),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.hidden_activation != GELU_TANH:
            raise ValueError(
                f"Only {GELU_TANH!r} hidden activation is implemented, got {self.hidden_activation}"
            )
        if not (1 <= self.top_k <= max(self.num_routed_experts_recurrent, 1)):
            raise ValueError("top_k out of range for routed expert count")
        if self.num_shared_experts < 1:
            raise ValueError("At least one shared expert is required")
        # head_dim consistency per layer type
        for layer_type in set(self.layer_types):
            dims = {
                self.head_dims[i]
                for i, lt in enumerate(self.layer_types)
                if lt == layer_type
            }
            if len(dims) != 1:
                raise ValueError(f"Inconsistent head_dim for layer type {layer_type}: {dims}")
        for block in self.blocks:
            if block.is_kv_shared and block.is_kv_provider:
                raise ValueError("KV-shared block cannot also be a KV provider")

    def head_dim_for_type(self, layer_type: str) -> int:
        for i, lt in enumerate(self.layer_types):
            if lt == layer_type:
                return self.head_dims[i]
        raise KeyError(layer_type)


class Gemma4RotaryEmbedding(nn.Module):
    """Per-layer-type RoPE with default and proportional (zero-padded) regimes.

    ``inv_freq`` for ``proportional`` RoPE contains the real frequencies
    followed by zeros so that the remaining head dimensions pass through
    unchanged under the ``rotate_half`` convention (cos=1, sin=0), matching
    transformers' ``_compute_proportional_rope_parameters``.
    """

    def __init__(self, spec: Gemma4Spec, max_seq_len: int):
        super().__init__()
        self.spec = spec
        self.max_seq_len = max_seq_len
        self.inv_freq: Dict[str, Tensor] = {}
        for layer_type, params in spec.rope_parameters.items():
            inv_freq = self._compute_inv_freq(layer_type, params)
            self.inv_freq[layer_type] = inv_freq
            self.register_buffer(f"{layer_type}_inv_freq", inv_freq, persistent=False)

    def _compute_inv_freq(self, layer_type: str, params: dict) -> Tensor:
        spec = self.spec
        head_dim = spec.head_dim_for_type(layer_type)
        rope_type = str(params.get("rope_type", "default"))
        theta = float(params["rope_theta"])
        if rope_type == "default":
            return 1.0 / (
                theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            )
        if rope_type == "proportional":
            proportion = float(params.get("partial_rotary_factor", 1.0))
            rope_angles = int(proportion * head_dim // 2)
            if rope_angles <= 0:
                raise ValueError("proportional RoPE with zero rotated angles")
            inv_rot = 1.0 / (
                theta
                ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
            )
            nope_angles = head_dim // 2 - rope_angles
            return torch.cat([inv_rot, torch.zeros(nope_angles, dtype=torch.float32)])
        raise ValueError(f"Unsupported Gemma-4 RoPE type: {rope_type}")

    def reinitialize_buffers(self) -> None:
        """Recompute non-persistent inv_freq buffers (meta materialization)."""
        for layer_type, params in self.spec.rope_parameters.items():
            inv_freq = self._compute_inv_freq(layer_type, params)
            self.inv_freq[layer_type] = inv_freq
            self.register_buffer(f"{layer_type}_inv_freq", inv_freq, persistent=False)

    def cos_sin(
        self, layer_type: str, offset: int, seq_len: int
    ) -> Tuple[Tensor, Tensor]:
        inv_freq = self.inv_freq[layer_type]
        end = offset + seq_len
        if end > self.max_seq_len:
            raise ValueError(
                f"Position {end} exceeds max_sequence_length {self.max_seq_len}"
            )
        positions = torch.arange(offset, end, device=inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq.float())
        return freqs.cos(), freqs.sin()


def build_gemma4_attention_mask(
    spec: Gemma4Spec,
    layer_type: str,
    q_positions: Tensor,
    kv_len: int,
    padding_mask: Optional[Tensor] = None,
) -> Tensor:
    """Boolean attention mask [B, 1, T, kv_len] (True = attend).

    Causal for all layers; additionally windowed to ``sliding_window``
    (``0 <= q_pos - kv_pos < sliding_window``) for sliding-attention layers,
    matching the HF sliding-window causal mask semantics.
    """
    device = q_positions.device
    i = q_positions[:, None].float()
    j = torch.arange(kv_len, device=device, dtype=torch.float32)[None, :]
    mask = j <= i
    if layer_type == "sliding_attention" and spec.sliding_window > 0:
        mask = mask & ((i - j) < float(spec.sliding_window))
    mask = mask[None, None, :, :]  # [1, 1, T, kv_len]
    if padding_mask is not None:
        # padding_mask: [B, kv_len] with 1 for real tokens
        mask = mask & padding_mask[:, None, None, :].to(mask.dtype)
    return mask


class Gemma4Attention(nn.Module):
    """Gemma-4 grouped-query attention with QK/V norms, dual RoPE and KV sharing."""

    def __init__(self, spec: Gemma4Spec, block: Gemma4BlockSpec):
        super().__init__()
        self.spec = spec
        self.block = block
        hidden = spec.hidden_size
        heads = spec.num_attention_heads
        kv_heads = spec.num_key_value_heads
        head_dim = block.head_dim
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=spec.rms_norm_eps)
        if not block.is_kv_shared:
            self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.k_norm = RMSNorm(head_dim, eps=spec.rms_norm_eps)
            self.v_norm = ScalelessRMSNorm(head_dim, eps=spec.rms_norm_eps)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_mask: Optional[Tensor],
        kv_cache: Optional[Tuple[Tensor, Tensor]],
        shared_kv: Dict[str, Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        batch, seq_len, _ = x.shape
        spec = self.spec
        block = self.block
        head_dim = block.head_dim

        q = self.q_proj(x).view(batch, seq_len, spec.num_attention_heads, head_dim)
        q = self.q_norm(q)
        q = apply_rotary_emb(q, cos, sin, style="hf_rotate_half")
        q = q.transpose(1, 2)

        new_cache: Optional[Tuple[Tensor, Tensor]] = None
        if block.is_kv_shared:
            k, v = shared_kv[block.layer_type]
        else:
            k = self.k_proj(x).view(batch, seq_len, spec.num_key_value_heads, head_dim)
            v = self.v_proj(x).view(batch, seq_len, spec.num_key_value_heads, head_dim)
            k = self.k_norm(k)
            k = apply_rotary_emb(k, cos, sin, style="hf_rotate_half")
            v = self.v_norm(v)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if kv_cache is not None:
                # K/V are in [B, heads, seq, head_dim] layout: the sequence
                # axis is dim=2.
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            if block.is_kv_provider:
                # Publish full-length K/V for the KV-shared layers of this type.
                shared_kv[block.layer_type] = (k, v)

        groups = spec.num_key_value_groups
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)

        # Gemma-4 uses scaling = 1.0 (the QK/V norms absorb the scale factor).
        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, scale=1.0
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch, seq_len, spec.num_attention_heads * head_dim)
        return self.o_proj(attn_output), new_cache


class Gemma4Expert(nn.Module):
    """GELU-tanh gated expert (Gemma-4 MLP layout) with optional LoRA delta on down_proj."""

    def __init__(self, spec: Gemma4Spec, lora_rank: int = 0):
        super().__init__()
        self.spec = spec
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)
        self.lora_rank = int(lora_rank)
        if self.lora_rank > 0:
            # Low-rank trainable delta on down_proj: W_eff = W + B @ A.
            # B is zero-initialised so the delta is exactly 0 at step 0.
            self.lora_A = nn.Parameter(
                torch.empty(self.lora_rank, spec.intermediate_size)
            )
            self.lora_B = nn.Parameter(
                torch.zeros(spec.hidden_size, self.lora_rank)
            )
            nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(self.lora_rank))

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x)
        out = self.down_proj(h)
        if self.lora_rank > 0:
            # Low-rank delta may live in fp32 (trainable) over bf16 states;
            # cast at use time so the cast stays in the autograd graph.
            a = self.lora_A if self.lora_A.dtype == h.dtype else self.lora_A.to(h.dtype)
            b = self.lora_B if self.lora_B.dtype == h.dtype else self.lora_B.to(h.dtype)
            out = out + (h @ a.t()) @ b.t()
        return out


class Gemma4MoELayer(nn.Module):
    """Routed + shared experts with a top-k router (Gemma-4 block placement).

    Shared and routed experts are each initialized from the pretrained FFN
    with ``down_proj * 0.5``; because top-k softmax weights sum to one, the
    combined output reconstructs the original MLP exactly at step 0.
    """

    def __init__(self, config: KSAMCV1Config, spec: Gemma4Spec, block: Gemma4BlockSpec):
        super().__init__()
        self.config = config
        self.spec = spec
        self.block = block
        self.num_routed = block.num_routed_experts
        self.num_shared = spec.num_shared_experts
        self.top_k = config.top_k

        self.router = (
            TopKRouter(config, num_experts=self.num_routed)
            if self.num_routed > 0
            else None
        )
        self.routed_experts = nn.ModuleList(
            [Gemma4Expert(spec, lora_rank=spec.expert_lora_rank) for _ in range(self.num_routed)]
        )
        self.shared_experts = nn.ModuleList(
            [Gemma4Expert(spec, lora_rank=0) for _ in range(self.num_shared)]
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        batch, seq_len, hidden = x.shape
        x_flat = x.view(-1, hidden)

        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output = shared_output + expert(x_flat)
        if self.num_shared > 0:
            shared_output = shared_output / self.num_shared

        router_logits = None
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        if self.router is not None:
            router_logits, expert_weights, expert_indices = self.router(x)
            # Keep expert weighting in the activation dtype even when the
            # router runs in fp32 (trainable fp32 routers over bf16 states).
            if expert_weights.dtype != x_flat.dtype:
                expert_weights = expert_weights.to(x_flat.dtype)
            routed_output = torch.zeros_like(x_flat)
            for expert_idx in range(self.num_routed):
                mask = (expert_indices == expert_idx).any(dim=-1)
                if not mask.any():
                    continue
                expert_mask = (expert_indices == expert_idx).to(x.dtype)
                weights = (expert_weights * expert_mask).sum(dim=-1, keepdim=True)
                expert_out = self.routed_experts[expert_idx](x_flat[mask])
                routed_output[mask] += expert_out * weights[mask]
            output = shared_output + routed_output
            aux_loss = self.router.compute_aux_loss(router_logits)
        else:
            output = shared_output

        output = output.view(batch, seq_len, hidden)
        return output, router_logits, aux_loss


class Gemma4Block(nn.Module):
    """One Gemma-4 decoder layer re-cast as a LoopMoE block.

    Flow (exact, from ``Gemma4TextDecoderLayer.forward``):
    input_layernorm -> attention -> post_attention_layernorm -> residual;
    pre_feedforward_layernorm -> MoE -> post_feedforward_layernorm ->
    residual; PLE gate/projection injection -> residual; ``* layer_scalar``.
    """

    def __init__(self, config: KSAMCV1Config, spec: Gemma4Spec, block: Gemma4BlockSpec):
        super().__init__()
        self.config = config
        self.spec = spec
        self.block = block
        hidden = spec.hidden_size
        self.input_layernorm = RMSNorm(hidden, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=spec.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(hidden, eps=spec.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(hidden, eps=spec.rms_norm_eps)
        self.attention = Gemma4Attention(spec, block)
        self.moe = Gemma4MoELayer(config, spec, block)
        self.per_layer_input_gate = nn.Linear(hidden, spec.per_layer_dim, bias=False)
        self.per_layer_projection = nn.Linear(spec.per_layer_dim, hidden, bias=False)
        self.post_per_layer_input_norm = RMSNorm(hidden, eps=spec.rms_norm_eps)
        # layer_scalar is a checkpoint-preserved buffer (real trained values in
        # the source model, range ~0.06..0.89); it is not re-initialized.
        self.register_buffer("layer_scalar", torch.ones(1), persistent=True)
        if block.section == "recurrent":
            # New trainable recurrent component: per-iteration gate on the
            # block's residual update.  Initialized to ones => identity at
            # step 0; training modulates how strongly each loop iteration
            # changes the residual stream.
            self.loop_gate = nn.Parameter(torch.ones(config.num_recurrent_iterations))

    def forward(
        self,
        x: Tensor,
        ple_slice: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_mask: Optional[Tensor],
        kv_cache: Optional[Tuple[Tensor, Tensor]],
        shared_kv: Dict[str, Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]], Optional[Tensor], Tensor]:
        residual = x
        attn_out, new_kv = self.attention(
            self.input_layernorm(x), cos, sin, attn_mask, kv_cache, shared_kv
        )
        x = residual + self.post_attention_layernorm(attn_out)

        residual = x
        moe_out, router_logits, aux_loss = self.moe(self.pre_feedforward_layernorm(x))
        x = residual + self.post_feedforward_layernorm(moe_out)

        residual = x
        gate = F.gelu(self.per_layer_input_gate(x), approximate="tanh")
        projected = self.per_layer_projection(gate * ple_slice)
        x = residual + self.post_per_layer_input_norm(projected)

        x = x * self.layer_scalar
        return x, new_kv, router_logits, aux_loss


class KSAMCGemma4LoopMoE(nn.Module):
    """KS AMC V1 Looping Flash with Gemma-4-derived blocks.

    Prefix blocks run once, recurrent blocks (shared weights) run
    ``num_recurrent_iterations`` times, suffix blocks run once.  All source
    layers are preserved as unique blocks; per-layer embeddings, KV sharing,
    dual RoPE, sliding windows and logit softcapping follow the source model
    exactly.
    """

    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        self.spec = Gemma4Spec.from_config(config)
        spec = self.spec

        self.tok_emb = nn.Embedding(spec.vocab_size, spec.hidden_size)
        self.per_layer_tok_emb = nn.Embedding(
            spec.vocab_size, spec.per_layer_num_layers * spec.per_layer_dim
        )
        self.per_layer_model_projection = nn.Linear(
            spec.hidden_size, spec.per_layer_num_layers * spec.per_layer_dim, bias=False
        )
        self.per_layer_projection_norm = RMSNorm(
            spec.per_layer_dim, eps=spec.rms_norm_eps
        )

        blocks = spec.blocks
        num_prefix = config.num_prefix_blocks
        num_recurrent = config.num_recurrent_blocks
        self.prefix_blocks = nn.ModuleList(
            [Gemma4Block(config, spec, b) for b in blocks[:num_prefix]]
        )
        self.recurrent_blocks = nn.ModuleList(
            [
                Gemma4Block(config, spec, b)
                for b in blocks[num_prefix : num_prefix + num_recurrent]
            ]
        )
        self.suffix_blocks = nn.ModuleList(
            [Gemma4Block(config, spec, b) for b in blocks[num_prefix + num_recurrent :]]
        )
        self.final_norm = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.rotary = Gemma4RotaryEmbedding(spec, config.max_sequence_length)
        self.gradient_checkpointing = False

    # -- helpers ------------------------------------------------------------
    def reinitialize_non_persistent_buffers(self) -> None:
        self.rotary.reinitialize_buffers()
        for module in self.modules():
            if isinstance(module, TopKRouter):
                module.reset_counters()

    def reset_router_counters(self) -> None:
        for module in self.modules():
            if isinstance(module, TopKRouter):
                module.reset_counters()

    def _block_list(self, section: str) -> nn.ModuleList:
        return getattr(self, f"{section}_blocks")

    def _compute_ple(self, input_ids: Tensor, x_emb: Tensor) -> Tensor:
        """PLE pipeline: (context projection + token identity) * 1/sqrt(2)."""
        spec = self.spec
        batch, seq_len = input_ids.shape
        ple_id = self.per_layer_tok_emb(input_ids)
        ple_id = ple_id.view(batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim)
        ple_id = ple_id * spec.per_layer_embed_scale
        ple_ctx = self.per_layer_model_projection(x_emb)
        ple_ctx = ple_ctx * spec.per_layer_model_projection_scale
        ple_ctx = ple_ctx.view(
            batch, seq_len, spec.per_layer_num_layers, spec.per_layer_dim
        )
        ple_ctx = self.per_layer_projection_norm(ple_ctx)
        return (ple_ctx + ple_id) * spec.per_layer_input_scale

    def _run_block(
        self,
        block: Gemma4Block,
        x: Tensor,
        ple: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_mask: Optional[Tensor],
        kv_cache: Optional[Tuple[Tensor, Tensor]],
        shared_kv: Dict[str, Tuple[Tensor, Tensor]],
    ):
        block_spec = block.block
        ple_slice = ple[:, :, block_spec.source_layer, :]
        return block(
            x, ple_slice, cos, sin, attn_mask, kv_cache, shared_kv
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[List[Optional[Tuple[Tensor, Tensor]]]] = None,
        use_cache: bool = False,
        return_aux_loss: bool = True,
        return_router_logits: bool = False,
        position_offset: int = 0,
        logits_positions: Optional[Tensor] = None,
    ) -> KSAMCV1Output:
        spec = self.spec
        batch_size, seq_len = input_ids.shape

        x = self.tok_emb(input_ids) * spec.embed_scale
        ple = self._compute_ple(input_ids, x)

        q_positions = torch.arange(
            position_offset, position_offset + seq_len, device=input_ids.device
        )

        num_effective = (
            len(self.prefix_blocks)
            + len(self.recurrent_blocks) * self.config.num_recurrent_iterations
            + len(self.suffix_blocks)
        )
        if kv_cache is None:
            kv_cache = [None] * num_effective

        shared_kv: Dict[str, Tuple[Tensor, Tensor]] = {}
        all_router_logits: List[Tensor] = [] if return_router_logits else None
        total_aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        cos_sin_cache: Dict[str, Tuple[Tensor, Tensor]] = {}

        def get_cos_sin(layer_type: str):
            if layer_type not in cos_sin_cache:
                cos_sin_cache[layer_type] = self.rotary.cos_sin(
                    layer_type, position_offset, seq_len
                )
            return cos_sin_cache[layer_type]

        def get_mask(layer_type: str):
            return build_gemma4_attention_mask(
                spec, layer_type, q_positions, position_offset + seq_len, attention_mask
            )

        layer_idx = 0

        def run(block: Gemma4Block, iteration_gate: Optional[Tensor] = None):
            nonlocal x, layer_idx, total_aux_loss
            layer_type = block.block.layer_type
            cos, sin = get_cos_sin(layer_type)
            attn_mask = get_mask(layer_type)
            cache_slot = kv_cache[layer_idx] if use_cache or kv_cache is not None else None
            if block.block.is_kv_shared:
                cache_slot = None  # shared layers consume provider K/V, no own cache
            block_input = x
            out, new_kv, router_logits, aux_loss = self._run_block(
                block, x, ple, cos, sin, attn_mask, cache_slot, shared_kv
            )
            if iteration_gate is not None:
                # Gated residual update for recurrent loops: gate=1 => identity.
                out = block_input + iteration_gate * (out - block_input)
            if use_cache and new_kv is not None and not block.block.is_kv_shared:
                kv_cache[layer_idx] = new_kv
            if return_router_logits and router_logits is not None:
                all_router_logits.append(router_logits)
            if return_aux_loss:
                total_aux_loss = total_aux_loss + aux_loss
            x = out
            layer_idx += 1

        for block in self.prefix_blocks:
            run(block)
        for iteration in range(self.config.num_recurrent_iterations):
            for block in self.recurrent_blocks:
                run(block, iteration_gate=block.loop_gate[iteration])
        for block in self.suffix_blocks:
            run(block)

        x = self.final_norm(x)
        if logits_positions is not None:
            flat_x = x.reshape(-1, x.size(-1))
            if logits_positions.dtype == torch.bool:
                positions = logits_positions.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            else:
                positions = logits_positions.reshape(-1).to(dtype=torch.long, device=x.device)
            if positions.numel() > 0 and int(positions.max().item()) >= flat_x.shape[0]:
                raise ValueError("logits_positions index exceeds flattened token count")
            x = flat_x.index_select(0, positions)
        logits = self.lm_head(x)
        if spec.final_logit_softcapping is not None:
            cap = spec.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap

        return KSAMCV1Output(
            logits=logits,
            aux_loss=total_aux_loss if return_aux_loss else None,
            router_logits=all_router_logits if return_router_logits else None,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        eos_token_id: Optional[int | List[int] | Tuple[int, ...]] = None,
    ) -> Tensor:
        """Autoregressive generation with per-effective-layer KV cache."""
        self.eval()
        max_len = self.config.max_sequence_length
        if input_ids.shape[1] >= max_len:
            raise ValueError(
                f"Prompt length {input_ids.shape[1]} leaves no room within "
                f"max_sequence_length {max_len}"
            )
        num_effective = (
            len(self.prefix_blocks)
            + len(self.recurrent_blocks) * self.config.num_recurrent_iterations
            + len(self.suffix_blocks)
        )
        kv_cache: List[Optional[Tuple[Tensor, Tensor]]] = [None] * num_effective

        if eos_token_id is None:
            eos_ids: List[int] = []
        elif isinstance(eos_token_id, (list, tuple)):
            eos_ids = [int(x) for x in eos_token_id]
        else:
            eos_ids = [int(eos_token_id)]
        eos_tensor = (
            torch.tensor(eos_ids, dtype=torch.long, device=input_ids.device)
            if eos_ids
            else None
        )

        generated = input_ids
        next_input = input_ids
        past_length = 0
        max_new_tokens = min(int(max_new_tokens), max_len - input_ids.shape[1])

        for _ in range(max_new_tokens):
            outputs = self.forward(
                next_input,
                kv_cache=kv_cache,
                use_cache=True,
                return_aux_loss=False,
                position_offset=past_length,
            )
            past_length += next_input.shape[1]
            logits = outputs.logits[:, -1, :]
            if temperature is not None and temperature > 0:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumprobs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)
            if eos_tensor is not None:
                is_eos = (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1).all()
                if is_eos:
                    break
            next_input = next_token

        return generated

    # -- parameter accounting ----------------------------------------------
    def num_parameters(self, count_embeddings: bool = True) -> int:
        total = 0
        for name, param in self.named_parameters():
            if not count_embeddings and ("tok_emb" in name or "lm_head" in name):
                continue
            total += param.numel()
        return total

    def num_parameters_by_type(self) -> dict:
        counts: dict = {}
        for name, param in self.named_parameters():
            if "per_layer_tok_emb" in name:
                key = "per_layer_embeddings"
            elif "tok_emb" in name:
                key = "token_embeddings"
            elif "lm_head" in name:
                key = "lm_head"
            elif "prefix_blocks" in name:
                key = "prefix_blocks"
            elif "recurrent_blocks" in name:
                key = "recurrent_blocks"
            elif "suffix_blocks" in name:
                key = "suffix_blocks"
            elif "final_norm" in name:
                key = "final_norm"
            else:
                key = "other"
            counts[key] = counts.get(key, 0) + param.numel()
        return counts
