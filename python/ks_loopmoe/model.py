"""
KS AMC V1 Looping Flash Model Implementation

A decoder-only recurrent Mixture-of-Experts Transformer with:
- Prefix blocks (processed once)
- Recurrent blocks (shared weights, looped N times)
- Suffix blocks (processed once)
- Top-K routing with load balancing
- RMSNorm, RoPE, GQA, SwiGLU
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor

from .config import KSAMCV1Config


@dataclass
class KSAMCV1Output:
    logits: Tensor
    aux_loss: Optional[Tensor] = None
    router_logits: Optional[List[Tensor]] = None
    hidden_states: Optional[List[Tensor]] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, x: Tensor) -> Tensor:
        # RMSNorm: x / sqrt(mean(x^2) + eps) * weight
        dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x / rms * self.weight.float()
        return x.to(dtype)


def make_norm(config: KSAMCV1Config, hidden_size: Optional[int] = None) -> nn.Module:
    """Create the configured normalization layer (RMSNorm by default)."""
    size = hidden_size if hidden_size is not None else config.hidden_size
    if getattr(config, "norm_type", "rmsnorm").lower() == "layernorm":
        return nn.LayerNorm(size, eps=config.norm_eps)
    return RMSNorm(size, config.norm_eps)


def apply_rotary_emb(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    style: str = "ks_v1",
) -> Tensor:
    """Apply rotary embeddings to query/key tensors.

    ``style="ks_v1"`` preserves the original KS AMC V1 convention.
    ``style="hf_rotate_half"`` matches Hugging Face's rotate_half convention
    used by Qwen2/Qwen2.5 (``q*cos + rotate_half(q)*sin``).
    """
    # x: [batch, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, head_dim//2] (from RotaryEmbedding)
    orig_dtype = x.dtype
    x = x.float()
    cos = cos.float()
    sin = sin.float()

    # Reshape cos/sin for broadcasting: [1, seq_len, 1, head_dim//2]
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)

    # Split last dim into two halves
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]

    if style == "hf_rotate_half":
        # rotate_half(cat(x1, x2)) == cat(-x2, x1); cos/sin are repeated
        # across both halves exactly like HF Qwen2RotaryEmbedding.
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
    else:
        # Original KS AMC V1 rotation.
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos

    return torch.cat([y1, y2], dim=-1).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed rotary embeddings."""
    
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 100000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        cos, sin = self._compute(torch.empty(0).device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def recompute_buffers(self) -> None:
        """Recompute non-persistent RoPE buffers (e.g. after meta materialisation)."""
        device = self.cos.device
        cos, sin = self._compute(device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _compute(self, device: torch.device) -> Tuple[Tensor, Tensor]:
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
        )
        t = torch.arange(self.max_seq_len, device=device).float()
        freqs = torch.outer(t, inv_freq)
        return freqs.cos(), freqs.sin()
    
    def forward(self, seq_len: int, offset: int = 0) -> Tuple[Tensor, Tensor]:
        """Get cos/sin for given sequence length and offset."""
        end = offset + seq_len
        assert end <= self.max_seq_len, f"Sequence length {end} exceeds max {self.max_seq_len}"
        return self.cos[offset:end], self.sin[offset:end]


class SwiGLU(nn.Module):
    """SwiGLU activation: x * sigmoid(x) for gating."""
    
    def forward(self, x: Tensor) -> Tensor:
        # x: [..., 2 * hidden_size]
        x, gate = x.chunk(2, dim=-1)
        return x * F.silu(gate)


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention with RoPE and QK-Norm."""
    
    def __init__(self, config: KSAMCV1Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        
        # Projections (optional per-projection biases for Qwen2 compatibility)
        legacy_bias = getattr(config, "use_bias", False)
        qkv_bias = getattr(config, "qkv_bias", None)
        o_bias = getattr(config, "o_bias", None)
        qkv_bias = legacy_bias if qkv_bias is None else qkv_bias
        o_bias = legacy_bias if o_bias is None else o_bias
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=o_bias)
        
        # QK-Norm
        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = make_norm(config, self.head_dim)
            self.k_norm = make_norm(config, self.head_dim)
        
        # RoPE
        self.rope_style = getattr(config, "rope_style", "ks_v1")
        self.rotary = RotaryEmbedding(
            self.head_dim,
            config.max_sequence_length,
            config.rope_theta,
        )
        
        # Dropout
        self.attn_dropout = config.attention_dropout
        
        # Causal mask cache
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_sequence_length, config.max_sequence_length, dtype=torch.bool)),
            persistent=False,
        )

    def recompute_causal_mask(self) -> None:
        """Recompute the non-persistent causal mask (e.g. after meta init)."""
        device = self.causal_mask.device if hasattr(self, "causal_mask") else torch.empty(0).device
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    self.config.max_sequence_length,
                    self.config.max_sequence_length,
                    dtype=torch.bool,
                    device=device,
                )
            ),
            persistent=False,
        )
    
    def forward(
        self,
        x: Tensor,
        cos: Optional[Tensor],
        sin: Optional[Tensor],
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        batch_size, seq_len, _ = x.shape
        
        # Project Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        
        # QK-Norm
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        
        # Apply RoPE (when enabled)
        if cos is not None and sin is not None:
            q = apply_rotary_emb(q, cos, sin, style=self.rope_style)
            k = apply_rotary_emb(k, cos, sin, style=self.rope_style)
        
        # Handle KV cache for inference
        has_kv_cache = kv_cache is not None
        if has_kv_cache:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=1)
            v = torch.cat([v_cache, v], dim=1)
        # Cache stores unrepeated K/V before GQA expansion.
        new_kv_cache = (k, v)
        
        # Repeat KV heads for GQA
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=2)
            v = v.repeat_interleave(self.num_kv_groups, dim=2)
        
        # Transpose for attention: [batch, heads, seq, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        
        # Build attention mask
        kv_seq_len = k.shape[2]
        if attention_mask is not None:
            # attention_mask: [batch, seq_len] or [batch, 1, seq_len, kv_seq_len]
            if attention_mask.dim() == 2:
                attention_mask = attention_mask[:, None, None, :]
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask[:, None, :, :]
        elif has_kv_cache:
            # Decode/prefill with cached keys: queries attend to all valid keys.
            past_len = kv_seq_len - seq_len
            rows = torch.arange(seq_len, device=x.device)[:, None]
            cols = torch.arange(kv_seq_len, device=x.device)[None, :]
            attention_mask = (cols <= (rows + past_len))[None, None, :, :]
        else:
            # Causal mask
            attention_mask = self.causal_mask[:seq_len, :kv_seq_len]
            attention_mask = attention_mask[None, None, :, :]
        
        # Flash attention / SDPA
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=attention_mask is None,
            scale=scale,
        )
        
        # Reshape output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_heads * self.head_dim)
        
        # Output projection
        output = self.o_proj(attn_output)
        
        return output, new_kv_cache


class Expert(nn.Module):
    """Single expert network (SwiGLU MLP by default, GELU MLP supported for conversion)."""
    
    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        self.activation = (getattr(config, "activation", "swiglu") or "swiglu").lower()
        expert_bias = getattr(config, "mlp_bias", None)
        if expert_bias is None:
            expert_bias = getattr(config, "use_bias", False)

        if self.activation == "swiglu":
            # SwiGLU: gate + up projection, then down projection
            self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.mlp_hidden_size, bias=expert_bias)
            self.down_proj = nn.Linear(config.mlp_hidden_size, config.hidden_size, bias=expert_bias)
            self.act = SwiGLU()
        else:
            # GELU / standard MLP layout used for faithful CodeParrot conversion.
            self.up_proj = nn.Linear(config.hidden_size, config.mlp_hidden_size, bias=expert_bias)
            self.down_proj = nn.Linear(config.mlp_hidden_size, config.hidden_size, bias=expert_bias)
            self.act = None
    
    def forward(self, x: Tensor) -> Tensor:
        if hasattr(self, "gate_up_proj"):
            x = self.gate_up_proj(x)
            x = self.act(x)
            return self.down_proj(x)

        x = self.up_proj(x)
        if self.activation in ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
            x = F.gelu(x, approximate="tanh")
        elif self.activation == "relu":
            x = F.relu(x)
        elif self.activation in ("silu", "swish"):
            x = F.silu(x)
        else:
            x = F.gelu(x)
        return self.down_proj(x)


class TopKRouter(nn.Module):
    """Top-K router with load balancing auxiliary loss."""
    
    def __init__(self, config: KSAMCV1Config, num_experts: Optional[int] = None):
        super().__init__()
        self.config = config
        # ``num_experts`` allows per-block expert counts (e.g. Gemma-4-derived
        # models that only attach routed experts to recurrent blocks).
        self.num_experts = int(num_experts) if num_experts is not None else config.num_routed_experts
        self.top_k = config.top_k
        self.jitter_noise = config.router_jitter_noise
        
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        
        # For load balancing loss
        self.register_buffer("expert_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("total_tokens", torch.zeros(1), persistent=False)

    def reset_counters(self) -> None:
        self.expert_counts.zero_()
        self.total_tokens.zero_()
    
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Returns:
            - router_logits: [batch*seq, num_experts]
            - expert_weights: [batch*seq, top_k]
            - expert_indices: [batch*seq, top_k] (long)
        """
        # x: [batch, seq, hidden]
        batch, seq, hidden = x.shape
        x_flat = x.view(batch * seq, hidden)

        # Router logits (cast the input when the router weight lives in a
        # different dtype, e.g. fp32 trainable routers over bf16 activations).
        # Quantized dynamic Linear modules expose .weight as a method; skip
        # the cast for those (they accept float inputs directly).
        weight = self.router.weight
        if isinstance(weight, torch.Tensor):
            router_input = (
                x_flat if x_flat.dtype == weight.dtype else x_flat.to(weight.dtype)
            )
        else:
            router_input = x_flat
        router_logits = self.router(router_input)  # [batch*seq, num_experts]
        
        # Add jitter noise during training for exploration
        if self.training and self.jitter_noise > 0:
            noise = torch.rand_like(router_logits) * self.jitter_noise
            router_logits = router_logits + noise
        
        # Top-K selection
        expert_weights, expert_indices = torch.topk(router_logits, self.top_k, dim=-1)
        expert_weights = F.softmax(expert_weights, dim=-1)
        
        # Update expert counts for load balancing
        if self.training:
            with torch.no_grad():
                flat_indices = expert_indices.view(-1)
                counts = torch.bincount(flat_indices, minlength=self.num_experts).float()
                self.expert_counts += counts
                self.total_tokens += x_flat.shape[0] * self.top_k
        
        return router_logits, expert_weights, expert_indices
    
    def compute_aux_loss(self, router_logits: Optional[Tensor] = None) -> Tensor:
        """Compute the load-balancing auxiliary loss.

        When ``router_logits`` is supplied (the normal forward path), the
        Switch-style auxiliary objective ``E * sum(f_i * P_i)`` is used where
        ``f_i`` is the fraction of tokens dispatched to expert ``i`` and
        ``P_i`` is the mean softmax gate probability over all experts.  The
        probability term is differentiable, so the router receives a genuine
        gradient even when ``top_k=1`` (where a softmax over only the selected
        logit would be identically 1 and provide no router gradient).  Without
        logits the historical non-differentiable balance penalty is retained.
        """
        if self.total_tokens.item() == 0:
            return torch.tensor(0.0, device=self.expert_counts.device)

        # Fraction of tokens routed to each expert (no gradient through counts).
        expert_fraction = (
            self.expert_counts / self.total_tokens.clamp(min=1)
        ).detach()

        if router_logits is not None:
            probs = F.softmax(router_logits.float(), dim=-1)
            mean_prob = probs.mean(dim=0)
            aux_loss = self.num_experts * torch.sum(expert_fraction * mean_prob)
        else:
            uniform = 1.0 / self.num_experts
            aux_loss = self.num_experts * torch.sum(
                expert_fraction * (expert_fraction - uniform).abs()
            )

        # Reset counters
        self.expert_counts.zero_()
        self.total_tokens.zero_()

        return aux_loss * self.config.router_aux_loss_coef


class MoELayer(nn.Module):
    """Mixture-of-Experts layer with routed and shared experts."""
    
    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        
        # Router
        self.router = TopKRouter(config)
        
        # Routed experts
        self.routed_experts = nn.ModuleList([
            Expert(config) for _ in range(config.num_routed_experts)
        ])
        
        # Shared experts (always active)
        self.shared_experts = nn.ModuleList([
            Expert(config) for _ in range(config.num_shared_experts)
        ])
        
        self.num_routed = config.num_routed_experts
        self.num_shared = config.num_shared_experts
        self.top_k = config.top_k
    
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Returns:
            - output: [batch, seq, hidden]
            - router_logits: [batch*seq, num_experts]
            - aux_loss: scalar
        """
        batch_size, seq_len, hidden = x.shape
        
        # Router
        router_logits, expert_weights, expert_indices = self.router(x)
        
        # Flatten for expert computation
        x_flat = x.view(-1, hidden)  # [batch*seq, hidden]
        
        # Shared experts (always active)
        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output += expert(x_flat)
        if self.num_shared > 0:
            shared_output = shared_output / self.num_shared
        
        # Routed experts (top-K)
        routed_output = torch.zeros_like(x_flat)
        
        # Process each expert
        for expert_idx in range(self.num_routed):
            # Find tokens routed to this expert
            mask = (expert_indices == expert_idx).any(dim=-1)  # [batch*seq]
            if not mask.any():
                continue
            
            # Get weights for this expert
            expert_mask = (expert_indices == expert_idx).float()  # [batch*seq, top_k]
            weights = (expert_weights * expert_mask).sum(dim=-1, keepdim=True)  # [batch*seq, 1]
            
            # Apply expert
            expert_input = x_flat[mask]
            expert_out = self.routed_experts[expert_idx](expert_input)
            routed_output[mask] += expert_out * weights[mask]
        
        # Combine
        output = shared_output + routed_output
        output = output.view(batch_size, seq_len, hidden)
        
        # Aux loss (differentiable router load-balancing objective in training)
        aux_loss = self.router.compute_aux_loss(router_logits)
        
        return output, router_logits, aux_loss


class TransformerBlock(nn.Module):
    """Single Transformer block with attention and MoE."""
    
    def __init__(self, config: KSAMCV1Config, layer_idx: int, is_recurrent: bool = False):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_recurrent = is_recurrent
        
        # Attention
        self.attention = GroupedQueryAttention(config, layer_idx)
        self.attn_norm = make_norm(config)
        
        # MoE
        self.moe = MoELayer(config)
        self.moe_norm = make_norm(config)
        
        # Residual scaling (for deep models)
        self.residual_scale = nn.Parameter(torch.ones(1))
    
    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]], Tensor, Tensor]:
        """
        Returns:
            - output: [batch, seq, hidden]
            - new_kv_cache: optional
            - router_logits: [batch*seq, num_experts]
            - aux_loss: scalar
        """
        # Attention with residual
        residual = x
        x = self.attn_norm(x)
        x, new_kv_cache = self.attention(x, cos, sin, attention_mask, kv_cache)
        x = residual + self.residual_scale * x
        
        # MoE with residual
        residual = x
        x = self.moe_norm(x)
        x, router_logits, aux_loss = self.moe(x)
        x = residual + self.residual_scale * x
        
        return x, new_kv_cache, router_logits, aux_loss


class KSAMCV1Model(nn.Module):
    """
    KS AMC V1 Looping Flash: Looped Mixture-of-Experts Transformer.
    
    Architecture:
    - Prefix blocks: processed once at the beginning
    - Recurrent blocks: shared weights, looped N times
    - Suffix blocks: processed once at the end
    """
    
    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_norm = make_norm(config) if getattr(config, "use_embedding_norm", True) else None

        # Positional embeddings (RoPE handled in attention, or learned positions)
        if getattr(config, "use_learned_positions", False):
            self.pos_emb = nn.Embedding(config.max_sequence_length, config.hidden_size)
        else:
            self.pos_emb = None
        
        # Prefix blocks (not recurrent)
        self.prefix_blocks = nn.ModuleList([
            TransformerBlock(config, i, is_recurrent=False)
            for i in range(config.num_prefix_blocks)
        ])
        
        # Recurrent blocks (shared weights, looped)
        self.recurrent_blocks = nn.ModuleList([
            TransformerBlock(config, config.num_prefix_blocks + i, is_recurrent=True)
            for i in range(config.num_recurrent_blocks)
        ])
        
        # Suffix blocks (not recurrent)
        suffix_start = config.num_prefix_blocks + config.num_recurrent_blocks
        self.suffix_blocks = nn.ModuleList([
            TransformerBlock(config, suffix_start + i, is_recurrent=False)
            for i in range(config.num_suffix_blocks)
        ])
        
        # Final norm
        self.final_norm = make_norm(config)
        
        # Output head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Tie weights if configured
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        
        # Gradient checkpointing
        self.gradient_checkpointing = config.gradient_checkpointing
        
        # Initialize weights
        self.apply(self._init_weights)

    def reset_router_counters(self) -> None:
        """Clear non-persistent router token counters between forward passes."""
        for module in self.modules():
            if isinstance(module, TopKRouter):
                module.reset_counters()

    def reinitialize_non_persistent_buffers(self) -> None:
        """Recompute caches/buffers that are not stored in checkpoints.

        Called after ``to_empty`` on a meta-initialised model so RoPE tables,
        causal masks and router counters contain valid values instead of
        uninitialised memory.
        """
        for module in self.modules():
            if isinstance(module, RotaryEmbedding):
                module.recompute_buffers()
            elif isinstance(module, GroupedQueryAttention):
                module.recompute_causal_mask()
            elif isinstance(module, TopKRouter):
                module.reset_counters()

    def _run_block(
        self,
        block: TransformerBlock,
        x: Tensor,
        cos: Optional[Tensor],
        sin: Optional[Tensor],
        attention_mask: Optional[Tensor],
        kv_cache: Optional[Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]], Tensor, Tensor]:
        if (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and kv_cache is None
        ):
            def _training_block(
                hidden: Tensor,
                c: Optional[Tensor],
                s: Optional[Tensor],
                mask: Optional[Tensor],
            ):
                out, _new_kv, router_logits, aux_loss = block(
                    hidden, c, s, mask, None
                )
                return out, router_logits, aux_loss

            x, router_logits, aux_loss = torch.utils.checkpoint.checkpoint(
                _training_block,
                x,
                cos,
                sin,
                attention_mask,
                use_reentrant=False,
            )
            return x, None, router_logits, aux_loss
        return block(x, cos, sin, attention_mask, kv_cache)
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, (RMSNorm, nn.LayerNorm)):
            torch.nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        return_aux_loss: bool = True,
        return_router_logits: bool = False,
        position_offset: int = 0,
        logits_positions: Optional[Tensor] = None,
    ) -> KSAMCV1Output:
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len] (1 for real tokens, 0 for padding)
            kv_cache: List of (k_cache, v_cache) for each effective layer
            use_cache: Whether to return updated kv_cache
            return_aux_loss: Whether to compute and return MoE aux loss
            return_router_logits: Whether to return router logits
            position_offset: Starting position (used with KV cache or learned positions)
            logits_positions: Optional flattened token positions (or boolean
              [batch, seq] mask) selecting which hidden states are projected to
              logits.  When omitted, every position produces logits as before.
              This avoids the large vocabulary projection on prompt positions
              during masked assistant-token training/evaluation.
        """
        batch_size, seq_len = input_ids.shape
        
        # RoPE cos/sin (or disable RoPE for converted models using learned positions)
        if getattr(self.config, "use_rope", True):
            if self.recurrent_blocks:
                rotary = self.recurrent_blocks[0].attention.rotary
            elif self.prefix_blocks:
                rotary = self.prefix_blocks[0].attention.rotary
            else:
                rotary = self.suffix_blocks[0].attention.rotary
            cos, sin = rotary(seq_len, offset=position_offset)
        else:
            cos, sin = None, None
        
        # Embeddings
        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            end_pos = position_offset + seq_len
            if end_pos > self.config.max_sequence_length:
                raise ValueError(
                    f"Position {end_pos} exceeds max_sequence_length "
                    f"{self.config.max_sequence_length}"
                )
            positions = torch.arange(position_offset, end_pos, device=input_ids.device)
            x = x + self.pos_emb(positions)
        if self.emb_norm is not None:
            x = self.emb_norm(x)
        
        # Prepare KV cache
        num_effective_layers = (
            len(self.prefix_blocks)
            + len(self.recurrent_blocks) * self.config.num_recurrent_iterations
            + len(self.suffix_blocks)
        )
        if kv_cache is None:
            kv_cache = [None] * num_effective_layers
        
        all_router_logits = [] if return_router_logits else None
        total_aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        
        layer_idx = 0
        
        # --- Prefix blocks (single pass) ---
        for block in self.prefix_blocks:
            x, new_kv, router_logits, aux_loss = self._run_block(
                block, x, cos, sin, attention_mask, kv_cache[layer_idx]
            )
            if use_cache:
                kv_cache[layer_idx] = new_kv
            if return_router_logits:
                all_router_logits.append(router_logits)
            if return_aux_loss:
                total_aux_loss = total_aux_loss + aux_loss
            layer_idx += 1
        
        # --- Recurrent blocks (looped) ---
        for iteration in range(self.config.num_recurrent_iterations):
            for block in self.recurrent_blocks:
                x, new_kv, router_logits, aux_loss = self._run_block(
                    block, x, cos, sin, attention_mask, kv_cache[layer_idx]
                )
                if use_cache:
                    kv_cache[layer_idx] = new_kv
                if return_router_logits:
                    all_router_logits.append(router_logits)
                if return_aux_loss:
                    total_aux_loss = total_aux_loss + aux_loss
                layer_idx += 1
        
        # --- Suffix blocks (single pass) ---
        for block in self.suffix_blocks:
            x, new_kv, router_logits, aux_loss = self._run_block(
                block, x, cos, sin, attention_mask, kv_cache[layer_idx]
            )
            if use_cache:
                kv_cache[layer_idx] = new_kv
            if return_router_logits:
                all_router_logits.append(router_logits)
            if return_aux_loss:
                total_aux_loss = total_aux_loss + aux_loss
            layer_idx += 1
        
        # Final norm and logits.  Optionally project only selected flattened
        # token positions (masked training/evaluation), preserving normal
        # dense-logit behaviour when no positions are requested.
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
        """Autoregressive generation with a per-effective-layer KV cache."""
        self.eval()
        max_len = self.config.max_sequence_length
        if input_ids.shape[1] >= max_len:
            raise ValueError(
                f"Prompt length {input_ids.shape[1]} leaves no room within "
                f"max_sequence_length {max_len}"
            )

        # Initialize KV cache for effective depth (recurrent iterations included).
        num_effective_layers = (
            len(self.prefix_blocks)
            + len(self.recurrent_blocks) * self.config.num_recurrent_iterations
            + len(self.suffix_blocks)
        )
        kv_cache = [None] * num_effective_layers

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

                # Top-k filtering
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < v[:, [-1]]] = -float('inf')

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumprobs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = -float('inf')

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

    @torch.inference_mode()
    def generate_stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        eos_token_id: Optional[int | List[int] | Tuple[int, ...]] = None,
    ):
        """Streaming variant of :meth:`generate`.

        Mirrors ``generate``'s KV-cache loop and sampling exactly, but yields
        each new token id as it is produced (instead of returning the full
        sequence) so callers such as the WebUI can stream partial output. It
        stops after yielding a token that matches ``eos_token_id``.
        """
        self.eval()
        max_len = self.config.max_sequence_length
        if input_ids.shape[1] >= max_len:
            raise ValueError(
                f"Prompt length {input_ids.shape[1]} leaves no room within "
                f"max_sequence_length {max_len}"
            )

        # Initialize KV cache for effective depth (recurrent iterations included).
        num_effective_layers = (
            len(self.prefix_blocks)
            + len(self.recurrent_blocks) * self.config.num_recurrent_iterations
            + len(self.suffix_blocks)
        )
        kv_cache = [None] * num_effective_layers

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

                # Top-k filtering
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < v[:, [-1]]] = -float('inf')

                # Top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumprobs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = -float('inf')

                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            yield int(next_token[0, 0].item())

            if eos_tensor is not None:
                is_eos = (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1).all()
                if is_eos:
                    break
            next_input = next_token

    def num_parameters(self, count_embeddings: bool = True) -> int:
        """Count total parameters."""
        total = 0
        for name, param in self.named_parameters():
            if not count_embeddings and 'tok_emb' in name:
                continue
            if not count_embeddings and 'lm_head' in name:
                continue
            total += param.numel()
        return total
    
    def num_parameters_by_type(self) -> dict:
        """Breakdown of parameters by component."""
        counts = {}
        for name, param in self.named_parameters():
            if 'tok_emb' in name:
                key = 'token_embeddings'
            elif 'lm_head' in name:
                key = 'lm_head'
            elif 'prefix_blocks' in name:
                key = 'prefix_blocks'
            elif 'recurrent_blocks' in name:
                key = 'recurrent_blocks'
            elif 'suffix_blocks' in name:
                key = 'suffix_blocks'
            elif 'final_norm' in name:
                key = 'final_norm'
            elif 'emb_norm' in name:
                key = 'emb_norm'
            elif 'pos_emb' in name:
                key = 'position_embeddings'
            else:
                key = 'other'
            counts[key] = counts.get(key, 0) + param.numel()
        return counts


def create_model(config: KSAMCV1Config, device: Optional[torch.device] = None) -> KSAMCV1Model:
    """Factory function to create model."""
    model = KSAMCV1Model(config)
    if device is not None:
        model = model.to(device)
    return model


if __name__ == "__main__":
    # Test model creation
    config = KSAMCV1Config()
    print(f"Config: {config}")
    print(f"Unique blocks: {config.num_unique_blocks}")
    print(f"Effective depth: {config.effective_depth}")
    print(f"Est. params: {config.num_parameters_estimate / 1e6:.1f}M")
    
    model = create_model(config)
    print(f"\nActual params: {model.num_parameters() / 1e6:.2f}M")
    print(f"Params by type:")
    for k, v in model.num_parameters_by_type().items():
        print(f"  {k}: {v / 1e6:.2f}M")
    
    # Test forward
    batch, seq = 2, 128
    input_ids = torch.randint(0, config.vocab_size, (batch, seq))
    out = model(input_ids)
    print(f"\nForward test:")
    print(f"  Input: {input_ids.shape}")
    print(f"  Logits: {out.logits.shape}")
    print(f"  Aux loss: {out.aux_loss}")