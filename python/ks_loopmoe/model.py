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


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embeddings to query/key tensors."""
    # x: [batch, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, head_dim//2] (from RotaryEmbedding)
    orig_dtype = x.dtype
    x = x.float()
    cos = cos.float()
    sin = sin.float()
    
    # Reshape cos/sin for broadcasting: [1, seq_len, 1, head_dim//2]
    # x has shape [batch, seq_len, num_heads, head_dim]
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)  # [1, seq_len, 1, head_dim//2]
        sin = sin.unsqueeze(0).unsqueeze(2)
    
    # Split last dim into two halves
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    
    # Apply rotation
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
        
        # Precompute cos/sin
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)
    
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
        
        # Projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # QK-Norm
        self.use_qk_norm = config.use_qk_norm
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.norm_eps)
        
        # RoPE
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
    
    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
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
        
        # Apply RoPE
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        
        # Handle KV cache for inference
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=1)
            v = torch.cat([v_cache, v], dim=1)
            # Update cache
            kv_cache = (k, v)
        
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
        
        return output, kv_cache


class Expert(nn.Module):
    """Single expert network (SwiGLU MLP)."""
    
    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        
        # SwiGLU: gate + up projection, then down projection
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.mlp_hidden_size, bias=False)
        self.down_proj = nn.Linear(config.mlp_hidden_size, config.hidden_size, bias=False)
        self.act = SwiGLU()
    
    def forward(self, x: Tensor) -> Tensor:
        x = self.gate_up_proj(x)
        x = self.act(x)
        x = self.down_proj(x)
        return x


class TopKRouter(nn.Module):
    """Top-K router with load balancing auxiliary loss."""
    
    def __init__(self, config: KSAMCV1Config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_routed_experts
        self.top_k = config.top_k
        self.jitter_noise = config.router_jitter_noise
        
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        
        # For load balancing loss
        self.register_buffer("expert_counts", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("total_tokens", torch.zeros(1), persistent=False)
    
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
        
        # Router logits
        router_logits = self.router(x_flat)  # [batch*seq, num_experts]
        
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
    
    def compute_aux_loss(self) -> Tensor:
        """Compute load balancing auxiliary loss."""
        if self.total_tokens.item() == 0:
            return torch.tensor(0.0, device=self.expert_counts.device)
        
        # Fraction of tokens routed to each expert
        expert_fraction = self.expert_counts / self.total_tokens.clamp(min=1)
        
        # Uniform target distribution
        uniform = 1.0 / self.num_experts
        
        # Load balancing loss: encourage uniform expert utilization
        aux_loss = self.num_experts * torch.sum(expert_fraction * (expert_fraction - uniform).abs())
        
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
        
        # Aux loss
        aux_loss = self.router.compute_aux_loss()
        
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
        self.attn_norm = RMSNorm(config.hidden_size, config.norm_eps)
        
        # MoE
        self.moe = MoELayer(config)
        self.moe_norm = RMSNorm(config.hidden_size, config.norm_eps)
        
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
        self.emb_norm = RMSNorm(config.hidden_size, config.norm_eps)
        
        # Positional embeddings (RoPE handled in attention)
        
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
        self.final_norm = RMSNorm(config.hidden_size, config.norm_eps)
        
        # Output head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Tie weights if configured
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        
        # Gradient checkpointing
        self.gradient_checkpointing = config.gradient_checkpointing
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, RMSNorm):
            torch.nn.init.ones_(module.weight)
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        kv_cache: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        return_aux_loss: bool = True,
        return_router_logits: bool = False,
    ) -> KSAMCV1Output:
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len] (1 for real tokens, 0 for padding)
            kv_cache: List of (k_cache, v_cache) for each layer
            use_cache: Whether to return updated kv_cache
            return_aux_loss: Whether to compute and return MoE aux loss
            return_router_logits: Whether to return router logits
        """
        batch_size, seq_len = input_ids.shape
        
        # RoPE cos/sin
        cos, sin = self.recurrent_blocks[0].attention.rotary(seq_len)
        
        # Embeddings
        x = self.tok_emb(input_ids)
        x = self.emb_norm(x)
        
        # Prepare KV cache
        if kv_cache is None:
            kv_cache = [None] * (len(self.prefix_blocks) + len(self.recurrent_blocks) + len(self.suffix_blocks))
        
        all_router_logits = [] if return_router_logits else None
        total_aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        
        layer_idx = 0
        
        # --- Prefix blocks (single pass) ---
        for block in self.prefix_blocks:
            x, new_kv, router_logits, aux_loss = block(
                x, cos, sin, attention_mask, kv_cache[layer_idx]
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
                x, new_kv, router_logits, aux_loss = block(
                    x, cos, sin, attention_mask, kv_cache[layer_idx]
                )
                if use_cache:
                    kv_cache[layer_idx] = new_kv
                if return_router_logits:
                    all_router_logits.append(router_logits)
                if return_aux_loss:
                    total_aux_loss = total_aux_loss + aux_loss
                layer_idx += 1
            # Reset layer_idx for next iteration to reuse same blocks
            layer_idx -= len(self.recurrent_blocks)
        
        # Move past recurrent blocks for suffix
        layer_idx += len(self.recurrent_blocks)
        
        # --- Suffix blocks (single pass) ---
        for block in self.suffix_blocks:
            x, new_kv, router_logits, aux_loss = block(
                x, cos, sin, attention_mask, kv_cache[layer_idx]
            )
            if use_cache:
                kv_cache[layer_idx] = new_kv
            if return_router_logits:
                all_router_logits.append(router_logits)
            if return_aux_loss:
                total_aux_loss = total_aux_loss + aux_loss
            layer_idx += 1
        
        # Final norm and logits
        x = self.final_norm(x)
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
        eos_token_id: Optional[int] = None,
    ) -> Tensor:
        """Autoregressive generation."""
        self.eval()
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Initialize KV cache
        kv_cache = [None] * (len(self.prefix_blocks) + len(self.recurrent_blocks) + len(self.suffix_blocks))
        
        generated = input_ids
        
        for _ in range(max_new_tokens):
            # Forward with cache
            outputs = self.forward(
                generated[:, -1:] if generated.shape[1] > 1 else generated,
                kv_cache=kv_cache,
                use_cache=True,
                return_aux_loss=False,
            )
            
            logits = outputs.logits[:, -1, :] / temperature
            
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
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            generated = torch.cat([generated, next_token], dim=1)
            
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        
        return generated
    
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