"""
Configuration for KS AMC V1 Looping Flash model.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List
import yaml


@dataclass
class KSAMCV1Config:
    """Configuration for the KS AMC V1 Looping Flash Transformer."""
    
    # Model dimensions
    hidden_size: int = 512
    num_attention_heads: int = 8
    num_kv_heads: int = 4
    head_dim: int = 64  # hidden_size // num_attention_heads
    
    # Architecture
    num_prefix_blocks: int = 2
    num_recurrent_blocks: int = 4
    num_suffix_blocks: int = 2
    num_recurrent_iterations: int = 3
    
    # Total unique blocks = prefix + recurrent + suffix = 8
    # Effective depth = prefix + recurrent * iterations + suffix = 2 + 4*3 + 2 = 16
    
    # MoE configuration
    num_routed_experts: int = 8
    num_shared_experts: int = 1
    top_k: int = 2
    expert_capacity_factor: float = 1.25
    router_jitter_noise: float = 0.01
    
    # MLP
    mlp_ratio: float = 4.0  # 4 * hidden_size = 2048
    mlp_hidden_size: int = 2048  # hidden_size * mlp_ratio
    activation: str = "swiglu"
    
    # Normalization
    norm_type: str = "rmsnorm"
    norm_eps: float = 1e-6
    
    # Attention
    rope_theta: float = 100000.0
    rope_scaling: Optional[dict] = None
    attention_dropout: float = 0.0
    use_qk_norm: bool = True

    # Architecture compatibility options used by pretrained weight conversion.
    # Defaults preserve the original KS AMC V1 architecture.
    use_bias: bool = False
    # Optional per-projection bias overrides.  ``None`` falls back to
    # ``use_bias`` so existing configs/checkpoints are unchanged.
    qkv_bias: Optional[bool] = None
    o_bias: Optional[bool] = None
    mlp_bias: Optional[bool] = None
    use_rope: bool = True
    # RoPE rotation convention: "ks_v1" preserves earlier checkpoints;
    # "hf_rotate_half" matches Hugging Face Qwen2/Llama rotate_half exactly.
    rope_style: str = "ks_v1"
    use_learned_positions: bool = False
    use_embedding_norm: bool = True
    
    # Vocabulary
    vocab_size: int = 32768
    max_sequence_length: int = 2048
    
    # Training
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    
    # Loss
    router_aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.001
    
    # Gradient checkpointing
    gradient_checkpointing: bool = True
    
    # Precision
    compute_dtype: str = "bfloat16"  # "float32", "bfloat16", "float16"

    # Gemma-4 family specification (optional).  When present, the checkpoint
    # uses the Gemma-4-compatible LoopMoE architecture (per-layer head dims,
    # dual RoPE regimes, sliding windows, KV sharing, per-layer embeddings,
    # logit softcapping).  ``None`` keeps the original KS AMC V1 behavior.
    # The dict is validated by ``ks_loopmoe.gemma4.Gemma4Spec`` at model build
    # time.  See docs/gemma4_maq_architecture.md for the source semantics.
    gemma4: Optional[dict] = None

    def __post_init__(self):
        if self.gemma4 is not None:
            # Gemma-4 configs carry per-layer head dims and KV sharing, so the
            # uniform-dimension assertions below do not apply.  Structure is
            # validated by Gemma4Spec when the model is constructed.
            assert self.num_recurrent_iterations >= 1
            assert self.top_k >= 1
            assert self.num_shared_experts >= 0
            self.num_unique_blocks = self.num_prefix_blocks + self.num_recurrent_blocks + self.num_suffix_blocks
            self.effective_depth = (
                self.num_prefix_blocks
                + self.num_recurrent_blocks * self.num_recurrent_iterations
                + self.num_suffix_blocks
            )
            return

        # Validate
        assert self.hidden_size % self.num_attention_heads == 0
        assert self.num_kv_heads <= self.num_attention_heads
        assert self.num_attention_heads % self.num_kv_heads == 0
        assert self.head_dim == self.hidden_size // self.num_attention_heads
        assert abs(self.mlp_hidden_size - self.hidden_size * self.mlp_ratio) < 1e-6
        assert self.num_recurrent_iterations >= 1
        assert self.top_k <= self.num_routed_experts
        assert self.top_k >= 1
        assert self.num_shared_experts >= 0
        
        # Compute derived values
        self.num_unique_blocks = self.num_prefix_blocks + self.num_recurrent_blocks + self.num_suffix_blocks
        self.effective_depth = (
            self.num_prefix_blocks 
            + self.num_recurrent_blocks * self.num_recurrent_iterations 
            + self.num_suffix_blocks
        )
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "KSAMCV1Config":
        return cls(**d)
    
    @classmethod
    def from_yaml(cls, path: str) -> "KSAMCV1Config":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    def to_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @property
    def num_parameters_estimate(self) -> int:
        """Rough parameter count estimate (non-embedding)."""
        # Attention per block
        qkv_params = self.hidden_size * (self.num_attention_heads + 2 * self.num_kv_heads) * self.head_dim
        out_params = self.hidden_size * self.hidden_size
        attn_params = qkv_params + out_params
        
        # MLP per block (shared expert + routed experts)
        mlp_params_per_expert = 2 * self.hidden_size * self.mlp_hidden_size  # gate + up, down
        mlp_params = mlp_params_per_expert * (self.num_shared_experts + self.num_routed_experts)
        
        # Router params
        router_params = self.hidden_size * self.num_routed_experts
        
        # Per block
        block_params = attn_params + mlp_params + router_params
        
        # Total (only count unique blocks)
        total = block_params * self.num_unique_blocks
        
        # Embeddings
        total += self.vocab_size * self.hidden_size * 2  # input + output
        
        # Norms
        total += self.hidden_size * 2 * self.num_unique_blocks
        
        return total


# Default configurations for different scales
CONFIGS = {
    "tiny": KSAMCV1Config(
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_prefix_blocks=1,
        num_recurrent_blocks=2,
        num_suffix_blocks=1,
        num_recurrent_iterations=2,
        num_routed_experts=4,
        top_k=2,
        mlp_hidden_size=1024,
        vocab_size=32768,
        max_sequence_length=1024,
    ),
    "small": KSAMCV1Config(
        hidden_size=512,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=64,
        num_prefix_blocks=2,
        num_recurrent_blocks=4,
        num_suffix_blocks=2,
        num_recurrent_iterations=3,
        num_routed_experts=8,
        top_k=2,
        mlp_hidden_size=2048,
        vocab_size=32768,
        max_sequence_length=2048,
    ),
    "medium": KSAMCV1Config(
        hidden_size=768,
        num_attention_heads=12,
        num_kv_heads=6,
        head_dim=64,
        num_prefix_blocks=2,
        num_recurrent_blocks=6,
        num_suffix_blocks=2,
        num_recurrent_iterations=4,
        num_routed_experts=16,
        top_k=2,
        mlp_hidden_size=3072,
        vocab_size=32768,
        max_sequence_length=4096,
    ),
    "large": KSAMCV1Config(
        hidden_size=1024,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=64,
        num_prefix_blocks=3,
        num_recurrent_blocks=8,
        num_suffix_blocks=2,
        num_recurrent_iterations=4,
        num_routed_experts=32,
        top_k=2,
        mlp_hidden_size=4096,
        vocab_size=32768,
        max_sequence_length=8192,
    ),
}


def get_config(name: str) -> KSAMCV1Config:
    """Get a predefined configuration by name."""
    if name not in CONFIGS:
        raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[name]


if __name__ == "__main__":
    # Print default config
    config = KSAMCV1Config()
    print(f"Default config:")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Attention heads: {config.num_attention_heads}")
    print(f"  KV heads: {config.num_kv_heads}")
    print(f"  Prefix blocks: {config.num_prefix_blocks}")
    print(f"  Recurrent blocks: {config.num_recurrent_blocks}")
    print(f"  Suffix blocks: {config.num_suffix_blocks}")
    print(f"  Recurrent iterations: {config.num_recurrent_iterations}")
    print(f"  Unique blocks: {config.num_unique_blocks}")
    print(f"  Effective depth: {config.effective_depth}")
    print(f"  Routed experts: {config.num_routed_experts}")
    print(f"  Shared experts: {config.num_shared_experts}")
    print(f"  Top-k: {config.top_k}")
    print(f"  MLP hidden: {config.mlp_hidden_size}")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Max seq len: {config.max_sequence_length}")
    print(f"  Est. params: {config.num_parameters_estimate / 1e6:.1f}M")