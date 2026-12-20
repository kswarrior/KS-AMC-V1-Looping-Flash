"""Genuine conversion of Qwen2.5-Coder-0.5B-Instruct into KS AMC V1 Looping Flash.

The official Hugging Face checkpoint is memory-mapped tensor-by-tensor and
mapped into the LoopMoE architecture while preserving every compatible
pretrained tensor:

  * token embeddings (tied LM head) and final RMSNorm
  * per-layer input/post-attention RMSNorm
  * grouped-query attention Q/K/V projections (including their biases) and
    the bias-free output projection
  * SwiGLU MLP gate/up/down projections, fused into each expert's
    ``gate_up_proj`` with the original down projection scaled by 0.5

The source MLP is reused in one shared expert and in every routed expert.
Because routed top-k softmax weights sum to one and the shared expert output
is averaged over shared experts, the combined expert output reconstructs the
source MLP exactly (0.5 shared + 0.5 routed) before training.  Routers and
per-block residual scales are the only newly introduced parameters.

All 24 source layers are mapped in order to 24 unique LoopMoE blocks
(prefix + recurrent + suffix).  With ``num_recurrent_iterations=1`` the
converted model is functionally equivalent to the original Qwen2 model and
is validated against the official ``Qwen2ForCausalLM`` logits.  The saved
checkpoint uses real recurrent looping (iterations >= 2).
"""

from __future__ import annotations

import gc
import json
import os
import resource
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import yaml
from safetensors import safe_open

from .checkpoint import (
    INTEGRITY_NAME,
    SAFETENSORS_NAME,
    build_integrity_manifest,
    compute_file_sha256,
    save_model_safetensors,
    tensor_sha256,
    verify_checkpoint_integrity,
    write_integrity_manifest,
)
from .config import KSAMCV1Config
from .convert import (
    _copy_to_param,
    _layer_block_plan,
    create_conversion_model,
)
from .cpu import configure_cpu_threads, memory_snapshot
from .inference import AI_NAME, FULL_MODEL_NAME, generate_text, load_checkpoint, load_tokenizer
from .model import KSAMCV1Model

SOURCE_REPO = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
SOURCE_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "README.md",
    "LICENSE",
]
DEFAULT_DOWNLOAD_DIR = "models/Qwen2.5-Coder-0.5B-Instruct"
DEFAULT_PROMPTS = [
    "def add(a, b):\n",
    "import numpy as np\n",
    "// JavaScript function to add two numbers\nfunction add(a, b) {",
    "# Python function to compute fibonacci\ndef fibonacci(n):\n",
]
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def resolve_source(source: str, download_dir: Optional[str] = None) -> Path:
    """Return a local directory for a local path or Hugging Face repo id."""
    path = Path(source)
    if path.exists():
        return path
    if path.is_absolute() or source.startswith(".") or "/" not in source:
        raise FileNotFoundError(f"Source checkpoint not found: {source}")

    from huggingface_hub import snapshot_download

    target = Path(download_dir or DEFAULT_DOWNLOAD_DIR)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=source,
        local_dir=str(target),
        allow_patterns=SOURCE_ALLOW_PATTERNS,
    )
    return target


class SourceSafetensors:
    """Lazy memory-mapped access to the source model.safetensors file."""

    def __init__(self, source_dir: Path):
        self.path = Path(source_dir) / "model.safetensors"
        if not self.path.exists():
            raise FileNotFoundError(f"Missing source weights: {self.path}")
        self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        self.keys = list(self._handle.keys())
        self._key_set = set(self.keys)

    def __contains__(self, key: str) -> bool:
        return key in self._key_set

    def get(self, key: str) -> torch.Tensor:
        if key not in self._key_set:
            raise KeyError(f"Missing source tensor: {key}")
        return self._handle.get_tensor(key)

    def dtype(self, key: str) -> str:
        return str(self._handle.get_slice(key).get_dtype())


def load_source_config(source_dir: Path) -> Dict[str, Any]:
    config_path = Path(source_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing source config: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fh:
        source_config = json.load(fh)
    required = (
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
    )
    missing = [key for key in required if key not in source_config]
    if missing:
        raise ValueError(f"Source config missing required fields: {missing}")
    return source_config


def build_target_config(
    source_config: Dict[str, Any],
    *,
    num_prefix_blocks: int = 8,
    num_recurrent_blocks: int = 8,
    num_suffix_blocks: int = 8,
    num_recurrent_iterations: int = 2,
    num_routed_experts: int = 4,
    num_shared_experts: int = 1,
    top_k: int = 2,
    max_sequence_length: int = 4096,
    dtype: str = "float32",
) -> KSAMCV1Config:
    """Create a KSAMCV1Config matching Qwen2.5-Coder-0.5B-Instruct."""
    hidden_size = int(source_config["hidden_size"])
    num_heads = int(source_config["num_attention_heads"])
    num_kv_heads = int(source_config["num_key_value_heads"])
    num_layers = int(source_config["num_hidden_layers"])
    intermediate_size = int(source_config["intermediate_size"])
    vocab_size = int(source_config["vocab_size"])

    if hidden_size % num_heads != 0:
        raise ValueError("Source hidden size is not divisible by attention heads")
    head_dim = int(source_config.get("head_dim") or hidden_size // num_heads)
    if head_dim != hidden_size // num_heads:
        raise ValueError("Source head_dim does not match hidden_size // num_attention_heads")
    if num_heads % num_kv_heads != 0:
        raise ValueError("Source num_attention_heads must be divisible by num_key_value_heads")
    if num_prefix_blocks + num_recurrent_blocks + num_suffix_blocks != num_layers:
        raise ValueError(
            "LoopMoE unique block count must match source layer count to preserve all weights: "
            f"{num_prefix_blocks}+{num_recurrent_blocks}+{num_suffix_blocks} != {num_layers}"
        )
    if num_recurrent_blocks < 1:
        raise ValueError("Converted LoopMoE model requires at least one recurrent block")
    if num_recurrent_iterations < 1:
        raise ValueError("num_recurrent_iterations must be >= 1")
    if not (1 <= top_k <= num_routed_experts):
        raise ValueError("top_k must be between 1 and num_routed_experts")
    if num_shared_experts < 1:
        raise ValueError("Converted LoopMoE model requires at least one shared expert")

    activation = str(source_config.get("hidden_act", "silu")).lower()
    if activation not in ("silu", "swish"):
        raise ValueError(f"Unsupported source activation for Qwen conversion: {activation}")

    rope_parameters = source_config.get("rope_parameters") or {}
    rope_theta = float(
        rope_parameters.get("rope_theta", source_config.get("rope_theta", 1000000.0))
    )
    rope_type = rope_parameters.get("rope_type", source_config.get("rope_scaling") and "scaling" or "default")
    if rope_type not in ("default", None):
        raise ValueError(f"Unsupported source RoPE type (only default RoPE supported): {rope_type}")

    if not bool(source_config.get("tie_word_embeddings", False)):
        raise ValueError("Qwen2.5-Coder conversion expects tie_word_embeddings=true")
    if str(source_config.get("model_type", "qwen2")).lower() != "qwen2":
        raise ValueError(f"Unexpected source model_type: {source_config.get('model_type')}")

    source_max_pos = int(source_config["max_position_embeddings"])
    target_max_pos = int(min(int(max_sequence_length), source_max_pos))
    if target_max_pos < 128:
        raise ValueError("max_sequence_length is too small")

    cfg = KSAMCV1Config(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_prefix_blocks=num_prefix_blocks,
        num_recurrent_blocks=num_recurrent_blocks,
        num_suffix_blocks=num_suffix_blocks,
        num_recurrent_iterations=num_recurrent_iterations,
        num_routed_experts=num_routed_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        expert_capacity_factor=1.25,
        router_jitter_noise=0.01,
        mlp_ratio=float(intermediate_size) / float(hidden_size),
        mlp_hidden_size=intermediate_size,
        activation="swiglu",  # exponent uses swiglu gating replaying silu(gate)*up
        norm_type="rmsnorm",
        norm_eps=float(source_config.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        rope_scaling=None,
        attention_dropout=float(source_config.get("attention_dropout", 0.0)),
        use_qk_norm=False,
        use_bias=False,
        qkv_bias=True,
        o_bias=False,
        mlp_bias=False,
        use_rope=True,
        rope_style="hf_rotate_half",
        use_learned_positions=False,
        use_embedding_norm=False,
        vocab_size=vocab_size,
        max_sequence_length=target_max_pos,
        initializer_range=float(source_config.get("initializer_range", 0.02)),
        tie_word_embeddings=True,
        router_aux_loss_coef=0.01,
        z_loss_coef=0.001,
        gradient_checkpointing=False,
        compute_dtype=dtype,
    )
    return cfg


def _expert_paths(block_path: str, config: KSAMCV1Config) -> List[str]:
    return [
        f"{block_path}.moe.shared_experts.{j}"
        for j in range(config.num_shared_experts)
    ] + [
        f"{block_path}.moe.routed_experts.{j}"
        for j in range(config.num_routed_experts)
    ]


def convert_weights(
    model: KSAMCV1Model,
    source: SourceSafetensors,
    config: KSAMCV1Config,
) -> Dict[str, Any]:
    """Map Qwen2 tensors into a LoopMoE model in-place (zero random replacement)."""
    mapped_source_keys: set = set()
    filled: set = set()
    layer_plan = _layer_block_plan(config)

    def src(layer_idx: int, suffix: str) -> torch.Tensor:
        key = f"model.layers.{layer_idx}.{suffix}"
        tensor = source.get(key)
        mapped_source_keys.add(key)
        return tensor

    def copy(target: str, tensor: torch.Tensor) -> None:
        _copy_to_param(model, target, tensor, filled)

    # --- Embeddings and tied output head ---
    embed = source.get("model.embed_tokens.weight").float()
    mapped_source_keys.add("model.embed_tokens.weight")
    if "lm_head.weight" in source:
        lm_head = source.get("lm_head.weight").float()
        mapped_source_keys.add("lm_head.weight")
        if not torch.equal(lm_head, embed):
            raise ValueError("Source lm_head is not tied/equal to embed_tokens; refusing silent replacement")
        del lm_head
    copy("tok_emb.weight", embed)
    del embed

    # --- Final norm ---
    final_norm = source.get("model.norm.weight").float()
    mapped_source_keys.add("model.norm.weight")
    copy("final_norm.weight", final_norm)
    del final_norm

    layer_records: List[Dict[str, Any]] = []
    for layer_idx, block_path in layer_plan:
        # RMSNorms (weight-only)
        for src_name, dst_name in (
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "moe_norm.weight"),
        ):
            t = src(layer_idx, src_name).float()
            copy(f"{block_path}.{dst_name}", t)
            del t

        # Attention projections (no transpose: source and target are both
        # torch Linear/out_features x in_features layout).
        q_w = src(layer_idx, "self_attn.q_proj.weight").float()
        q_b = src(layer_idx, "self_attn.q_proj.bias").float()
        k_w = src(layer_idx, "self_attn.k_proj.weight").float()
        k_b = src(layer_idx, "self_attn.k_proj.bias").float()
        v_w = src(layer_idx, "self_attn.v_proj.weight").float()
        v_b = src(layer_idx, "self_attn.v_proj.bias").float()
        o_w = src(layer_idx, "self_attn.o_proj.weight").float()
        copy(f"{block_path}.attention.q_proj.weight", q_w)
        copy(f"{block_path}.attention.q_proj.bias", q_b)
        copy(f"{block_path}.attention.k_proj.weight", k_w)
        copy(f"{block_path}.attention.k_proj.bias", k_b)
        copy(f"{block_path}.attention.v_proj.weight", v_w)
        copy(f"{block_path}.attention.v_proj.bias", v_b)
        copy(f"{block_path}.attention.o_proj.weight", o_w)
        del q_w, q_b, k_w, k_b, v_w, v_b, o_w

        # SwiGLU MLP -> shared + routed SwiGLU experts.
        # SwiGLU(x) = chunk(x,2) -> up * silu(gate); gate_up_proj rows are
        # [up_proj; gate_proj] so the fused linear reproduces the source.
        # down_proj is scaled by 0.5: shared contributes 0.5 and the
        # top-k-softmax weighted routed experts contribute 0.5 (weights sum 1).
        gate_w = src(layer_idx, "mlp.gate_proj.weight").float()
        up_w = src(layer_idx, "mlp.up_proj.weight").float()
        down_w = src(layer_idx, "mlp.down_proj.weight").float() * 0.5
        gate_up_w = torch.cat([up_w, gate_w], dim=0).contiguous()
        del gate_w, up_w

        expert_path_list = _expert_paths(block_path, config)
        for expert_path in expert_path_list:
            copy(f"{expert_path}.gate_up_proj.weight", gate_up_w)
            copy(f"{expert_path}.down_proj.weight", down_w)
        del gate_up_w, down_w

        layer_records.append({
            "source_layer": layer_idx,
            "target_block": block_path,
            "experts_reusing_mlp": len(expert_path_list),
        })

    unhandled_source = sorted(set(source.keys) - mapped_source_keys)
    if unhandled_source:
        raise RuntimeError(f"Unhandled source tensors: {unhandled_source}")

    new_prefixes = (".moe.router.router.", ".residual_scale")
    expected_params = {name for name, _ in model.named_parameters()}
    unfilled = sorted(
        name
        for name in expected_params
        if name not in filled and not any(p in name for p in new_prefixes)
    )
    if unfilled:
        raise RuntimeError(f"Target parameters left unmapped: {unfilled}")

    if config.tie_word_embeddings:
        if model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
            raise RuntimeError("Tied LM head does not share storage with token embeddings")
        filled.add("lm_head.weight")

    router_params = [
        p for n, p in model.named_parameters() if ".moe.router.router." in n
    ]
    residual_scales = [
        p for n, p in model.named_parameters() if n.endswith(".residual_scale")
    ]
    for p in residual_scales:
        if not torch.allclose(p.detach().double(), torch.ones_like(p, dtype=torch.double)):
            raise RuntimeError("Residual scale should be initialized to ones")

    return {
        "source_repo": SOURCE_REPO,
        "source_layer_count": len(layer_plan),
        "target_unique_blocks": config.num_unique_blocks,
        "target_effective_depth": config.effective_depth,
        "layer_assignment": layer_records,
        "mapped_source_tensors": len(mapped_source_keys),
        "ignored_non_parameter_tensors": [],
        "ignored_reason": "none; all 290 source tensors are mapped",
        "new_components": {
            "routers": {
                "count": len(router_params),
                "parameters": sum(p.numel() for p in router_params),
                "initialization": f"normal(0, {config.initializer_range})",
            },
            "residual_scales": {
                "count": len(residual_scales),
                "parameters": sum(p.numel() for p in residual_scales),
                "initialization": "ones",
            },
            "experts": {
                "routed_per_block": config.num_routed_experts,
                "shared_per_block": config.num_shared_experts,
                "initialization": (
                    "Pretrained Qwen2.5-Coder MLP reused in each expert; gate/up fused "
                    "into gate_up_proj=[up;gate] and down_proj scaled by 0.5 so "
                    "shared + top-k weighted routed experts reconstruct the original "
                    "MLP output exactly before training."
                ),
            },
        },
        "mapping_details": {
            "tok_emb": "model.embed_tokens.weight -> tok_emb.weight (lm_head tied)",
            "final_norm": "model.norm.weight -> final_norm.weight",
            "norm_type": "Qwen2 RMSNorm (weight only)",
            "attention": (
                "model.layers[i].self_attn.q/k/v_proj.{weight,bias} -> "
                "attention.q/k/v_proj.{weight,bias}; o_proj.weight -> "
                "attention.o_proj.weight (o_proj bias-free)"
            ),
            "mlp_experts": (
                "mlp.gate_proj and mlp.up_proj fused as gate_up_proj[np.concatenate(up,gate), :]; "
                "mlp.down_proj * 0.5 copied to shared and routed experts"
            ),
        },
        "unmapped_source_keys": unhandled_source,
    }


def validate_weight_mapping_integrity(
    model: KSAMCV1Model,
    source: SourceSafetensors,
    config: KSAMCV1Config,
) -> Dict[str, Any]:
    """Exact tensor-level comparison of every mapped pretrained target tensor."""
    checked = 0
    mismatches: List[str] = []
    max_abs = 0.0

    def verify(target_name: str, expected: torch.Tensor) -> None:
        nonlocal checked, max_abs
        param = model.get_parameter(target_name).detach()
        expected_t = expected.to(device=param.device, dtype=param.dtype)
        if tuple(param.shape) != tuple(expected_t.shape):
            mismatches.append(
                f"{target_name}: shape {tuple(param.shape)} != {tuple(expected_t.shape)}"
            )
            return
        diff = (param - expected_t).abs().max().item() if param.numel() else 0.0
        if diff > max_abs:
            max_abs = float(diff)
        if diff != 0.0:
            mismatches.append(f"{target_name}: max_abs_diff={diff:.3e}")
        checked += 1

    def src(layer_idx: int, suffix: str) -> torch.Tensor:
        key = f"model.layers.{layer_idx}.{suffix}"
        return source.get(key).float()

    verify("tok_emb.weight", source.get("model.embed_tokens.weight").float())
    verify("final_norm.weight", source.get("model.norm.weight").float())

    for layer_idx, block_path in _layer_block_plan(config):
        verify(f"{block_path}.attn_norm.weight", src(layer_idx, "input_layernorm.weight"))
        verify(f"{block_path}.moe_norm.weight", src(layer_idx, "post_attention_layernorm.weight"))
        for src_name, dst_name in (
            ("q_proj", "q_proj"),
            ("k_proj", "k_proj"),
            ("v_proj", "v_proj"),
        ):
            verify(
                f"{block_path}.attention.{dst_name}.weight",
                src(layer_idx, f"self_attn.{src_name}.weight"),
            )
            verify(
                f"{block_path}.attention.{dst_name}.bias",
                src(layer_idx, f"self_attn.{src_name}.bias"),
            )
        verify(
            f"{block_path}.attention.o_proj.weight",
            src(layer_idx, "self_attn.o_proj.weight"),
        )

        gate_w = src(layer_idx, "mlp.gate_proj.weight")
        up_w = src(layer_idx, "mlp.up_proj.weight")
        gate_up_w = torch.cat([up_w, gate_w], dim=0).contiguous()
        down_w = src(layer_idx, "mlp.down_proj.weight") * 0.5
        for expert_path in _expert_paths(block_path, config):
            verify(f"{expert_path}.gate_up_proj.weight", gate_up_w)
            verify(f"{expert_path}.down_proj.weight", down_w)
        del gate_w, up_w, gate_up_w, down_w

    passed = not mismatches and max_abs == 0.0
    result = {
        "checked_target_tensors": checked,
        "max_abs_diff": max_abs,
        "exact_match": passed,
        "mismatches": mismatches[:20],
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Weight mapping integrity check failed: {result}")
    return result


def build_source_integrity_info(
    source_dir: Path,
    source: SourceSafetensors,
) -> Dict[str, Any]:
    weights_path = Path(source_dir) / "model.safetensors"
    tensor_hashes: Dict[str, Dict[str, Any]] = {}
    for key in sorted(source.keys):
        tensor = source.get(key)
        tensor_hashes[key] = {
            "sha256": tensor_sha256(tensor),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "numel": int(tensor.numel()),
        }
        del tensor
    source_files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        path = Path(source_dir) / name
        if path.exists():
            source_files[name] = {
                "size_bytes": path.stat().st_size,
                "sha256": compute_file_sha256(path),
            }
    return {
        "path": str(weights_path),
        "size_bytes": weights_path.stat().st_size,
        "sha256": compute_file_sha256(weights_path),
        "loaded_with_mmap": True,
        "total_tensors_in_source": len(source.keys),
        "mapped_source_tensors": len(source.keys),
        "ignored_source_tensors": 0,
        "mapped_source_tensor_hashes": tensor_hashes,
        "source_files": source_files,
    }


def validate_model_structure(
    model: KSAMCV1Model,
    config: KSAMCV1Config,
    tokenizer,
    sample_text: str = "def add(a, b):\n    return a + b\n",
) -> Dict[str, Any]:
    finite = True
    for _, param in model.named_parameters():
        if not torch.isfinite(param).all():
            finite = False
            break
    if not finite:
        raise RuntimeError("Non-finite values found in converted model weights")

    ids = tokenizer.encode(sample_text, add_special_tokens=False).ids
    input_ids = torch.tensor([ids], dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        output = model(input_ids, return_aux_loss=False)
    logits = output.logits
    expected_shape = (1, len(ids), config.vocab_size)
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)} != {expected_shape}")
    finite_logits = bool(torch.isfinite(logits).all().item())
    if not finite_logits:
        raise RuntimeError("Model forward produced non-finite logits")

    param_count = model.num_parameters()
    model_mb = param_count * 4 / (1024 * 1024)
    breakdown = model.num_parameters_by_type()
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if peak_rss_mb > 12 * 1024:
        raise RuntimeError(f"RAM usage {peak_rss_mb:.1f} MB exceeds 12 GB requirement")

    return {
        "parameter_count": param_count,
        "parameter_count_million": round(param_count / 1e6, 3),
        "parameter_breakdown": breakdown,
        "model_weight_memory_mb_float32": round(model_mb, 1),
        "peak_process_rss_mb": round(peak_rss_mb, 1),
        "ram_budget_gb": 12,
        "finite_weights": finite,
        "forward_input_shape": list(input_ids.shape),
        "forward_logits_shape": list(logits.shape),
        "forward_logits_finite": finite_logits,
        "forward_logits_mean": float(logits.mean().item()),
        "forward_logits_std": float(logits.std().item()),
        "passed": True,
    }


def validate_tokenizer(
    source_dir: Path,
    output_dir: Path,
    vocab_size: int,
) -> Dict[str, Any]:
    from tokenizers import Tokenizer as HFTokenizer
    from transformers import AutoTokenizer

    source_auto = AutoTokenizer.from_pretrained(str(source_dir), local_files_only=True)
    saved_auto = AutoTokenizer.from_pretrained(str(output_dir), local_files_only=True)
    saved_path = output_dir / "tokenizer.json"
    if not saved_path.exists():
        raise FileNotFoundError(f"Missing saved tokenizer.json: {saved_path}")
    saved_tok = HFTokenizer.from_file(str(saved_path))

    source_vocab = source_auto.get_vocab()
    saved_vocab = saved_tok.get_vocab()
    vocabs_equal = source_vocab == saved_vocab
    source_tokenizer_vocab = int(source_auto.get_vocab_size())
    saved_tokenizer_vocab = int(saved_tok.get_vocab_size())
    config_vocab_size = int(vocab_size)

    test_strings = [
        "def hello_world():",
        "import numpy as np\n",
        "// JavaScript function\n",
        "Hello world! 123",
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n</tool_call>',
    ]
    ids_match = True
    sample_ids = {}
    for text in test_strings:
        src_ids = source_auto.encode(text, add_special_tokens=False)
        saved_auto_ids = saved_auto.encode(text, add_special_tokens=False)
        raw_ids = saved_tok.encode(text, add_special_tokens=False).ids
        sample_ids[text] = raw_ids
        if src_ids != saved_auto_ids or src_ids != raw_ids:
            ids_match = False

    files_equal = True
    file_records = {}
    for name in TOKENIZER_FILES:
        src = source_dir / name
        dst = output_dir / name
        exists = dst.exists()
        equal = bool(exists and src.exists() and src.read_bytes() == dst.read_bytes())
        files_equal = files_equal and equal
        file_records[name] = {
            "present": exists,
            "byte_identical": equal,
            "size_bytes": dst.stat().st_size if exists else 0,
        }

    raw_tok, eos_id = load_tokenizer(str(output_dir))
    messages = [{"role": "user", "content": "Write a Python function to add two numbers."}]
    src_chat = source_auto.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    saved_chat = saved_auto.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    chat_template_equal = src_chat == saved_chat
    eos_token = saved_auto.eos_token
    im_end_id = saved_tok.token_to_id("<|im_end|>")
    im_start_id = saved_tok.token_to_id("<|im_start|>")
    pad_id = saved_tok.token_to_id("<|endoftext|>")

    passed = (
        saved_tokenizer_vocab == source_tokenizer_vocab
        and saved_tokenizer_vocab <= config_vocab_size
        and vocabs_equal
        and ids_match
        and files_equal
        and chat_template_equal
        and eos_id == im_end_id
        and eos_token == "<|im_end|>"
    )
    result = {
        "tokenizer_vocab_size": saved_tokenizer_vocab,
        "source_tokenizer_vocab_size": source_tokenizer_vocab,
        "config_vocab_size": config_vocab_size,
        "embedding_vocab_size": int(vocab_size),
        "vocab_size_note": (
            "Qwen2.5 tokenizer defines 151,665 tokens; the model config/embedding "
            "table has 151,936 rows (official padded vocabulary size), preserved "
            "from the source checkpoint config and weights."
        ),
        "eos_token": eos_token,
        "eos_token_id": eos_id,
        "im_end_token_id": im_end_id,
        "im_start_token_id": im_start_id,
        "pad_token_id": pad_id,
        "vocab_dict_equal": vocabs_equal,
        "test_encoding_match": ids_match,
        "chat_template_equal": chat_template_equal,
        "chat_template_sample": src_chat,
        "tokenizer_files": file_records,
        "files_preserved_byte_identical": files_equal,
        "sample_token_ids": sample_ids,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Tokenizer validation failed: {result}")
    return result


def validate_reference_equivalence(
    model: KSAMCV1Model,
    source_dir: Path,
    source_config: Dict[str, Any],
    tokenizer,
    config: KSAMCV1Config,
    sample_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare converted model (iterations=1) logits with Qwen2ForCausalLM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if sample_text is None:
        auto_tok = AutoTokenizer.from_pretrained(str(source_dir), local_files_only=True)
        messages = [
            {
                "role": "user",
                "content": "Write a Python function that adds two numbers and returns the result.",
            }
        ]
        sample_text = auto_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    ids = tokenizer.encode(sample_text, add_special_tokens=False).ids
    input_ids = torch.tensor([ids], dtype=torch.long)

    ref_model = AutoModelForCausalLM.from_pretrained(
        str(source_dir),
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    ref_model.eval()

    original_iterations = model.config.num_recurrent_iterations
    model.config.num_recurrent_iterations = 1
    try:
        model.eval()
        with torch.inference_mode():
            converted_logits = model(input_ids, return_aux_loss=False).logits.float()
            reference_logits = ref_model(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
            ).logits.float()
    finally:
        model.config.num_recurrent_iterations = original_iterations
        del ref_model
        gc.collect()

    diff = (converted_logits - reference_logits).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    if converted_logits.numel() == 0:
        raise RuntimeError("Empty logits during reference validation")
    cos = float(
        F.cosine_similarity(
            converted_logits.reshape(1, -1),
            reference_logits.reshape(1, -1),
            dim=-1,
        ).item()
    )
    top1_ref = reference_logits.argmax(dim=-1)
    top1_conv = converted_logits.argmax(dim=-1)
    top1_agreement = float((top1_ref == top1_conv).float().mean().item())

    ref_top5 = reference_logits.topk(5, dim=-1).indices
    conv_top5 = converted_logits.topk(5, dim=-1).indices
    overlaps = []
    for pos in range(ref_top5.shape[1]):
        r = set(ref_top5[0, pos].tolist())
        c = set(conv_top5[0, pos].tolist())
        overlaps.append(len(r & c) / 5.0)
    top5_overlap = float(sum(overlaps) / max(len(overlaps), 1))

    passed = max_abs <= 1e-3 and cos >= 0.9999 and top1_agreement >= 0.99
    result = {
        "sample_text": sample_text,
        "sample_tokens": len(ids),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "cosine_similarity": cos,
        "top1_agreement": top1_agreement,
        "top5_overlap": top5_overlap,
        "note": (
            "Compared with official Qwen2ForCausalLM using num_recurrent_iterations=1 "
            "(all 24 mapped layers executed once in original order). Saved checkpoint "
            f"uses num_recurrent_iterations={original_iterations}."
        ),
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Reference equivalence validation failed: {result}")
    return result


def save_tokenizer_and_configs(
    source_dir: Path,
    output_dir: Path,
    config: KSAMCV1Config,
    config_out: Optional[Path] = None,
    source_config: Optional[Dict[str, Any]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the official tokenizer files byte-for-byte.
    for name in TOKENIZER_FILES + ("generation_config.json",):
        src = source_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
    if source_config is not None:
        with open(output_dir / "source_config.json", "w", encoding="utf-8") as fh:
            json.dump(source_config, fh, indent=2, sort_keys=True)

    config_dict = config.to_dict()
    with open(output_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(config_dict, fh, indent=2, sort_keys=True)
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config_dict, fh, sort_keys=False)
    if config_out is not None:
        config_out.parent.mkdir(parents=True, exist_ok=True)
        with open(config_out, "w", encoding="utf-8") as fh:
            fh.write("# Converted Qwen/Qwen2.5-Coder-0.5B-Instruct -> KS AMC V1 Looping Flash config\n")
            fh.write("# Official Qwen2.5 tokenizer/vocab (151936) preserved\n")
            yaml.safe_dump(config_dict, fh, sort_keys=False)


def save_checkpoint(
    model: KSAMCV1Model,
    config: KSAMCV1Config,
    output_dir: Path,
    mapping_report: Dict[str, Any],
    *,
    step: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    conversion_extra: Optional[Dict[str, Any]] = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / SAFETENSORS_NAME
    conversion = {
        "source_repo": SOURCE_REPO,
        "target_unique_blocks": config.num_unique_blocks,
        "target_effective_depth": config.effective_depth,
        "mapped_source_tensors": mapping_report.get("mapped_source_tensors"),
        "source_layer_count": mapping_report.get("source_layer_count"),
    }
    if conversion_extra:
        conversion.update(conversion_extra)
    metadata = {
        "format": "ks_amc_v1_loopmoe",
        "identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
        },
        "model_config": config.to_dict(),
        "step": int(step),
        "metrics": metrics or {"converted_from": SOURCE_REPO},
        "conversion": conversion,
    }
    save_model_safetensors(
        model,
        checkpoint_path,
        metadata=metadata,
        metadata_path=output_dir / "checkpoint_meta.json",
    )
    return checkpoint_path


def run_inference_tests(
    checkpoint_path: Path,
    tokenizer_dir: Path,
    prompts: List[str],
    max_new_tokens: int = 24,
    seed: int = 42,
    load_info: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    torch.manual_seed(seed)
    model, config, ckpt = load_checkpoint(str(checkpoint_path), device="cpu")
    if load_info is not None:
        load_report = ckpt.get("load_report", {})
        load_info.update({
            "checkpoint_format": ckpt.get("checkpoint_format"),
            "tensors_loaded": load_report.get("tensors_loaded"),
            "bytes_loaded": load_report.get("bytes_loaded"),
            "loading": load_report.get("loading"),
            "layer_groups": [
                {"name": group["name"], "tensors": group["tensors"], "bytes": group["bytes"]}
                for group in load_report.get("layer_groups", [])
            ],
            "identity": ckpt.get("identity", {}),
        })
    tokenizer, eos_id = load_tokenizer(str(tokenizer_dir))

    results = []
    for prompt in prompts:
        result = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            eos_token_id=eos_id,
        )
        result["decoding"] = "greedy"
        results.append(result)

    sampled = generate_text(
        model,
        tokenizer,
        prompts[0],
        max_new_tokens=min(12, max_new_tokens),
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        eos_token_id=eos_id,
    )
    sampled["decoding"] = "sample(temperature=0.8, top_k=50, top_p=0.95)"
    results.append(sampled)

    for r in results:
        if r["tokens_generated"] <= 0:
            raise RuntimeError(f"Inference produced no new tokens: {r}")
        if not r["continuation"].strip():
            raise RuntimeError(f"Inference produced empty continuation: {r}")
    return results


def convert_qwen_coder(
    source: str = SOURCE_REPO,
    output_dir: str = "checkpoints/ks_amc_flash_qwen_coder",
    config_out: Optional[str] = "configs/qwen2.5_coder_0.5b_loopmoe.yaml",
    download_dir: Optional[str] = DEFAULT_DOWNLOAD_DIR,
    *,
    num_prefix_blocks: int = 8,
    num_recurrent_blocks: int = 8,
    num_suffix_blocks: int = 8,
    num_recurrent_iterations: int = 2,
    num_routed_experts: int = 4,
    num_shared_experts: int = 1,
    top_k: int = 2,
    max_sequence_length: int = 4096,
    seed: int = 42,
    max_new_tokens: int = 24,
    prompts: Optional[List[str]] = None,
    validate_reference: bool = True,
    threads: int = 4,
) -> Dict[str, Any]:
    """Download (if needed), convert, validate, save, and inference-test Qwen."""
    cpu_thread_info = configure_cpu_threads(threads if threads > 0 else 4)
    torch.manual_seed(seed)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    start_time = time.time()
    memory_stages: List[Dict[str, Any]] = []

    def record_stage(label: str) -> Dict[str, Any]:
        snapshot = memory_snapshot()
        snapshot["stage"] = label
        memory_stages.append(snapshot)
        return snapshot

    source_dir = resolve_source(source, download_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config_out_path = Path(config_out) if config_out else None
    prompts = list(prompts or DEFAULT_PROMPTS)

    print(f"Source checkpoint: {source_dir}", flush=True)
    source_config = load_source_config(source_dir)
    print(
        f"Source config: hidden={source_config['hidden_size']}, "
        f"layers={source_config['num_hidden_layers']}, "
        f"heads={source_config['num_attention_heads']}/{source_config['num_key_value_heads']}, "
        f"intermediate={source_config['intermediate_size']}, "
        f"vocab={source_config['vocab_size']}",
        flush=True,
    )
    source = SourceSafetensors(source_dir)
    snap = record_stage("source_mmap_loaded")
    print(
        f"Memory-mapped source weights: {len(source.keys)} tensors "
        f"({snap['current_rss_mb']:.1f} MB RSS)",
        flush=True,
    )

    config = build_target_config(
        source_config,
        num_prefix_blocks=num_prefix_blocks,
        num_recurrent_blocks=num_recurrent_blocks,
        num_suffix_blocks=num_suffix_blocks,
        num_recurrent_iterations=num_recurrent_iterations,
        num_routed_experts=num_routed_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        max_sequence_length=max_sequence_length,
    )
    print(
        f"Target KS AMC V1 config: hidden={config.hidden_size}, blocks="
        f"{config.num_prefix_blocks}/{config.num_recurrent_blocks}/"
        f"{config.num_suffix_blocks}, iterations={config.num_recurrent_iterations}, "
        f"experts={config.num_routed_experts} routed + {config.num_shared_experts} shared, "
        f"top_k={config.top_k}, vocab={config.vocab_size}, "
        f"max_seq={config.max_sequence_length}, effective_depth={config.effective_depth}",
        flush=True,
    )

    torch.manual_seed(seed)
    model = create_conversion_model(config, seed=seed)
    snap = record_stage("meta_model_materialized")
    print(
        f"Materialized model with {model.num_parameters() / 1e6:.2f}M params "
        f"({snap['current_rss_mb']:.1f} MB RSS)",
        flush=True,
    )

    mapping_report = convert_weights(model, source, config)
    snap = record_stage("weights_mapped_layer_by_layer")
    print(
        f"Mapped {mapping_report['mapped_source_tensors']} source tensors into "
        f"{model.num_parameters() / 1e6:.2f}M parameters "
        f"({snap['current_rss_mb']:.1f} MB RSS)",
        flush=True,
    )

    weight_integrity = validate_weight_mapping_integrity(model, source, config)
    print(
        f"Weight mapping integrity: {weight_integrity['checked_target_tensors']} target "
        f"tensors exact match (max_abs_diff={weight_integrity['max_abs_diff']:.1e})",
        flush=True,
    )
    source_integrity_info = build_source_integrity_info(source_dir, source)
    record_stage("integrity_hashes_computed")
    source_summary = {
        "repo": SOURCE_REPO,
        "local_dir": str(source_dir),
        "config": source_config,
        "weights_file": source_integrity_info["path"],
        "weights_size_bytes": source_integrity_info["size_bytes"],
        "weights_sha256": source_integrity_info["sha256"],
        "loaded_with_mmap": True,
        "total_tensors_in_source": source_integrity_info["total_tensors_in_source"],
        "mapped_source_tensors": mapping_report["mapped_source_tensors"],
        "source_files": source_integrity_info["source_files"],
    }
    del source
    gc.collect()
    record_stage("source_mmap_released")

    save_tokenizer_and_configs(
        source_dir, output_path, config, config_out_path, source_config=source_config
    )
    tokenizer, eos_id = load_tokenizer(str(output_path))

    structure_checks = validate_model_structure(model, config, tokenizer)
    tokenizer_checks = validate_tokenizer(source_dir, output_path, config.vocab_size)

    reference_checks = None
    if validate_reference:
        print("Validating end-to-end weight mapping against official Qwen2ForCausalLM...", flush=True)
        reference_checks = validate_reference_equivalence(
            model, source_dir, source_config, tokenizer, config
        )
        print(
            f"Reference match: max_abs_diff={reference_checks['max_abs_diff']:.2e}, "
            f"cosine={reference_checks['cosine_similarity']:.8f}, "
            f"top1={reference_checks['top1_agreement']:.3f}",
            flush=True,
        )
    record_stage("validation_complete")

    print("Saving converted checkpoint in safetensors format...", flush=True)
    model.eval()
    checkpoint_path = save_checkpoint(
        model,
        config,
        output_path,
        mapping_report,
        conversion_extra={
            "source_weights_sha256": source_integrity_info["sha256"],
            "checkpoint_format": "safetensors",
            "loading": "memory_mapped_layer_by_layer",
        },
    )
    record_stage("safetensors_saved")

    integrity_manifest = build_integrity_manifest(
        checkpoint_path,
        source_info=source_integrity_info,
        extra={
            "conversion": {
                "source_repo": SOURCE_REPO,
                "mapped_source_tensors": mapping_report["mapped_source_tensors"],
                "target_unique_blocks": config.num_unique_blocks,
                "target_effective_depth": config.effective_depth,
            }
        },
    )
    integrity_path = write_integrity_manifest(checkpoint_path, integrity_manifest)
    integrity_verification = verify_checkpoint_integrity(
        checkpoint_path, raise_on_error=True, deep=True
    )
    record_stage("integrity_verified")
    print(
        f"Integrity verified: {integrity_manifest['tensor_count']} tensors, "
        f"file sha256={integrity_manifest['checkpoint_sha256'][:12]}...",
        flush=True,
    )
    checkpoint_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)

    del model
    gc.collect()
    record_stage("model_freed_before_reload")

    print("Reloading saved checkpoint (memory-mapped) for inference tests...", flush=True)
    inference_load_info: Dict[str, Any] = {}
    inference_results = run_inference_tests(
        checkpoint_path,
        output_path,
        prompts,
        max_new_tokens=max_new_tokens,
        seed=seed,
        load_info=inference_load_info,
    )
    record_stage("inference_complete")

    peak_rss_mb = memory_snapshot()["peak_rss_mb"]
    if peak_rss_mb > 12 * 1024:
        raise RuntimeError(f"Peak process RAM {peak_rss_mb:.1f} MB exceeds 12 GB")

    report = {
        "identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
            "architecture": "KS AMC V1 Looping Flash (LoopMoE)",
            "converted_from": SOURCE_REPO,
        },
        "source": source_summary,
        "target_config": config.to_dict(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "format": "safetensors",
            "loading": "memory-mapped tensor-by-tensor with meta materialization",
            "size_mb": round(checkpoint_size_mb, 1),
            "sha256": integrity_manifest["checkpoint_sha256"],
            "integrity_manifest": str(integrity_path),
        },
        "structure_validation": structure_checks,
        "tokenizer_validation": tokenizer_checks,
        "weight_integrity_validation": weight_integrity,
        "reference_validation": reference_checks,
        "integrity_validation": {
            "manifest_path": str(integrity_path),
            "checkpoint_sha256": integrity_manifest["checkpoint_sha256"],
            "checkpoint_size_bytes": integrity_manifest["checkpoint_size_bytes"],
            "tensor_count": integrity_manifest["tensor_count"],
            "total_tensor_bytes": integrity_manifest["total_tensor_bytes"],
            "file_size_ok": integrity_verification["file_size_ok"],
            "file_sha256_ok": integrity_verification["file_sha256_ok"],
            "tensors_checked": integrity_verification["tensors_checked"],
            "passed": integrity_verification["passed"],
        },
        "mapping": mapping_report,
        "inference_loading": inference_load_info,
        "inference_tests": inference_results,
        "threading": cpu_thread_info,
        "memory": {
            "final_peak_rss_mb": round(peak_rss_mb, 1),
            "budget_gb": 12,
            "passed": peak_rss_mb <= 12 * 1024,
            "stages": memory_stages,
        },
        "total_time_seconds": round(time.time() - start_time, 1),
        "passed": True,
    }

    report_path = output_path / "conversion_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(output_path / "identity.json", "w", encoding="utf-8") as fh:
        json.dump(report["identity"], fh, indent=2)

    lines = [
        f"{FULL_MODEL_NAME} ({AI_NAME})",
        f"Converted from: {SOURCE_REPO}",
        f"Checkpoint: {checkpoint_path} ({report['checkpoint']['format']})",
        "",
    ]
    for r in inference_results:
        lines.append(
            f"=== {r['decoding']} | {r['tokens_generated']} tokens | "
            f"{r['time_seconds']}s ({r['tokens_per_second']} tok/s) ==="
        )
        lines.append(r["full_text"])
        lines.append("")
    (output_path / "sample_outputs.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"Checkpoint saved: {checkpoint_path} ({checkpoint_size_mb:.1f} MB)", flush=True)
    print(f"Conversion report: {report_path}", flush=True)
    for r in inference_results:
        print(
            f"--- {r['decoding']} ({r['tokens_generated']} tokens, {r['time_seconds']}s) ---",
            flush=True,
        )
        print(r["full_text"], flush=True)
    print(
        f"Done in {report['total_time_seconds']}s; peak RSS {peak_rss_mb:.1f} MB "
        f"(< 12 GB budget)",
        flush=True,
    )
    return report
