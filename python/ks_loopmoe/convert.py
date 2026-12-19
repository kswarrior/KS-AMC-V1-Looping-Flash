"""
Conversion of pretrained CodeParrot GPT-2 checkpoints into KS AMC V1 Looping Flash.

The conversion preserves compatible pretrained parameters:
  - token embeddings and tied LM head
  - learned position embeddings
  - LayerNorm weights and biases
  - Q/K/V/O attention weights and biases
  - MLP up/down weights and biases

The pretrained transformer layer stack is mapped to 12 unique LoopMoE blocks
(prefix + recurrent + suffix). Each block's MLP is reused by one shared expert
and all routed experts with a 0.5 down-projection split so that, before training,
shared + top-k routed experts reconstruct the original MLP output.
"""

from __future__ import annotations

import gc
import json
import math
import os
import resource
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import yaml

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
from .cpu import configure_cpu_threads, memory_snapshot
from .inference import AI_NAME, FULL_MODEL_NAME, generate_text, load_checkpoint, load_tokenizer
from .model import KSAMCV1Model, create_model

SOURCE_REPO = "codeparrot/codeparrot-small-multi"
SOURCE_ALLOW_PATTERNS = [
    "config.json",
    "pytorch_model.bin",
    "vocab.json",
    "merges.txt",
]
DEFAULT_PROMPTS = [
    "def hello_world():",
    "import numpy as np\n",
    "// JavaScript function to add two numbers\nfunction add(a, b) {",
    "# Python function to compute fibonacci\n",
]


def resolve_source(source: str, download_dir: Optional[str] = None) -> Path:
    """Return a local directory for a local path or Hugging Face repo id."""
    path = Path(source)
    if path.exists():
        return path

    if path.is_absolute() or source.startswith(".") or "/" not in source:
        raise FileNotFoundError(f"Source checkpoint not found: {source}")

    from huggingface_hub import snapshot_download

    target = Path(download_dir or "models/codeparrot-small-multi")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=source,
        local_dir=str(target),
        allow_patterns=SOURCE_ALLOW_PATTERNS,
    )
    return target


def load_source_checkpoint(source_dir: Path) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Load source config and memory-map the PyTorch weights file.

    ``torch.load(..., mmap=True)`` maps source tensors lazily from disk; the
    conversion loop then touches source layers one at a time instead of
    materialising a second full copy of the checkpoint.
    """
    config_path = source_dir / "config.json"
    weights_path = source_dir / "pytorch_model.bin"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing source config: {config_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing source weights: {weights_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        source_config = json.load(f)
    try:
        state_dict = torch.load(
            weights_path, map_location="cpu", weights_only=True, mmap=True
        )
    except (TypeError, RuntimeError, ValueError):
        # Older PyTorch versions may not support mmap=True for every format.
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    return source_config, state_dict


def create_conversion_model(config: KSAMCV1Config, seed: int = 42) -> KSAMCV1Model:
    """Build the conversion target without random-initialising pretrained slots.

    The model is constructed on the meta device, materialised with
    ``to_empty`` (no 337M-parameter random init pass), tied embeddings are
    restored, non-persistent buffers are recomputed, and only genuinely new
    components (routers, residual scales) are initialised.
    """
    with torch.device("meta"):
        model = KSAMCV1Model(config)
    model = model.to_empty(device="cpu")
    if config.tie_word_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    model.reinitialize_non_persistent_buffers()
    generator = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".moe.router.router." in name:
                param.normal_(0.0, config.initializer_range, generator=generator)
            elif name.endswith(".residual_scale"):
                param.fill_(1.0)
    return model


def build_target_config(
    source_config: dict,
    *,
    num_prefix_blocks: int = 5,
    num_recurrent_blocks: int = 2,
    num_suffix_blocks: int = 5,
    num_recurrent_iterations: int = 2,
    num_routed_experts: int = 4,
    num_shared_experts: int = 1,
    top_k: int = 2,
    dtype: str = "float32",
) -> KSAMCV1Config:
    """Create a KSAMCV1Config matching a GPT-2/CodeParrot source checkpoint."""
    hidden_size = int(source_config["n_embd"])
    num_heads = int(source_config["n_head"])
    num_layers = int(source_config["n_layer"])
    n_inner = int(source_config.get("n_inner") or hidden_size * 4)
    if hidden_size % num_heads != 0:
        raise ValueError("Source hidden size is not divisible by attention heads")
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

    activation = str(source_config.get("activation_function", "gelu_fast")).lower()
    if activation not in ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
        raise ValueError(f"Unsupported source activation for conversion: {activation}")

    cfg = KSAMCV1Config(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_heads,  # Full MHA preserves GPT-2 Q/K/V weights exactly
        head_dim=hidden_size // num_heads,
        num_prefix_blocks=num_prefix_blocks,
        num_recurrent_blocks=num_recurrent_blocks,
        num_suffix_blocks=num_suffix_blocks,
        num_recurrent_iterations=num_recurrent_iterations,
        num_routed_experts=num_routed_experts,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        expert_capacity_factor=1.25,
        router_jitter_noise=0.01,
        mlp_ratio=float(n_inner) / float(hidden_size),
        mlp_hidden_size=n_inner,
        activation=activation,
        norm_type="layernorm",
        norm_eps=float(source_config.get("layer_norm_epsilon", 1e-5)),
        rope_theta=100000.0,
        rope_scaling=None,
        attention_dropout=0.0,
        use_qk_norm=False,
        use_bias=True,
        use_rope=False,
        use_learned_positions=True,
        use_embedding_norm=False,
        vocab_size=int(source_config["vocab_size"]),
        max_sequence_length=int(source_config["n_positions"]),
        initializer_range=float(source_config.get("initializer_range", 0.02)),
        tie_word_embeddings=True,
        router_aux_loss_coef=0.01,
        z_loss_coef=0.001,
        gradient_checkpointing=False,
        compute_dtype=dtype,
    )
    return cfg


def _layer_block_plan(config: KSAMCV1Config) -> List[Tuple[int, str]]:
    """Map each source layer index to its LoopMoE block path."""
    plan: List[Tuple[int, str]] = []
    for i in range(config.num_prefix_blocks):
        plan.append((i, f"prefix_blocks.{i}"))
    for i in range(config.num_recurrent_blocks):
        plan.append((config.num_prefix_blocks + i, f"recurrent_blocks.{i}"))
    suffix_start = config.num_prefix_blocks + config.num_recurrent_blocks
    for i in range(config.num_suffix_blocks):
        plan.append((suffix_start + i, f"suffix_blocks.{i}"))
    return plan


def _copy_to_param(
    model: KSAMCV1Model,
    target_name: str,
    tensor: torch.Tensor,
    filled: set,
) -> None:
    param = model.get_parameter(target_name)
    if tuple(param.shape) != tuple(tensor.shape):
        raise ValueError(
            f"Shape mismatch for {target_name}: target {tuple(param.shape)}, "
            f"source {tuple(tensor.shape)}"
        )
    with torch.no_grad():
        param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    filled.add(target_name)


def convert_weights(
    model: KSAMCV1Model,
    source_state: Dict[str, torch.Tensor],
    config: KSAMCV1Config,
) -> Dict:
    """Efficiently map CodeParrot GPT-2 weights into the LoopMoE model in-place."""
    n_layers = len(_layer_block_plan(config))
    mapped_source_keys = set()
    filled = set()
    layer_plan = _layer_block_plan(config)

    def src(layer_idx: int, suffix: str) -> torch.Tensor:
        key = f"transformer.h.{layer_idx}.{suffix}"
        if key not in source_state:
            raise KeyError(f"Missing source weight: {key}")
        mapped_source_keys.add(key)
        return source_state[key]

    def copy(target: str, tensor: torch.Tensor) -> None:
        _copy_to_param(model, target, tensor, filled)

    # --- Metadata / embeddings ---
    wte_raw = source_state["transformer.wte.weight"]
    lm_head = source_state.get("lm_head.weight")
    if lm_head is not None and lm_head.data_ptr() != wte_raw.data_ptr():
        if not torch.equal(lm_head, wte_raw):
            raise ValueError("Source checkpoint has untied lm_head; refusing silent weight replacement")
    mapped_source_keys.add("transformer.wte.weight")
    if lm_head is not None:
        mapped_source_keys.add("lm_head.weight")
    wte = wte_raw.float()
    del wte_raw
    copy("tok_emb.weight", wte)
    del wte

    wpe = source_state["transformer.wpe.weight"].float()
    if wpe.shape[0] != config.max_sequence_length:
        raise ValueError(
            f"Source position embeddings {tuple(wpe.shape)} do not match max_sequence_length "
            f"{config.max_sequence_length}"
        )
    mapped_source_keys.add("transformer.wpe.weight")
    copy("pos_emb.weight", wpe)

    ln_f_weight = source_state["transformer.ln_f.weight"].float()
    ln_f_bias = source_state["transformer.ln_f.bias"].float()
    mapped_source_keys.add("transformer.ln_f.weight")
    mapped_source_keys.add("transformer.ln_f.bias")
    copy("final_norm.weight", ln_f_weight)
    copy("final_norm.bias", ln_f_bias)

    split_size = config.hidden_size  # q/k/v each have hidden_size rows/cols here
    if config.num_kv_heads != config.num_attention_heads:
        raise ValueError("Exact GPT-2 conversion requires num_kv_heads == num_attention_heads")

    layer_records = []
    for layer_idx, block_path in layer_plan:
        # LayerNorm 1/2 (LayerNorm is used for exact GPT-2 preservation)
        for src_name, dst_name in (
            ("ln_1.weight", "attn_norm.weight"),
            ("ln_1.bias", "attn_norm.bias"),
            ("ln_2.weight", "moe_norm.weight"),
            ("ln_2.bias", "moe_norm.bias"),
        ):
            tensor = src(layer_idx, src_name).float()
            copy(f"{block_path}.{dst_name}", tensor)

        # Fused GPT-2 Conv1D c_attn [hidden, 3*hidden] -> Linear q/k/v [hidden, hidden]
        c_attn_w = src(layer_idx, "attn.c_attn.weight").float().t().contiguous()
        c_attn_b = src(layer_idx, "attn.c_attn.bias").float()
        q_w, k_w, v_w = torch.split(c_attn_w, split_size, dim=0)
        q_b, k_b, v_b = torch.split(c_attn_b, split_size, dim=0)
        copy(f"{block_path}.attention.q_proj.weight", q_w)
        copy(f"{block_path}.attention.k_proj.weight", k_w)
        copy(f"{block_path}.attention.v_proj.weight", v_w)
        copy(f"{block_path}.attention.q_proj.bias", q_b)
        copy(f"{block_path}.attention.k_proj.bias", k_b)
        copy(f"{block_path}.attention.v_proj.bias", v_b)

        c_proj_w = src(layer_idx, "attn.c_proj.weight").float().t().contiguous()
        c_proj_b = src(layer_idx, "attn.c_proj.bias").float()
        copy(f"{block_path}.attention.o_proj.weight", c_proj_w)
        copy(f"{block_path}.attention.o_proj.bias", c_proj_b)

        # GPT-2 MLP -> shared + routed GELU experts.
        # Up projection is identical in every expert; down projection is scaled by
        # 0.5 in both shared and each routed copy. Because routed top-k softmax
        # weights sum to 1, shared + routed reconstructs the original MLP output.
        fc_w = src(layer_idx, "mlp.c_fc.weight").float().t().contiguous()
        fc_b = src(layer_idx, "mlp.c_fc.bias").float()
        down_w = src(layer_idx, "mlp.c_proj.weight").float().t().contiguous() * 0.5
        down_b = src(layer_idx, "mlp.c_proj.bias").float() * 0.5

        expert_paths = []
        for j in range(config.num_shared_experts):
            expert_paths.append(f"{block_path}.moe.shared_experts.{j}")
        for j in range(config.num_routed_experts):
            expert_paths.append(f"{block_path}.moe.routed_experts.{j}")

        for expert_path in expert_paths:
            copy(f"{expert_path}.up_proj.weight", fc_w)
            copy(f"{expert_path}.up_proj.bias", fc_b)
            copy(f"{expert_path}.down_proj.weight", down_w)
            copy(f"{expert_path}.down_proj.bias", down_b)

        layer_records.append({
            "source_layer": layer_idx,
            "target_block": block_path,
            "reuses_mlp_in_experts": len(expert_paths),
        })
        del (
            c_attn_w, c_attn_b, q_w, k_w, v_w, q_b, k_b, v_b,
            c_proj_w, c_proj_b, fc_w, fc_b, down_w, down_b,
        )

        # Ignore GPT-2 causal mask buffers (recomputed analytically by KS AMC).
        for ignored_suffix in ("attn.bias", "attn.masked_bias"):
            key = f"transformer.h.{layer_idx}.{ignored_suffix}"
            if key in source_state:
                mapped_source_keys.add(key)

    # All non-buffer source tensors must have been consumed.
    ignored_keys = sorted(
        k for k in source_state
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias")
    )
    unhandled_source = sorted(set(source_state) - mapped_source_keys)
    if unhandled_source:
        raise RuntimeError(f"Unhandled source tensors: {unhandled_source}")

    # Check every non-new model parameter was filled.
    new_prefixes = (".moe.router.router.", ".residual_scale")
    expected_params = {name for name, _ in model.named_parameters()}
    unfilled = sorted(
        name for name in expected_params
        if name not in filled and not any(p in name for p in new_prefixes)
    )
    if unfilled:
        raise RuntimeError(f"Target parameters left unmapped: {unfilled}")

    # Tied lm_head shares storage with tok_emb in KSAMC.
    if config.tie_word_embeddings:
        if model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
            raise RuntimeError("Tied LM head does not share storage with token embeddings")
        filled.add("lm_head.weight")

    # New components: routers (normal init) and residual scales (ones).
    router_params = [
        p for n, p in model.named_parameters() if ".moe.router.router." in n
    ]
    residual_scales = [
        p for n, p in model.named_parameters() if n.endswith(".residual_scale")
    ]
    for p in residual_scales:
        if not torch.allclose(p.detach(), torch.ones_like(p)):
            raise RuntimeError("Residual scale should be initialized to ones")

    mapping_report = {
        "source_repo": SOURCE_REPO,
        "source_layer_count": n_layers,
        "target_unique_blocks": config.num_unique_blocks,
        "target_effective_depth": config.effective_depth,
        "layer_assignment": layer_records,
        "mapped_source_tensors": len(mapped_source_keys) - len(ignored_keys),
        "ignored_non_parameter_tensors": ignored_keys,
        "ignored_reason": "GPT-2 causal-mask buffers; KS AMC recomputes causal masks",
        "new_components": {
            "routers": {
                "count": len(router_params),
                "parameters": sum(p.numel() for p in router_params),
                "initialization": f"normal(0, {config.initializer_range})",
            },
            "residual_scales": {
                "count": len(residual_scales),
                "initialization": "ones",
            },
            "experts": {
                "routed_per_block": config.num_routed_experts,
                "shared_per_block": config.num_shared_experts,
                "initialization": (
                    "Pretrained CodeParrot MLP reused in each expert; down projection "
                    "split 0.5 shared / 0.5 routed copies so combined output equals "
                    "the original MLP before training."
                ),
            },
        },
        "mapping_details": {
            "tok_emb": "transformer.wte.weight -> tok_emb.weight (lm_head tied)",
            "pos_emb": "transformer.wpe.weight -> pos_emb.weight",
            "final_norm": "transformer.ln_f.{weight,bias} -> final_norm.{weight,bias}",
            "attention": (
                "transformer.h[i].attn.c_attn.{weight,bias} transposed and split into "
                "q_proj/k_proj/v_proj; c_proj transposed into o_proj"
            ),
            "mlp_experts": (
                "c_fc transposed -> up_proj (all experts); c_proj transposed * 0.5 -> "
                "down_proj (shared + all routed experts)"
            ),
        },
        "unmapped_source_keys": unhandled_source,
    }
    return mapping_report


def validate_weight_mapping_integrity(
    model: KSAMCV1Model,
    source_state: Dict[str, torch.Tensor],
    config: KSAMCV1Config,
) -> Dict:
    """Verify every mapped pretrained target tensor equals its source transform.

    This is an exact tensor-level integrity check (no sampling): embeddings,
    final norm, attention projections, LayerNorm parameters, and all expert
    copies (including the 0.5 down-projection split) are compared against the
    memory-mapped source tensors.
    """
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

    verify("tok_emb.weight", source_state["transformer.wte.weight"].float())
    verify("pos_emb.weight", source_state["transformer.wpe.weight"].float())
    verify("final_norm.weight", source_state["transformer.ln_f.weight"].float())
    verify("final_norm.bias", source_state["transformer.ln_f.bias"].float())

    split_size = config.hidden_size
    for layer_idx, block_path in _layer_block_plan(config):
        def src(suffix: str) -> torch.Tensor:
            key = f"transformer.h.{layer_idx}.{suffix}"
            if key not in source_state:
                raise KeyError(f"Missing source weight during integrity check: {key}")
            return source_state[key]

        verify(f"{block_path}.attn_norm.weight", src("ln_1.weight").float())
        verify(f"{block_path}.attn_norm.bias", src("ln_1.bias").float())
        verify(f"{block_path}.moe_norm.weight", src("ln_2.weight").float())
        verify(f"{block_path}.moe_norm.bias", src("ln_2.bias").float())

        c_attn_w = src("attn.c_attn.weight").float().t().contiguous()
        c_attn_b = src("attn.c_attn.bias").float()
        q_w, k_w, v_w = torch.split(c_attn_w, split_size, dim=0)
        q_b, k_b, v_b = torch.split(c_attn_b, split_size, dim=0)
        verify(f"{block_path}.attention.q_proj.weight", q_w)
        verify(f"{block_path}.attention.k_proj.weight", k_w)
        verify(f"{block_path}.attention.v_proj.weight", v_w)
        verify(f"{block_path}.attention.q_proj.bias", q_b)
        verify(f"{block_path}.attention.k_proj.bias", k_b)
        verify(f"{block_path}.attention.v_proj.bias", v_b)
        verify(
            f"{block_path}.attention.o_proj.weight",
            src("attn.c_proj.weight").float().t().contiguous(),
        )
        verify(f"{block_path}.attention.o_proj.bias", src("attn.c_proj.bias").float())

        fc_w = src("mlp.c_fc.weight").float().t().contiguous()
        fc_b = src("mlp.c_fc.bias").float()
        down_w = src("mlp.c_proj.weight").float().t().contiguous() * 0.5
        down_b = src("mlp.c_proj.bias").float() * 0.5
        expert_paths = [
            f"{block_path}.moe.shared_experts.{j}"
            for j in range(config.num_shared_experts)
        ] + [
            f"{block_path}.moe.routed_experts.{j}"
            for j in range(config.num_routed_experts)
        ]
        for expert_path in expert_paths:
            verify(f"{expert_path}.up_proj.weight", fc_w)
            verify(f"{expert_path}.up_proj.bias", fc_b)
            verify(f"{expert_path}.down_proj.weight", down_w)
            verify(f"{expert_path}.down_proj.bias", down_b)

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
    source_state: Dict[str, torch.Tensor],
) -> Dict:
    """Hash the source weights file and every mapped source tensor."""
    weights_path = source_dir / "pytorch_model.bin"
    ignored = sorted(
        key
        for key in source_state
        if key.endswith(".attn.bias") or key.endswith(".attn.masked_bias")
    )
    tensor_hashes: Dict[str, Dict] = {}
    for key in sorted(source_state):
        if key in ignored:
            continue
        tensor = source_state[key]
        tensor_hashes[key] = {
            "sha256": tensor_sha256(tensor),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "numel": int(tensor.numel()),
        }
    return {
        "path": str(weights_path),
        "size_bytes": weights_path.stat().st_size,
        "sha256": compute_file_sha256(weights_path),
        "loaded_with_mmap": True,
        "total_tensors_in_source": len(source_state),
        "ignored_causal_mask_tensors": len(ignored),
        "mapped_source_tensor_hashes": tensor_hashes,
    }


def _tokenizer_files_preserved(source_dir: Path, output_dir: Path) -> bool:
    for name in ("vocab.json", "merges.txt"):
        src = source_dir / name
        dst = output_dir / name
        if not dst.exists() or src.read_bytes() != dst.read_bytes():
            return False
    return True


def validate_tokenizer(source_dir: Path, output_dir: Path, vocab_size: int) -> Dict:
    from tokenizers import Tokenizer as HFTokenizer
    from transformers import AutoTokenizer

    source_tok = AutoTokenizer.from_pretrained(str(source_dir), local_files_only=True)
    saved_path = output_dir / "tokenizer.json"
    if not saved_path.exists():
        raise FileNotFoundError(f"Missing saved tokenizer.json: {saved_path}")
    saved_tok = HFTokenizer.from_file(str(saved_path))

    source_vocab = json.loads((source_dir / "vocab.json").read_text(encoding="utf-8"))
    saved_vocab = saved_tok.get_vocab()
    vocabs_equal = source_vocab == saved_vocab

    test_strings = [
        "def hello_world():",
        "import numpy as np\n",
        "// JavaScript\n",
        "Hello world! 123",
        "<|endoftext|>",
    ]
    ids_match = True
    sample_ids = {}
    for text in test_strings:
        src_ids = source_tok.encode(text)
        saved_ids = saved_tok.encode(text, add_special_tokens=False).ids
        sample_ids[text] = saved_ids
        if src_ids != saved_ids:
            ids_match = False

    eos_id = saved_tok.token_to_id("<|endoftext|>")
    files_equal = _tokenizer_files_preserved(source_dir, output_dir)
    result = {
        "vocab_size": saved_tok.get_vocab_size(),
        "source_vocab_size": source_tok.vocab_size,
        "eos_token_id": eos_id,
        "source_eos_token_id": source_tok.eos_token_id,
        "vocab_json_preserved": files_equal,
        "vocab_dict_equal": vocabs_equal,
        "test_encoding_match": ids_match,
        "sample_token_ids": sample_ids,
    }
    passed = (
        saved_tok.get_vocab_size() == vocab_size
        and source_tok.vocab_size == vocab_size
        and vocabs_equal
        and ids_match
        and files_equal
        and eos_id == source_tok.eos_token_id
    )
    if not passed:
        raise RuntimeError(f"Tokenizer validation failed: {result}")
    result["passed"] = True
    return result


def validate_reference_equivalence(
    model: KSAMCV1Model,
    source_dir: Path,
    tokenizer,
    config: KSAMCV1Config,
    sample_text: str = "def add(a, b):\n    return a + b\n\n# next function\n",
) -> Dict:
    """
    Verify exact end-to-end weight mapping against the original GPT-2 model.

    The target loop setup maps all 12 source layers to 12 unique blocks. Running
    with num_recurrent_iterations=1 executes them once in original order, so
    logits must match the original CodeParrot model on the same token ids.
    """
    from transformers import AutoModelForCausalLM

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
            "Compared with source CodeParrot GPT-2 using num_recurrent_iterations=1 "
            "(all 12 mapped layers in original order)."
        ),
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Reference equivalence validation failed: {result}")
    return result


def validate_model_structure(
    model: KSAMCV1Model,
    config: KSAMCV1Config,
    tokenizer,
    sample_text: str = "def add(a, b):\n    return a + b\n",
) -> Dict:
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
    model_mb = param_count * 4 / (1024 * 1024)  # float32 checkpoint tensors
    breakdown = model.num_parameters_by_type()
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if peak_rss_mb > 12 * 1024:
        raise RuntimeError(
            f"RAM usage {peak_rss_mb:.1f} MB exceeds 12 GB requirement"
        )

    result = {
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
    return result


def save_tokenizer_and_configs(
    source_dir: Path,
    output_dir: Path,
    config: KSAMCV1Config,
    config_out: Optional[Path] = None,
) -> None:
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(source_dir), local_files_only=True)
    tokenizer.save_pretrained(str(output_dir))
    # Preserve original tokenizer vocabulary/merges files byte-for-byte.
    for name in ("vocab.json", "merges.txt"):
        shutil.copy2(source_dir / name, output_dir / name)

    config_dict = config.to_dict()
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, sort_keys=True)
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False)
    if config_out is not None:
        config_out.parent.mkdir(parents=True, exist_ok=True)
        with open(config_out, "w", encoding="utf-8") as f:
            f.write("# Converted CodeParrot-small-multi -> KS AMC V1 Looping Flash config\n")
            f.write("# Vocab and tokenizer match codeparrot/codeparrot-small-multi (32768)\n")
            yaml.safe_dump(config_dict, f, sort_keys=False)


def save_checkpoint(
    model: KSAMCV1Model,
    config: KSAMCV1Config,
    output_dir: Path,
    mapping_report: Dict,
    *,
    step: int = 0,
    metrics: Optional[Dict] = None,
    conversion_extra: Optional[Dict] = None,
) -> Path:
    """Atomically save converted weights in safetensors format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / SAFETENSORS_NAME
    conversion = {
        "source_repo": SOURCE_REPO,
        "target_unique_blocks": config.num_unique_blocks,
        "target_effective_depth": config.effective_depth,
        "mapped_source_tensors": mapping_report.get("mapped_source_tensors"),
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
    max_new_tokens: int = 48,
    seed: int = 42,
    load_info: Optional[Dict] = None,
) -> List[Dict]:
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
        # Greedy deterministic continuation for reproducible validation.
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

    # One sampled generation to exercise sampling/filtering path.
    sampled = generate_text(
        model,
        tokenizer,
        prompts[0],
        max_new_tokens=min(24, max_new_tokens),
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


def convert_codeparrot(
    source: str = SOURCE_REPO,
    output_dir: str = "checkpoints/ks_amc_flash_codeparrot",
    config_out: Optional[str] = "configs/codeparrot_small_multi_loopmoe.yaml",
    download_dir: Optional[str] = None,
    *,
    num_prefix_blocks: int = 5,
    num_recurrent_blocks: int = 2,
    num_suffix_blocks: int = 5,
    num_recurrent_iterations: int = 2,
    num_routed_experts: int = 4,
    num_shared_experts: int = 1,
    top_k: int = 2,
    seed: int = 42,
    max_new_tokens: int = 48,
    prompts: Optional[List[str]] = None,
    validate_reference: bool = True,
    threads: int = 4,
) -> Dict:
    """Download (if needed), convert, validate, save, and inference-test a checkpoint."""
    cpu_thread_info = configure_cpu_threads(threads if threads > 0 else 4)
    torch.manual_seed(seed)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    start_time = time.time()

    memory_stages: List[Dict] = []

    def record_stage(label: str) -> Dict:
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
    source_config, source_state = load_source_checkpoint(source_dir)
    print(
        f"Memory-mapped source weights: {len(source_state)} tensors "
        f"({record_stage('source_mmap_loaded')['current_rss_mb']:.1f} MB RSS)",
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
    )
    print(
        f"Target KS AMC V1 config: hidden={config.hidden_size}, blocks="
        f"{config.num_prefix_blocks}/{config.num_recurrent_blocks}/"
        f"{config.num_suffix_blocks}, iterations={config.num_recurrent_iterations}, "
        f"experts={config.num_routed_experts} routed + {config.num_shared_experts} shared, "
        f"vocab={config.vocab_size}, effective_depth={config.effective_depth}",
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

    mapping_report = convert_weights(model, source_state, config)
    snap = record_stage("weights_mapped_layer_by_layer")
    print(
        f"Mapped {mapping_report['mapped_source_tensors']} source tensors into "
        f"{model.num_parameters() / 1e6:.2f}M parameters "
        f"({snap['current_rss_mb']:.1f} MB RSS)",
        flush=True,
    )

    weight_integrity = validate_weight_mapping_integrity(model, source_state, config)
    print(
        f"Weight mapping integrity: {weight_integrity['checked_target_tensors']} target "
        f"tensors exact match (max_abs_diff={weight_integrity['max_abs_diff']:.1e})",
        flush=True,
    )
    source_integrity_info = build_source_integrity_info(source_dir, source_state)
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
        "ignored_causal_mask_tensors": source_integrity_info["ignored_causal_mask_tensors"],
        "mapped_source_tensors": mapping_report["mapped_source_tensors"],
    }
    del source_state
    gc.collect()
    record_stage("source_mmap_released")

    # Save tokenizer/config files first so tokenizer validation can run.
    save_tokenizer_and_configs(source_dir, output_path, config, config_out_path)
    tokenizer, eos_id = load_tokenizer(str(output_path))

    structure_checks = validate_model_structure(model, config, tokenizer)
    tokenizer_checks = validate_tokenizer(source_dir, output_path, config.vocab_size)

    reference_checks = None
    if validate_reference:
        print("Validating end-to-end weight mapping against source GPT-2...", flush=True)
        reference_checks = validate_reference_equivalence(
            model, source_dir, tokenizer, config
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

    # Free the in-memory model before fresh load/inference tests.
    del model
    gc.collect()
    record_stage("model_freed_before_reload")

    print("Reloading saved checkpoint (memory-mapped) for inference tests...", flush=True)
    inference_load_info: Dict = {}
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
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(output_path / "identity.json", "w", encoding="utf-8") as f:
        json.dump(report["identity"], f, indent=2)

    lines = [
        f"{FULL_MODEL_NAME} ({AI_NAME})",
        f"Converted from: {SOURCE_REPO}",
        f"Checkpoint: {checkpoint_path} ({report['checkpoint']['format']})",
        "",
    ]
    for r in inference_results:
        lines.append(f"=== {r['decoding']} | {r['tokens_generated']} tokens | "
                     f"{r['time_seconds']}s ({r['tokens_per_second']} tok/s) ===")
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
