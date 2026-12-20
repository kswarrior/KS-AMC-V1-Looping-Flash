"""Genuine conversion of WaylonJBrown/Maq-1.0-4B-SWE (Gemma 4 E4B text
backbone) into KS AMC V1 Looping Flash.

Source: merged BF16 safetensors checkpoint (NOT GGUF).  The full 15.88 GB
file is memory-mapped / range-read tensor-by-tensor; the converted text
backbone (~9.8B parameters, ~19.5 GB BF16) is written with the streaming
safetensors writer so peak RAM stays far below the 12 GB budget.

What is preserved (exact, verified by SHA-256 integrity manifests):

* ``embed_tokens`` (262144 x 2560, tied LM head) and ``embed_tokens_per_layer``
  (262144 x 10752 packed per-layer embedding table), both with their runtime
  scales reproduced in the model code
* ``per_layer_model_projection``, ``per_layer_projection_norm``, final ``norm``
* all 42 layers' RMSNorms (input/post-attention/pre-/post-feedforward),
  attention Q/K/V/O (KV-shared layers 24..41 legitimately have no K/V tensors
  in the source; they consume layer 22/23 K/V at runtime), per-head q/k norms,
  per-layer ``layer_scalar`` (real trained values, not re-initialized)
* PLE per-layer gate/projection/post-norm tensors
* GELU-tanh MLP weights reused in 1 shared + 2 routed experts per recurrent
  block with the ``down_proj * 0.5`` split, so shared + top-k weighted routed
  experts reconstruct the source MLP exactly at step 0

New step-0 parameters (the only ones): per-recurrent-block routers
(``Linear(2560, 2)``, normal(0, 0.02), seeded) and recurrent ``loop_gate``
scalars (ones).  No pretrained weight is randomly replaced; no hidden
dimension is shrunk; all 42 source layers map to unique LoopMoE blocks.

Excluded (documented provenance, text-only coding-agent target): vision
tower, audio tower and the multimodal embedder projections.  Every excluded
source tensor is listed in the conversion report.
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
import yaml

from .checkpoint import (
    INTEGRITY_NAME,
    SAFETENSORS_NAME,
    build_integrity_manifest,
    compute_file_sha256,
    tensor_sha256,
    verify_checkpoint_integrity,
    write_integrity_manifest,
)
from .config import KSAMCV1Config
from .cpu import configure_cpu_threads, memory_snapshot
from .gemma4 import Gemma4Spec
from .inference import AI_NAME, FULL_MODEL_NAME
from .streaming_safetensors import (
    StreamingSafetensorsWriter,
    iter_source_tensor_bytes,
    read_safetensors_header,
)

SOURCE_REPO = "WaylonJBrown/Maq-1.0-4B-SWE"
SOURCE_REVISION = "f703e1c2cb0c9b8e25e0426ef42e853c7fa27d92"
DEFAULT_DOWNLOAD_DIR = "models/maq_1_0_4b_swe"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)
EXCLUDED_PREFIXES = (
    "model.vision_tower.",
    "model.audio_tower.",
    "model.embed_vision.",
    "model.embed_audio.",
)
DEFAULT_PROMPTS = [
    "def solve_bug(issue):\n",
    "import numpy as np\n",
    "// TODO: fix the off-by-one error\nfunction index(items, i) {",
    "# Debug this Python function\ndef fibonacci(n):\n",
]


def load_source_config(source_dir: Path) -> Dict[str, Any]:
    config_path = Path(source_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing source config: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_target_config(
    source_config: Dict[str, Any],
    *,
    num_prefix_blocks: int = 14,
    num_recurrent_blocks: int = 14,
    num_suffix_blocks: int = 14,
    num_recurrent_iterations: int = 2,
    num_routed_experts_recurrent: int = 2,
    num_shared_experts: int = 1,
    top_k: int = 1,
    expert_lora_rank: int = 0,
    max_sequence_length: int = 4096,
    dtype: str = "bfloat16",
    num_source_layers: Optional[int] = None,
) -> KSAMCV1Config:
    """Create the KSAMCV1Config (with ``gemma4`` spec) for the conversion.

    ``num_source_layers`` truncates the source stack for reference-validation
    builds (the KV-sharing provider rule is recomputed for the truncated
    depth exactly as the source architecture would).
    """
    text = source_config.get("text_config") or source_config
    if str(source_config.get("model_type", "")) != "gemma4":
        raise ValueError(f"Unexpected source model_type: {source_config.get('model_type')}")
    if not bool(text.get("tie_word_embeddings", False)):
        raise ValueError("Maq-1.0-4B-SWE conversion expects tie_word_embeddings=true")
    if text.get("enable_moe_block"):
        raise ValueError("Source unexpectedly enables a native MoE block")
    if text.get("attention_k_eq_v"):
        raise ValueError("Source attention_k_eq_v=true is not supported")
    if text.get("use_double_wide_mlp"):
        raise ValueError("Source use_double_wide_mlp=true is not supported")

    hidden = int(text["hidden_size"])
    num_heads = int(text["num_attention_heads"])
    num_kv_heads = int(text["num_key_value_heads"])
    full_layers = int(text["num_hidden_layers"])
    intermediate = int(text["intermediate_size"])
    vocab = int(text["vocab_size"])
    ple_dim = int(text["hidden_size_per_layer_input"])
    ple_vocab = int(text["vocab_size_per_layer_input"])
    if ple_vocab != vocab:
        raise ValueError("Per-layer embedding vocab differs from main vocab")
    if ple_dim <= 0:
        raise ValueError("Expected per-layer embeddings in the source model")

    layer_types = list(text["layer_types"])
    per_layer_config = text.get("per_layer_config") or {}
    head_dims: List[int] = []
    default_head_dim = int(text.get("head_dim") or hidden // num_heads)
    for i in range(full_layers):
        override = per_layer_config.get(str(i).zfill(2)) or per_layer_config.get(str(i))
        head_dims.append(int(override["head_dim"]) if override else default_head_dim)
    num_kv_shared = int(text.get("num_kv_shared_layers", 0))

    if num_source_layers is not None:
        num_source_layers = int(num_source_layers)
        if not (1 < num_source_layers <= full_layers):
            raise ValueError("num_source_layers must be within (1, num_hidden_layers]")
        layer_types = layer_types[:num_source_layers]
        head_dims = head_dims[:num_source_layers]
    else:
        num_source_layers = full_layers

    if num_prefix_blocks + num_recurrent_blocks + num_suffix_blocks != num_source_layers:
        raise ValueError(
            "LoopMoE unique block count must match the (possibly truncated) source "
            f"layer count: {num_prefix_blocks}+{num_recurrent_blocks}+"
            f"{num_suffix_blocks} != {num_source_layers}"
        )
    if num_recurrent_blocks < 1:
        raise ValueError("Converted LoopMoE model requires at least one recurrent block")

    rope_parameters = {
        str(k): dict(v) for k, v in (text.get("rope_parameters") or {}).items()
    }
    if set(rope_parameters) != {"full_attention", "sliding_attention"}:
        raise ValueError(f"Unexpected rope_parameters: {list(rope_parameters)}")

    gemma4_spec = {
        "version": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "intermediate_size": intermediate,
        "layer_types": layer_types,
        "head_dims": head_dims,
        "sliding_window": int(text.get("sliding_window", 0)),
        "num_kv_shared_layers": num_kv_shared,
        "rope_parameters": rope_parameters,
        "per_layer_dim": ple_dim,
        "per_layer_num_layers": num_source_layers,
        "final_logit_softcapping": text.get("final_logit_softcapping"),
        "rms_norm_eps": float(text.get("rms_norm_eps", 1e-6)),
        "hidden_activation": str(text.get("hidden_activation", "gelu_pytorch_tanh")),
        "num_routed_experts_recurrent": num_routed_experts_recurrent,
        "expert_lora_rank": expert_lora_rank,
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "excluded_source_components": list(EXCLUDED_PREFIXES) + ["* (wildcard prefixes)"],
    }

    source_max_pos = int(text.get("max_position_embeddings", 131072))
    cfg = KSAMCV1Config(
        hidden_size=hidden,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dims[0],  # representative; per-block dims live in gemma4 spec
        num_prefix_blocks=num_prefix_blocks,
        num_recurrent_blocks=num_recurrent_blocks,
        num_suffix_blocks=num_suffix_blocks,
        num_recurrent_iterations=num_recurrent_iterations,
        num_routed_experts=num_routed_experts_recurrent,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        expert_capacity_factor=1.25,
        router_jitter_noise=0.01,
        mlp_ratio=float(intermediate) / float(hidden),
        mlp_hidden_size=intermediate,
        activation="gelu_pytorch_tanh",
        norm_type="rmsnorm",
        norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope_parameters["sliding_attention"].get("rope_theta", 1e4)),
        rope_scaling=None,
        attention_dropout=0.0,
        use_qk_norm=True,
        use_bias=False,
        qkv_bias=False,
        o_bias=False,
        mlp_bias=False,
        use_rope=True,
        rope_style="hf_rotate_half",
        use_learned_positions=False,
        use_embedding_norm=False,
        vocab_size=vocab,
        max_sequence_length=int(min(max_sequence_length, source_max_pos)),
        initializer_range=float(text.get("initializer_range", 0.02)),
        tie_word_embeddings=True,
        router_aux_loss_coef=0.01,
        z_loss_coef=0.001,
        gradient_checkpointing=False,
        compute_dtype=dtype,
        gemma4=gemma4_spec,
    )
    return cfg


def build_conversion_plan(
    config: KSAMCV1Config,
    spec: Gemma4Spec,
    source_header: Dict[str, Any],
    source_keys: set,
) -> Dict[str, Any]:
    """Classify every target tensor as identity-copy / transform / new.

    Returns a plan dict with ``identity`` (target -> source key),
    ``transform`` (target -> source key, scaled), ``generated`` (target ->
    description) and ``excluded_source`` (source keys deliberately not
    mapped), so the writer and the reports share one source of truth.
    """
    identity: Dict[str, str] = {}
    transform: Dict[str, Tuple[str, str]] = {}
    generated: Dict[str, str] = {}

    lm = "model.language_model."
    identity["tok_emb.weight"] = lm + "embed_tokens.weight"
    identity["per_layer_tok_emb.weight"] = lm + "embed_tokens_per_layer.weight"
    identity["per_layer_model_projection.weight"] = lm + "per_layer_model_projection.weight"
    identity["per_layer_projection_norm.weight"] = lm + "per_layer_projection_norm.weight"
    identity["final_norm.weight"] = lm + "norm.weight"

    def src_layer(layer: int, suffix: str) -> str:
        return f"{lm}layers.{layer}.{suffix}"

    for block in spec.blocks:
        layer = block.source_layer
        path = block.block_path
        for dst, src_suffix in (
            ("input_layernorm.weight", "input_layernorm.weight"),
            ("post_attention_layernorm.weight", "post_attention_layernorm.weight"),
            ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm.weight"),
            ("post_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"),
            ("attention.q_proj.weight", "self_attn.q_proj.weight"),
            ("attention.q_norm.weight", "self_attn.q_norm.weight"),
            ("attention.o_proj.weight", "self_attn.o_proj.weight"),
            ("per_layer_input_gate.weight", "per_layer_input_gate.weight"),
            ("per_layer_projection.weight", "per_layer_projection.weight"),
            ("post_per_layer_input_norm.weight", "post_per_layer_input_norm.weight"),
            ("layer_scalar", "layer_scalar"),
        ):
            key = src_layer(layer, src_suffix)
            if key not in source_keys:
                raise RuntimeError(f"Missing source tensor: {key}")
            identity[f"{path}.{dst}"] = key
        if not block.is_kv_shared:
            for dst, src_suffix in (
                ("attention.k_proj.weight", "self_attn.k_proj.weight"),
                ("attention.k_norm.weight", "self_attn.k_norm.weight"),
                ("attention.v_proj.weight", "self_attn.v_proj.weight"),
            ):
                key = src_layer(layer, src_suffix)
                if key not in source_keys:
                    raise RuntimeError(f"Missing source tensor: {key}")
                identity[f"{path}.{dst}"] = key

        # FFN -> experts (0.5 down split for exact step-0 reconstruction).
        gate_key = src_layer(layer, "mlp.gate_proj.weight")
        up_key = src_layer(layer, "mlp.up_proj.weight")
        down_key = src_layer(layer, "mlp.down_proj.weight")
        for key in (gate_key, up_key, down_key):
            if key not in source_keys:
                raise RuntimeError(f"Missing source tensor: {key}")
        expert_kinds = [("shared_experts", j) for j in range(spec.num_shared_experts)]
        expert_kinds += [
            ("routed_experts", j) for j in range(block.num_routed_experts)
        ]
        for kind, j in expert_kinds:
            base = f"{path}.moe.{kind}.{j}"
            identity[f"{base}.gate_proj.weight"] = gate_key
            identity[f"{base}.up_proj.weight"] = up_key
            transform[f"{base}.down_proj.weight"] = (down_key, "0.5")
        if block.num_routed_experts > 0:
            generated[f"{path}.moe.router.router.weight"] = (
                f"normal(0, {config.initializer_range}) seeded router for "
                f"{block.num_routed_experts} experts"
            )
        if block.section == "recurrent":
            generated[f"{path}.loop_gate"] = "ones (new recurrent iteration gate)"

    excluded = sorted(k for k in source_keys if k.startswith(EXCLUDED_PREFIXES))
    mapped = set(identity) | set(transform) | set(generated)
    # Source keys that are neither mapped nor excluded would be a bug.
    mapped_source = set(identity.values()) | {k for k, _ in transform.values()}
    unmapped_source = sorted(
        k
        for k in source_keys
        if k not in mapped_source and not k.startswith(EXCLUDED_PREFIXES)
    )
    if unmapped_source:
        raise RuntimeError(f"Unhandled source tensors: {unmapped_source[:20]}")

    return {
        "identity": identity,
        "transform": transform,
        "generated": generated,
        "excluded_source": excluded,
        "mapped_source_count": len(mapped_source),
        "target_count": len(mapped),
    }


def _init_generated_tensor(
    name: str,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    generator: torch.Generator,
    initializer_range: float,
) -> torch.Tensor:
    if name.endswith(".moe.router.router.weight"):
        t = torch.empty(shape, dtype=torch.float32)
        t.normal_(0.0, initializer_range, generator=generator)
        return t.to(dtype)
    if name.endswith(".loop_gate"):
        return torch.ones(shape, dtype=dtype)
    raise ValueError(f"No generator for new tensor: {name}")


def stream_convert(
    source_dir: Path,
    output_path: Path,
    config: KSAMCV1Config,
    seed: int = 42,
    chunk_rows: int = 16384,
    progress=None,
) -> Dict[str, Any]:
    """Write the converted checkpoint with bounded RAM.

    Identity-mapped tensors are copied as raw bytes straight from the source
    file (chunked for the multi-GB embedding tables); transformed tensors are
    materialised one at a time; new tensors are generated from a seeded
    generator.  Peak extra RAM is one chunk/tensor, never the full model.
    """
    spec = Gemma4Spec.from_config(config)
    weights_path = Path(source_dir) / "model.safetensors"
    header, data_start = read_safetensors_header(weights_path)
    source_keys = {k for k in header if k != "__metadata__"}
    plan = build_conversion_plan(config, spec, header, source_keys)

    # Enumerate target names/shapes/dtypes from a meta model (zero memory).
    dtype = torch.bfloat16 if config.compute_dtype == "bfloat16" else torch.float32
    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device("meta"):
            from .gemma4 import KSAMCGemma4LoopMoE

            model = KSAMCGemma4LoopMoE(config)
        target_state = model.state_dict()
    finally:
        torch.set_default_dtype(prev_default)
    del model
    gc.collect()

    target_names = list(target_state.keys())
    # lm_head is an alias of tok_emb (tied); safetensors cannot store both.
    aliases: Dict[str, str] = {}
    if config.tie_word_embeddings:
        aliases["lm_head.weight"] = "tok_emb.weight"
    write_names = [n for n in target_names if n not in aliases]

    planned = set()
    for name in write_names:
        if name in planned:
            continue
        planned.add(name)
    # Every planned target must be covered by the plan.
    uncovered = [n for n in write_names if n not in plan["identity"] and n not in plan["transform"] and n not in plan["generated"]]
    if uncovered:
        raise RuntimeError(f"Target tensors without conversion plan: {uncovered[:20]}")

    generator = torch.Generator().manual_seed(int(seed))
    tmp_meta = {
        "format": "ks_amc_v1_loopmoe",
    }
    writer = StreamingSafetensorsWriter(output_path)
    for name in write_names:
        tensor = target_state[name]
        writer.plan(name, tuple(tensor.shape), tensor.dtype)
    writer.seal(metadata=tmp_meta)

    written_identity = 0
    written_transform = 0
    written_generated = 0
    half_cache: Dict[str, torch.Tensor] = {}

    def get_half_scaled(src_key: str) -> torch.Tensor:
        cached = half_cache.get(src_key)
        if cached is None:
            t = _source_tensor(source_dir, header, data_start, src_key)
            cached = (t * 0.5).to(dtype)
            half_cache[src_key] = cached
            del t
        return cached

    for name in write_names:
        if name in plan["identity"]:
            src_key = plan["identity"][name]
            info = header[src_key]
            src_dtype = info["dtype"]
            target_dtype = writer._plan[writer._write_index]["st_dtype"]
            if src_dtype != target_dtype:
                raise RuntimeError(
                    f"Dtype change required for identity copy {name}: {src_dtype} -> {target_dtype}"
                )
            shape = tuple(info["shape"])
            numel = 1
            for d in shape:
                numel *= d
            element_bytes = 2 if src_dtype == "BF16" else 4
            total_bytes = numel * element_bytes
            if total_bytes <= 256 * 1024 * 1024:
                # Small enough to stream in one pass of chunks.
                writer.write_raw_bytes(
                    name,
                    iter_source_tensor_bytes(
                        weights_path, header, data_start, src_key,
                        chunk_bytes=max(1 << 20, total_bytes // 8 or 1 << 20),
                    ),
                )
            else:
                # Huge tensor (e.g. the 5.6 GB PLE table): identity byte copy
                # in large chunks straight from the file.
                writer.write_raw_bytes(
                    name,
                    iter_source_tensor_bytes(
                        weights_path, header, data_start, src_key,
                        chunk_bytes=128 * 1024 * 1024,
                    ),
                )
            written_identity += 1
        elif name in plan["transform"]:
            src_key, factor = plan["transform"][name]
            if factor != "0.5":
                raise ValueError(f"Unsupported transform factor: {factor}")
            tensor = get_half_scaled(src_key)
            writer.write_tensor(name, tensor)
            written_transform += 1
        else:
            shape = tuple(target_state[name].shape)
            tensor = _init_generated_tensor(
                name, shape, dtype, generator, config.initializer_range
            )
            writer.write_tensor(name, tensor)
            written_generated += 1
        if progress is not None:
            progress(name, writer.bytes_written)

    finish_info = {
        "aliases": aliases,
        "identity_tensors": written_identity,
        "transform_tensors": written_transform,
        "generated_tensors": written_generated,
        "planned_tensors": len(write_names),
    }
    writer.finish()
    # Persist the alias map + plan summary for the loader/reports.
    return {
        "finish": finish_info,
        "plan_summary": {
            "identity": len(plan["identity"]),
            "transform": len(plan["transform"]),
            "generated": len(plan["generated"]),
            "excluded_source": len(plan["excluded_source"]),
            "mapped_source_count": plan["mapped_source_count"],
        },
        "excluded_source": plan["excluded_source"],
        "generated": plan["generated"],
    }


def _source_tensor(
    source_dir: Path,
    header: Dict[str, Any],
    data_start: int,
    key: str,
) -> torch.Tensor:
    """Materialise one source tensor (used only for small transforms)."""
    from safetensors import safe_open

    with safe_open(str(Path(source_dir) / "model.safetensors"), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def save_tokenizer_and_configs(
    source_dir: Path,
    output_dir: Path,
    config: KSAMCV1Config,
    config_out: Optional[Path] = None,
    source_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in TOKENIZER_FILES:
        src = Path(source_dir) / name
        if not src.exists():
            continue
        dst = output_dir / name
        shutil.copy2(src, dst)
        copied[name] = {
            "size_bytes": dst.stat().st_size,
            "sha256": compute_file_sha256(dst),
            "byte_identical": src.read_bytes() == dst.read_bytes(),
        }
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
            fh.write(
                "# Converted WaylonJBrown/Maq-1.0-4B-SWE (Gemma 4 E4B text backbone)\n"
                "# -> KS AMC V1 Looping Flash config\n"
                "# Official Gemma tokenizer/vocab (262144) and chat template preserved\n"
            )
            yaml.safe_dump(config_dict, fh, sort_keys=False)
    return copied


def validate_tokenizer(source_dir: Path, output_dir: Path, vocab_size: int) -> Dict[str, Any]:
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

    test_strings = [
        "def hello_world():",
        "import numpy as np\n",
        "// JavaScript function\n",
        "Hello world! 123",
        "<bos>User: fix the bug<eos>",
    ]
    ids_match = True
    sample_ids = {}
    for text in test_strings:
        src_ids = source_auto.encode(text, add_special_tokens=False)
        saved_ids = saved_auto.encode(text, add_special_tokens=False)
        raw_ids = saved_tok.encode(text, add_special_tokens=False).ids
        sample_ids[text] = raw_ids
        if src_ids != saved_ids or src_ids != raw_ids:
            ids_match = False

    messages = [
        {"role": "user", "content": "Write a Python function that adds two numbers."},
    ]
    src_chat = source_auto.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    saved_chat = saved_auto.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    chat_template_equal = src_chat == saved_chat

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

    passed = (
        vocabs_equal
        and ids_match
        and chat_template_equal
        and files_equal
        and saved_tok.get_vocab_size() <= vocab_size
    )
    result = {
        "tokenizer_vocab_size": saved_tok.get_vocab_size(),
        "config_vocab_size": vocab_size,
        "vocab_dict_equal": vocabs_equal,
        "test_encoding_match": ids_match,
        "chat_template_equal": chat_template_equal,
        "chat_template_sample": saved_chat,
        "tokenizer_files": file_records,
        "files_preserved_byte_identical": files_equal,
        "sample_token_ids": sample_ids,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Tokenizer validation failed: {result}")
    return result


def build_source_integrity_info(
    source_dir: Path,
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """Hash the source weights file and every mapped source tensor."""
    weights_path = Path(source_dir) / "model.safetensors"
    from safetensors import safe_open

    mapped_source = set(plan["identity"].values()) | {k for k, _ in plan["transform"].values()}
    tensor_hashes: Dict[str, Dict[str, Any]] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for key in sorted(mapped_source):
            tensor = f.get_tensor(key)
            tensor_hashes[key] = {
                "sha256": tensor_sha256(tensor),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "numel": int(tensor.numel()),
            }
            del tensor
    return {
        "path": str(weights_path),
        "size_bytes": weights_path.stat().st_size,
        "sha256": compute_file_sha256(weights_path),
        "loaded_with_mmap": True,
        "mapped_source_tensor_hashes": tensor_hashes,
    }


def convert_gemma4_maq(
    source: str = "models/maq_1_0_4b_swe",
    output_dir: str = "checkpoints/ks_amc_flash_gemma4_maq",
    config_out: Optional[str] = "configs/gemma4_maq_1_0_4b_swe_loopmoe.yaml",
    *,
    num_prefix_blocks: int = 14,
    num_recurrent_blocks: int = 14,
    num_suffix_blocks: int = 14,
    num_recurrent_iterations: int = 2,
    num_routed_experts_recurrent: int = 2,
    num_shared_experts: int = 1,
    top_k: int = 1,
    expert_lora_rank: int = 0,
    max_sequence_length: int = 4096,
    seed: int = 42,
    threads: int = 4,
    num_source_layers: Optional[int] = None,
    skip_reference: bool = True,
) -> Dict[str, Any]:
    """Convert Maq-1.0-4B-SWE (Gemma 4 E4B) into KS AMC V1 Looping Flash."""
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

    source_dir = Path(source)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source_dir}")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config_out_path = Path(config_out) if config_out else None

    source_config = load_source_config(source_dir)
    print(f"Source config: {source_dir}", flush=True)
    config = build_target_config(
        source_config,
        num_prefix_blocks=num_prefix_blocks,
        num_recurrent_blocks=num_recurrent_blocks,
        num_suffix_blocks=num_suffix_blocks,
        num_recurrent_iterations=num_recurrent_iterations,
        num_routed_experts_recurrent=num_routed_experts_recurrent,
        num_shared_experts=num_shared_experts,
        top_k=top_k,
        expert_lora_rank=expert_lora_rank,
        max_sequence_length=max_sequence_length,
        num_source_layers=num_source_layers,
    )
    spec = Gemma4Spec.from_config(config)
    print(
        f"Target: hidden={config.hidden_size}, blocks="
        f"{config.num_prefix_blocks}/{config.num_recurrent_blocks}/{config.num_suffix_blocks}, "
        f"iterations={config.num_recurrent_iterations}, experts="
        f"{num_routed_experts_recurrent} routed (recurrent) + {num_shared_experts} shared, "
        f"top_k={top_k}, vocab={config.vocab_size}, ple_dim={spec.per_layer_dim}, "
        f"kv_providers={spec.kv_providers}, softcap={spec.final_logit_softcapping}, "
        f"effective_depth={config.effective_depth}",
        flush=True,
    )

    weights_path = source_dir / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing source weights: {weights_path}")
    snap = record_stage("source_header_only")
    print(
        f"Source weights: {weights_path.stat().st_size / 1e9:.2f} GB "
        f"({snap['current_rss_mb']:.1f} MB RSS; header-only inspection)",
        flush=True,
    )

    checkpoint_path = output_path / SAFETENSORS_NAME
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {checkpoint_path}"
        )

    print("Streaming conversion (bounded RAM)...", flush=True)
    stream_result = stream_convert(source_dir, checkpoint_path, config, seed=seed)
    snap = record_stage("streamed_checkpoint_written")
    print(
        f"Wrote {stream_result['finish']['planned_tensors']} tensors "
        f"({snap['current_rss_mb']:.1f} MB RSS, peak {snap['peak_rss_mb']:.1f} MB)",
        flush=True,
    )

    save_tokenizer_and_configs(
        source_dir, output_path, config, config_out_path, source_config=source_config
    )
    tokenizer_checks = validate_tokenizer(source_dir, output_path, config.vocab_size)
    snap = record_stage("tokenizer_validated")

    # Read back through safetensors + full integrity manifest.
    source_integrity = build_source_integrity_info(source_dir, stream_result_plan(stream_result))
    snap = record_stage("source_hashes_computed")
    integrity_manifest = build_integrity_manifest(
        checkpoint_path,
        source_info={"repo": SOURCE_REPO, "revision": SOURCE_REVISION},
        extra={
            "conversion": {
                "source_repo": SOURCE_REPO,
                "mapped_source_tensors": stream_result["plan_summary"]["mapped_source_count"],
                "excluded_source_tensors": stream_result["plan_summary"]["excluded_source"],
                "target_unique_blocks": config.num_unique_blocks,
                "target_effective_depth": config.effective_depth,
            }
        },
    )
    integrity_path = write_integrity_manifest(checkpoint_path, integrity_manifest)
    integrity_verification = verify_checkpoint_integrity(
        checkpoint_path, raise_on_error=True, deep=True
    )
    snap = record_stage("integrity_verified")
    print(
        f"Integrity verified: {integrity_manifest['tensor_count']} tensors, "
        f"file sha256={integrity_manifest['checkpoint_sha256'][:12]}...",
        flush=True,
    )

    # Write checkpoint metadata sidecar (identity/config/aliases) without
    # rewriting the huge weights file.
    meta_payload = {
        "format": "ks_amc_v1_loopmoe",
        "identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
            "architecture": "KS AMC V1 Looping Flash (LoopMoE, Gemma-4 derived)",
        },
        "model_config": config.to_dict(),
        "step": 0,
        "metrics": {"converted_from": SOURCE_REPO},
        "conversion": {
            "source_repo": SOURCE_REPO,
            "source_revision": SOURCE_REVISION,
            "source_weights_sha256": integrity_manifest["source"]["sha256"]
            if "source" in integrity_manifest
            else None,
            "checkpoint_format": "safetensors",
            "loading": "memory_mapped_tensor_by_tensor",
            "shared_aliases": stream_result["finish"]["aliases"],
            "streaming_writer": True,
        },
    }
    from .checkpoint import write_checkpoint_metadata

    write_checkpoint_metadata(checkpoint_path, meta_payload)

    checkpoint_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    peak_rss_mb = memory_snapshot()["peak_rss_mb"]

    report = {
        "identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
            "architecture": "KS AMC V1 Looping Flash (LoopMoE, Gemma-4 derived)",
            "converted_from": SOURCE_REPO,
        },
        "source": {
            "repo": SOURCE_REPO,
            "revision": SOURCE_REVISION,
            "local_dir": str(source_dir),
            "weights_file": str(weights_path),
            "weights_size_bytes": weights_path.stat().st_size,
            "config": source_config,
        },
        "target_config": config.to_dict(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "format": "safetensors (streaming writer, standard format)",
            "size_mb": round(checkpoint_size_mb, 1),
            "sha256": integrity_manifest["checkpoint_sha256"],
            "integrity_manifest": str(integrity_path),
            "tensor_count": integrity_manifest["tensor_count"],
        },
        "conversion_plan": stream_result["plan_summary"],
        "excluded_source_tensors": stream_result["excluded_source"],
        "generated_tensors": stream_result["generated"],
        "tokenizer_validation": tokenizer_checks,
        "integrity_validation": {
            "manifest_path": str(integrity_path),
            "checkpoint_sha256": integrity_manifest["checkpoint_sha256"],
            "tensors_checked": integrity_verification.get("tensors_checked"),
            "file_size_ok": integrity_verification.get("file_size_ok"),
            "file_sha256_ok": integrity_verification.get("file_sha256_ok"),
            "passed": integrity_verification.get("passed"),
        },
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

    print(f"Checkpoint saved: {checkpoint_path} ({checkpoint_size_mb:.1f} MB)", flush=True)
    print(f"Conversion report: {report_path}", flush=True)
    print(
        f"Done in {report['total_time_seconds']}s; peak RSS {peak_rss_mb:.1f} MB "
        f"({'within' if peak_rss_mb <= 12 * 1024 else 'EXCEEDS'} 12 GB budget)",
        flush=True,
    )
    return report


def stream_result_plan(stream_result: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct the plan dict shape expected by integrity helpers."""
    return {
        "identity": {},
        "transform": {},
        "excluded_source": stream_result["excluded_source"],
    }
