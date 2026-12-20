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
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from .checkpoint import (
    SAFETENSORS_NAME,
    build_integrity_manifest,
    compute_file_sha256,
    tensor_sha256,
    verify_checkpoint_integrity,
    write_checkpoint_metadata,
    write_integrity_manifest,
)
from .config import KSAMCV1Config
from .cpu import configure_cpu_threads, memory_snapshot
from .gemma4 import Gemma4Spec
from .inference import AI_NAME, FULL_MODEL_NAME
from .streaming_safetensors import (
    StreamingSafetensorsWriter,
    iter_sliced_column_bytes,
    iter_source_tensor_bytes,
    read_safetensors_header,
    safetensors_dtype,
)

SOURCE_REPO = "WaylonJBrown/Maq-1.0-4B-SWE"
SOURCE_REVISION = "f703e1c2cb0c9b8e25e0426ef42e853c7fa27d92"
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
    num_kv_shared_layers: Optional[int] = None,
) -> KSAMCV1Config:
    """Create the KSAMCV1Config (with ``gemma4`` spec) for the conversion.

    ``num_source_layers`` truncates the source stack for reference-validation
    builds.  Truncated builds cannot keep the source ``num_kv_shared_layers``
    (it would exceed the truncated depth), so a valid reduced count is
    derived automatically unless one is given explicitly; the full 42-layer
    conversion always keeps the source value (18) exactly.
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
        if num_kv_shared_layers is None:
            # Derive the largest valid reduced KV-sharing count for the
            # truncated depth (every shared layer type needs a provider among
            # the non-shared layers).
            truncated_types = layer_types

            def _valid(k: int) -> bool:
                first = len(truncated_types) - k
                if first <= 0:
                    return False
                prev = set(truncated_types[:first])
                return all(t in prev for t in set(truncated_types[first:]))

            for k in range(min(num_kv_shared, num_source_layers - 1), -1, -1):
                if _valid(k):
                    num_kv_shared = k
                    break
    else:
        num_source_layers = full_layers
        if num_kv_shared_layers is not None:
            num_kv_shared = int(num_kv_shared_layers)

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
        "excluded_source_components": list(EXCLUDED_PREFIXES),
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
    source_keys: set,
) -> Dict[str, Any]:
    """Classify every target tensor as identity-copy / transform / new.

    Returns a plan dict with ``identity`` (target -> source key),
    ``transform`` (target -> (source key, factor)), ``generated`` (target ->
    description), ``excluded_source`` and ``mapped_source`` so the writer and
    the reports share one source of truth.
    """
    identity: Dict[str, str] = {}
    transform: Dict[str, Tuple[str, str]] = {}
    generated: Dict[str, str] = {}

    lm = "model.language_model."
    identity["tok_emb.weight"] = lm + "embed_tokens.weight"
    identity["per_layer_tok_emb.weight"] = lm + "embed_tokens_per_layer.weight"
    identity["per_layer_model_projection.weight"] = (
        lm + "per_layer_model_projection.weight"
    )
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
        expert_kinds += [("routed_experts", j) for j in range(block.num_routed_experts)]
        # The 0.5 down split reconstructs the source FFN exactly only when
        # routed experts exist (shared 0.5 + top-k weighted routed 0.5).
        # Shared-only blocks keep the full-scale FFN.
        down_factor = "0.5" if block.num_routed_experts > 0 else "1.0"
        for kind, j in expert_kinds:
            base = f"{path}.moe.{kind}.{j}"
            identity[f"{base}.gate_proj.weight"] = gate_key
            identity[f"{base}.up_proj.weight"] = up_key
            transform[f"{base}.down_proj.weight"] = (down_key, down_factor)
        if block.num_routed_experts > 0:
            generated[f"{path}.moe.router.router.weight"] = (
                f"normal(0, {config.initializer_range}) seeded router for "
                f"{block.num_routed_experts} experts"
            )
        if block.section == "recurrent":
            generated[f"{path}.loop_gate"] = "ones (new recurrent iteration gate)"

    excluded = sorted(k for k in source_keys if k.startswith(EXCLUDED_PREFIXES))
    num_layers = len(spec.layer_types)
    truncated = sorted(
        k
        for k in source_keys
        if _source_layer_index(k) is not None and _source_layer_index(k) >= num_layers
    )
    # KV-shared target blocks consume provider K/V at runtime; if the source
    # still contains K/V tensors for such a layer (possible only in truncated
    # validation builds, where the sharing rule is recomputed for the reduced
    # depth), they are intentionally unused and recorded, not mapped.
    shared_layers = {b.source_layer for b in spec.blocks if b.is_kv_shared}
    kv_unused = sorted(
        k
        for k in source_keys
        if _source_layer_index(k) in shared_layers
        and any(
            k.endswith(f".self_attn.{name}.weight")
            for name in ("k_proj", "v_proj", "k_norm")
        )
    )
    kv_unused_set = set(kv_unused)
    mapped_source = set(identity.values()) | {k for k, _ in transform.values()}
    unmapped_source = sorted(
        k
        for k in source_keys
        if k not in mapped_source
        and not k.startswith(EXCLUDED_PREFIXES)
        and k not in set(truncated)
        and k not in kv_unused_set
    )
    if unmapped_source:
        raise RuntimeError(f"Unhandled source tensors: {unmapped_source[:20]}")

    return {
        "identity": identity,
        "transform": transform,
        "generated": generated,
        "excluded_source": excluded,
        "truncated_source": truncated,
        "kv_sharing_unused_source": kv_unused,
        "mapped_source": sorted(mapped_source),
        "mapped_source_count": len(mapped_source),
        "target_count": len(identity) + len(transform) + len(generated),
    }


def _source_layer_index(key: str) -> Optional[int]:
    """Return the source layer index of a ``model.language_model.layers.N.*`` key."""
    prefix = "model.language_model.layers."
    if not key.startswith(prefix):
        return None
    rest = key[len(prefix):]
    digits = ""
    for ch in rest:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else None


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
    header_metadata: Optional[Dict[str, Any]] = None,
    progress=None,
) -> Dict[str, Any]:
    """Write the converted checkpoint with bounded RAM.

    Identity-mapped tensors are copied as raw bytes straight from the source
    file (chunked for the multi-GB embedding tables); transformed tensors are
    materialised one at a time; new tensors are generated from a seeded
    generator.  Peak extra RAM is one tensor/chunk, never the full model.
    """
    spec = Gemma4Spec.from_config(config)
    weights_path = Path(source_dir) / "model.safetensors"
    header, data_start = read_safetensors_header(weights_path)
    source_keys = {k for k in header if k != "__metadata__"}
    plan = build_conversion_plan(config, spec, source_keys)

    # Enumerate target names/shapes/dtypes from a meta model (zero memory).
    dtype = torch.bfloat16 if config.compute_dtype == "bfloat16" else torch.float32
    target_st_dtype = safetensors_dtype(dtype)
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

    aliases: Dict[str, str] = {}
    if config.tie_word_embeddings:
        aliases["lm_head.weight"] = "tok_emb.weight"
    write_names = [n for n in target_state if n not in aliases]

    uncovered = [
        n
        for n in write_names
        if n not in plan["identity"] and n not in plan["transform"] and n not in plan["generated"]
    ]
    if uncovered:
        raise RuntimeError(f"Target tensors without conversion plan: {uncovered[:20]}")

    generator = torch.Generator().manual_seed(int(seed))
    writer = StreamingSafetensorsWriter(output_path)
    for name in write_names:
        tensor = target_state[name]
        writer.plan(name, tuple(tensor.shape), tensor.dtype)
    writer.seal(metadata=header_metadata or {"format": "ks_amc_v1_loopmoe"})

    counts = {"identity": 0, "transform": 0, "generated": 0}
    for name in write_names:
        if name in plan["identity"]:
            src_key = plan["identity"][name]
            info = header[src_key]
            if info["dtype"] != target_st_dtype:
                raise RuntimeError(
                    f"Dtype change required for identity copy {name}: "
                    f"{info['dtype']} -> {target_st_dtype}"
                )
            target_shape = tuple(target_state[name].shape)
            src_shape = tuple(info["shape"])
            if name == "per_layer_tok_emb.weight" and target_shape != src_shape:
                # Truncated build: the packed per-layer table is a column
                # prefix of the source table; stream it in row chunks.
                writer.write_raw_bytes(
                    name,
                    iter_sliced_column_bytes(
                        weights_path, header, data_start, src_key,
                        column_count=target_shape[1], chunk_rows=4096,
                    ),
                )
            elif target_shape != src_shape:
                # Contiguous row-prefix slice (e.g. per_layer_model_projection
                # in truncated builds): stream only the leading rows' bytes.
                element_bytes = 2 if info["dtype"] == "BF16" else 4
                row_bytes = src_shape[1] * element_bytes
                prefix_bytes = target_shape[0] * row_bytes
                writer.write_raw_bytes(
                    name,
                    iter_source_tensor_bytes(
                        weights_path, header, data_start, src_key,
                        chunk_bytes=128 * 1024 * 1024, byte_limit=prefix_bytes,
                    ),
                )
            else:
                writer.write_raw_bytes(
                    name,
                    iter_source_tensor_bytes(
                        weights_path, header, data_start, src_key,
                        chunk_bytes=128 * 1024 * 1024,
                    ),
                )
            counts["identity"] += 1
        elif name in plan["transform"]:
            src_key, factor = plan["transform"][name]
            if factor not in ("0.5", "1.0"):
                raise ValueError(f"Unsupported transform factor: {factor}")
            from safetensors import safe_open

            with safe_open(str(weights_path), framework="pt", device="cpu") as f:
                tensor = f.get_tensor(src_key)
            # BF16 * 0.5 is exact (exponent decrement, no mantissa change).
            tensor = (tensor * float(factor)).to(dtype)
            writer.write_tensor(name, tensor)
            del tensor
            counts["transform"] += 1
        else:
            shape = tuple(target_state[name].shape)
            tensor = _init_generated_tensor(
                name, shape, dtype, generator, config.initializer_range
            )
            writer.write_tensor(name, tensor)
            counts["generated"] += 1
        if progress is not None:
            progress(name, writer.bytes_written)

    writer.finish()
    return {
        "aliases": aliases,
        "counts": counts,
        "planned_tensors": len(write_names),
        "plan": plan,
    }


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
        "def solve(issue: str) -> str:",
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
    }
    if not passed:
        raise RuntimeError(f"Tokenizer validation failed: {result}")
    result["passed"] = passed
    return result


def build_source_integrity_info(
    source_dir: Path,
    plan: Dict[str, Any],
    source_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Hash the source weights file and every mapped source tensor.

    Large tensors (e.g. the 5.6 GB per-layer embedding table) are hashed from
    their contiguous file byte range so they are never materialised in RAM.
    """
    from .checkpoint import LARGE_TENSOR_HASH_THRESHOLD, _hash_tensor_entry, _numel_from_shape
    from .streaming_safetensors import read_safetensors_header

    weights_path = Path(source_dir) / "model.safetensors"
    header, data_start = read_safetensors_header(weights_path)
    mapped_source = plan["mapped_source"]
    tensor_hashes: Dict[str, Dict[str, Any]] = {}
    for key in mapped_source:
        info = header[key]
        tensor_hashes[key] = {
            "sha256": _hash_tensor_entry(weights_path, header, data_start, key),
            "shape": list(info["shape"]),
            "dtype": info["dtype"],
            "numel": int(_numel_from_shape(info["shape"])),
        }
    return {
        "repo": SOURCE_REPO,
        "revision": SOURCE_REVISION,
        "path": str(weights_path),
        "size_bytes": weights_path.stat().st_size,
        "sha256": source_sha256 or compute_file_sha256(weights_path),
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
    num_kv_shared_layers: Optional[int] = None,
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
    print(f"Source checkpoint: {source_dir}", flush=True)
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
        num_kv_shared_layers=num_kv_shared_layers,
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
        f"({snap['current_rss_mb']:.1f} MB RSS; header-only inspection so far)",
        flush=True,
    )

    checkpoint_path = output_path / SAFETENSORS_NAME
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {checkpoint_path}"
        )

    # Hash the source file once (streamed) for provenance.
    print("Hashing source weights file (provenance)...", flush=True)
    source_sha256 = compute_file_sha256(weights_path)
    print(f"Source SHA-256: {source_sha256}", flush=True)
    snap = record_stage("source_file_hashed")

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
            "source_weights_sha256": source_sha256,
            "checkpoint_format": "safetensors",
            "loading": "memory_mapped_tensor_by_tensor",
            "streaming_writer": True,
        },
        "shared_aliases": {"lm_head.weight": "tok_emb.weight"},
    }

    print("Streaming conversion (bounded RAM)...", flush=True)

    def _progress(name: str, nbytes: int) -> None:
        if writer_state["last"] is None or time.time() - writer_state["last"] > 30:
            writer_state["last"] = time.time()
            print(
                f"  wrote {name} ({nbytes / 1e9:.2f} GB streamed, "
                f"{memory_snapshot()['current_rss_mb']:.0f} MB RSS)",
                flush=True,
            )

    writer_state = {"last": None}
    stream_result = stream_convert(
        source_dir,
        checkpoint_path,
        config,
        seed=seed,
        header_metadata={
            "format": "ks_amc_v1_loopmoe",
            "ks_amc_meta": json.dumps(meta_payload, separators=(",", ":")),
        },
        progress=_progress,
    )
    snap = record_stage("streamed_checkpoint_written")
    print(
        f"Wrote {stream_result['planned_tensors']} tensors "
        f"(identity={stream_result['counts']['identity']}, "
        f"transform={stream_result['counts']['transform']}, "
        f"generated={stream_result['counts']['generated']}; "
        f"peak RSS {snap['peak_rss_mb']:.1f} MB)",
        flush=True,
    )

    save_tokenizer_and_configs(
        source_dir, output_path, config, config_out_path, source_config=source_config
    )
    tokenizer_checks = validate_tokenizer(source_dir, output_path, config.vocab_size)
    snap = record_stage("tokenizer_validated")

    source_integrity = build_source_integrity_info(
        source_dir, stream_result["plan"], source_sha256=source_sha256
    )
    snap = record_stage("source_hashes_computed")

    integrity_manifest = build_integrity_manifest(
        checkpoint_path,
        source_info=source_integrity,
        extra={
            "conversion": {
                "source_repo": SOURCE_REPO,
                "mapped_source_tensors": stream_result["plan"]["mapped_source_count"],
                "excluded_source_tensors": len(stream_result["plan"]["excluded_source"]),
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
            "weights_sha256": source_sha256,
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
        "conversion_plan": {
            "identity": len(stream_result["plan"]["identity"]),
            "transform": len(stream_result["plan"]["transform"]),
            "generated": len(stream_result["plan"]["generated"]),
            "excluded_source": len(stream_result["plan"]["excluded_source"]),
            "truncated_source": len(stream_result["plan"]["truncated_source"]),
            "kv_sharing_unused_source": len(stream_result["plan"]["kv_sharing_unused_source"]),
            "mapped_source_count": stream_result["plan"]["mapped_source_count"],
        },
        "excluded_source_prefixes": list(EXCLUDED_PREFIXES),
        "generated_tensors": stream_result["plan"]["generated"],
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
