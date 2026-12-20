#!/usr/bin/env python3
"""Standalone verification CLI for KS AMC V1 Looping Flash checkpoints.

Validates a converted safetensors checkpoint without requiring the training
pipeline:

* resolves a checkpoint file or directory;
* checks embedded metadata, identity, config and sidecar consistency;
* verifies the SHA-256 integrity manifest (file + every tensor);
* cross-checks optional conversion_report.json results;
* validates the tokenizer vocabulary/EOS configuration;
* optionally loads the model tensor-by-tensor, verifies tied embeddings and
  parameter counts, and runs a small forward/generation smoke test.

Exit code is 0 only when every executed check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# Set OpenMP/MKL thread environment before importing PyTorch.
from ks_loopmoe.cpu import (
    configure_cpu_threads,
    current_rss_mb,
    memory_snapshot,
    peak_rss_mb,
    set_cpu_env,
)

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

FULL_MODEL_NAME = "KS AMC V1 Looping Flash"
AI_NAME = "KS AMC Flash"


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_checkpoint(
    checkpoint: str,
    *,
    tokenizer: str | None = None,
    skip_integrity: bool = False,
    skip_tokenizer: bool = False,
    skip_model: bool = False,
    generate: bool = False,
    max_new_tokens: int = 8,
    prompt: str = "def hello_world():",
    threads: int = 4,
    overlay_dir: str | None = None,
) -> dict:
    """Run all verification checks and return a JSON-serialisable report."""
    from ks_loopmoe.checkpoint import (
        INTEGRITY_NAME,
        resolve_checkpoint_path,
        verify_checkpoint_integrity,
    )

    start = time.time()
    checks: list[dict] = []

    def add(name: str, passed: bool, **details) -> bool:
        checks.append({"name": name, "passed": bool(passed), **details})
        return bool(passed)

    report: dict = {"checkpoint_input": checkpoint, "checks": checks}
    path = None
    try:
        input_path = Path(checkpoint)
        if input_path.is_dir() and not (input_path / "model.safetensors").exists() and not (
            input_path / "model.pt"
        ).exists():
            latest_path = input_path / "latest.json"
            resolved = None
            if latest_path.exists():
                latest = _load_json(latest_path)
                if latest.get("model_file"):
                    resolved = input_path / latest["model_file"]
            if resolved is None or not resolved.exists():
                symlink = input_path / "model_latest.safetensors"
                if symlink.exists():
                    resolved = symlink
            if resolved is None or not resolved.exists():
                steps = sorted(input_path.glob("model_step_*.safetensors"))
                if steps:
                    resolved = steps[-1]
            if resolved is not None and resolved.exists():
                path = resolved
        if path is None:
            path = resolve_checkpoint_path(checkpoint)
        add("path_resolves", True, resolved=str(path), size_bytes=path.stat().st_size)
    except Exception as exc:  # noqa: BLE001 - report any failure as a check
        add("path_resolves", False, error=str(exc))
        report["passed"] = False
        report["time_seconds"] = round(time.time() - start, 3)
        report["memory"] = memory_snapshot()
        report["peak_rss_mb"] = round(peak_rss_mb(), 1)
        report["current_rss_mb"] = round(current_rss_mb(), 1)
        report["threads"] = threads
        return report

    report["resolved_checkpoint"] = str(path)
    is_safetensors = path.suffix == ".safetensors"
    metadata: dict = {}
    conversion_report = None

    if is_safetensors:
        from ks_loopmoe.checkpoint import read_safetensors_metadata

        try:
            metadata = read_safetensors_metadata(path)
            add(
                "metadata_present",
                bool(metadata),
                keys=sorted(metadata.keys()),
            )
        except Exception as exc:  # noqa: BLE001
            add("metadata_present", False, error=str(exc))

        identity = metadata.get("identity") or {}
        identity_ok = (
            identity.get("full_name") == FULL_MODEL_NAME
            and identity.get("ai_name") == AI_NAME
        )
        add(
            "identity",
            identity_ok,
            full_name=identity.get("full_name"),
            ai_name=identity.get("ai_name"),
        )

        model_config = metadata.get("model_config") or metadata.get("config") or {}
        config_path = path.parent / "config.json"
        if config_path.exists() and model_config:
            sidecar_config = _load_json(config_path)
            add(
                "config_sidecar_matches_metadata",
                sidecar_config == model_config,
                config_path=str(config_path),
            )
        else:
            add(
                "config_sidecar_matches_metadata",
                bool(model_config),
                note="no config.json sidecar; metadata model_config checked only",
            )

        sidecar_meta = path.parent / "checkpoint_meta.json"
        if sidecar_meta.exists() and metadata:
            sidecar = _load_json(sidecar_meta)
            mismatched = sorted(
                key
                for key in ("model_config", "identity", "shared_aliases", "step")
                if key in sidecar and sidecar.get(key) != metadata.get(key)
            )
            add(
                "checkpoint_meta_sidecar_matches_embedded",
                not mismatched,
                mismatched_keys=mismatched,
            )
        else:
            add("checkpoint_meta_sidecar_matches_embedded", True, note="sidecar absent")

        report["identity"] = identity
        report["model_config"] = model_config

        report_path = path.parent / "conversion_report.json"
        if report_path.exists():
            try:
                conversion_report = _load_json(report_path)
                failed_sections = sorted(
                    key
                    for key, value in conversion_report.items()
                    if isinstance(value, dict)
                    and value.get("passed") is False
                )
                add(
                    "conversion_report",
                    bool(conversion_report.get("passed")) and not failed_sections,
                    path=str(report_path),
                    overall_passed=conversion_report.get("passed"),
                    failed_sections=failed_sections,
                )
                source_sha = (
                    conversion_report.get("source", {}).get("weights_sha256")
                )
                meta_source_sha = (
                    metadata.get("conversion", {}).get("source_weights_sha256")
                )
                if source_sha and meta_source_sha:
                    add(
                        "source_weights_sha256_consistent",
                        source_sha == meta_source_sha,
                        source_weights_sha256=source_sha,
                    )
                expected_params = conversion_report.get("structure_validation", {}).get(
                    "parameter_count"
                )
                if expected_params is not None:
                    report["expected_parameter_count"] = int(expected_params)
                report["conversion_report_summary"] = {
                    "passed": conversion_report.get("passed"),
                    "mapped_source_tensors": conversion_report.get("mapping", {}).get(
                        "mapped_source_tensors"
                    ),
                    "target_unique_blocks": conversion_report.get("mapping", {}).get(
                        "target_unique_blocks"
                    ),
                    "target_effective_depth": conversion_report.get("mapping", {}).get(
                        "target_effective_depth"
                    ),
                    "max_abs_diff_weight_mapping": conversion_report.get(
                        "weight_integrity_validation", {}
                    ).get("max_abs_diff"),
                    "reference_max_abs_diff": conversion_report.get(
                        "reference_validation", {}
                    ).get("max_abs_diff"),
                    "reference_cosine_similarity": conversion_report.get(
                        "reference_validation", {}
                    ).get("cosine_similarity"),
                    "checkpoint_sha256": conversion_report.get("checkpoint", {}).get(
                        "sha256"
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                add("conversion_report", False, path=str(report_path), error=str(exc))
        else:
            add("conversion_report", True, note="conversion_report.json absent")
    else:
        add(
            "safetensors_format",
            False,
            error=f"Expected a .safetensors checkpoint, got {path.suffix or 'unknown'}",
        )
        report["passed"] = False
        report["time_seconds"] = round(time.time() - start, 3)
        report["memory"] = memory_snapshot()
        report["peak_rss_mb"] = round(peak_rss_mb(), 1)
        report["current_rss_mb"] = round(current_rss_mb(), 1)
        report["threads"] = threads
        return report

    if is_safetensors and not skip_integrity:
        from ks_loopmoe.checkpoint import compute_file_sha256
        import re

        manifest_path = path.parent / INTEGRITY_NAME
        step_match = re.search(r"model_step_(\d+)\.safetensors$", path.name)
        training_state_path = (
            path.parent / f"training_state_step_{int(step_match.group(1)):08d}.json"
            if step_match
            else None
        )
        try:
            if manifest_path.exists():
                integrity = verify_checkpoint_integrity(path, deep=True, raise_on_error=False)
                add(
                    "integrity_sha256",
                    bool(integrity.get("passed")),
                    method="integrity_manifest",
                    manifest=str(manifest_path),
                    tensors_checked=integrity.get("tensors_checked"),
                    expected_tensor_count=integrity.get("expected_tensor_count"),
                    file_size_ok=integrity.get("file_size_ok"),
                    file_sha256_ok=integrity.get("file_sha256_ok"),
                    errors=integrity.get("errors", []),
                )
                reported_sha = (conversion_report or {}).get("checkpoint", {}).get(
                    "sha256"
                )
                if integrity.get("passed") and reported_sha:
                    manifest = _load_json(manifest_path)
                    add(
                        "checkpoint_sha256_matches_conversion_report",
                        manifest.get("checkpoint_sha256") == reported_sha,
                        expected=reported_sha,
                        manifest=manifest.get("checkpoint_sha256"),
                    )
            elif training_state_path is not None and training_state_path.exists():
                state = _load_json(training_state_path)
                size_ok = path.stat().st_size == int(
                    state.get("model_size_bytes", -1)
                )
                actual_sha = compute_file_sha256(path)
                sha_ok = actual_sha == state.get("model_sha256")
                add(
                    "integrity_sha256",
                    bool(size_ok and sha_ok),
                    method="training_state",
                    state_json=str(training_state_path),
                    file_size_ok=bool(size_ok),
                    file_sha256_ok=bool(sha_ok),
                    model_sha256=actual_sha,
                )
            else:
                add(
                    "integrity_sha256",
                    False,
                    error=(
                        f"Integrity manifest not found: {manifest_path} "
                        "(and no matching training_state_step_*.json)"
                    ),
                )
        except Exception as exc:  # noqa: BLE001
            add("integrity_sha256", False, error=str(exc))
    elif is_safetensors:
        add("integrity_sha256", True, skipped=True)

    config = None
    if is_safetensors and metadata:
        from ks_loopmoe.config import KSAMCV1Config

        config_dict = metadata.get("model_config") or metadata.get("config")
        try:
            config = KSAMCV1Config(**config_dict)
        except Exception as exc:  # noqa: BLE001
            add("config_parses", False, error=str(exc))
        else:
            add(
                "config_parses",
                True,
                unique_blocks=config.total_unique_blocks
                if hasattr(config, "total_unique_blocks")
                else (
                    config.num_prefix_blocks
                    + config.num_recurrent_blocks
                    + config.num_suffix_blocks
                ),
                effective_depth=config.effective_depth,
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
            )

    raw_config_dict = metadata.get("model_config") or metadata.get("config") or {}
    is_gemma4 = isinstance(raw_config_dict, dict) and bool(raw_config_dict.get("gemma4"))
    gemma4_chat_tok = None
    if is_gemma4:
        report["architecture"] = "gemma4_looping_flash"
        report["converted_from"] = (metadata.get("conversion") or {}).get("source_repo")

    if not skip_tokenizer:
        tok_path = Path(tokenizer) if tokenizer else (
            path.parent if path.parent.is_dir() else path.parent
        )
        if tok_path.is_dir():
            tok_file = tok_path / "tokenizer.json"
        else:
            tok_file = tok_path
        if tok_file.exists():
            from ks_loopmoe.inference import load_tokenizer

            try:
                tok, eos_id = load_tokenizer(str(tok_path))
                vocab_size = tok.get_vocab_size()
                expected_vocab = config.vocab_size if config is not None else None
                vocab_ok = expected_vocab is None or vocab_size == expected_vocab
                vocab_note = None
                if not vocab_ok and isinstance(conversion_report, dict):
                    # Qwen2.5 legitimately has a padded embedding/config vocab
                    # larger than its tokenizer dictionary. Accept that only
                    # when the conversion report explicitly verified both sizes
                    # and the tokenizer vocabulary mapping.
                    tv = conversion_report.get("tokenizer_validation") or {}
                    if (
                        tv.get("passed") is True
                        and tv.get("vocab_dict_equal") is True
                        and tv.get("tokenizer_vocab_size") == vocab_size
                        and tv.get("config_vocab_size") == expected_vocab
                    ):
                        vocab_ok = True
                        vocab_note = tv.get("vocab_size_note")
                sample_ids = tok.encode("def hello_world():", add_special_tokens=False).ids
                decoded = tok.decode(sample_ids, skip_special_tokens=False)
                add(
                    "tokenizer",
                    bool(vocab_ok and eos_id is not None and sample_ids and decoded),
                    path=str(tok_file),
                    vocab_size=vocab_size,
                    expected_vocab_size=expected_vocab,
                    eos_token_id=eos_id,
                    sample_token_ids=sample_ids[:8],
                    **({"vocab_size_note": vocab_note} if vocab_note else {}),
                )
                for name in ("vocab.json", "merges.txt"):
                    if (tok_file.parent / name).exists():
                        add(
                            f"tokenizer_file_{name}",
                            True,
                            path=str(tok_file.parent / name),
                            size_bytes=(tok_file.parent / name).stat().st_size,
                        )
            except Exception as exc:  # noqa: BLE001
                add("tokenizer", False, path=str(tok_file), error=str(exc))
        else:
            add(
                "tokenizer",
                True,
                skipped=True,
                note=f"tokenizer not found at {tok_file}",
            )
    else:
        add("tokenizer", True, skipped=True)

    if is_gemma4 and not skip_tokenizer:
        from ks_loopmoe.chat import (
            get_stop_token_ids,
            load_chat_tokenizer,
            normalize_messages,
        )

        tok_dir = Path(tokenizer) if tokenizer else path.parent
        if tok_dir.is_file():
            tok_dir = tok_dir.parent
        try:
            gemma4_chat_tok = load_chat_tokenizer(str(tok_dir))
            rendered = gemma4_chat_tok.apply_chat_template(
                normalize_messages([{"role": "user", "content": "def hello_world():"}]),
                tokenize=False,
                add_generation_prompt=True,
            )
            stop_ids = get_stop_token_ids(gemma4_chat_tok, tokenizer_path=str(tok_dir))

            def _special_exists(name: str) -> bool:
                try:
                    tid = gemma4_chat_tok.convert_tokens_to_ids(name)
                    return (
                        isinstance(tid, int)
                        and tid >= 0
                        and gemma4_chat_tok.convert_ids_to_tokens(tid) == name
                    )
                except Exception:
                    return False

            markers_ok = all(
                _special_exists(name)
                for name in ("<|tool_call>", "<tool_call|>", '<|"|>')
            )
            template_ok = bool(
                "<|turn>model" in rendered
                and "<turn|>" in rendered
                and "<bos>" in rendered
                and markers_ok
                and stop_ids
            )
            add(
                "gemma4_chat_template",
                template_ok,
                tokenizer=str(tok_dir),
                rendered_chars=len(rendered),
                rendered_prefix=rendered[:160],
                stop_token_ids=stop_ids,
                tool_markers_present=markers_ok,
            )
        except Exception as exc:  # noqa: BLE001
            add("gemma4_chat_template", False, tokenizer=str(tok_dir), error=str(exc))

    if not skip_model:
        from ks_loopmoe.inference import generate_text, load_checkpoint, load_tokenizer
        import torch

        if is_safetensors and is_gemma4:
            from ks_loopmoe.gemma4_offload import OffloadedGemma4Engine
            from ks_loopmoe.chat import decode_chat_visible

            engine = None
            try:
                engine = OffloadedGemma4Engine(
                    path.parent,
                    dtype=torch.bfloat16,
                    overlay_dir=overlay_dir,
                )
                engine_config = engine.config
                tensors_loaded = len(engine.source_keys)
                parameter_count = int(engine.parameter_count)
                trainable_state = engine.trainable_state()
                expected_count = report.get("expected_parameter_count")
                count_ok = expected_count is None or parameter_count == expected_count
                add(
                    "model_load",
                    bool(tensors_loaded > 0 and count_ok),
                    loading="offloaded_gemma4_streaming",
                    tensors_loaded=tensors_loaded,
                    checkpoint_bytes=path.stat().st_size,
                    parameter_count=parameter_count,
                    expected_parameter_count=expected_count,
                    parameter_count_matches=count_ok,
                    trainable_parameters=int(trainable_state.total_params()),
                    lora_rank=int(engine.lora_rank),
                    cache_recurrent_blocks=bool(engine.cache_recurrent_blocks),
                )

                # Verify tied output projection explicitly: Gemma4 offload
                # computes logits with the token embedding matrix and never
                # allocates a separate lm_head weight.
                add(
                    "tied_embeddings",
                    bool(engine_config.tie_word_embeddings),
                    tied_via="tok_emb matrix used for output projection",
                )

                finite_report = engine.check_all_tensors_finite()
                add(
                    "all_weights_finite",
                    bool(finite_report.get("passed")),
                    tensors_checked=finite_report.get("tensors_checked"),
                    bytes_checked=finite_report.get("bytes_checked"),
                    nonfinite_count=len(finite_report.get("nonfinite_tensors", [])),
                    nonfinite_tensors=finite_report.get("nonfinite_tensors", [])[:20],
                )

                if engine.overlay_meta is not None:
                    overlay_meta = engine.overlay_meta
                    report["serving_overlay"] = {
                        "format": overlay_meta.get("format"),
                        "lora_rank": overlay_meta.get("lora_rank"),
                        "trainable_parameters": overlay_meta.get(
                            "trainable_parameters"
                        ),
                        "base_checkpoint_sha256": overlay_meta.get(
                            "base_checkpoint_sha256"
                        ),
                        "trainable_state_sha256": overlay_meta.get(
                            "trainable_state_sha256"
                        ),
                        "training": overlay_meta.get("training"),
                        "trainable_state_meta": engine.trainable_state_meta,
                    }
                    add(
                        "serving_overlay",
                        bool(
                            overlay_meta.get("trainable_state_sha256")
                            and overlay_meta.get("base_checkpoint_sha256")
                        ),
                        format=overlay_meta.get("format"),
                        lora_rank=overlay_meta.get("lora_rank"),
                        trainable_parameters=overlay_meta.get(
                            "trainable_parameters"
                        ),
                        trainable_state_sha256=overlay_meta.get(
                            "trainable_state_sha256"
                        ),
                        base_checkpoint_sha256=overlay_meta.get(
                            "base_checkpoint_sha256"
                        ),
                        converted_from=overlay_meta.get("converted_from"),
                        training=overlay_meta.get("training"),
                    )

                tokenizer_obj = None
                eos_id = None
                if not skip_tokenizer:
                    try:
                        tokenizer_obj, eos_id = load_tokenizer(
                            str(Path(tokenizer)) if tokenizer else str(path.parent)
                        )
                    except Exception:  # noqa: BLE001 - optional for forward check
                        tokenizer_obj = None
                sample_ids: list[int] = []
                if tokenizer_obj is not None:
                    sample_ids = [
                        int(i)
                        for i in tokenizer_obj.encode(
                            prompt, add_special_tokens=False
                        ).ids[:8]
                    ]
                elif gemma4_chat_tok is not None:
                    sample_ids = [
                        int(i)
                        for i in gemma4_chat_tok.encode(prompt, add_special_tokens=False)[:8]
                    ]
                if not sample_ids:
                    sample_ids = [1, 2, 3, 4]
                input_ids = torch.tensor([sample_ids], dtype=torch.long)
                engine.eval()
                forward_start = time.time()
                with torch.inference_mode():
                    logits, aux_loss, router_logits = engine.forward(
                        input_ids, training=False, return_aux_loss=True
                    )
                forward_seconds = time.time() - forward_start
                logits_finite = bool(torch.isfinite(logits).all().item())
                forward_ok = (
                    tuple(logits.shape)
                    == (1, len(sample_ids), engine_config.vocab_size)
                    and logits_finite
                )
                add(
                    "forward_smoke",
                    forward_ok,
                    input_shape=list(input_ids.shape),
                    logits_shape=list(logits.shape),
                    logits_finite=logits_finite,
                    logits_mean=round(float(logits.float().mean().item()), 6),
                    logits_std=round(float(logits.float().std().item()), 6),
                    aux_loss=round(float(aux_loss.float().item()), 6)
                    if hasattr(aux_loss, "float")
                    else float(aux_loss),
                    router_logits_count=len(router_logits),
                    time_seconds=round(forward_seconds, 3),
                    peak_rss_mb=round(peak_rss_mb(), 1),
                )

                if generate:
                    stop_ids_for_generation = (
                        get_stop_token_ids(
                            gemma4_chat_tok,
                            tokenizer_path=str(
                                Path(tokenizer).parent
                                if tokenizer and Path(tokenizer).is_file()
                                else (tokenizer or path.parent)
                            ),
                        )
                        if gemma4_chat_tok is not None
                        else ([int(eos_id)] if eos_id is not None else [])
                    )
                    gen_start = time.time()
                    with torch.inference_mode():
                        output_ids = engine.generate(
                            input_ids,
                            max_new_tokens=int(max_new_tokens),
                            temperature=0.0,
                            top_k=None,
                            top_p=1.0,
                            eos_token_id=stop_ids_for_generation or None,
                        )
                    gen_seconds = time.time() - gen_start
                    new_ids = [
                        int(x) for x in output_ids[0, len(sample_ids):].tolist()
                    ]
                    stop_set = set(stop_ids_for_generation)
                    visible_ids = [x for x in new_ids if x not in stop_set]
                    decode_tok = gemma4_chat_tok or tokenizer_obj
                    if decode_tok is not None:
                        try:
                            continuation = decode_chat_visible(decode_tok, visible_ids)
                            full_text = decode_chat_visible(
                                decode_tok, sample_ids + visible_ids
                            )
                        except Exception:
                            continuation = str(visible_ids)
                            full_text = str(sample_ids + visible_ids)
                    else:
                        continuation = str(visible_ids)
                        full_text = str(sample_ids + visible_ids)
                    generation = {
                        "prompt": prompt,
                        "prompt_token_ids": sample_ids,
                        "continuation": continuation,
                        "full_text": full_text,
                        "tokens_generated": len(new_ids),
                        "new_token_ids": new_ids,
                        "stop_token_ids": stop_ids_for_generation,
                        "time_seconds": round(gen_seconds, 3),
                        "tokens_per_second": round(
                            len(new_ids) / max(gen_seconds, 1e-6), 2
                        ),
                    }
                    add(
                        "generation_smoke",
                        bool(1 <= len(new_ids) <= int(max_new_tokens)),
                        prompt=prompt,
                        continuation=continuation,
                        tokens_generated=len(new_ids),
                        tokens_per_second=generation["tokens_per_second"],
                        time_seconds=generation["time_seconds"],
                        stop_token_ids=stop_ids_for_generation,
                    )
                    report["generation"] = generation
            except Exception as exc:  # noqa: BLE001
                add("model_load", False, error=str(exc))
            finally:
                if engine is not None:
                    engine.close()
        else:
            model = None
            try:
                if is_safetensors and config is not None:
                    model, load_report = load_safetensors_model(
                        path,
                        config,
                        device="cpu",
                        metadata=metadata,
                    )
                    ckpt_info = {
                        "checkpoint_format": "safetensors",
                        "identity": metadata.get("identity", {}),
                        "load_report": load_report,
                    }
                else:
                    model, config, ckpt_info = load_checkpoint(
                        str(path), device="cpu"
                    )
                load_report = ckpt_info.get("load_report", {})
                param_count = int(model.num_parameters())
                expected_count = report.get("expected_parameter_count")
                count_ok = expected_count is None or param_count == expected_count
                add(
                    "model_load",
                    bool(load_report.get("tensors_loaded", 0) > 0),
                    loading=load_report.get("loading", "legacy_pytorch"),
                    tensors_loaded=load_report.get("tensors_loaded"),
                    bytes_loaded=load_report.get("bytes_loaded"),
                    parameter_count=param_count,
                    expected_parameter_count=expected_count,
                    parameter_count_matches=count_ok,
                )
                if not count_ok:
                    checks[-1]["passed"] = False

                if config.tie_word_embeddings:
                    tied = (
                        model.lm_head.weight.data_ptr()
                        == model.tok_emb.weight.data_ptr()
                    )
                    add("tied_embeddings", bool(tied))
                else:
                    add("tied_embeddings", True, skipped=True)

                finite = True
                for param in model.parameters():
                    if not bool(torch.isfinite(param).all().item()):
                        finite = False
                        break
                add("all_weights_finite", finite)

                model.eval()
                tokenizer_obj = None
                eos_id = None
                if not skip_tokenizer:
                    try:
                        tokenizer_obj, eos_id = load_tokenizer(
                            str(Path(tokenizer)) if tokenizer else str(path.parent)
                        )
                    except Exception:  # noqa: BLE001 - optional for forward check
                        tokenizer_obj = None
                if tokenizer_obj is not None:
                    sample_ids = tokenizer_obj.encode(
                        "def hello_world():", add_special_tokens=False
                    ).ids[:8]
                    sample_ids = [int(i) for i in sample_ids] or [1]
                else:
                    sample_ids = [1, 2, 3, 4]
                input_ids = torch.tensor([sample_ids], dtype=torch.long)
                with torch.inference_mode():
                    logits = model(input_ids, return_aux_loss=False).logits
                forward_ok = (
                    tuple(logits.shape) == (1, len(sample_ids), config.vocab_size)
                    and bool(torch.isfinite(logits).all().item())
                )
                add(
                    "forward_smoke",
                    forward_ok,
                    input_shape=list(input_ids.shape),
                    logits_shape=list(logits.shape),
                    logits_finite=bool(torch.isfinite(logits).all().item()),
                    logits_mean=round(float(logits.mean().item()), 6),
                    logits_std=round(float(logits.std().item()), 6),
                )

                if generate:
                    if tokenizer_obj is None:
                        add(
                            "generation_smoke",
                            False,
                            error="tokenizer unavailable",
                        )
                    else:
                        result = generate_text(
                            model,
                            tokenizer_obj,
                            prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=0.0,
                            top_k=None,
                            top_p=1.0,
                            eos_token_id=eos_id,
                        )
                        add(
                            "generation_smoke",
                            result["tokens_generated"] == max_new_tokens,
                            prompt=prompt,
                            continuation=result["continuation"],
                            tokens_generated=result["tokens_generated"],
                            tokens_per_second=result["tokens_per_second"],
                        )
                        report["generation"] = result
            except Exception as exc:  # noqa: BLE001
                add("model_load", False, error=str(exc))
    else:
        add("model_load", True, skipped=True)

    report["passed"] = all(check["passed"] for check in checks)
    report["time_seconds"] = round(time.time() - start, 3)
    report["memory"] = memory_snapshot()
    report["peak_rss_mb"] = round(peak_rss_mb(), 1)
    report["current_rss_mb"] = round(current_rss_mb(), 1)
    report["threads"] = threads
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a KS AMC V1 Looping Flash safetensors checkpoint: metadata, "
            "integrity, tokenizer, model load, and optional generation smoke test."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot"),
        help="Checkpoint directory, model.safetensors, or legacy model.pt",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or tokenizer.json (default: checkpoint directory)",
    )
    parser.add_argument(
        "--overlay-dir",
        default=None,
        help="Optional serving_overlay.json directory (Gemma-4 offloaded checkpoints)",
    )
    parser.add_argument(
        "--skip-integrity",
        action="store_true",
        help="Skip deep SHA-256 integrity verification of the checkpoint file and tensors",
    )
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Skip tokenizer validation",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Skip model loading, weight finiteness, and forward smoke checks",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also run a short deterministic generation smoke test",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prompt", default="def hello_world():")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--json-out",
        default=None,
        help="Write the full JSON verification report to this path",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print the final result line")
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    report = verify_checkpoint(
        args.checkpoint,
        tokenizer=args.tokenizer,
        skip_integrity=args.skip_integrity,
        skip_tokenizer=args.skip_tokenizer,
        skip_model=args.skip_model,
        generate=args.generate,
        max_new_tokens=args.max_new_tokens,
        prompt=args.prompt,
        threads=args.threads,
        overlay_dir=args.overlay_dir,
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    if not args.quiet:
        print(f"Checkpoint: {report.get('resolved_checkpoint', args.checkpoint)}")
        if "identity" in report:
            print(
                f"Identity: {report['identity'].get('full_name')} "
                f"({report['identity'].get('ai_name')})"
            )
        for check in report["checks"]:
            status = "PASS" if check["passed"] else "FAIL"
            extra = ""
            if "skipped" in check:
                extra = " (skipped)"
            elif "error" in check:
                extra = f" - {check['error']}"
            elif check["name"] == "integrity_sha256" and check.get("method") == "integrity_manifest":
                extra = (
                    f" ({check.get('tensors_checked')}/"
                    f"{check.get('expected_tensor_count')} tensors)"
                )
            elif check["name"] == "integrity_sha256" and check.get("method") == "training_state":
                extra = " (training state SHA-256)"
            elif check["name"] == "model_load" and "parameter_count" in check:
                extra = (
                    f" ({check.get('tensors_loaded')} tensors, "
                    f"{check['parameter_count'] / 1e6:.2f}M params)"
                )
            elif check["name"] == "forward_smoke":
                extra = (
                    f" (logits {check.get('logits_shape')}, "
                    f"mean {check.get('logits_mean')}, std {check.get('logits_std')})"
                )
            print(f"  [{status}] {check['name']}{extra}")
        if args.generate and "generation" in report:
            print("Continuation:")
            print(report["generation"]["full_text"])
        print(
            f"Peak RSS: {report['peak_rss_mb']:.1f} MB | "
            f"Time: {report['time_seconds']:.2f}s"
        )
    print(
        f"RESULT: {'PASSED' if report['passed'] else 'FAILED'} "
        f"({sum(c['passed'] for c in report['checks'])}/{len(report['checks'])} checks)"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
