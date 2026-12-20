"""Real Qwen-derived LoRA training reports and serving-checkpoint export.

This module only summarises values measured by an actual training run and
writes them next to real exported weights.  It never invents losses, router
statistics, or training steps.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from .checkpoint import (
    build_integrity_manifest,
    save_model_safetensors,
    verify_checkpoint_integrity,
    write_integrity_manifest,
)
from .config import KSAMCV1Config
from .inference import AI_NAME, FULL_MODEL_NAME
from .optimizations import merge_and_unwrap_lora
from .qwen_data import AssistantPackedDataset

TOKENIZER_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "source_config.json",
)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=False)
        fh.flush()
    tmp.replace(path)


def snapshot_trainable_parameters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Clone trainable parameters before a real training run for later audit."""
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def summarize_parameter_updates(
    before: Dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> Dict[str, Any]:
    """Compare trainable parameters with an in-memory pre-training snapshot."""
    groups: Dict[str, Dict[str, Any]] = {}
    changed_tensors = 0
    total_elements = 0
    changed_elements = 0
    total_abs_delta = 0.0
    max_abs_delta = 0.0
    missing = []
    for name, param in model.named_parameters():
        if name not in before:
            continue
        old = before[name]
        if old.shape != param.shape:
            missing.append(name)
            continue
        diff = (param.detach() - old).abs()
        elements = int(diff.numel())
        changed = int((diff > 0).sum().item())
        sum_delta = float(diff.sum().item())
        max_delta = float(diff.max().item()) if elements else 0.0
        if "lora_A" in name:
            group = "lora_A"
        elif "lora_B" in name:
            group = "lora_B"
        elif ".moe.router.router." in name:
            group = "routers"
        elif name.endswith(".residual_scale"):
            group = "residual_scales"
        else:
            group = "other"
        entry = groups.setdefault(
            group,
            {
                "tensors": 0,
                "elements": 0,
                "changed_elements": 0,
                "sum_abs_delta": 0.0,
                "max_abs_delta": 0.0,
            },
        )
        entry["tensors"] += 1
        entry["elements"] += elements
        entry["changed_elements"] += changed
        entry["sum_abs_delta"] += sum_delta
        entry["max_abs_delta"] = max(entry["max_abs_delta"], max_delta)
        total_elements += elements
        changed_elements += changed
        total_abs_delta += sum_delta
        max_abs_delta = max(max_abs_delta, max_delta)
        if changed:
            changed_tensors += 1
    for entry in groups.values():
        entry["sum_abs_delta"] = round(entry["sum_abs_delta"], 6)
        entry["max_abs_delta"] = round(entry["max_abs_delta"], 8)
        entry["mean_abs_delta"] = round(
            entry["sum_abs_delta"] / max(entry["elements"], 1), 8
        )
    return {
        "snapshot_tensors": len(before),
        "compared_tensors": len(before) - len(missing),
        "missing_or_reshaped": missing,
        "changed_tensors": changed_tensors,
        "total_elements": total_elements,
        "changed_elements": changed_elements,
        "changed_fraction": round(changed_elements / max(total_elements, 1), 8),
        "total_abs_delta": round(total_abs_delta, 6),
        "max_abs_delta": round(max_abs_delta, 8),
        "groups": groups,
    }


def router_utilization(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> Dict[str, Any]:
    """Return measured top-1 router utilization for one real input window."""
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            output = model(
                input_ids,
                return_aux_loss=False,
                return_router_logits=True,
            )
    finally:
        model.train(was_training)
    layers = []
    num_experts = int(getattr(model.config, "num_routed_experts", 0))
    for index, logits in enumerate(output.router_logits or []):
        logits = logits.detach().float()
        indices = logits.argmax(dim=-1)
        counts = torch.bincount(indices, minlength=num_experts).tolist()
        probs = torch.softmax(logits, dim=-1).mean(dim=0)
        entropy = float(
            -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        )
        max_entropy = math.log(num_experts) if num_experts > 1 else 1.0
        layers.append(
            {
                "router_index": index,
                "tokens": int(indices.numel()),
                "top1_counts": [int(x) for x in counts],
                "top1_fraction": [
                    round(int(x) / max(int(indices.numel()), 1), 6) for x in counts
                ],
                "mean_expert_probability": [round(float(x), 6) for x in probs],
                "normalized_entropy": round(entropy / max_entropy, 6),
            }
        )
    top1_fractions = [
        max(layer["top1_fraction"]) if layer["top1_fraction"] else 0.0
        for layer in layers
    ]
    entropies = [layer["normalized_entropy"] for layer in layers]
    return {
        "input_tokens": int(input_ids.shape[-1]),
        "routed_experts": num_experts,
        "router_calls": len(layers),
        "mean_max_top1_fraction": round(
            sum(top1_fractions) / max(len(top1_fractions), 1), 6
        ),
        "mean_normalized_entropy": round(
            sum(entropies) / max(len(entropies), 1), 6
        ),
        "layers": layers,
    }


def _copy_sidecar_files(base_checkpoint_dir: Path, export_dir: Path) -> Dict[str, Any]:
    copied = {}
    for name in TOKENIZER_COPY_FILES:
        source = base_checkpoint_dir / name
        if not source.exists():
            continue
        target = export_dir / name
        shutil.copy2(source, target)
        copied[name] = {
            "size_bytes": target.stat().st_size,
            "sha256": _sha256_file(target),
        }
    return copied


def _sha256_file(path: Path) -> str:
    from .checkpoint import compute_file_sha256

    return compute_file_sha256(path)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def export_trained_serving_checkpoint(
    model: torch.nn.Module,
    config: KSAMCV1Config,
    base_checkpoint: Path,
    training_summary: Dict[str, Any],
    export_dir: Path,
    *,
    base_metadata: Optional[Dict[str, Any]] = None,
    base_conversion_report: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Merge LoRA, unwrap adapters, and write a clean verified serving checkpoint.

    ``base_checkpoint`` may be a checkpoint directory or its ``model.safetensors``
    file; tokenizer/metadata sidecars are resolved from the directory.
    """
    base_checkpoint = Path(base_checkpoint)
    base_checkpoint_dir = (
        base_checkpoint if base_checkpoint.is_dir() else base_checkpoint.parent
    )
    base_checkpoint_file = (
        base_checkpoint if base_checkpoint.suffix == ".safetensors"
        else base_checkpoint_dir / "model.safetensors"
    )
    export_dir = Path(export_dir)
    checkpoint_path = export_dir / "model.safetensors"
    if checkpoint_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing exported checkpoint: {checkpoint_path}"
        )
    export_dir.mkdir(parents=True, exist_ok=True)
    base_metadata = dict(base_metadata or {})
    base_conversion_report = base_conversion_report or _load_json(
        base_checkpoint_dir / "conversion_report.json"
    ) or {}

    model.eval()
    merge_report = merge_and_unwrap_lora(model)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    remaining_lora = sum(
        1 for name, _ in model.named_parameters() if "lora_A" in name or "lora_B" in name
    )
    if remaining_lora:
        raise RuntimeError(f"{remaining_lora} LoRA parameters remain after merge")

    source_repo = (
        (base_metadata.get("conversion") or {}).get("source_repo")
        or (base_conversion_report.get("source") or {}).get("repo")
        or (base_conversion_report.get("identity") or {}).get("converted_from")
    )
    if not source_repo:
        raise ValueError("Base checkpoint metadata does not record a conversion source")
    source_sha = (
        (base_metadata.get("conversion") or {}).get("source_weights_sha256")
        or (base_conversion_report.get("source") or {}).get("weights_sha256")
    )
    identity = {
        "full_name": FULL_MODEL_NAME,
        "ai_name": AI_NAME,
        "architecture": "KS AMC V1 Looping Flash (LoopMoE)",
        "converted_from": str(source_repo),
    }
    conversion = dict(base_metadata.get("conversion") or {})
    conversion.update(
        {
            "source_repo": str(source_repo),
            "base_checkpoint": {
                "path": str(base_checkpoint_file),
                "sha256": (base_conversion_report.get("checkpoint") or {}).get(
                    "sha256"
                ),
                "step": int(base_metadata.get("step") or 0),
            },
            "training_method": "LoRA adapters and MoE routers trained, then LoRA merged",
        }
    )
    if source_sha:
        conversion["source_weights_sha256"] = str(source_sha)

    parameter_count = int(model.num_parameters())
    training_run = training_summary.get("training") or {}
    final_step = int(
        training_summary.get("final_step")
        or training_run.get("final_step")
        or 0
    )
    train_loss_last = training_summary.get("train_loss_last")
    if train_loss_last is None:
        history = training_run.get("history") or []
        if history and isinstance(history[-1], dict):
            train_loss_last = history[-1].get("loss")
    metadata = {
        "format": "ks_amc_v1_loopmoe",
        "identity": identity,
        "model_config": config.to_dict(),
        "step": final_step,
        "metrics": {
            "training_steps": final_step,
            "train_loss_last": train_loss_last,
            "val_loss_before": (training_summary.get("evaluation") or {}).get(
                "before", {}
            ).get("val_loss"),
            "val_loss_after": (training_summary.get("evaluation") or {}).get(
                "after", {}
            ).get("val_loss"),
        },
        "conversion": conversion,
        "training": training_summary,
    }

    # Write config/tokenizer sidecars before the weights so a partial export is
    # obviously incomplete rather than silently missing its tokenizer.
    with open(export_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2, sort_keys=True)
    with open(export_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)
    copied_files = _copy_sidecar_files(base_checkpoint_dir, export_dir)

    saved_path, payload = save_model_safetensors(
        model,
        checkpoint_path,
        metadata=metadata,
        metadata_path=export_dir / "checkpoint_meta.json",
    )
    manifest = build_integrity_manifest(
        saved_path,
        source_info={
            "conversion_source": str(source_repo),
            "source_weights_sha256": source_sha,
            "base_checkpoint": conversion.get("base_checkpoint"),
        },
        extra={
            "identity": identity,
            "conversion": conversion,
            "training": training_summary,
        },
    )
    integrity_path = write_integrity_manifest(saved_path, manifest)
    integrity_verification = verify_checkpoint_integrity(
        saved_path, deep=True, raise_on_error=False
    )
    if not integrity_verification.get("passed"):
        raise RuntimeError(
            f"Exported checkpoint failed integrity verification: {integrity_verification}"
        )

    structure = dict(base_conversion_report.get("structure_validation") or {})
    structure.update(
        {
            "parameter_count": parameter_count,
            "parameter_count_million": round(parameter_count / 1e6, 3),
            "trained_export": True,
            "note": (
                "Base conversion structure measurements are inherited; "
                "parameter_count is updated for this LoRA-merged export."
            ),
            "passed": True,
        }
    )
    weight_integrity = dict(
        base_conversion_report.get("weight_integrity_validation") or {}
    )
    if weight_integrity:
        weight_integrity["note"] = (
            "Validation applies to the step-0 conversion before LoRA training; "
            "the exported serving weights include trained LoRA deltas."
        )
    reference = dict(base_conversion_report.get("reference_validation") or {})
    if reference:
        reference["note"] = (
            "Reference comparison applies to the step-0 conversion before LoRA "
            "training; it is not a post-training quality benchmark."
        )
    conversion_report = {
        "identity": identity,
        "source": dict(base_conversion_report.get("source") or {}),
        "target_config": config.to_dict(),
        "checkpoint": {
            "path": str(saved_path),
            "format": "safetensors",
            "loading": "memory-mapped tensor-by-tensor with meta materialization",
            "size_mb": round(saved_path.stat().st_size / (1024 * 1024), 1),
            "sha256": manifest["checkpoint_sha256"],
            "integrity_manifest": str(integrity_path),
            "trained_export": True,
        },
        "structure_validation": structure,
        "tokenizer_validation": dict(
            base_conversion_report.get("tokenizer_validation") or {}
        ),
        "weight_integrity_validation": weight_integrity,
        "reference_validation": reference,
        "mapping": dict(base_conversion_report.get("mapping") or {}),
        "conversion_step": 0,
        "training": training_summary,
        "integrity_validation": {
            "manifest_path": str(integrity_path),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "checkpoint_size_bytes": manifest["checkpoint_size_bytes"],
            "tensor_count": manifest["tensor_count"],
            "tensors_checked": integrity_verification.get("tensors_checked"),
            "file_size_ok": integrity_verification.get("file_size_ok"),
            "file_sha256_ok": integrity_verification.get("file_sha256_ok"),
            "passed": bool(integrity_verification.get("passed")),
        },
        "sidecar_files": copied_files,
        "shared_aliases": payload.get("shared_aliases", {}),
        "passed": bool(integrity_verification.get("passed")),
    }
    _atomic_write_json(export_dir / "conversion_report.json", conversion_report)
    _atomic_write_json(export_dir / "identity.json", identity)
    _atomic_write_json(export_dir / "training_report.json", training_summary)
    return {
        "checkpoint_path": str(saved_path),
        "checkpoint_size_bytes": saved_path.stat().st_size,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "integrity_manifest": str(integrity_path),
        "integrity_verification": integrity_verification,
        "merge_report": merge_report,
        "parameter_count": parameter_count,
        "conversion_report_path": str(export_dir / "conversion_report.json"),
        "identity_path": str(export_dir / "identity.json"),
        "shared_aliases": payload.get("shared_aliases", {}),
        "copied_files": copied_files,
    }


def make_dataset(
    token_ids,
    token_mask,
    sequence_length: int,
    *,
    min_supervised_tokens: int,
    shuffle: bool,
    seed: int,
    max_windows: Optional[int] = None,
) -> AssistantPackedDataset:
    """Build a fixed-length masked dataset and record deterministic ordering."""
    return AssistantPackedDataset(
        token_ids,
        token_mask,
        sequence_length,
        min_supervised_tokens=min_supervised_tokens,
        shuffle=shuffle,
        seed=seed,
        max_windows=max_windows,
    )
