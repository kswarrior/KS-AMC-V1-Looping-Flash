#!/usr/bin/env python3
"""Real masked assistant-token LoRA training for the Qwen-derived KS AMC Flash.

This script loads the converted ``checkpoints/ks_amc_flash_qwen_coder`` model,
trains LoRA adapters and MoE routers on real CodeAlpaca/Hermes examples with a
supervised assistant-token mask, saves genuine safetensors training checkpoints
with automatic recovery metadata, and (unless disabled) merges LoRA into a new
clean serving checkpoint.  It reports only measured losses, router statistics,
and generated outputs; no metrics or artifacts are synthesized.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.cpu import configure_cpu_threads, memory_snapshot, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
from torch.utils.data import DataLoader

from ks_loopmoe.chat import (
    generate_chat,
    generate_structured_json,
    generate_with_tools,
    load_chat_tokenizer,
)
from ks_loopmoe.inference import load_checkpoint
from ks_loopmoe.optimizations import configure_trainable_parameters, inject_lora
from ks_loopmoe.qwen_data import AssistantPackedDataset, build_qwen_agent_data
from ks_loopmoe.qwen_training import (
    export_trained_serving_checkpoint,
    router_utilization,
    snapshot_trainable_parameters,
    summarize_parameter_updates,
)
from ks_loopmoe.training import (
    TrainingConfig,
    evaluate,
    find_latest_valid_checkpoint,
    load_checkpoint as load_training_checkpoint,
    train,
)

DEFAULT_BASE_CHECKPOINT = ROOT / "checkpoints" / "ks_amc_flash_qwen_coder"
DEFAULT_TRAIN_DIR = ROOT / "checkpoints" / "ks_amc_flash_qwen_coder_agent_train"
DEFAULT_EXPORT_DIR = ROOT / "checkpoints" / "ks_amc_flash_qwen_coder_agent_serving"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(_jsonable(value), fh, indent=2)
        fh.flush()
    tmp.replace(path)


def _behavior_suite(
    model,
    tokenizer,
    tokenizer_path: str,
) -> Dict[str, Any]:
    """Run fixed JSON/tool/code probes and report raw measured outputs."""
    results: Dict[str, Any] = {}

    try:
        results["structured_json"] = generate_structured_json(
            model,
            tokenizer,
            "Create a JSON object for a person named Alice with age 30.",
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name", "age"],
                "additionalProperties": False,
            },
            max_new_tokens=64,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            tokenizer_path=tokenizer_path,
        )
    except Exception as exc:  # report failures truthfully without aborting
        results["structured_json"] = {"error": f"{type(exc).__name__}: {exc}"}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    try:
        results["tool_call"] = generate_with_tools(
            model,
            tokenizer,
            [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
            tools,
            max_new_tokens=64,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            tokenizer_path=tokenizer_path,
        )
    except Exception as exc:
        results["tool_call"] = {"error": f"{type(exc).__name__}: {exc}"}

    try:
        results["code_instruction"] = generate_chat(
            model,
            tokenizer,
            [
                {
                    "role": "user",
                    "content": (
                        "Write a Python function add_two_numbers(a, b) that "
                        "returns the sum of a and b."
                    ),
                }
            ],
            max_new_tokens=64,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            tokenizer_path=tokenizer_path,
        )
    except Exception as exc:
        results["code_instruction"] = {"error": f"{type(exc).__name__}: {exc}"}

    return results


def _resume_candidate(output_dir: Path):
    if not output_dir.exists():
        return None
    return find_latest_valid_checkpoint(output_dir, verify_checksum=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Masked real-data LoRA training for Qwen-derived KS AMC Flash"
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_BASE_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--stage", default="new", choices=["new", "experts", "attention", "full"])
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--eval-steps", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=6)
    parser.add_argument("--keep-last-n", type=int, default=3)
    parser.add_argument("--max-code", type=int, default=1600)
    parser.add_argument("--max-tools", type=int, default=1893)
    parser.add_argument("--max-json", type=int, default=1241)
    parser.add_argument(
        "--max-general",
        type=int,
        default=1500,
        help="Natural-language Alpaca examples; prevents forgetting general chat",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--min-tokens", type=int, default=12)
    parser.add_argument("--max-code-tokens", type=int, default=160)
    parser.add_argument("--max-tool-tokens", type=int, default=768)
    parser.add_argument("--max-json-tokens", type=int, default=384)
    parser.add_argument("--max-general-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-behavior", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--overwrite-export", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_cpu_threads(args.threads)
    torch.manual_seed(args.seed)

    started = time.time()
    started_utc = datetime.now(timezone.utc)
    base_checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    export_dir = Path(args.export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_checkpoint_dir = (
        base_checkpoint if base_checkpoint.is_dir() else base_checkpoint.parent
    )
    base_conversion_report = (
        _load_json(base_checkpoint_dir / "conversion_report.json") or {}
    )

    print(f"Loading converted checkpoint: {base_checkpoint}", flush=True)
    load_time = time.time()
    model, config, base_metadata = load_checkpoint(
        str(base_checkpoint), device="cpu", verify_integrity=False
    )
    print(
        f"Loaded in {time.time() - load_time:.2f}s; "
        f"params={model.num_parameters() / 1e6:.3f}M; "
        f"identity={base_metadata.get('identity', {})}",
        flush=True,
    )

    tokenizer_path = str(
        base_checkpoint if base_checkpoint.is_dir() else base_checkpoint.parent
    )
    tokenizer = load_chat_tokenizer(tokenizer_path)
    print("Building real filtered dataset...", flush=True)
    data_time = time.time()
    data = build_qwen_agent_data(
        tokenizer,
        datasets_dir=ROOT / "models" / "datasets",
        max_code=args.max_code,
        max_tools=args.max_tools,
        max_json=args.max_json,
        max_general=args.max_general,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        max_code_tokens=args.max_code_tokens,
        max_tool_tokens=args.max_tool_tokens,
        max_json_tokens=args.max_json_tokens,
        max_general_tokens=args.max_general_tokens,
        seed=args.seed,
        val_fraction=0.1,
    )
    data_report = data["report"]
    _write_json(output_dir / "data_report.json", data_report)
    print(
        f"Data built in {time.time() - data_time:.2f}s; "
        f"train={data_report['split']['train_examples']} "
        f"val={data_report['split']['val_examples']} "
        f"train_supervised={data_report['split']['train_supervised_assistant_tokens']} "
        f"val_supervised={data_report['split']['val_supervised_assistant_tokens']}",
        flush=True,
    )

    train_dataset = AssistantPackedDataset(
        data["train_packed_tokens"],
        data["train_packed_mask"],
        args.sequence_length,
        min_supervised_tokens=4,
        shuffle=True,
        seed=args.seed,
    )
    val_dataset = AssistantPackedDataset(
        data["val_packed_tokens"],
        data["val_packed_mask"],
        args.sequence_length,
        min_supervised_tokens=4,
        shuffle=False,
        seed=args.seed,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError(
            "Real dataset produced no usable packed windows; increase "
            "sequence-length or relax token filters"
        )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    print(
        f"Packed windows: train={len(train_dataset)} "
        f"supervised={train_dataset.supervised_tokens}; "
        f"val={len(val_dataset)} supervised={val_dataset.supervised_tokens}",
        flush=True,
    )

    # Prepare trainable adapters before evaluation so the pre-training report
    # reflects exactly the parameters that will receive gradients.
    lora_report = inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
    stage_report = configure_trainable_parameters(model, args.stage)
    model.gradient_checkpointing = bool(args.gradient_checkpointing)
    model.reset_router_counters()
    print(
        f"LoRA: rank={args.lora_rank}, modules={lora_report['replaced_linear_count']}, "
        f"adapter_params={lora_report['lora_parameters'] / 1e6:.4f}M; "
        f"stage={args.stage}, trainable={stage_report['trainable_parameters'] / 1e6:.4f}M "
        f"({stage_report['trainable_percent']:.4f}%)",
        flush=True,
    )

    resume_candidate = _resume_candidate(output_dir)
    resumed_step = 0
    if resume_candidate is not None:
        # Load weights before pre-training measurements so resumed runs report
        # the true current state rather than silently re-measuring step 0.
        resumed_step, resumed_metrics = load_training_checkpoint(
            resume_candidate, model, None, None, torch.device("cpu")
        )
        model.reset_router_counters()
        print(
            f"Resuming from step {resumed_step}; stored metrics={resumed_metrics}",
            flush=True,
        )

    # Fixed masked validation loss on the first evaluation windows.
    eval_cfg = TrainingConfig(
        mixed_precision="fp32",
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        num_threads=args.threads,
    )
    print(
        f"Evaluating first {args.eval_steps} real validation windows...",
        flush=True,
    )
    val_before = evaluate(model, val_loader, eval_cfg, torch.device("cpu"), args.eval_steps)
    model.reset_router_counters()
    first_val_input = val_dataset.inputs[0].unsqueeze(0)
    router_before = router_utilization(model, first_val_input)
    behavior_before = (
        {} if args.skip_behavior else _behavior_suite(model, tokenizer, tokenizer_path)
    )
    if not args.skip_behavior:
        _write_json(output_dir / "behavior_before.json", behavior_before)
    model.reset_router_counters()
    trainable_before = snapshot_trainable_parameters(model)

    train_config = TrainingConfig(
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="fp32",
        save_every=args.save_every,
        keep_last_n=args.keep_last_n,
        checkpoint_dir=str(output_dir),
        eval_every=args.max_steps + 1,
        eval_steps=args.eval_steps,
        log_every=1,
        resume_from=str(resume_candidate["model_path"]) if resume_candidate else None,
        auto_resume=resume_candidate is None,
        save_on_interrupt=True,
        stage=args.stage,
        stage_schedule=None,
        optimizer="adamw",
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.gradient_checkpointing,
        num_threads=args.threads,
        num_workers=0,
    )

    print("Starting real LoRA/router training...", flush=True)
    train_result = train(
        model,
        train_loader,
        val_loader,
        train_config,
        device=torch.device("cpu"),
        rank=0,
    )
    model.reset_router_counters()
    val_after = evaluate(model, val_loader, eval_cfg, torch.device("cpu"), args.eval_steps)
    model.reset_router_counters()
    router_after = router_utilization(model, first_val_input)
    behavior_after = (
        {} if args.skip_behavior else _behavior_suite(model, tokenizer, tokenizer_path)
    )
    updates = summarize_parameter_updates(trainable_before, model)
    history = train_result.get("history", [])
    train_loss_last = (
        history[-1].get("loss") if history and isinstance(history[-1], dict) else None
    )

    training_summary: Dict[str, Any] = {
        "run_started_utc": started_utc.isoformat(),
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": (
            base_conversion_report.get("checkpoint") or {}
        ).get("sha256"),
        "base_source_weights_sha256": (
            base_conversion_report.get("source") or {}
        ).get("weights_sha256"),
        "output_dir": str(output_dir),
        "export_dir": str(export_dir),
        "data": data_report,
        "train_loss_last": train_loss_last,
        "training": {
            "objective": "assistant-token-only masked cross-entropy + MoE load-balancing aux loss",
            "stage": args.stage,
            "max_steps": args.max_steps,
            "start_step": train_result.get("start_step", 0),
            "final_step": train_result.get("final_step", 0),
            "steps_completed": train_result.get("steps_completed", 0),
            "interrupted": train_result.get("interrupted", False),
            "history": train_result.get("history", []),
        },
        "lora": lora_report,
        "trainable_parameters": stage_report,
        "parameter_updates": updates,
        "evaluation": {
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "windows": args.eval_steps,
            "before": val_before,
            "after": val_after,
        },
        "router_utilization": {
            "input": "first deterministic real validation window",
            "before": router_before,
            "after": router_after,
        },
        "behavior": {
            "before": behavior_before,
            "after": behavior_after,
            "skipped": args.skip_behavior,
        },
        "memory": memory_snapshot(),
        "wall_seconds": round(time.time() - started, 3),
        "threads": args.threads,
        "seed": args.seed,
    }
    _write_json(output_dir / "training_report.json", training_summary)
    print(
        f"Training report written: {output_dir / 'training_report.json'}",
        flush=True,
    )
    print(
        f"Measured val loss before={val_before['val_loss']:.6f} "
        f"after={val_after['val_loss']:.6f}",
        flush=True,
    )

    if args.skip_export:
        print("--skip-export set; serving checkpoint not written", flush=True)
        return 0

    export_path = export_dir / "model.safetensors"
    if export_path.exists() and not args.overwrite_export:
        print(
            f"Refusing to overwrite existing serving checkpoint: {export_path}. "
            "Use --overwrite-export only after deliberate inspection.",
            flush=True,
        )
        return 2

    print(f"Merging LoRA and exporting clean serving checkpoint: {export_dir}", flush=True)
    export_report = export_trained_serving_checkpoint(
        model,
        config,
        base_checkpoint_dir,
        training_summary,
        export_dir,
        base_metadata=base_metadata,
        base_conversion_report=base_conversion_report,
        overwrite=args.overwrite_export,
    )
    print(
        f"Exported {export_report['parameter_count'] / 1e6:.3f}M params; "
        f"sha256={export_report['checkpoint_sha256']}; "
        f"integrity_passed={export_report['integrity_verification'].get('passed')}",
        flush=True,
    )
    print(
        f"Serving checkpoint: {export_report['checkpoint_path']} "
        f"({export_report['checkpoint_size_bytes']} bytes)",
        flush=True,
    )
    training_summary["export"] = export_report
    training_summary["memory_after_export"] = memory_snapshot()
    _write_json(output_dir / "training_report.json", training_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
