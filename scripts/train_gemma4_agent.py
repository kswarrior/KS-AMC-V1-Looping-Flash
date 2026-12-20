#!/usr/bin/env python3
"""Real bounded-memory training of the Gemma-4-derived KS AMC LoopMoE model.

All pretrained weights stay frozen and are streamed block-by-block; only the
new components (routers, recurrent loop gates, optional expert LoRA deltas)
are trained on the repository's real code/text corpus.  The run is resumable,
writes honest training/validation reports, and can export a small serving
overlay that leaves the 19.3 GB base checkpoint untouched.

Example:
    python scripts/train_gemma4_agent.py \
        --checkpoint checkpoints/ks_amc_flash_gemma4_maq \
        --output-dir checkpoints/ks_amc_flash_gemma4_maq_agent_train \
        --export-dir checkpoints/ks_amc_flash_gemma4_maq_agent_serving \
        --max-steps 24 --sequence-length 96 --lora-rank 8 --threads 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from ks_loopmoe.cpu import set_cpu_env  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/ks_amc_flash_gemma4_maq")
    parser.add_argument("--output-dir", default="checkpoints/ks_amc_flash_gemma4_maq_agent_train")
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Optional directory for serving_overlay.json + trainable state export",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export an existing training output directory without training",
    )
    parser.add_argument(
        "--allow-unpassed-export",
        action="store_true",
        help="Allow exporting a training state whose report did not pass",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--sequence-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--aux-loss-coef", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--val-windows", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-corpus-mb", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--no-cache-recurrent",
        action="store_true",
        help="Disable the 7 GB recurrent-block RAM cache (strict streaming)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_cpu_env(args.threads)
    from ks_loopmoe.gemma4_training import (
        Gemma4TrainingConfig,
        export_serving_overlay,
        train_gemma4,
    )

    if args.export_only:
        if not args.export_dir:
            raise SystemExit("--export-only requires --export-dir")
        overlay = export_serving_overlay(
            args.output_dir,
            args.export_dir,
            checkpoint_dir=args.checkpoint,
            allow_unpassed=args.allow_unpassed_export,
        )
        print(json.dumps({"exported": True, "overlay": overlay}, indent=2))
        return 0

    config = Gemma4TrainingConfig(
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        aux_loss_coef=args.aux_loss_coef,
        lora_rank=args.lora_rank,
        val_windows=args.val_windows,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
        threads=args.threads,
        max_corpus_bytes=(args.max_corpus_mb * 1024 * 1024) if args.max_corpus_mb else None,
        cache_recurrent_blocks=not args.no_cache_recurrent,
    )
    report = train_gemma4(
        args.checkpoint, args.output_dir, args.data_dir, config, resume=not args.no_resume
    )
    training = report["training"]
    summary = {
        "passed": report["passed"],
        "status": report.get("status"),
        "checks": report.get("checks"),
        "final_step": training["final_step"],
        "trainable_parameters": training["trainable_parameters"],
        "loss_first": training["history"][0]["loss"] if training["history"] else None,
        "loss_last": training["history"][-1]["loss"] if training["history"] else None,
        "val_before": training["evaluation"]["before"],
        "val_after": training["evaluation"]["after"],
        "total_time_seconds": training["total_time_seconds"],
        "session_time_seconds": training["session_time_seconds"],
    }
    if args.export_dir:
        overlay = export_serving_overlay(
            args.output_dir,
            args.export_dir,
            checkpoint_dir=args.checkpoint,
            allow_unpassed=args.allow_unpassed_export,
        )
        summary["export"] = {
            "export_dir": str(Path(args.export_dir)),
            "format": overlay["format"],
            "lora_rank": overlay["lora_rank"],
            "trainable_state_sha256": overlay["trainable_state_sha256"],
            "base_checkpoint_sha256": overlay["base_checkpoint_sha256"],
            "training": overlay["training"],
        }
    print(json.dumps(summary, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
