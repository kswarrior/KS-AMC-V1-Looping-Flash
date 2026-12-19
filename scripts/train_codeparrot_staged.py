#!/usr/bin/env python3
"""CPU staged training / recovery smoke workflow for KS AMC Flash.

Loads the converted CodeParrot safetensors checkpoint, freezes pretrained
weights, and trains newly added components first (router/residual/LoRA), then
optionally unfreezes experts/attention via a stage schedule.  Training
checkpoints are written in safetensors with automatic recovery.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.cpu import configure_cpu_threads, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
from torch.utils.data import DataLoader, IterableDataset

from ks_loopmoe.inference import load_checkpoint
from ks_loopmoe.optimizations import configure_trainable_parameters
from ks_loopmoe.training import (
    TrainingConfig,
    configure_trainable_parameters as _cfg_trainable,
    train,
)


class SyntheticTokenDataset(IterableDataset):
    """Deterministic random token stream for CPU smoke / recovery tests."""

    def __init__(self, vocab_size: int, sequence_length: int, batches: int, batch_size: int, seed: int = 42):
        self.vocab_size = int(vocab_size)
        self.sequence_length = int(sequence_length)
        self.batches = int(batches)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        for _ in range(self.batches):
            for _ in range(self.batch_size):
                g = torch.Generator().manual_seed(self.seed)
                tokens = torch.randint(
                    0,
                    self.vocab_size,
                    (self.sequence_length + 1,),
                    generator=g,
                    dtype=torch.long,
                )
                yield tokens[:-1], tokens[1:]


def parse_stage_plan(plan: Optional[str]) -> Optional[dict]:
    if not plan:
        return None
    schedule = {}
    for item in plan.split(","):
        if not item.strip():
            continue
        stage, end_step = item.split(":", 1)
        schedule[stage.strip()] = int(end_step)
    return schedule or None


def main():
    parser = argparse.ArgumentParser(
        description="Staged frozen-pretrained training for converted KS AMC Flash"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "model.safetensors"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot_staged"),
    )
    parser.add_argument("--resume", default=None, help="Explicit training checkpoint/dir to resume")
    parser.add_argument("--stage", default="new", help="new, experts, attention, or full")
    parser.add_argument(
        "--stage-plan",
        default=None,
        help='Cumulative schedule, e.g. "new:2,experts:3" (full after last end step)',
    )
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=1000000)
    parser.add_argument("--eval-steps", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--keep-last-n", type=int, default=3)
    parser.add_argument("--optimizer", choices=["adamw", "galore"], default="adamw")
    parser.add_argument("--galore-rank", type=int, default=16)
    parser.add_argument("--galore-update-proj-gap", type=int, default=50)
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    torch.manual_seed(args.seed)
    t0 = time.time()

    model, config, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    print(
        f"Loaded {ckpt.get('identity', {}).get('full_name')} from {args.checkpoint} "
        f"({ckpt.get('checkpoint_format')})",
        flush=True,
    )
    model.train()

    schedule = parse_stage_plan(args.stage_plan)
    if args.gradient_checkpointing:
        model.gradient_checkpointing = True

    train_config = TrainingConfig(
        learning_rate=args.learning_rate,
        warmup_steps=min(10, max(1, args.max_steps // 2)),
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="fp32",
        save_every=args.save_every,
        keep_last_n=args.keep_last_n,
        checkpoint_dir=args.output_dir,
        eval_every=args.eval_every,
        eval_steps=args.eval_steps,
        log_every=args.log_every,
        resume_from=args.resume,
        auto_resume=True,
        save_on_interrupt=True,
        stage=args.stage,
        stage_schedule=schedule,
        optimizer=args.optimizer,
        galore_rank=args.galore_rank,
        galore_update_proj_gap=args.galore_update_proj_gap,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.gradient_checkpointing if args.gradient_checkpointing else None,
        num_threads=args.threads,
        num_workers=0,
    )

    # If generation is requested via LoRA, train() injects adapters before
    # resume/optimizer creation so checkpoint keys line up.
    train_batches = max(
        1,
        (max(args.max_steps, 0) * args.gradient_accumulation_steps + args.batch_size - 1)
        // args.batch_size
        + 1,
    )
    train_dataset = SyntheticTokenDataset(
        config.vocab_size,
        args.sequence_length,
        batches=train_batches,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    val_dataset = SyntheticTokenDataset(
        config.vocab_size,
        args.sequence_length,
        batches=max(1, args.eval_steps),
        batch_size=args.batch_size,
        seed=args.seed + 1,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=0)

    train(
        model,
        train_loader,
        val_loader,
        train_config,
        device=torch.device("cpu"),
        rank=0,
    )
    print(
        f"Staged run finished in {time.time() - t0:.1f}s. "
        f"Checkpoint dir: {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
