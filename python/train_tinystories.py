#!/usr/bin/env python3
"""
Train tiny KS AMC V1 Looping Flash model on tokenized TinyStories shards (CPU-friendly).
"""

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

# Configure OpenMP/MKL thread environment before importing PyTorch.
from ks_loopmoe.cpu import configure_cpu_threads, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
import torch.nn.functional as F

from ks_loopmoe.config import KSAMCV1Config
from ks_loopmoe.model import create_model


def load_shard_tokens(directory):
    directory = Path(directory)
    shard_files = sorted(directory.glob("shard_*.bin"))
    if not shard_files:
        raise ValueError(f"No shards in {directory}")

    chunks = []
    seq_len = None
    vocab_size = None
    for f in shard_files:
        with open(f, "rb") as fh:
            header = fh.read(64)
            if header[:9] != b"KSLOOPMOE":
                raise ValueError(f"Bad shard magic: {f}")
            _, num_sequences, sl, vs, _, _, _ = struct.unpack("<IQIIIII", header[9:41])
            if seq_len is None:
                seq_len, vocab_size = sl, vs
            elif sl != seq_len or vs != vocab_size:
                raise ValueError(f"Mismatched shard metadata: {f}")
            tokens = torch.frombuffer(bytearray(fh.read()), dtype=torch.int32).clone()
            chunks.append(tokens)
    all_tokens = torch.cat(chunks).to(torch.long)
    expected = sum(1 for _ in shard_files)  # placeholder
    n_seq = all_tokens.numel() // seq_len
    sequences = all_tokens[: n_seq * seq_len].view(n_seq, seq_len)
    return sequences, seq_len, vocab_size


def lr_for_step(step, max_steps, warmup_steps, base_lr, min_lr_ratio=0.1):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * min_lr_ratio
    return min_lr + (base_lr - min_lr) * cosine


@torch.no_grad()
def evaluate(model, val_sequences, batch_size, device, max_batches=8):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n = min(max_batches, max(1, val_sequences.size(0) // batch_size))
    for i in range(n):
        seq = val_sequences[i * batch_size:(i + 1) * batch_size].to(device)
        x = seq[:, :-1]
        y = seq[:, 1:]
        out = model(x, return_aux_loss=False)
        loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), y.reshape(-1))
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    model.train()
    avg = total_loss / max(1, total_tokens)
    return avg, math.exp(min(avg, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tiny_tinystories.yaml")
    parser.add_argument("--data-dir", default="data/english/processed")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--checkpoint-name", default="ks_amc_tinystories.pt")
    parser.add_argument("--steps", type=int, default=200, help="Number of additional optimizer steps to run")
    parser.add_argument("--max-steps", type=int, default=4000, help="Total steps for LR cosine schedule")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    cfg = KSAMCV1Config.from_yaml(args.config)
    checkpoints = Path(args.checkpoint_dir)
    checkpoints.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoints / args.checkpoint_name
    optimizer_path = checkpoints / (Path(args.checkpoint_name).stem + "_optim.pt")

    model = create_model(cfg, device=device)
    print(f"Model parameters: {model.num_parameters() / 1e6:.2f}M", flush=True)

    train_sequences, seq_len, vocab_size = load_shard_tokens(Path(args.data_dir) / "train")
    val_sequences, _, _ = load_shard_tokens(Path(args.data_dir) / "val")
    print(f"Data: train {tuple(train_sequences.shape)}, val {tuple(val_sequences.shape)}, "
          f"seq_len={seq_len}, vocab={vocab_size}", flush=True)

    # Fixed deterministic shuffle over all training sequences (one epoch range).
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(train_sequences.size(0), generator=g)
    # Keep only complete batches.
    usable = (train_sequences.size(0) // args.batch_size) * args.batch_size
    perm = perm[:usable]

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in name or "norm" in name or "emb" in name or "router" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    start_step = 0
    if args.resume or latest_path.exists():
        resume_path = Path(args.resume) if args.resume else latest_path
        if resume_path.exists():
            print(f"Resuming from {resume_path}", flush=True)
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            start_step = int(ckpt.get("step", 0))
            if optimizer_path.exists():
                try:
                    op = torch.load(optimizer_path, map_location=device, weights_only=False)
                    # Adjust LR in optimizer state to current schedule on next step anyway.
                    optimizer.load_state_dict(op["optimizer"])
                    print(f"Loaded optimizer state (step {start_step})", flush=True)
                except Exception as e:
                    print(f"Could not load optimizer state: {e}", flush=True)

    model.train()
    run_start = time.time()
    last_loss = None

    for local_i in range(args.steps):
        step = start_step + local_i
        t0 = time.time()

        idx_base = (step * args.batch_size) % usable
        if idx_base + args.batch_size <= usable:
            batch_idx = perm[idx_base:idx_base + args.batch_size]
        else:
            # Wrap across end of permutation.
            need = args.batch_size - (usable - idx_base)
            batch_idx = torch.cat([perm[idx_base:], perm[:need]])

        seq = train_sequences[batch_idx]
        x = seq[:, :-1].to(device)
        y = seq[:, 1:].to(device)

        lr = lr_for_step(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        out = model(x, return_aux_loss=False)
        loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        last_loss = loss.item()

        now_step = step + 1
        if now_step % args.log_every == 0 or local_i == 0:
            dt = time.time() - t0
            tok_s = (args.batch_size * (seq_len - 1)) / max(dt, 1e-6)
            print(f"step {now_step:5d}/{args.max_steps} | loss {loss.item():.4f} | "
                  f"lr {lr:.2e} | grad {grad_norm.item():.2f} | "
                  f"dt {dt:.3f}s | {tok_s:.0f} tok/s", flush=True)

        if now_step % args.eval_every == 0:
            vl, vp = evaluate(model, val_sequences, args.batch_size, device)
            print(f"  eval step {now_step}: val_loss {vl:.4f} | ppl {vp:.2f}", flush=True)

        if now_step % args.save_every == 0 or local_i == args.steps - 1:
            ckpt = {
                "model": model.state_dict(),
                "model_config": cfg.to_dict(),
                "step": now_step,
                "metrics": {"loss": last_loss},
            }
            tmp = latest_path.with_suffix(".tmp")
            torch.save(ckpt, tmp)
            tmp.replace(latest_path)
            torch.save({"optimizer": optimizer.state_dict(), "step": now_step}, optimizer_path)
            print(f"  saved checkpoint: {latest_path} (step {now_step})", flush=True)

    elapsed = time.time() - run_start
    final_step = start_step + args.steps
    print(f"Finished {args.steps} steps in {elapsed:.1f}s (total step {final_step}), last loss {last_loss}", flush=True)


if __name__ == "__main__":
    main()
