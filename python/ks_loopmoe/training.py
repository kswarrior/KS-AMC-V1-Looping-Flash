"""
Training utilities for KS AMC V1 Looping Flash.
"""

import os
import math
import re
import signal
import time
import json
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Iterator, Tuple, List
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset
from torch.amp import GradScaler, autocast

from .checkpoint import (
    INTEGRITY_NAME,
    SAFETENSORS_NAME,
    compute_file_sha256,
    load_model_state_safetensors,
    pack_state_to_safetensors,
    resolve_checkpoint_path,
    save_model_safetensors,
    unpack_state_from_safetensors,
)
from .cpu import configure_cpu_threads
from .model import KSAMCV1Model, KSAMCV1Output
from .config import KSAMCV1Config
from .optimizations import (
    GaLoreAdamW,
    configure_trainable_parameters,
    inject_lora,
)


@dataclass
class TrainingConfig:
    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Schedule
    warmup_steps: int = 1000
    max_steps: int = 100000
    min_lr_ratio: float = 0.1
    
    # Batch
    batch_size: int = 32  # per device
    sequence_length: int = 2048
    gradient_accumulation_steps: int = 1
    
    # Precision
    mixed_precision: str = "bf16"  # "fp32", "bf16", "fp16"
    
    # Checkpointing
    save_every: int = 1000
    keep_last_n: int = 3
    checkpoint_dir: str = "./checkpoints"
    
    # Evaluation
    eval_every: int = 500
    eval_steps: int = 100
    
    # Logging
    log_every: int = 10
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    
    # Resume / recovery
    resume_from: Optional[str] = None
    auto_resume: bool = True
    save_on_interrupt: bool = True

    # Staged training (new components first, then experts/attention, then full)
    stage: str = "full"
    # Optional cumulative schedule mapping stage -> exclusive end step, e.g.
    # {"new": 100, "experts": 500}; after the last entry the stage is "full".
    stage_schedule: Optional[Dict[str, int]] = None

    # Optimizer / memory optimizations
    optimizer: str = "adamw"  # "adamw" or "galore"
    galore_rank: int = 16
    galore_update_proj_gap: int = 50
    galore_scale: float = 0.25
    lora_rank: int = 0
    lora_alpha: float = 16.0
    gradient_checkpointing: Optional[bool] = None
    num_threads: int = 4
    
    # Data
    train_data_dir: str = "./data/train"
    val_data_dir: str = "./data/val"
    num_workers: int = 4
    
    def __post_init__(self):
        self.effective_batch_size = self.batch_size * self.gradient_accumulation_steps
        self.tokens_per_step = self.effective_batch_size * self.sequence_length


class ShardedDataset(IterableDataset):
    """Load sharded binary dataset created by Rust data engine."""
    
    def __init__(
        self,
        data_dir: str,
        sequence_length: int,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.seed = seed
        
        # Find shard files
        self.shard_files = sorted(self.data_dir.glob("shard_*.bin"))
        if not self.shard_files:
            raise ValueError(f"No shard files found in {data_dir}")
        
        # Load metadata from first shard
        self._load_metadata()
    
    def _load_metadata(self):
        """Read header from first shard."""
        import struct
        with open(self.shard_files[0], "rb") as f:
            header = f.read(64)
            magic, version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags = struct.unpack(
                "<8sIQIIIHH", header[:32]
            )
            self.vocab_size = vocab_size
            self.num_sequences_per_shard = num_sequences
    
    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        # Determine shard assignment for this rank
        shards_per_rank = len(self.shard_files) // self.world_size
        start_shard = self.rank * shards_per_rank
        end_shard = start_shard + shards_per_rank if self.rank < self.world_size - 1 else len(self.shard_files)
        
        my_shards = self.shard_files[start_shard:end_shard]
        
        if self.shuffle:
            # Deterministic shuffle per epoch
            g = torch.Generator()
            g.manual_seed(self.seed)
            my_shards = [my_shards[i] for i in torch.randperm(len(my_shards), generator=g).tolist()]
        
        for shard_file in my_shards:
            yield from self._iter_shard(shard_file)
    
    def _iter_shard(self, shard_file: Path) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Iterate over sequences in a shard."""
        import struct
        import mmap
        
        with open(shard_file, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            
            # Read header
            header = mm[:64]
            magic, version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags = struct.unpack(
                "<8sIQIIIHH", header[:32]
            )
            
            # Data starts after header
            data_start = 64
            tokens_per_seq = seq_len
            bytes_per_seq = tokens_per_seq * 4  # u32
            
            # Iterate sequences
            for seq_idx in range(num_sequences):
                offset = data_start + seq_idx * bytes_per_seq
                token_bytes = mm[offset:offset + bytes_per_seq]
                
                # Convert to tensor
                tokens = torch.frombuffer(token_bytes, dtype=torch.int32).clone()
                tokens = tokens.to(torch.long)
                
                # Create input/target (shifted by 1)
                input_ids = tokens[:-1]
                target_ids = tokens[1:]
                
                yield input_ids, target_ids


def create_dataloaders(config: TrainingConfig) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    
    # Get distributed info
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    train_dataset = ShardedDataset(
        config.train_data_dir,
        config.sequence_length,
        rank=rank,
        world_size=world_size,
        shuffle=True,
    )
    
    val_dataset = ShardedDataset(
        config.val_data_dir,
        config.sequence_length,
        rank=rank,
        world_size=world_size,
        shuffle=False,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    
    return train_loader, val_loader


def get_lr_schedule(
    step: int,
    config: TrainingConfig,
) -> float:
    """Cosine learning rate schedule with warmup."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    
    if step >= config.max_steps:
        return config.learning_rate * config.min_lr_ratio
    
    # Cosine decay
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
    lr = config.learning_rate * config.min_lr_ratio + (config.learning_rate - config.learning_rate * config.min_lr_ratio) * cosine_decay
    return lr


def create_optimizer(
    model: KSAMCV1Model,
    config: TrainingConfig,
    *,
    include_frozen: bool = False,
) -> torch.optim.Optimizer:
    """Create optimizer with parameter groups.

    ``include_frozen=True`` registers all parameters up front so a staged
    training schedule can unfreeze groups without recreating the optimizer;
    optimizer state is still allocated lazily by Adam/GaLore only for params
    that receive gradients.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not include_frozen and not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "emb" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": config.weight_decay})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    optimizer_name = str(getattr(config, "optimizer", "adamw")).lower()
    if optimizer_name in ("galore", "galore_adamw"):
        return GaLoreAdamW(
            param_groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
            rank=config.galore_rank,
            update_proj_gap=config.galore_update_proj_gap,
            scale=config.galore_scale,
        )
    if optimizer_name != "adamw":
        raise ValueError(f"Unknown optimizer: {config.optimizer}")

    # AdamW on CPU: do not pass fused=True (unsupported on CPU in many builds).
    return torch.optim.AdamW(
        param_groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
    )


def train_step(
    model: KSAMCV1Model,
    batch: Tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    config: TrainingConfig,
    step: int,
    device: torch.device,
    accumulation_step: int = 0,
) -> Dict[str, float]:
    """Single training step."""
    
    input_ids, target_ids = batch
    input_ids = input_ids.to(device, non_blocking=True)
    target_ids = target_ids.to(device, non_blocking=True)
    
    # Mixed precision context
    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    with autocast(device_type=device.type, dtype=dtype, enabled=config.mixed_precision != "fp32"):
        outputs: KSAMCV1Output = model(
            input_ids,
            return_aux_loss=True,
            return_router_logits=False,
        )
        
        # Compute loss
        logits = outputs.logits  # [batch, seq, vocab]
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target_ids.view(-1),
            ignore_index=-1,
        )
        
        # Add aux loss
        if outputs.aux_loss is not None:
            loss = loss + outputs.aux_loss
        
        # Scale for gradient accumulation
        loss = loss / config.gradient_accumulation_steps
    
    # Backward
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    
    metrics = {"loss": loss.item() * config.gradient_accumulation_steps}
    if outputs.aux_loss is not None:
        metrics["aux_loss"] = outputs.aux_loss.item()
    
    # Optimizer step (only on accumulation boundary)
    if (accumulation_step + 1) % config.gradient_accumulation_steps == 0:
        # Gradient clipping
        if scaler is not None:
            scaler.unscale_(optimizer)
        
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        metrics["grad_norm"] = grad_norm.item()
        
        # Step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        optimizer.zero_grad(set_to_none=True)
        
        # LR schedule
        lr = get_lr_schedule(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        metrics["lr"] = lr
    
    return metrics


@torch.no_grad()
def evaluate(
    model: KSAMCV1Model,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluation loop."""
    model.eval()
    
    total_loss = 0.0
    total_tokens = 0
    total_aux_loss = 0.0
    steps = 0
    
    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    for batch in val_loader:
        input_ids, target_ids = batch
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)
        
        with autocast(device_type=device.type, dtype=dtype, enabled=config.mixed_precision != "fp32"):
            outputs: KSAMCV1Output = model(
                input_ids,
                return_aux_loss=True,
            )
            
            loss = F.cross_entropy(
                outputs.logits.view(-1, outputs.logits.size(-1)),
                target_ids.view(-1),
                ignore_index=-1,
            )
            
            if outputs.aux_loss is not None:
                total_aux_loss += outputs.aux_loss.item() * input_ids.numel()
        
        total_loss += loss.item() * input_ids.numel()
        total_tokens += input_ids.numel()
        steps += 1
        
        if max_steps and steps >= max_steps:
            break
    
    model.train()
    
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    avg_aux = total_aux_loss / max(total_tokens, 1)
    
    return {
        "val_loss": avg_loss,
        "val_ppl": ppl,
        "val_aux_loss": avg_aux,
    }


def save_checkpoint(
    model: KSAMCV1Model,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    step: int,
    config: TrainingConfig,
    metrics: Dict[str, float],
    checkpoint_dir: Path,
) -> Path:
    """Save training checkpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model state
    model_path = checkpoint_dir / f"model_step_{step:08d}.pt"
    torch.save({
        "model": model.state_dict(),
        "config": asdict(config),
        "step": step,
        "metrics": metrics,
    }, model_path)
    
    # Save optimizer state
    optim_path = checkpoint_dir / f"optimizer_step_{step:08d}.pt"
    torch.save({
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "step": step,
    }, optim_path)
    
    # Save latest symlink
    latest_model = checkpoint_dir / "model_latest.pt"
    latest_optim = checkpoint_dir / "optimizer_latest.pt"
    try:
        latest_model.unlink()
    except FileNotFoundError:
        pass
    latest_model.symlink_to(model_path.name)
    try:
        latest_optim.unlink()
    except FileNotFoundError:
        pass
    latest_optim.symlink_to(optim_path.name)
    
    # Clean old checkpoints
    checkpoints = sorted(checkpoint_dir.glob("model_step_*.pt"))
    while len(checkpoints) > config.keep_last_n:
        old = checkpoints.pop(0)
        old.unlink()
        optim_old = checkpoint_dir / old.name.replace("model_", "optimizer_")
        if optim_old.exists():
            optim_old.unlink()
    
    return model_path


def load_checkpoint(
    checkpoint_path: Path,
    model: KSAMCV1Model,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, Dict[str, float]]:
    """Load training checkpoint."""
    if device is None:
        device = torch.device("cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    
    step = checkpoint.get("step", 0)
    metrics = checkpoint.get("metrics", {})
    
    if optimizer and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    
    if scaler and checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    
    return step, metrics


def train(
    model: KSAMCV1Model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    rank: int = 0,
) -> None:
    """Main training loop."""
    
    # Setup
    optimizer = create_optimizer(model, config)
    scaler = GradScaler() if config.mixed_precision == "fp16" else None
    
    # Resume if needed
    start_step = 0
    if config.resume_from:
        start_step, _ = load_checkpoint(
            Path(config.resume_from),
            model,
            optimizer,
            scaler,
            device,
        )
        print(f"Resumed from step {start_step}")
    
    # Wrap with DDP if distributed
    if dist.is_initialized():
        model = DDP(model, device_ids=[rank] if device.type == "cuda" else None)
    
    model.train()
    
    # Training loop
    step = start_step
    accumulation_step = 0
    epoch = 0
    
    print(f"Starting training from step {step}")
    print(f"Effective batch size: {config.effective_batch_size}")
    print(f"Tokens per step: {config.tokens_per_step:,}")
    
    while step < config.max_steps:
        epoch += 1
        
        for batch in train_loader:
            if step >= config.max_steps:
                break
            
            t0 = time.time()
            metrics = train_step(model, batch, optimizer, scaler, config, step, device, accumulation_step)
            dt = time.time() - t0
            
            accumulation_step += 1
            
            # Only step on accumulation boundary
            if accumulation_step % config.gradient_accumulation_steps == 0:
                step += 1
                
                # Logging
                if step % config.log_every == 0 and rank == 0:
                    tokens_per_sec = config.tokens_per_step / dt
                    print(
                        f"step {step:7d}/{config.max_steps} | "
                        f"loss: {metrics['loss']:.4f} | "
                        f"lr: {metrics.get('lr', 0):.2e} | "
                        f"dt: {dt*1000:.1f}ms | "
                        f"tok/s: {tokens_per_sec:,.0f}"
                    )
                
                # Evaluation
                if step % config.eval_every == 0 and rank == 0:
                    eval_metrics = evaluate(model, val_loader, config, device, config.eval_steps)
                    print(
                        f"  eval: loss={eval_metrics['val_loss']:.4f} "
                        f"ppl={eval_metrics['val_ppl']:.2f} "
                        f"aux={eval_metrics['val_aux_loss']:.6f}"
                    )
                
                # Checkpoint
                if step % config.save_every == 0 and rank == 0:
                    ckpt_dir = Path(config.checkpoint_dir)
                    save_checkpoint(model, optimizer, scaler, step, config, metrics, ckpt_dir)
                    print(f"  Saved checkpoint at step {step}")
    
    # Final checkpoint
    if rank == 0:
        ckpt_dir = Path(config.checkpoint_dir)
        save_checkpoint(model, optimizer, scaler, step, config, metrics, ckpt_dir)
        print(f"Training complete. Final checkpoint saved.")
    
    # Cleanup DDP
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    print("Training module loaded")