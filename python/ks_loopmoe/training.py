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


def unpack_batch(
    batch: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Unpack ``(input_ids, targets)`` or ``(input_ids, targets, mask)``.

    The optional boolean mask marks target positions included in the language
    modelling loss; masked-out (prompt) positions are ignored, while the MoE
    auxiliary load-balancing loss still sees the whole forward pass.
    """
    if not isinstance(batch, (tuple, list)):
        raise TypeError("Batch must be a tuple/list of tensors")
    if len(batch) == 2:
        input_ids, target_ids = batch
        return input_ids, target_ids, None
    if len(batch) == 3:
        input_ids, target_ids, label_mask = batch
        return input_ids, target_ids, label_mask
    raise ValueError(f"Expected batch of 2 or 3 tensors, got {len(batch)}")


def supervised_positions_and_labels(
    target_ids: torch.Tensor,
    label_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Return flattened supervised positions, shifted labels, and token count."""
    mask = label_mask.to(device=target_ids.device, dtype=torch.bool).reshape(-1)
    positions = torch.nonzero(mask, as_tuple=False).squeeze(1)
    labels = target_ids.reshape(-1).index_select(0, positions)
    return positions, labels, int(mask.sum().item())


def masked_lm_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    label_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """Token mean cross-entropy, optionally restricted to ``label_mask``."""
    vocab = logits.size(-1)
    if label_mask is None:
        labels = target_ids.reshape(-1)
        token_count = int(labels.numel())
    else:
        mask = label_mask.to(device=target_ids.device, dtype=torch.bool)
        labels = target_ids.masked_fill(~mask, -100).reshape(-1)
        token_count = int(mask.sum().item())
    if token_count <= 0:
        # Keep the graph connected so backward never sees a constant tensor.
        return logits.sum() * 0.0, 0
    loss = F.cross_entropy(
        logits.reshape(-1, vocab),
        labels,
        ignore_index=-100,
    )
    return loss, token_count


def train_step(
    model: KSAMCV1Model,
    batch: Tuple[torch.Tensor, ...],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    config: TrainingConfig,
    step: int,
    device: torch.device,
    accumulation_step: int = 0,
) -> Dict[str, float]:
    """Single training step (supports an optional assistant-token mask)."""
    
    input_ids, target_ids, label_mask = unpack_batch(batch)
    input_ids = input_ids.to(device, non_blocking=True)
    target_ids = target_ids.to(device, non_blocking=True)
    if label_mask is not None:
        label_mask = label_mask.to(device, non_blocking=True)
    if hasattr(model, "reset_router_counters"):
        model.reset_router_counters()
    
    # Mixed precision context
    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    with autocast(device_type=device.type, dtype=dtype, enabled=config.mixed_precision != "fp32"):
        if label_mask is not None:
            positions, labels, supervised_tokens = supervised_positions_and_labels(
                target_ids, label_mask
            )
            outputs: KSAMCV1Output = model(
                input_ids,
                return_aux_loss=True,
                return_router_logits=False,
                logits_positions=positions,
            )
            # Compute language-modelling loss only on supervised tokens.
            if supervised_tokens > 0:
                lm_loss = F.cross_entropy(outputs.logits, labels, ignore_index=-100)
            else:
                lm_loss = outputs.logits.sum() * 0.0
        else:
            outputs = model(
                input_ids,
                return_aux_loss=True,
                return_router_logits=False,
            )
            lm_loss, supervised_tokens = masked_lm_loss(outputs.logits, target_ids, None)
        loss = lm_loss
        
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
    
    metrics = {
        "loss": loss.item() * config.gradient_accumulation_steps,
        "lm_loss": lm_loss.item() if lm_loss.numel() else 0.0,
        "supervised_tokens": int(supervised_tokens),
    }
    if outputs.aux_loss is not None:
        metrics["aux_loss"] = outputs.aux_loss.item()
    
    # Optimizer step (only on accumulation boundary)
    if (accumulation_step + 1) % config.gradient_accumulation_steps == 0:
        # Gradient clipping
        if scaler is not None:
            scaler.unscale_(optimizer)
        
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        metrics["grad_norm"] = grad_norm.item()
        
        # Learning-rate schedule is applied before the update.
        lr = get_lr_schedule(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        metrics["lr"] = lr
        
        # Step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        
        optimizer.zero_grad(set_to_none=True)
    
    return metrics


@torch.no_grad()
def evaluate(
    model: KSAMCV1Model,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluation loop (supports an optional assistant-token mask)."""
    model.eval()
    if hasattr(model, "reset_router_counters"):
        model.reset_router_counters()
    
    total_loss = 0.0
    total_tokens = 0
    total_supervised = 0
    total_aux_loss = 0.0
    total_aux_weight = 0
    steps = 0
    
    dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16
    
    for batch in val_loader:
        input_ids, target_ids, label_mask = unpack_batch(batch)
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)
        if label_mask is not None:
            label_mask = label_mask.to(device, non_blocking=True)
        
        with autocast(device_type=device.type, dtype=dtype, enabled=config.mixed_precision != "fp32"):
            if label_mask is not None:
                positions, labels, supervised = supervised_positions_and_labels(
                    target_ids, label_mask
                )
                outputs = model(
                    input_ids,
                    return_aux_loss=True,
                    logits_positions=positions,
                )
                if supervised > 0:
                    loss = F.cross_entropy(outputs.logits, labels, ignore_index=-100)
                else:
                    loss = outputs.logits.sum() * 0.0
            else:
                outputs = model(
                    input_ids,
                    return_aux_loss=True,
                )
                loss, supervised = masked_lm_loss(
                    outputs.logits, target_ids, None
                )
            if outputs.aux_loss is not None:
                total_aux_loss += float(outputs.aux_loss.item()) * (
                    supervised if label_mask is not None else input_ids.numel()
                )
            total_aux_weight += (
                supervised if label_mask is not None else input_ids.numel()
            )
        
        # Weight each batch by its number of supervised tokens.
        total_loss += float(loss.item()) * supervised
        total_tokens += supervised
        total_supervised += supervised
        steps += 1
        
        if max_steps and steps >= max_steps:
            break
    
    model.train()
    
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20)) if total_tokens > 0 else float("inf")
    avg_aux = total_aux_loss / max(total_aux_weight, 1)
    
    return {
        "val_loss": avg_loss,
        "val_ppl": ppl,
        "val_aux_loss": avg_aux,
        "val_supervised_tokens": int(total_supervised),
    }


def _base_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _atomic_write_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _model_config_dict(model: nn.Module) -> Optional[Dict[str, Any]]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    return cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)


def _parse_model_step(path: Path) -> int:
    match = re.search(r"model_step_(\d+)\.safetensors$", path.name)
    return int(match.group(1)) if match else -1


def _step_paths(checkpoint_dir: Path, step: int) -> Tuple[Path, Path, Path, Path]:
    ckpt_dir = Path(checkpoint_dir)
    model_path = ckpt_dir / f"model_step_{step:08d}.safetensors"
    state_path = ckpt_dir / f"optimizer_step_{step:08d}.safetensors"
    json_path = ckpt_dir / f"training_state_step_{step:08d}.json"
    latest_path = ckpt_dir / "latest.json"
    return model_path, state_path, json_path, latest_path


def _symlink_latest(link_path: Path, target_name: str) -> None:
    try:
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(target_name)
    except OSError:
        # Symlinks are a convenience; latest.json remains the source of truth.
        pass


def save_checkpoint(
    model: KSAMCV1Model,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    step: int,
    config: TrainingConfig,
    metrics: Dict[str, float],
    checkpoint_dir: Path,
) -> Path:
    """Save a training checkpoint in safetensors with atomic recovery metadata.

    Files written:
      - ``model_step_XXXXXXXX.safetensors`` (model weights + embedded metadata)
      - ``optimizer_step_XXXXXXXX.safetensors`` (optimizer/scaler/RNG tensors)
      - ``training_state_step_XXXXXXXX.json`` (JSON skeleton + step/metrics)
      - ``latest.json`` (atomic pointer to the newest complete checkpoint)
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    base_model = _base_model(model)
    model_path, state_path, state_json_path, latest_path = _step_paths(checkpoint_dir, step)

    metadata = {
        "format": "ks_amc_v1_loopmoe",
        "identity": {
            "full_name": "KS AMC V1 Looping Flash",
            "ai_name": "KS AMC Flash",
        },
        "step": int(step),
        "metrics": metrics,
        "model_config": _model_config_dict(base_model),
        "training_config": asdict(config),
    }
    save_model_safetensors(base_model, model_path, metadata=metadata)
    model_sha256 = compute_file_sha256(model_path)

    state_object = {
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng_torch": torch.get_rng_state(),
    }
    skeleton = pack_state_to_safetensors(state_object, state_path)
    state_record = {
        "format": "ks_amc_v1_training_state",
        "step": int(step),
        "metrics": metrics,
        "model_config": _model_config_dict(base_model),
        "training_config": asdict(config),
        "model_file": model_path.name,
        "state_file": state_path.name,
        "model_sha256": model_sha256,
        "model_size_bytes": model_path.stat().st_size,
        "state_size_bytes": state_path.stat().st_size,
        "state_skeleton": skeleton,
    }
    _atomic_write_json_file(state_json_path, state_record)

    # Publish latest.json only after both data files and state JSON exist.
    latest_record = {
        "step": int(step),
        "model_file": model_path.name,
        "state_file": state_path.name,
        "state_json": state_json_path.name,
        "model_sha256": model_sha256,
        "metrics": metrics,
    }
    _atomic_write_json_file(latest_path, latest_record)
    _symlink_latest(checkpoint_dir / "model_latest.safetensors", model_path.name)
    _symlink_latest(checkpoint_dir / "optimizer_latest.safetensors", state_path.name)

    # Keep only the newest keep_last_n complete checkpoints.
    checkpoints = sorted(
        checkpoint_dir.glob("model_step_*.safetensors"),
        key=_parse_model_step,
    )
    keep = max(int(getattr(config, "keep_last_n", 3)), 1)
    while len(checkpoints) > keep:
        old_model = checkpoints.pop(0)
        old_step = _parse_model_step(old_model)
        if old_step == int(step):
            continue
        old_model_path, old_state_path, old_json_path, _ = _step_paths(checkpoint_dir, old_step)
        for p in (old_state_path, old_json_path, old_model_path):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return model_path


def _load_candidate(
    model_path: Path,
    *,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint file not found: {model_path}")
    checkpoint_dir = model_path.parent
    step = _parse_model_step(model_path)
    if step < 0:
        raise ValueError(f"Unrecognised model checkpoint filename: {model_path}")
    state_json_path = checkpoint_dir / f"training_state_step_{step:08d}.json"
    state_path = checkpoint_dir / f"optimizer_step_{step:08d}.safetensors"
    if not state_json_path.exists():
        raise FileNotFoundError(f"Missing training state JSON: {state_json_path}")
    with open(state_json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    declared_model = payload.get("model_file")
    if declared_model and (checkpoint_dir / declared_model).exists():
        model_path = checkpoint_dir / declared_model
    declared_state = payload.get("state_file")
    if declared_state and (checkpoint_dir / declared_state).exists():
        state_path = checkpoint_dir / declared_state
    if not state_path.exists():
        raise FileNotFoundError(f"Missing optimizer state safetensors: {state_path}")
    expected_size = payload.get("model_size_bytes")
    if expected_size is not None and model_path.stat().st_size != int(expected_size):
        raise ValueError(
            f"Incomplete checkpoint {model_path}: size {model_path.stat().st_size} != {expected_size}"
        )
    expected_sha = payload.get("model_sha256")
    if verify_checksum and expected_sha:
        actual_sha = compute_file_sha256(model_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Corrupt checkpoint {model_path}: SHA-256 {actual_sha} != {expected_sha}"
            )
    # Verify safetensors headers are readable without loading much data.
    from safetensors import safe_open

    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if not keys:
            raise ValueError(f"Empty model safetensors file: {model_path}")
    with safe_open(str(state_path), framework="pt", device="cpu") as f:
        _ = list(f.keys())
    return {
        "step": step,
        "model_path": str(model_path),
        "state_path": str(state_path),
        "state_json_path": str(state_json_path),
        "payload": payload,
    }


def find_latest_valid_checkpoint(
    checkpoint_dir: str | Path,
    *,
    verify_checksum: bool = True,
) -> Optional[Dict[str, Any]]:
    """Find the newest recoverable training checkpoint.

    If ``latest.json`` points at a missing/corrupt checkpoint, this falls back
    to scanning ``model_step_*.safetensors`` from newest to oldest and returns
    the first candidate whose metadata, checksum, and headers validate.
    """
    directory = Path(checkpoint_dir)
    if not directory.exists():
        return None
    errors: List[str] = []
    latest_path = directory / "latest.json"
    if latest_path.exists():
        try:
            with open(latest_path, "r", encoding="utf-8") as fh:
                latest = json.load(fh)
            model_file = latest.get("model_file")
            if model_file:
                candidate = _load_candidate(directory / model_file, verify_checksum=verify_checksum)
                return candidate
            raise ValueError("latest.json missing model_file")
        except Exception as exc:
            errors.append(f"latest.json invalid: {exc}")

    candidates = sorted(
        directory.glob("model_step_*.safetensors"),
        key=_parse_model_step,
        reverse=True,
    )
    for candidate_path in candidates:
        try:
            candidate = _load_candidate(candidate_path, verify_checksum=verify_checksum)
            if errors:
                candidate["recovery_notes"] = errors
            return candidate
        except Exception as exc:
            errors.append(f"{candidate_path.name}: {exc}")
    return None


def _resolve_training_checkpoint(
    checkpoint_path: Any,
    *,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    if isinstance(checkpoint_path, dict):
        return checkpoint_path
    path = Path(checkpoint_path)
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.is_dir():
        candidate = find_latest_valid_checkpoint(path, verify_checksum=verify_checksum)
        if candidate is None:
            raise FileNotFoundError(f"No valid training checkpoints found in {path}")
        return candidate
    if path.name == "latest.json":
        with open(path, "r", encoding="utf-8") as fh:
            latest = json.load(fh)
        return _load_candidate(path.parent / latest["model_file"], verify_checksum=verify_checksum)
    if path.name.startswith("training_state_step_") and path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return _load_candidate(
            path.parent / payload["model_file"], verify_checksum=verify_checksum
        )
    if path.suffix == ".safetensors":
        return _load_candidate(path, verify_checksum=verify_checksum)
    if path.suffix == ".pt":
        return {"legacy_pt": str(path), "step": -1, "payload": {}}
    raise ValueError(f"Unsupported training checkpoint path: {path}")


def load_checkpoint(
    checkpoint_path: Any,
    model: KSAMCV1Model,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, Dict[str, float]]:
    """Load a training checkpoint (safetensors or legacy .pt) into model/optimizer."""
    if device is None:
        device = torch.device("cpu")
    candidate = _resolve_training_checkpoint(checkpoint_path)

    if candidate.get("legacy_pt"):
        checkpoint = torch.load(candidate["legacy_pt"], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        return int(checkpoint.get("step", 0)), checkpoint.get("metrics", {})

    base_model = _base_model(model)
    load_report = load_model_state_safetensors(
        base_model,
        candidate["model_path"],
        verify_keys=True,
    )
    payload = candidate["payload"]
    state_object = unpack_state_from_safetensors(
        candidate["state_path"],
        payload["state_skeleton"],
    )
    if optimizer is not None and state_object.get("optimizer") is not None:
        optimizer.load_state_dict(state_object["optimizer"])
    if scaler is not None and state_object.get("scaler"):
        scaler.load_state_dict(state_object["scaler"])
    if device.type == "cpu" and state_object.get("rng_torch") is not None:
        try:
            torch.set_rng_state(state_object["rng_torch"].to(torch.uint8))
        except Exception:
            pass
    step = int(payload.get("step", candidate.get("step", 0)))
    metrics = payload.get("metrics", {})
    return step, metrics


def stage_for_step(config: TrainingConfig, step: int) -> str:
    """Resolve the active training stage for a given completed step."""
    schedule = getattr(config, "stage_schedule", None)
    if not schedule:
        return config.stage
    ordered = sorted(
        ((stage, int(end_step)) for stage, end_step in schedule.items()),
        key=lambda item: item[1],
    )
    for stage, end_step in ordered:
        if step < end_step:
            return stage
    return "full"


def train(
    model: KSAMCV1Model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    rank: int = 0,
) -> None:
    """Main training loop with staged freezing and automatic recovery."""
    if getattr(config, "num_threads", 0):
        try:
            configure_cpu_threads(config.num_threads)
        except Exception:
            pass

    base_model = _base_model(model)
    if config.gradient_checkpointing is not None:
        base_model.gradient_checkpointing = bool(config.gradient_checkpointing)

    if getattr(config, "lora_rank", 0) and not any(
        "lora_A" in name for name, _ in base_model.named_parameters()
    ):
        lora_report = inject_lora(
            base_model,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
        )
        if rank == 0:
            print(
                f"LoRA enabled: rank={config.lora_rank}, "
                f"{lora_report['replaced_linear_count']} modules, "
                f"{lora_report['lora_parameters'] / 1e6:.3f}M trainable adapter params"
            )

    include_frozen = bool(config.stage_schedule)
    current_stage = stage_for_step(config, 0)
    stage_report = configure_trainable_parameters(base_model, current_stage)
    if rank == 0:
        print(
            f"Training stage: {current_stage} | trainable "
            f"{stage_report['trainable_parameters'] / 1e6:.3f}M / "
            f"{stage_report['total_parameters'] / 1e6:.3f}M "
            f"({stage_report['trainable_percent']:.3f}%)"
        )

    optimizer = create_optimizer(base_model, config, include_frozen=include_frozen)
    scaler = GradScaler() if config.mixed_precision == "fp16" else None

    # Resume explicitly or automatically from the newest valid checkpoint.
    start_step = 0
    resume_source: Any = None
    if config.resume_from:
        resume_source = config.resume_from
    elif getattr(config, "auto_resume", True):
        candidate = find_latest_valid_checkpoint(
            Path(config.checkpoint_dir), verify_checksum=True
        )
        if candidate is not None:
            resume_source = candidate
            if rank == 0:
                print(
                    f"Auto-recovery: found checkpoint at step {candidate['step']} "
                    f"({candidate['model_path']})"
                )
                for note in candidate.get("recovery_notes", []):
                    print(f"  skipped invalid checkpoint: {note}")
    if resume_source is not None:
        start_step, _ = load_checkpoint(
            resume_source, base_model, optimizer, scaler, device
        )
        if rank == 0:
            print(f"Resumed from step {start_step}")
        desired_stage = stage_for_step(config, start_step)
        if desired_stage != current_stage:
            configure_trainable_parameters(base_model, desired_stage)
            current_stage = desired_stage

    # Wrap with DDP if distributed
    if dist.is_initialized():
        model = DDP(model, device_ids=[rank] if device.type == "cuda" else None)

    model.train()

    step = start_step
    accumulation_step = 0
    epoch = 0
    metrics: Dict[str, float] = {}
    has_new_work = False
    last_saved_step = start_step if resume_source is not None else None
    step_history: List[Dict[str, Any]] = []
    interrupted = False

    old_handlers: Dict[int, Any] = {}
    if config.save_on_interrupt and rank == 0:
        def _handle_signal(signum, frame):
            raise KeyboardInterrupt

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    print(f"Starting training from step {step}")
    print(f"Effective batch size: {config.effective_batch_size}")
    print(f"Tokens per step: {config.tokens_per_step:,}")

    try:
        while step < config.max_steps:
            epoch += 1
            for batch in train_loader:
                if step >= config.max_steps:
                    break

                desired_stage = stage_for_step(config, step)
                if desired_stage != current_stage:
                    stage_report = configure_trainable_parameters(
                        base_model, desired_stage
                    )
                    current_stage = desired_stage
                    if rank == 0:
                        print(
                            f"Stage transition at step {step}: {desired_stage} | "
                            f"trainable {stage_report['trainable_parameters'] / 1e6:.3f}M "
                            f"({stage_report['trainable_percent']:.3f}%)"
                        )

                t0 = time.time()
                metrics = train_step(
                    model,
                    batch,
                    optimizer,
                    scaler,
                    config,
                    step,
                    device,
                    accumulation_step,
                )
                dt = time.time() - t0
                accumulation_step += 1

                if accumulation_step % config.gradient_accumulation_steps == 0:
                    step += 1
                    has_new_work = True
                    if rank == 0:
                        history_entry = {
                            "step": int(step),
                            "stage": current_stage,
                            "seconds": round(dt, 3),
                        }
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                history_entry[key] = value
                        step_history.append(history_entry)

                    if step % config.log_every == 0 and rank == 0:
                        tokens_per_sec = config.tokens_per_step / max(dt, 1e-9)
                        print(
                            f"step {step:7d}/{config.max_steps} | "
                            f"stage: {current_stage} | "
                            f"loss: {metrics['loss']:.4f} | "
                            f"lr: {metrics.get('lr', 0):.2e} | "
                            f"dt: {dt*1000:.1f}ms | "
                            f"tok/s: {tokens_per_sec:,.0f}"
                        )

                    if step % config.eval_every == 0 and rank == 0 and val_loader is not None:
                        eval_metrics = evaluate(
                            model, val_loader, config, device, config.eval_steps
                        )
                        print(
                            f"  eval: loss={eval_metrics['val_loss']:.4f} "
                            f"ppl={eval_metrics['val_ppl']:.2f} "
                            f"aux={eval_metrics['val_aux_loss']:.6f}"
                        )

                    if step % config.save_every == 0 and rank == 0:
                        ckpt_dir = Path(config.checkpoint_dir)
                        save_checkpoint(model, optimizer, scaler, step, config, metrics, ckpt_dir)
                        last_saved_step = step
                        print(f"  Saved safetensors checkpoint at step {step}")

        if rank == 0 and has_new_work and last_saved_step != step:
            ckpt_dir = Path(config.checkpoint_dir)
            save_checkpoint(model, optimizer, scaler, step, config, metrics, ckpt_dir)
            last_saved_step = step
            print("Training complete. Final safetensors checkpoint saved.")
        elif rank == 0:
            print("Training complete.")

    except KeyboardInterrupt:
        interrupted = True
        print("\nTraining interrupted; saving recovery checkpoint...", flush=True)
        if (
            rank == 0
            and config.save_on_interrupt
            and has_new_work
            and last_saved_step != step
        ):
            try:
                save_checkpoint(
                    model,
                    optimizer,
                    scaler,
                    step,
                    config,
                    metrics,
                    Path(config.checkpoint_dir),
                )
                print(f"Recovery checkpoint saved at step {step}", flush=True)
            except Exception as exc:
                print(f"Failed to save recovery checkpoint: {exc}", flush=True)
    except BaseException:
        if (
            rank == 0
            and config.save_on_interrupt
            and has_new_work
            and last_saved_step != step
        ):
            try:
                save_checkpoint(
                    model,
                    optimizer,
                    scaler,
                    step,
                    config,
                    metrics,
                    Path(config.checkpoint_dir),
                )
                print(f"Emergency checkpoint saved at step {step}", flush=True)
            except Exception as exc:
                print(f"Failed to save emergency checkpoint: {exc}", flush=True)
        raise
    finally:
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        if dist.is_initialized():
            dist.destroy_process_group()
    return {
        "start_step": int(start_step),
        "final_step": int(step),
        "steps_completed": int(step - start_step),
        "interrupted": bool(interrupted),
        "history": step_history,
    }


if __name__ == "__main__":
    print("Training module loaded")
