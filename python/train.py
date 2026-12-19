#!/usr/bin/env python3
"""
KS AMC V1 Looping Flash Training Script

Usage:
    python train.py --config configs/small.yaml
    torchrun --nproc_per_node=8 python train.py --config configs/small.yaml
"""

import os
import sys
import argparse
from pathlib import Path

# Add python to path
sys.path.insert(0, str(Path(__file__).parent / "python"))

# Configure OpenMP/MKL thread environment before importing PyTorch.
from ks_loopmoe.cpu import configure_cpu_threads, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
import torch.distributed as dist

from ks_loopmoe.config import KSAMCV1Config, get_config
from ks_loopmoe.model import KSAMCV1Model, create_model
from ks_loopmoe.training import (
    TrainingConfig,
    create_dataloaders,
    train,
    save_checkpoint,
    load_checkpoint,
)
from ks_loopmoe.data import create_dataloader


def setup_distributed() -> tuple[int, int, torch.device]:
    """Initialize distributed training."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    return rank, world_size, device


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description="Train KS AMC V1 Looping Flash")
    parser.add_argument("--config", type=str, default="small", help="Config name or path to YAML")
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--mixed-precision", type=str, choices=["fp32", "bf16", "fp16"], default=None)
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name")
    parser.add_argument("--wandb-run", type=str, default=None, help="W&B run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (OMP/MKL/PyTorch)")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_cpu_threads(args.threads)
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Setup distributed
    rank, world_size, device = setup_distributed()
    is_main = rank == 0
    
    if is_main:
        print(f"KS AMC V1 Looping Flash Training")
        print(f"  Device: {device}")
        print(f"  Rank: {rank}/{world_size}")
        print(f"  Torch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name()}")
    
    try:
        # Load model config
        if args.config.endswith(".yaml") or args.config.endswith(".yml"):
            model_config = KSAMCV1Config.from_yaml(args.config)
        else:
            model_config = get_config(args.config)
        
        if is_main:
            print(f"\nModel Config:")
            print(f"  Hidden: {model_config.hidden_size}")
            print(f"  Heads: {model_config.num_attention_heads}")
            print(f"  Prefix/Recurrent/Suffix: {model_config.num_prefix_blocks}/{model_config.num_recurrent_blocks}/{model_config.num_suffix_blocks}")
            print(f"  Iterations: {model_config.num_recurrent_iterations}")
            print(f"  Experts: {model_config.num_routed_experts} routed + {model_config.num_shared_experts} shared")
            print(f"  Top-K: {model_config.top_k}")
            print(f"  Vocab: {model_config.vocab_size}")
            print(f"  Seq Len: {model_config.max_sequence_length}")
            print(f"  Est. Params: {model_config.num_parameters_estimate / 1e6:.1f}M")
        
        # Create model
        model = create_model(model_config, device)
        
        if is_main:
            actual_params = model.num_parameters()
            print(f"\nActual Parameters: {actual_params / 1e6:.2f}M")
            for k, v in model.num_parameters_by_type().items():
                print(f"  {k}: {v / 1e6:.2f}M")
        
        # Training config
        train_config = TrainingConfig(
            batch_size=args.batch_size or 32,
            sequence_length=model_config.max_sequence_length,
            mixed_precision=args.mixed_precision or model_config.compute_dtype,
            checkpoint_dir=args.checkpoint_dir,
            train_data_dir=str(Path(args.data_dir) / "train"),
            val_data_dir=str(Path(args.data_dir) / "val"),
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run,
            resume_from=args.resume,
            num_threads=args.threads,
        )
        
        if args.max_steps:
            train_config.max_steps = args.max_steps
        if args.lr:
            train_config.learning_rate = args.lr
        
        if is_main:
            print(f"\nTraining Config:")
            print(f"  Batch size: {train_config.batch_size} (per device)")
            print(f"  Grad accum: {train_config.gradient_accumulation_steps}")
            print(f"  Effective batch: {train_config.effective_batch_size}")
            print(f"  Tokens/step: {train_config.tokens_per_step:,}")
            print(f"  Max steps: {train_config.max_steps}")
            print(f"  LR: {train_config.learning_rate}")
            print(f"  Precision: {train_config.mixed_precision}")
        
        # Create dataloaders
        train_loader, val_loader = create_dataloaders(train_config)
        
        if is_main:
            print(f"\nDataLoaders created")
            print(f"  Train: {train_config.train_data_dir}")
            print(f"  Val: {train_config.val_data_dir}")
        
        # Train
        train(model, train_loader, val_loader, train_config, device, rank)
        
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()