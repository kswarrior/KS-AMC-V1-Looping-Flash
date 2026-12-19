#!/usr/bin/env python3
"""
CPU training test for KS AMC V1 Looping Flash.
Creates synthetic data and runs a few training steps to verify everything works.
"""

import os
import sys
import tempfile
from pathlib import Path
import torch
import torch.nn as nn

# Add python to path
sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "python")))

from ks_loopmoe.config import KSAMCV1Config, get_config
from ks_loopmoe.model import KSAMCV1Model, create_model
from ks_loopmoe.training import TrainingConfig, train_step, create_optimizer, get_lr_schedule
from ks_loopmoe.data import KSAMCV1Dataset
from torch.utils.data import DataLoader


def create_synthetic_data(data_dir: str, num_shards: int = 2, sequences_per_shard: int = 100, seq_len: int = 256, vocab_size: int = 32768):
    """Create synthetic binary shards for testing."""
    import struct
    
    os.makedirs(data_dir, exist_ok=True)
    
    MAGIC = b"KSLOOPMOE"
    VERSION = 1
    
    for shard_id in range(num_shards):
        shard_path = os.path.join(data_dir, f"shard_{shard_id:05d}.bin")
        mask_path = os.path.join(data_dir, f"mask_{shard_id:05d}.bin")
        docidx_path = os.path.join(data_dir, f"docidx_{shard_id:05d}.bin")
        
        with open(shard_path, "wb") as f, \
             open(mask_path, "wb") as mf, \
             open(docidx_path, "wb") as df:
            
            # Write header (must match Rust ShardHeader: 64 bytes)
            header = bytearray()
            header.extend(MAGIC)                    # 9 bytes
            header.extend(struct.pack("<I", VERSION))      # 4 bytes
            header.extend(struct.pack("<Q", sequences_per_shard))  # 8 bytes
            header.extend(struct.pack("<I", seq_len))       # 4 bytes
            header.extend(struct.pack("<I", vocab_size))    # 4 bytes
            header.extend(struct.pack("<I", num_shards))    # 4 bytes
            header.extend(struct.pack("<I", shard_id))      # 4 bytes (u32!)
            header.extend(struct.pack("<I", 0))             # 4 bytes (u32 flags!)
            header.extend(b"\x00" * 23)            # 23 bytes
            assert len(header) == 64, f"Header size: {len(header)}"
            f.write(header)
            
            # Generate random sequences
            for seq_idx in range(sequences_per_shard):
                # Random tokens (avoid 0 which is pad)
                tokens = torch.randint(1, vocab_size - 1, (seq_len,), dtype=torch.int32).numpy()
                f.write(tokens.tobytes())
                
                # All valid (no padding in synthetic data)
                mask = torch.ones(seq_len, dtype=torch.uint8).numpy()
                mf.write(mask.tobytes())
                
                # Document indices (all same doc for simplicity)
                docidx = torch.full((seq_len,), seq_idx, dtype=torch.int32).numpy()
                df.write(docidx.tobytes())
    
    print(f"Created {num_shards} synthetic shards in {data_dir}")
    print(f"  Sequences per shard: {sequences_per_shard}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Vocab size: {vocab_size}")


def test_model_forward():
    """Test model forward pass on CPU."""
    print("\n=== Testing Model Forward Pass ===")
    
    config = KSAMCV1Config(
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_prefix_blocks=1,
        num_recurrent_blocks=2,
        num_suffix_blocks=1,
        num_recurrent_iterations=2,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        mlp_hidden_size=1024,
        vocab_size=32768,
        max_sequence_length=256,
        compute_dtype="float32",
        gradient_checkpointing=False,
    )
    
    model = create_model(config, device=torch.device("cpu"))
    print(f"Model parameters: {model.num_parameters() / 1e6:.2f}M")
    
    # Test forward
    batch_size = 2
    seq_len = 64
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids)
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Logits shape: {outputs.logits.shape}")
    print(f"Aux loss: {outputs.aux_loss}")
    print("Forward pass OK!")
    
    return model, config


def test_training_step():
    """Test a single training step."""
    print("\n=== Testing Training Step ===")
    
    config = KSAMCV1Config(
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_prefix_blocks=1,
        num_recurrent_blocks=2,
        num_suffix_blocks=1,
        num_recurrent_iterations=2,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        mlp_hidden_size=1024,
        vocab_size=32768,
        max_sequence_length=256,
        compute_dtype="float32",
        gradient_checkpointing=False,
    )
    
    model = create_model(config, device=torch.device("cpu"))
    train_config = TrainingConfig(
        learning_rate=3e-4,
        weight_decay=0.1,
        batch_size=2,
        sequence_length=64,
        gradient_accumulation_steps=1,
        mixed_precision="fp32",
        max_steps=10,
    )
    
    optimizer = create_optimizer(model, train_config)
    
    # Create dummy batch
    input_ids = torch.randint(0, config.vocab_size, (train_config.batch_size, train_config.sequence_length))
    target_ids = torch.randint(0, config.vocab_size, (train_config.batch_size, train_config.sequence_length))
    
    model.train()
    metrics = train_step(model, (input_ids, target_ids), optimizer, None, train_config, 0, torch.device("cpu"), 0)
    
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"LR: {metrics.get('lr', 0):.6f}")
    if 'aux_loss' in metrics:
        print(f"Aux loss: {metrics['aux_loss']:.6f}")
    print("Training step OK!")
    
    return model


def test_dataloader():
    """Test data loading from synthetic shards."""
    print("\n=== Testing DataLoader ===")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        train_dir = os.path.join(tmpdir, "train")
        val_dir = os.path.join(tmpdir, "val")
        
        create_synthetic_data(train_dir, num_shards=2, sequences_per_shard=50, seq_len=128, vocab_size=1000)
        create_synthetic_data(val_dir, num_shards=1, sequences_per_shard=20, seq_len=128, vocab_size=1000)
        
        # Create dataset
        dataset = KSAMCV1Dataset(
            data_dir=tmpdir,
            sequence_length=128,
            rank=0,
            world_size=1,
            shuffle=True,
            split="train",
        )
        
        loader = DataLoader(dataset, batch_size=4, num_workers=0)
        
        # Get a few batches
        for i, batch in enumerate(loader):
            if len(batch) == 3:
                input_ids, target_ids, mask = batch
                print(f"Batch {i}: input={input_ids.shape}, target={target_ids.shape}, mask={mask.shape}")
            else:
                input_ids, target_ids = batch
                print(f"Batch {i}: input={input_ids.shape}, target={target_ids.shape}")
            if i >= 2:
                break
        
        print("DataLoader OK!")


def test_checkpoint_save_load():
    """Test checkpoint saving and loading."""
    print("\n=== Testing Checkpoint Save/Load ===")
    
    config = KSAMCV1Config(
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_prefix_blocks=1,
        num_recurrent_blocks=2,
        num_suffix_blocks=1,
        num_recurrent_iterations=2,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        mlp_hidden_size=1024,
        vocab_size=32768,
        max_sequence_length=256,
        compute_dtype="float32",
    )
    
    model = create_model(config, device=torch.device("cpu"))
    train_config = TrainingConfig(
        learning_rate=3e-4,
        batch_size=2,
        sequence_length=64,
        mixed_precision="fp32",
    )
    optimizer = create_optimizer(model, train_config)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        from ks_loopmoe.training import save_checkpoint, load_checkpoint
        
        # Save
        save_checkpoint(model, optimizer, None, 100, train_config, {"loss": 2.5}, ckpt_dir)
        print(f"Checkpoint saved to {ckpt_dir}")
        
        # Load into new model
        model2 = create_model(config, device=torch.device("cpu"))
        optimizer2 = create_optimizer(model2, train_config)
        
        step, metrics = load_checkpoint(
            ckpt_dir / "model_step_00000100.pt",
            model2, optimizer2, None, torch.device("cpu")
        )
        
        print(f"Loaded step: {step}")
        print(f"Loaded metrics: {metrics}")
        print("Checkpoint save/load OK!")


def test_generation():
    """Test text generation."""
    print("\n=== Testing Generation ===")
    
    config = KSAMCV1Config(
        hidden_size=256,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_prefix_blocks=1,
        num_recurrent_blocks=2,
        num_suffix_blocks=1,
        num_recurrent_iterations=2,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        mlp_hidden_size=1024,
        vocab_size=32768,
        max_sequence_length=256,
        compute_dtype="float32",
    )
    
    model = create_model(config, device=torch.device("cpu"))
    model.eval()
    
    # Generate
    input_ids = torch.randint(0, config.vocab_size, (1, 10))
    
    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=20, temperature=0.8, top_k=50)
    
    print(f"Input length: {input_ids.shape[1]}")
    print(f"Generated length: {generated.shape[1]}")
    print("Generation OK!")


def main():
    print("=" * 60)
    print("KS AMC V1 Looping Flash CPU Test Suite")
    print("=" * 60)
    
    # Set deterministic behavior
    torch.manual_seed(42)
    
    try:
        test_model_forward()
        test_training_step()
        test_dataloader()
        test_checkpoint_save_load()
        test_generation()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
        return 0
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())