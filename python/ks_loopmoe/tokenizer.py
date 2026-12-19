#!/usr/bin/env python3
"""
Train a BPE tokenizer using Hugging Face tokenizers library.
"""

import argparse
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers


def train_tokenizer(input_files, output_path, vocab_size=32768):
    """Train a BPE tokenizer on the given text files."""
    
    # Initialize a BPE tokenizer
    tokenizer = Tokenizer(models.BPE())
    
    # Normalizer
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFC(),
    ])
    
    # Pre-tokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=[
            "<|bos|>",
            "<|eos|>",
            "<|pad|>",
            "<|unk|>",
            "<|mask|>",
        ],
    )
    
    # Train from files
    print(f"Training tokenizer on {len(input_files)} files...")
    tokenizer.train(input_files, trainer)
    
    # Save
    tokenizer.save(str(output_path))
    print(f"Tokenizer saved to {output_path}")
    print(f"Vocab size: {tokenizer.get_vocab_size()}")
    
    # Test
    test_text = "Hello, world! This is a test."
    encoding = tokenizer.encode(test_text)
    print(f"Test encoding: {encoding.tokens}")
    print(f"Test IDs: {encoding.ids}")


def main():
    parser = argparse.ArgumentParser(description="Train BPE tokenizer")
    parser.add_argument("--input", nargs="+", required=True, help="Input text files")
    parser.add_argument("--output", default="./tokenizer.json", help="Output tokenizer path")
    parser.add_argument("--vocab-size", type=int, default=32768, help="Vocabulary size")
    
    args = parser.parse_args()
    
    train_tokenizer(args.input, args.output, args.vocab_size)


if __name__ == "__main__":
    main()