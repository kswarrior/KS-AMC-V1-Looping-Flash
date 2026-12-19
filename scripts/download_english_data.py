#!/usr/bin/env python3
"""
Download English-only datasets for KS LoopMoE training.

Supports:
- FineWeb-Edu (high-quality educational English)
- FineWeb (full English web corpus)
- C4 (Colossal Clean Crawled Corpus)
- Wikipedia (clean English)
- OpenWebText (English web text)
"""

import os
import sys
import argparse
import json
from pathlib import Path
from tqdm import tqdm

try:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets", "huggingface_hub", "tqdm"])
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download


DATASETS = {
    "fineweb-edu": {
        "name": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",  # 10B token sample
        "split": "train",
        "text_column": "text",
        "description": "High-quality educational English (10B tokens)",
    },
    "fineweb-edu-full": {
        "name": "HuggingFaceFW/fineweb-edu",
        "subset": None,
        "split": "train",
        "text_column": "text",
        "description": "Full FineWeb-Edu (1.3T tokens - very large!)",
    },
    "fineweb": {
        "name": "HuggingFaceFW/fineweb",
        "subset": "sample-10BT",
        "split": "train",
        "text_column": "text",
        "description": "General English web corpus (10B tokens)",
    },
    "c4": {
        "name": "allenai/c4",
        "subset": "en",
        "split": "train",
        "text_column": "text",
        "description": "Colossal Clean Crawled Corpus (English)",
    },
    "wikipedia": {
        "name": "wikipedia",
        "subset": "20231101.en",
        "split": "train",
        "text_column": "text",
        "description": "English Wikipedia dump",
    },
    "openwebtext": {
        "name": "Skylion007/openwebtext",
        "subset": None,
        "split": "train",
        "text_column": "text",
        "description": "OpenWebText (English web text)",
    },
}


def download_dataset(
    dataset_key: str,
    output_dir: str,
    max_samples: int = None,
    shard_size: int = 100000,
    min_chars: int = 100,
):
    """Download and save dataset as JSONL shards."""
    
    if dataset_key not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}. Available: {list(DATASETS.keys())}")
    
    config = DATASETS[dataset_key]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {config['description']}...")
    print(f"Dataset: {config['name']}")
    if config['subset']:
        print(f"Subset: {config['subset']}")
    
    # Load dataset (streaming for large datasets)
    if config['subset']:
        dataset = load_dataset(
            config['name'],
            config['subset'],
            split=config['split'],
            streaming=True,
        )
    else:
        dataset = load_dataset(
            config['name'],
            split=config['split'],
            streaming=True,
        )
    
    # Filter for English if needed (most are already English)
    text_column = config['text_column']
    
    shard_idx = 0
    sample_count = 0
    current_shard = []
    
    def write_shard(shard_data, idx):
        shard_file = output_path / f"{dataset_key}_shard_{idx:05d}.jsonl"
        with open(shard_file, "w", encoding="utf-8") as f:
            for item in shard_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  Wrote {shard_file} ({len(shard_data)} samples)")
    
    print(f"Downloading to {output_dir}...")
    
    for example in tqdm(dataset, desc="Processing", total=max_samples):
        text = example.get(text_column, "")
        
        # Basic filtering
        if not text or len(text) < min_chars:
            continue
        
        # Clean text
        text = text.strip()
        
        current_shard.append({
            "text": text,
            "source": dataset_key,
            "length": len(text),
        })
        sample_count += 1
        
        if len(current_shard) >= shard_size:
            write_shard(current_shard, shard_idx)
            current_shard = []
            shard_idx += 1
        
        if max_samples and sample_count >= max_samples:
            break
    
    # Write remaining
    if current_shard:
        write_shard(current_shard, shard_idx)
    
    print(f"\nDone! Total samples: {sample_count}")
    print(f"Shards written: {shard_idx + (1 if current_shard else 0)}")
    print(f"Output directory: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Download English datasets for KS LoopMoE")
    parser.add_argument(
        "dataset",
        choices=list(DATASETS.keys()) + ["all"],
        help="Dataset to download"
    )
    parser.add_argument(
        "--output-dir",
        default="./data/raw",
        help="Output directory for JSONL shards"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to download (None = all)"
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=100000,
        help="Samples per shard file"
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=100,
        help="Minimum characters per sample"
    )
    
    args = parser.parse_args()
    
    if args.dataset == "all":
        for key in DATASETS:
            print(f"\n{'='*60}")
            print(f"Downloading {key}...")
            print(f"{'='*60}")
            download_dataset(
                key,
                os.path.join(args.output_dir, key),
                max_samples=args.max_samples,
                shard_size=args.shard_size,
                min_chars=args.min_chars,
            )
    else:
        download_dataset(
            args.dataset,
            args.output_dir,
            max_samples=args.max_samples,
            shard_size=args.shard_size,
            min_chars=args.min_chars,
        )


if __name__ == "__main__":
    main()