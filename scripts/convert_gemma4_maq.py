#!/usr/bin/env python3
"""Convert WaylonJBrown/Maq-1.0-4B-SWE (Gemma 4 E4B text backbone) into a
KS AMC V1 Looping Flash checkpoint.

The source must be the merged BF16 safetensors checkpoint (not GGUF).  The
conversion streams the 15.88 GB source and writes a standard safetensors
checkpoint with bounded RAM (see docs/gemma4_maq_architecture.md).

Example:
    python scripts/convert_gemma4_maq.py \
        --source models/maq_1_0_4b_swe \
        --output-dir checkpoints/ks_amc_flash_gemma4_maq \
        --threads 4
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
    parser.add_argument("--source", default="models/maq_1_0_4b_swe",
                        help="Local directory with the source BF16 safetensors checkpoint")
    parser.add_argument("--output-dir", default="checkpoints/ks_amc_flash_gemma4_maq")
    parser.add_argument("--config-out", default="configs/gemma4_maq_1_0_4b_swe_loopmoe.yaml")
    parser.add_argument("--num-prefix-blocks", type=int, default=14)
    parser.add_argument("--num-recurrent-blocks", type=int, default=14)
    parser.add_argument("--num-suffix-blocks", type=int, default=14)
    parser.add_argument("--num-recurrent-iterations", type=int, default=2)
    parser.add_argument("--num-routed-experts-recurrent", type=int, default=2)
    parser.add_argument("--num-shared-experts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--expert-lora-rank", type=int, default=0)
    parser.add_argument("--max-sequence-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-source-layers", type=int, default=None,
                        help="Truncate the source stack (validation builds only)")
    parser.add_argument("--num-kv-shared-layers", type=int, default=None,
                        help="Override KV-shared layer count (auto-derived for truncated builds)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_cpu_env(args.threads)
    from ks_loopmoe.convert_gemma4 import convert_gemma4_maq

    report = convert_gemma4_maq(
        source=args.source,
        output_dir=args.output_dir,
        config_out=args.config_out,
        num_prefix_blocks=args.num_prefix_blocks,
        num_recurrent_blocks=args.num_recurrent_blocks,
        num_suffix_blocks=args.num_suffix_blocks,
        num_recurrent_iterations=args.num_recurrent_iterations,
        num_routed_experts_recurrent=args.num_routed_experts_recurrent,
        num_shared_experts=args.num_shared_experts,
        top_k=args.top_k,
        expert_lora_rank=args.expert_lora_rank,
        max_sequence_length=args.max_sequence_length,
        seed=args.seed,
        threads=args.threads,
        num_source_layers=args.num_source_layers,
        num_kv_shared_layers=args.num_kv_shared_layers,
    )
    print(json.dumps({"passed": report["passed"], "checkpoint": report["checkpoint"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
