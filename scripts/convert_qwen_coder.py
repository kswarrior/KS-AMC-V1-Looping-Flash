#!/usr/bin/env python3
"""Download and convert Qwen/Qwen2.5-Coder-0.5B-Instruct into KS AMC V1 Looping Flash."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# Set OpenMP/MKL thread environment before importing PyTorch.
from ks_loopmoe.cpu import set_cpu_env, configure_cpu_threads

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

from ks_loopmoe.convert_qwen import (
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_PROMPTS,
    SOURCE_REPO,
    convert_qwen_coder,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert Qwen/Qwen2.5-Coder-0.5B-Instruct into a CPU-friendly "
            "KS AMC V1 Looping Flash (LoopMoE) safetensors checkpoint."
        )
    )
    parser.add_argument(
        "--source",
        default=SOURCE_REPO,
        help="Local snapshot directory or Hugging Face repo id (default: %(default)s)",
    )
    parser.add_argument(
        "--download-dir",
        default=str(ROOT / DEFAULT_DOWNLOAD_DIR),
        help="Where to download source files if --source is a repo id",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_qwen_coder"),
    )
    parser.add_argument(
        "--config-out",
        default=str(ROOT / "configs" / "qwen2.5_coder_0.5b_loopmoe.yaml"),
    )
    parser.add_argument("--prefix-blocks", type=int, default=8)
    parser.add_argument("--recurrent-blocks", type=int, default=8)
    parser.add_argument("--suffix-blocks", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--num-routed-experts", type=int, default=4)
    parser.add_argument("--num-shared-experts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-sequence-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--no-reference-validation",
        action="store_true",
        help="Skip end-to-end logits comparison against official Qwen2ForCausalLM",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt for inference smoke test (repeatable; defaults to code prompts)",
    )
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    prompts = args.prompts or DEFAULT_PROMPTS
    convert_qwen_coder(
        source=args.source,
        output_dir=args.output_dir,
        config_out=args.config_out,
        download_dir=args.download_dir,
        num_prefix_blocks=args.prefix_blocks,
        num_recurrent_blocks=args.recurrent_blocks,
        num_suffix_blocks=args.suffix_blocks,
        num_recurrent_iterations=args.iterations,
        num_routed_experts=args.num_routed_experts,
        num_shared_experts=args.num_shared_experts,
        top_k=args.top_k,
        max_sequence_length=args.max_sequence_length,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        prompts=prompts,
        validate_reference=not args.no_reference_validation,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
