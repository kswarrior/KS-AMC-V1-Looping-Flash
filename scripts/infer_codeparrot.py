#!/usr/bin/env python3
"""Run CPU inference with the converted CodeParrot -> KS AMC V1 Looping Flash checkpoint."""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.inference import generate_text, load_checkpoint, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate code with converted KS AMC Flash")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "model.pt"),
    )
    parser.add_argument(
        "--tokenizer",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot"),
        help="Tokenizer directory or tokenizer.json path",
    )
    parser.add_argument("--prompt", default="def hello_world():")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    load_start = time.time()
    model, config, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    tokenizer, eos_id = load_tokenizer(args.tokenizer)
    load_time = time.time() - load_start

    identity = ckpt.get("identity", {})
    print(f"Loaded {identity.get('full_name', 'KS AMC V1 Looping Flash')}")
    print(f"AI name: {identity.get('ai_name', 'KS AMC Flash')}")
    print(
        f"Parameters: {model.num_parameters() / 1e6:.2f}M | "
        f"effective depth: {config.effective_depth} | "
        f"experts: {config.num_routed_experts} routed + {config.num_shared_experts} shared"
    )
    print(f"Load time: {load_time:.2f}s | EOS id: {eos_id}\n")

    result = generate_text(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=eos_id,
    )
    print(result["full_text"])
    print(
        f"\n[{result['tokens_generated']} tokens in {result['time_seconds']}s "
        f"({result['tokens_per_second']} tok/s)]"
    )


if __name__ == "__main__":
    main()
