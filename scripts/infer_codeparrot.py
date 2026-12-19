#!/usr/bin/env python3
"""Run CPU inference with the converted CodeParrot -> KS AMC V1 Looping Flash checkpoint."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# Environment must be configured before the first torch import.
from ks_loopmoe.cpu import configure_cpu_threads, memory_snapshot, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

from ks_loopmoe.inference import generate_text, load_checkpoint, load_tokenizer
from ks_loopmoe.quantization import quantize_dynamic_int8


def main():
    parser = argparse.ArgumentParser(description="Generate code with converted KS AMC Flash")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "model.safetensors"),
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
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Use dynamic INT8 quantization for Linear layers (CPU inference)",
    )
    parser.add_argument(
        "--keep-lm-head-fp32",
        action="store_true",
        help="With --int8, leave lm_head in float32 for higher logit fidelity",
    )
    parser.add_argument(
        "--verify-integrity",
        action="store_true",
        help="Verify safetensors SHA-256 integrity manifest before loading",
    )
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    load_start = time.time()
    model, config, ckpt = load_checkpoint(
        args.checkpoint,
        device="cpu",
        verify_integrity=args.verify_integrity,
    )
    tokenizer, eos_id = load_tokenizer(args.tokenizer)
    load_time = time.time() - load_start

    identity = ckpt.get("identity", {})
    print(f"Loaded {identity.get('full_name', 'KS AMC V1 Looping Flash')}")
    print(f"AI name: {identity.get('ai_name', 'KS AMC Flash')}")
    print(f"Checkpoint format: {ckpt.get('checkpoint_format', 'unknown')}")
    load_report = ckpt.get("load_report", {})
    if load_report:
        print(
            f"Loading: {load_report.get('loading')} "
            f"({load_report.get('tensors_loaded')} tensors, "
            f"{load_report.get('bytes_loaded', 0) / (1024 * 1024):.1f} MB)"
        )
    print(
        f"Parameters: {model.num_parameters() / 1e6:.2f}M | "
        f"effective depth: {config.effective_depth} | "
        f"experts: {config.num_routed_experts} routed + {config.num_shared_experts} shared"
    )

    if args.int8:
        exclude = ("lm_head",) if args.keep_lm_head_fp32 else ()
        model, qreport = quantize_dynamic_int8(model, exclude_names=exclude, inplace=True)
        print(
            f"Dynamic INT8: {qreport['quantized_linear_count']} Linear layers quantized, "
            f"estimated tensor memory {qreport['estimated_model_mb']:.1f} MB"
        )

    print(
        f"Load time: {load_time:.2f}s | EOS id: {eos_id} | "
        f"threads: {args.threads} | RSS: {memory_snapshot()['current_rss_mb']:.1f} MB\n"
    )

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
