#!/usr/bin/env python3
"""Chat, structured-JSON, and tool-call CLI for Qwen-derived KS AMC Flash."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.cpu import configure_cpu_threads, memory_snapshot, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch

from ks_loopmoe.chat import (
    generate_chat,
    generate_structured_json,
    generate_with_tools,
    load_chat_tokenizer,
)
from ks_loopmoe.inference import load_checkpoint
from ks_loopmoe.quantization import quantize_dynamic_int8


def _load_json_arg(value: Optional[str], *, is_file: bool = False):
    if value is None or value == "":
        return None
    path = Path(value)
    if is_file and path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="KS AMC Flash Qwen-derived chat / JSON / tool inference"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_qwen_coder_agent_serving"),
    )
    parser.add_argument("--tokenizer", default=None, help="Checkpoint/tokenizer directory")
    parser.add_argument("--mode", choices=["chat", "json", "tools"], default="chat")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default=None)
    parser.add_argument("--history", default=None, help="JSON message list or path")
    parser.add_argument("--schema", default=None, help="JSON Schema JSON or path")
    parser.add_argument("--tools", default=None, help="Tool definitions JSON list or path")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--keep-lm-head-fp32", action="store_true")
    parser.add_argument("--verify-integrity", action="store_true")
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    load_start = time.time()
    model, config, ckpt = load_checkpoint(
        args.checkpoint,
        device="cpu",
        verify_integrity=args.verify_integrity,
    )
    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(
        args.tokenizer
        or (checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent)
    )
    tokenizer = load_chat_tokenizer(str(tokenizer_path))
    if args.int8:
        exclude = ("lm_head",) if args.keep_lm_head_fp32 else ()
        model, int8_report = quantize_dynamic_int8(
            model, exclude_names=exclude, inplace=True
        )
    else:
        int8_report = None

    identity = ckpt.get("identity", {})
    print(
        f"Loaded {identity.get('full_name', 'KS AMC V1 Looping Flash')} / "
        f"{identity.get('ai_name', 'KS AMC Flash')} from {args.checkpoint}"
    )
    print(
        f"Converted from: {(ckpt.get('conversion') or {}).get('source_repo', 'unknown')} | "
        f"step {ckpt.get('step', 0)} | params {model.num_parameters() / 1e6:.3f}M | "
        f"load {time.time() - load_start:.2f}s | threads {args.threads} | "
        f"RSS {memory_snapshot()['current_rss_mb']:.1f} MB"
    )
    if int8_report:
        print(f"Dynamic INT8: {int8_report['quantized_linear_count']} Linear layers")

    history = _load_json_arg(args.history) or []
    messages = list(history) + [{"role": "user", "content": args.prompt}]
    common: Dict[str, Any] = {
        "system_prompt": args.system,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": None,
        "top_p": args.top_p,
        "tokenizer_path": str(tokenizer_path),
    }

    if args.mode == "json":
        schema = _load_json_arg(args.schema)
        if not isinstance(schema, dict):
            raise ValueError("--schema must contain a JSON object")
        result = generate_structured_json(
            model, tokenizer, args.prompt, schema, history=history, **common
        )
        print(result["response"])
        print(
            f"\n[valid={result['valid']} errors={result['errors']} "
            f"tokens={result['tokens_generated']} time={result['time_seconds']}s]"
        )
    elif args.mode == "tools":
        tools = _load_json_arg(args.tools)
        if not isinstance(tools, list):
            raise ValueError("--tools must contain a JSON list")
        result = generate_with_tools(model, tokenizer, messages, tools, **common)
        print(result["response"])
        print(
            f"\n[tool_parse_valid={result['tool_parse_valid']} "
            f"used_tags={result['tool_used_tags']} "
            f"raw_json_fallback={result['tool_raw_json_fallback']} "
            f"errors={result['tool_errors']} tokens={result['tokens_generated']} "
            f"time={result['time_seconds']}s]"
        )
        print(json.dumps(result["tool_calls"], indent=2))
    else:
        result = generate_chat(model, tokenizer, messages, **common)
        print(result["response"])
        print(
            f"\n[tokens={result['tokens_generated']} time={result['time_seconds']}s "
            f"rate={result['tokens_per_second']} tok/s]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
