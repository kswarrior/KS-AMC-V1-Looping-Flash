#!/usr/bin/env python3
"""Evaluate CPU optimizations for KS AMC Flash on the converted checkpoint.

Runs each memory-sensitive evaluation in a fresh child process so peak RSS
measurements are isolated:
  - float32 baseline inference + staged-freeze parameter accounting
  - dynamic INT8 inference accuracy/speed/memory
  - gradient checkpointing gradient equivalence + timing
  - LoRA initial equivalence, trainable params, and one frozen-base step
  - GaLore-style optimizer state-memory / projection benchmark
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.cpu import configure_cpu_threads, memory_snapshot, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
import torch.nn.functional as F

from ks_loopmoe.inference import generate_text, load_checkpoint, load_tokenizer
from ks_loopmoe.optimizations import (
    GaLoreAdamW,
    configure_trainable_parameters,
    inject_lora,
    optimizer_state_nbytes,
)
from ks_loopmoe.quantization import estimate_model_bytes, quantize_dynamic_int8, summarize_model_memory
from ks_loopmoe.training import TrainingConfig, create_optimizer, train_step

PROMPT_FOR_GEN = "def hello_world():"
TEXT_FOR_LOGITS = "def add(a, b):\n    return a + b\n"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def _tokens_for(text: str, tokenizer, max_len: int = 16):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return ids[:max_len]


def _logits_and_generation(model, tokenizer, eos_id):
    ids = _tokens_for(TEXT_FOR_LOGITS, tokenizer, max_len=16)
    input_ids = torch.tensor([ids], dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        logits = model(input_ids, return_aux_loss=False).logits.float().clone()
    gen = generate_text(
        model,
        tokenizer,
        PROMPT_FOR_GEN,
        max_new_tokens=16,
        temperature=0.0,
        top_k=None,
        top_p=1.0,
        eos_token_id=eos_id,
    )
    return logits, gen


def _compare_logits(ref: torch.Tensor, other: torch.Tensor) -> dict:
    diff = (ref - other).abs()
    cos = F.cosine_similarity(ref.reshape(1, -1), other.reshape(1, -1), dim=-1).item()
    top1_ref = ref.argmax(dim=-1)
    top1_other = other.argmax(dim=-1)
    top5_ref = ref.topk(5, dim=-1).indices
    top5_other = other.topk(5, dim=-1).indices
    overlaps = [
        len(set(top5_ref[0, p].tolist()) & set(top5_other[0, p].tolist())) / 5.0
        for p in range(top5_ref.shape[1])
    ]
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "cosine_similarity": float(cos),
        "top1_agreement": float((top1_ref == top1_other).float().mean().item()),
        "top5_overlap": float(sum(overlaps) / max(len(overlaps), 1)),
    }


def worker_float32_baseline(args) -> dict:
    torch.manual_seed(42)
    load_start = time.time()
    model, config, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    tokenizer, eos_id = load_tokenizer(args.tokenizer)
    load_time = time.time() - load_start
    load_report = ckpt.get("load_report", {})
    memory_after_load = memory_snapshot()
    tensor_mb = estimate_model_bytes(model) / (1024 * 1024)

    logits, gen = _logits_and_generation(model, tokenizer, eos_id)
    torch.save(
        {
            "logits": logits,
            "prompt_tokens": _tokens_for(PROMPT_FOR_GEN, tokenizer, max_len=64),
            "text_for_logits_tokens": _tokens_for(TEXT_FOR_LOGITS, tokenizer, max_len=16),
            "gen_full_text": gen["full_text"],
            "gen_continuation": gen["continuation"],
            "gen_tokens_generated": gen["tokens_generated"],
            "gen_tokens_per_second": gen["tokens_per_second"],
            "gen_time_seconds": gen["time_seconds"],
        },
        str(Path(args.work_dir) / "float32_reference.pt"),
    )

    staged = {}
    for stage in ("new", "experts", "attention", "full"):
        report = configure_trainable_parameters(model, stage)
        staged[stage] = {
            "trainable_parameters": report["trainable_parameters"],
            "frozen_parameters": report["frozen_parameters"],
            "trainable_percent": report["trainable_percent"],
            "groups": report["groups"],
        }
    # Leave model in a neutral full-trainable state (no weights changed).
    return {
        "mode": "float32",
        "checkpoint_format": ckpt.get("checkpoint_format"),
        "model_parameters": int(model.num_parameters()),
        "estimated_tensor_mb": round(tensor_mb, 2),
        "load_time_seconds": round(load_time, 2),
        "loading": load_report.get("loading"),
        "tensors_loaded": load_report.get("tensors_loaded"),
        "bytes_loaded": load_report.get("bytes_loaded"),
        "memory_after_load": memory_after_load,
        "memory_end": memory_snapshot(),
        "generation": {
            "tokens_generated": gen["tokens_generated"],
            "time_seconds": gen["time_seconds"],
            "tokens_per_second": gen["tokens_per_second"],
            "continuation": gen["continuation"],
        },
        "logits_samples_shape": list(logits.shape),
        "staged_freeze": staged,
        "threads": configure_cpu_threads(args.threads),
    }


def worker_int8(args) -> dict:
    torch.manual_seed(42)
    load_start = time.time()
    model, config, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    tokenizer, eos_id = load_tokenizer(args.tokenizer)
    load_seconds = time.time() - load_start
    before_bytes = estimate_model_bytes(model)
    memory_before_quant = memory_snapshot()
    exclude = ("lm_head",) if args.keep_lm_head_fp32 else ()
    model, qreport = quantize_dynamic_int8(model, exclude_names=exclude, inplace=True)
    memory_after_quant = memory_snapshot()
    logits, gen = _logits_and_generation(model, tokenizer, eos_id)
    ref = torch.load(str(Path(args.work_dir) / "float32_reference.pt"), weights_only=False)
    logits_cmp = _compare_logits(ref["logits"], logits)
    gen_tokens_match = (
        ref["gen_continuation"] == gen["continuation"]
        and ref["gen_tokens_generated"] == gen["tokens_generated"]
    )
    return {
        "mode": "int8",
        "exclude_names": list(exclude),
        "load_seconds": round(load_seconds, 2),
        "quantization": {
            "method": qreport["method"],
            "dtype": qreport["dtype"],
            "per_channel": qreport["per_channel"],
            "quantized_linear_count": qreport["quantized_linear_count"],
            "skipped_linear_count": qreport["skipped_linear_count"],
            "skipped_layers": qreport["skipped_layers"],
        },
        "estimated_tensor_bytes_before": int(before_bytes),
        "estimated_tensor_mb_before": round(before_bytes / (1024 * 1024), 2),
        "estimated_tensor_mb_after": qreport["estimated_model_mb"],
        "tensor_memory_reduction_factor": round(
            before_bytes / max(estimate_model_bytes(model), 1), 2
        ),
        "memory_before_quantization": memory_before_quant,
        "memory_after_quantization": memory_after_quant,
        "memory_end": memory_snapshot(),
        "logits_comparison_vs_float32": logits_cmp,
        "generation": {
            "tokens_generated": gen["tokens_generated"],
            "time_seconds": gen["time_seconds"],
            "tokens_per_second": gen["tokens_per_second"],
            "continuation": gen["continuation"],
            "greedy_tokens_match_float32": gen_tokens_match,
        },
        "model_summary": summarize_model_memory(model),
        "threads": configure_cpu_threads(args.threads),
    }


def worker_train_opt(args) -> dict:
    torch.manual_seed(42)
    model, config, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    tokenizer, eos_id = load_tokenizer(args.tokenizer)
    memory_after_load = memory_snapshot()

    # Fixed tiny batch from the real CodeParrot tokenizer/vocab.
    ids = tokenizer.encode(TEXT_FOR_LOGITS, add_special_tokens=False).ids
    ids = ids[:16]
    if len(ids) < 2:
        raise RuntimeError("Tokenizer produced too few tokens for optimization eval")
    tokens = torch.tensor(ids, dtype=torch.long)
    input_ids = tokens[:-1].unsqueeze(0)
    target_ids = tokens[1:].unsqueeze(0)
    batch = (input_ids, target_ids)

    # --- Gradient checkpointing: exact gradient check on new components ---
    configure_trainable_parameters(model, "new")
    # TopKRouter copies jitter_noise from config at construction time, so
    # disable it on every router module as well as the config.
    old_jitter = float(getattr(model.config, "router_jitter_noise", 0.0))
    old_module_jitter = {}
    for name, module in model.named_modules():
        if hasattr(module, "jitter_noise"):
            old_module_jitter[name] = module.jitter_noise
            module.jitter_noise = 0.0
    model.config.router_jitter_noise = 0.0
    model.train()

    def grad_run(checkpointing: bool):
        model.gradient_checkpointing = checkpointing
        model.reinitialize_non_persistent_buffers()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1234)
        t0 = time.time()
        out = model(input_ids, return_aux_loss=False)
        loss = F.cross_entropy(out.logits.view(-1, config.vocab_size), target_ids.view(-1))
        loss.backward()
        elapsed = time.time() - t0
        grads = {
            name: param.grad.detach().float().clone()
            for name, param in model.named_parameters()
            if param.grad is not None
            and (".moe.router.router." in name or name.endswith(".residual_scale"))
        }
        return float(loss.item()), elapsed, grads

    loss_off, time_off, grads_off = grad_run(False)
    loss_on, time_on, grads_on = grad_run(True)
    grad_max_diff = max(
        ((grads_off[k] - grads_on[k]).abs().max().item() if k in grads_on else float("inf"))
        for k in grads_off
    )
    missing_grads = sorted(set(grads_off) ^ set(grads_on))
    grad_ckpt = {
        "loss_no_checkpoint": loss_off,
        "loss_with_checkpoint": loss_on,
        "loss_abs_diff": abs(loss_off - loss_on),
        "grad_tensors_compared": len(grads_off),
        "grad_tensors_missing": missing_grads,
        "grad_max_abs_diff": float(grad_max_diff),
        "gradients_exact_match": grad_max_diff == 0.0 and not missing_grads,
        "forward_backward_seconds_no_checkpoint": round(time_off, 3),
        "forward_backward_seconds_checkpoint": round(time_on, 3),
        "time_overhead_ratio": round(time_on / max(time_off, 1e-9), 3),
        "note": (
            "Tracks all trainable router/residual grads through every checkpointed "
            "block with router jitter disabled; activation memory is traded for "
            "recompute time."
        ),
    }
    model.gradient_checkpointing = False
    model.zero_grad(set_to_none=True)

    # --- LoRA: exact initial output, frozen base, one trainable-adapter step ---
    model.eval()
    with torch.inference_mode():
        before_lora_logits = model(input_ids, return_aux_loss=False).logits.float().clone()
    lora_report = inject_lora(model, rank=4, alpha=8.0)
    model.eval()
    with torch.inference_mode():
        after_lora_logits = model(input_ids, return_aux_loss=False).logits.float()
    init_diff = float((before_lora_logits - after_lora_logits).abs().max().item())
    stage_report = configure_trainable_parameters(model, "new")
    model.reinitialize_non_persistent_buffers()
    model.train()
    config_t = TrainingConfig(
        learning_rate=1e-3,
        max_steps=1,
        warmup_steps=1,
        batch_size=1,
        sequence_length=int(input_ids.shape[1]),
        gradient_accumulation_steps=1,
        mixed_precision="fp32",
        optimizer="adamw",
        stage="new",
        num_threads=args.threads,
    )
    optimizer = create_optimizer(model, config_t)
    base_name = "prefix_blocks.0.attention.q_proj.base.weight"
    lora_name = "prefix_blocks.0.attention.q_proj.lora_B"
    base_before = model.get_parameter(base_name).detach().clone()
    lora_before = model.get_parameter(lora_name).detach().clone()
    t0 = time.time()
    metrics = train_step(
        model,
        batch,
        optimizer,
        None,
        config_t,
        0,
        torch.device("cpu"),
        0,
    )
    step_seconds = time.time() - t0
    base_after = model.get_parameter(base_name).detach()
    lora_after = model.get_parameter(lora_name).detach()
    lora_eval = {
        "rank": lora_report["rank"],
        "alpha": lora_report["alpha"],
        "replaced_linear_count": lora_report["replaced_linear_count"],
        "lora_parameters": lora_report["lora_parameters"],
        "lora_parameter_percent": lora_report["lora_parameter_percent"],
        "initial_logit_max_abs_diff": init_diff,
        "initial_output_preserved": init_diff == 0.0,
        "stage_new_trainable_parameters": stage_report["trainable_parameters"],
        "stage_new_trainable_percent": stage_report["trainable_percent"],
        "one_step_metrics": {k: float(v) for k, v in metrics.items()},
        "one_step_seconds": round(step_seconds, 3),
        "frozen_base_weight_max_abs_change": float((base_after - base_before).abs().max().item()),
        "frozen_base_unchanged": bool(torch.equal(base_after, base_before)),
        "lora_B_max_abs_change": float((lora_after - lora_before).abs().max().item()),
        "lora_adapter_updated": not torch.equal(lora_after, lora_before),
    }

    model.config.router_jitter_noise = old_jitter
    for name, module in model.named_modules():
        if name in old_module_jitter:
            module.jitter_noise = old_module_jitter[name]
    return {
        "mode": "train_opt",
        "memory_after_load": memory_after_load,
        "memory_end": memory_snapshot(),
        "gradient_checkpointing": grad_ckpt,
        "lora": lora_eval,
        "threads": configure_cpu_threads(args.threads),
    }


def worker_galore(args) -> dict:
    torch.manual_seed(123)
    # Representative expert down_proj shape from the converted model.
    shape = (768, 3072)
    rank = 16
    steps = 3
    lr = 1e-3
    wd = 0.0
    grads = [torch.randn(shape, dtype=torch.float32) for _ in range(steps)]

    p_adam = torch.nn.Parameter(torch.randn(shape))
    opt_adam = torch.optim.AdamW([p_adam], lr=lr, weight_decay=wd)
    t0 = time.time()
    for g in grads:
        opt_adam.zero_grad(set_to_none=True)
        p_adam.grad = g.clone()
        opt_adam.step()
    t_adam = time.time() - t0
    adam_bytes = optimizer_state_nbytes(opt_adam)

    p_galore = torch.nn.Parameter(torch.randn(shape))
    opt_galore = GaLoreAdamW(
        [p_galore],
        lr=lr,
        weight_decay=wd,
        rank=rank,
        update_proj_gap=2,
        scale=0.25,
    )
    t0 = time.time()
    for g in grads:
        opt_galore.zero_grad(set_to_none=True)
        p_galore.grad = g.clone()
        opt_galore.step()
    t_galore = time.time() - t0
    galore_bytes = optimizer_state_nbytes(opt_galore)
    state = opt_galore.state[p_galore]
    basis = state.get("basis")
    g0 = grads[0]
    if basis is not None and state.get("side") == "left":
        proj = basis.t().matmul(g0)
        recon = basis.matmul(proj)
    elif basis is not None:
        proj = g0.matmul(basis)
        recon = proj.matmul(basis.t())
    else:
        recon = g0
    rel_error = float((g0 - recon).norm() / max(g0.norm().item(), 1e-9))
    return {
        "mode": "galore",
        "shape": list(shape),
        "rank": rank,
        "steps": steps,
        "adamw_optimizer_state_bytes": int(adam_bytes),
        "galore_optimizer_state_bytes": int(galore_bytes),
        "optimizer_state_memory_reduction_factor": round(adam_bytes / max(galore_bytes, 1), 2),
        "adamw_seconds": round(t_adam, 3),
        "galore_seconds": round(t_galore, 3),
        "time_ratio_galore_over_adamw": round(t_galore / max(t_adam, 1e-9), 2),
        "galore_state_projected": bool(state.get("projected")),
        "galore_rank_used": int(state.get("rank", 0)),
        "projected_grad_relative_error": round(rel_error, 4),
        "finite_update": bool(torch.isfinite(p_galore).all().item()),
        "note": "Low-rank gradient projection trades SVD/lift CPU time for much smaller Adam moments on large 2D weights.",
    }


def run_worker(args) -> None:
    configure_cpu_threads(args.threads)
    if args.worker == "float32":
        result = worker_float32_baseline(args)
    elif args.worker == "int8":
        result = worker_int8(args)
    elif args.worker == "train_opt":
        result = worker_train_opt(args)
    elif args.worker == "galore":
        result = worker_galore(args)
    else:
        raise ValueError(f"Unknown worker mode: {args.worker}")
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    _write_json(Path(args.json_out), result)
    print(json.dumps({k: v for k, v in result.items() if k != "threads"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "model.safetensors"),
    )
    parser.add_argument(
        "--tokenizer",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot"),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--output",
        default=str(ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "optimization_eval.json"),
    )
    parser.add_argument(
        "--keep-lm-head-fp32",
        action="store_true",
        help="Test INT8 with lm_head kept in float32",
    )
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--json-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--work-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    start = time.time()
    modes = ["float32", "int8", "train_opt", "galore"]
    results = {}
    with tempfile.TemporaryDirectory(prefix="ks_amc_eval_") as work_dir:
        for mode in modes:
            out_path = Path(work_dir) / f"{mode}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                mode,
                "--checkpoint",
                args.checkpoint,
                "--tokenizer",
                args.tokenizer,
                "--threads",
                str(args.threads),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--json-out",
                str(out_path),
                "--work-dir",
                work_dir,
            ]
            if args.keep_lm_head_fp32:
                cmd.append("--keep-lm-head-fp32")
            print(f"[eval] running worker: {mode}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout, flush=True)
                print(proc.stderr, file=sys.stderr, flush=True)
                raise RuntimeError(f"Evaluation worker {mode} failed with code {proc.returncode}")
            with open(out_path, "r", encoding="utf-8") as fh:
                results[mode] = json.load(fh)
            print(f"[eval] worker {mode} complete", flush=True)

    report = {
        "format": "ks_amc_v1_optimization_eval_v1",
        "checkpoint": args.checkpoint,
        "tokenizer": args.tokenizer,
        "threads_requested": args.threads,
        "thread_env": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "results": results,
        "total_seconds": round(time.time() - start, 1),
    }
    _write_json(Path(args.output), report)
    print(f"Optimization evaluation written to {args.output}", flush=True)
    print(
        json.dumps(
            {
                "float32_tok_s": results["float32"]["generation"]["tokens_per_second"],
                "int8_tok_s": results["int8"]["generation"]["tokens_per_second"],
                "int8_top1_agreement": results["int8"]["logits_comparison_vs_float32"]["top1_agreement"],
                "grad_checkpoint_exact": results["train_opt"]["gradient_checkpointing"]["gradients_exact_match"],
                "lora_initial_preserved": results["train_opt"]["lora"]["initial_output_preserved"],
                "galore_state_reduction": results["galore"]["optimizer_state_memory_reduction_factor"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
