"""Real, memory-bounded training for the Gemma-4-derived LoopMoE model.

All pretrained weights stay **frozen** and are streamed block-by-block from
the checkpoint (see :mod:`ks_loopmoe.gemma4_offload`; the repeatedly executed
recurrent blocks are cached in RAM within the 12 GB budget).  Only the
genuinely new, small components are trained:

* per-recurrent-block **routers** (``Linear(hidden, num_routed)``)
* per-recurrent-block **loop gates** (per-iteration residual gates)
* optional low-rank **expert LoRA deltas** (zero-init B => exact step-0
  preservation until training moves them)

The training signal is standard masked-free next-token cross-entropy over the
repository's real code/text corpus (``data/text`` tagged python/rust/text in
``data/manifest.jsonl``) plus the router load-balancing auxiliary loss.  Loss
values, router statistics, validation perplexity and timings reported here are
measured by real runs; nothing is simulated.

Runs are resumable: trainable state, optimizer state, RNG state and the data
cursor are checkpointed with the project's safetensors state packer.  A
trained run can be exported as a small serving overlay (``serving_overlay.json``
+ trainable state) that :class:`OffloadedGemma4Engine` loads on top of the
unchanged 19.3 GB base checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .checkpoint import (
    compute_file_sha256,
    pack_state_to_safetensors,
    unpack_state_from_safetensors,
)
from .gemma4_offload import OffloadedGemma4Engine, TrainableState
from .inference import AI_NAME, FULL_MODEL_NAME

CORPUS_CODE_LANGUAGES = ("python", "rust")
CORPUS_TEXT_FRACTION = 0.15  # fraction of selected files that may be general text
TRAINING_STATE_FORMAT = "ks_amc_v1_gemma4_training_state_v1"
SERVING_OVERLAY_FORMAT = "ks_amc_v1_gemma4_overlay_v1"


@dataclass
class Gemma4TrainingConfig:
    sequence_length: int = 96
    batch_size: int = 1
    max_steps: int = 30
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    aux_loss_coef: Optional[float] = None  # default: config.router_aux_loss_coef
    lora_rank: int = 8
    val_windows: int = 8
    eval_every: int = 5
    save_every: int = 10
    seed: int = 42
    threads: int = 4
    max_corpus_bytes: Optional[int] = None
    cache_recurrent_blocks: bool = True


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically (temp file + replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class CodeCorpus:
    """Deterministic token-window corpus built from ``data/text`` + manifest."""

    def __init__(
        self,
        data_dir: str | Path,
        tokenizer_path: str | Path,
        sequence_length: int,
        seed: int = 42,
        max_corpus_bytes: Optional[int] = None,
        val_windows: int = 8,
    ):
        from tokenizers import Tokenizer as HFTokenizer

        if int(sequence_length) < 2:
            raise ValueError("sequence_length must be >= 2")
        if int(val_windows) < 1:
            raise ValueError("val_windows must be >= 1")
        self.sequence_length = int(sequence_length)
        self.val_window_count = int(val_windows)
        data_dir = Path(data_dir)
        self.tokenizer = HFTokenizer.from_file(
            str(Path(tokenizer_path) / "tokenizer.json")
        )
        manifest_path = data_dir / "manifest.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing corpus manifest: {manifest_path}")

        records = []
        with open(manifest_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                path = Path(record["path"])
                if not path.is_absolute():
                    path = (data_dir.parent / path).resolve()
                if not path.exists():
                    continue
                # Keep the resolved path on the record: manifest paths are
                # relative to the repository/data root, not the process cwd.
                record = dict(record)
                record["_resolved_path"] = str(path)
                records.append(record)
        # Deterministic ordering, then select code-first with a text minority.
        records.sort(key=lambda r: r["hash"])
        code = [r for r in records if r.get("language") in CORPUS_CODE_LANGUAGES]
        text = [r for r in records if r.get("language") not in CORPUS_CODE_LANGUAGES]
        selected: List[Dict[str, Any]] = []
        text_budget = max(
            1,
            int(len(code) * CORPUS_TEXT_FRACTION / max(1 - CORPUS_TEXT_FRACTION, 1e-9)),
        )
        selected.extend(code)
        selected.extend(text[:text_budget])
        total_bytes = sum(int(r.get("size_bytes", 0)) for r in selected)
        if max_corpus_bytes and total_bytes > max_corpus_bytes:
            # Keep the deterministic prefix within the byte budget.
            capped: List[Dict[str, Any]] = []
            running = 0
            for r in selected:
                if running + int(r.get("size_bytes", 0)) > max_corpus_bytes:
                    break
                capped.append(r)
                running += int(r.get("size_bytes", 0))
            selected = capped
        self.selected_files = [r["_resolved_path"] for r in selected]
        self.language_counts: Dict[str, int] = {}
        for r in selected:
            lang = str(r.get("language", "unknown"))
            self.language_counts[lang] = self.language_counts.get(lang, 0) + 1

        # Tokenize into one stream per file; windows never cross file
        # boundaries (simple, deterministic, honest about document edges).
        all_windows: List[torch.Tensor] = []
        self.tokenized_tokens = 0
        for file_path in self.selected_files:
            raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
            ids = self.tokenizer.encode(raw, add_special_tokens=False).ids
            self.tokenized_tokens += len(ids)
            if len(ids) < self.sequence_length + 1:
                continue
            ids_t = torch.tensor(ids, dtype=torch.long)
            n_windows = len(ids_t) // (self.sequence_length + 1)
            for w in range(n_windows):
                start = w * (self.sequence_length + 1)
                chunk = ids_t[start : start + self.sequence_length + 1]
                all_windows.append(chunk)
        if len(all_windows) <= self.val_window_count:
            raise RuntimeError(
                "Corpus produced too few windows "
                f"({len(all_windows)}) for val_windows={self.val_window_count}"
            )
        # Reserve the tail as validation windows (deterministic holdout).
        self.val_windows = all_windows[-self.val_window_count :]
        self.train_windows = all_windows[: -self.val_window_count]

    def stats(self) -> Dict[str, Any]:
        return {
            "files_selected": len(self.selected_files),
            "language_counts": self.language_counts,
            "tokens_tokenized": self.tokenized_tokens,
            "train_windows": len(self.train_windows),
            "val_windows": len(self.val_windows),
            "sequence_length": self.sequence_length,
        }

    def train_window(self, index: int) -> torch.Tensor:
        return self.train_windows[index % len(self.train_windows)]


def _router_statistics(router_logits: List[torch.Tensor], num_experts: int) -> Dict[str, Any]:
    """Measured routing statistics for one forward pass."""
    if not router_logits:
        return {}
    entropies = []
    top1_fractions: List[List[float]] = []
    for logits in router_logits:
        probs = F.softmax(logits.detach().float(), dim=-1)
        mean_prob = probs.mean(dim=0)
        entropy = float(
            -(mean_prob * torch.log(mean_prob.clamp_min(1e-12))).sum().item()
        )
        max_entropy = math.log(num_experts) if num_experts > 1 else 1.0
        entropies.append(entropy / max_entropy if max_entropy > 0 else 1.0)
        counts = torch.bincount(logits.detach().argmax(dim=-1), minlength=num_experts)
        total = max(int(counts.sum().item()), 1)
        top1_fractions.append(
            [round(int(c) / total, 6) for c in counts.tolist()]
        )
    mean_top1 = [
        round(
            sum(frac[e] for frac in top1_fractions) / len(top1_fractions), 6
        )
        for e in range(num_experts)
    ]
    return {
        "router_calls": len(router_logits),
        "mean_normalized_entropy": round(
            sum(entropies) / len(entropies), 6
        ),
        "mean_top1_fraction_per_expert": mean_top1,
    }


def _state_from_payload(payload: Dict[str, Any]) -> TrainableState:
    return TrainableState.from_payload(payload)


def nn_parameter(tensor: torch.Tensor) -> torch.nn.Parameter:
    return torch.nn.Parameter(tensor.detach().clone().float())


def _optimizer_payload(
    engine: OffloadedGemma4Engine, optimizer: torch.optim.Optimizer
) -> Dict[str, Any]:
    opt_payload: Dict[str, Any] = {}
    for name, param in engine.trainable_parameters():
        opt_state = optimizer.state.get(param, {})
        opt_payload[name] = {
            "exp_avg": opt_state.get("exp_avg"),
            "exp_avg_sq": opt_state.get("exp_avg_sq"),
            "step": opt_state.get("step"),
        }
    return opt_payload


def _save_training_state(
    output_dir: Path,
    engine: OffloadedGemma4Engine,
    optimizer: torch.optim.Optimizer,
    step: int,
    cursor: int,
    rng_state: Dict[str, Any],
    param_names: List[str],
) -> Dict[str, Any]:
    """Persist trainable + optimizer state with integrity metadata.

    ``training_state.safetensors`` stores the packed nested state; the raw
    packer skeleton remains in ``training_state_skeleton.json`` (the format
    :class:`OffloadedGemma4Engine` expects for serving overlays) and
    ``training_state_meta.json`` records step/cursor/RNG/parameter names plus
    SHA-256 hashes of the state and skeleton files so resume never silently
    loads a mismatched pair.
    """
    state = engine.trainable_state()
    payload: Dict[str, Any] = {"trainable": state.named_tensors()}
    payload["optimizer"] = _optimizer_payload(engine, optimizer)
    meta: Dict[str, Any] = {
        "format": TRAINING_STATE_FORMAT,
        "step": int(step),
        "cursor": int(cursor),
        "param_names": list(param_names),
        "trainable_names": sorted(state.named_tensors().keys()),
        "lora_rank": int(engine.lora_rank),
        "trainable_parameters": int(trainable_params_count(state)),
        "base_checkpoint": str(Path(engine.checkpoint_dir)),
        "converted_from": engine.conversion.get("source_repo"),
        "rng": rng_state,
    }
    payload["meta"] = meta

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_state = output_dir / "training_state.safetensors"
    final_skeleton = output_dir / "training_state_skeleton.json"
    final_meta = output_dir / "training_state_meta.json"
    staging_state = output_dir / "training_state.safetensors.staging"
    staging_skeleton = output_dir / "training_state_skeleton.json.staging"
    staging_meta = output_dir / "training_state_meta.json.staging"
    for path in (staging_state, staging_skeleton, staging_meta):
        if path.exists():
            path.unlink()

    skeleton = pack_state_to_safetensors(payload, staging_state)
    state_sha = compute_file_sha256(staging_state)

    skeleton_text = json.dumps(skeleton, indent=2)
    with open(staging_skeleton, "w", encoding="utf-8") as fh:
        fh.write(skeleton_text)
    skeleton_sha = hashlib.sha256(skeleton_text.encode("utf-8")).hexdigest()

    meta["state_sha256"] = state_sha
    meta["skeleton_sha256"] = skeleton_sha
    _atomic_write_json(staging_meta, meta)
    # Replace state first, then skeleton/meta.  A crash before all three
    # land leaves a hash mismatch that _load_training_state rejects clearly.
    os.replace(staging_state, final_state)
    os.replace(staging_skeleton, final_skeleton)
    os.replace(staging_meta, final_meta)
    return meta


def _load_training_state(
    output_dir: Path,
    engine: OffloadedGemma4Engine,
    optimizer: Optional[torch.optim.Optimizer],
) -> Tuple[int, int, Dict[str, Any]]:
    """Restore trainable state, optimizer state and cursor from a resume point."""
    path = Path(output_dir) / "training_state.safetensors"
    skeleton_path = Path(output_dir) / "training_state_skeleton.json"
    meta_path = Path(output_dir) / "training_state_meta.json"
    if not path.exists() or not skeleton_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Incomplete training state in {output_dir}: need "
            "training_state.safetensors + skeleton + meta"
        )
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    expected_state_sha = meta.get("state_sha256")
    if not expected_state_sha:
        raise ValueError("Training state meta is missing state_sha256")
    actual_state_sha = compute_file_sha256(path)
    if actual_state_sha != expected_state_sha:
        raise ValueError(
            "Training state SHA-256 mismatch: "
            f"expected {expected_state_sha}, got {actual_state_sha}"
        )
    skeleton_bytes = skeleton_path.read_bytes()
    expected_skeleton_sha = meta.get("skeleton_sha256")
    if expected_skeleton_sha:
        actual_skeleton_sha = hashlib.sha256(skeleton_bytes).hexdigest()
        if actual_skeleton_sha != expected_skeleton_sha:
            raise ValueError(
                "Training state skeleton SHA-256 mismatch: "
                f"expected {expected_skeleton_sha}, got {actual_skeleton_sha}"
            )
    skeleton = json.loads(skeleton_bytes.decode("utf-8"))
    restored = unpack_state_from_safetensors(path, skeleton)
    trainable_payload = restored.get("trainable") if isinstance(restored, dict) else None
    if not isinstance(trainable_payload, dict):
        raise ValueError("Training state file lacks trainable tensors")
    engine.load_trainable_state(_state_from_payload(trainable_payload))
    if optimizer is not None:
        _restore_optimizer(
            optimizer, restored.get("optimizer", {}), engine.trainable_parameters()
        )
    return int(meta["step"]), int(meta["cursor"]), meta.get("rng", {})


def _restore_optimizer(
    optimizer,
    opt_payload: Dict[str, Any],
    params: List[Tuple[str, torch.nn.Parameter]],
) -> None:
    with torch.no_grad():
        for name, param in params:
            entry = opt_payload.get(name)
            if not entry:
                continue
            state = optimizer.state[param]
            if entry.get("exp_avg") is not None:
                state["exp_avg"] = entry["exp_avg"].to(param.dtype).clone()
            if entry.get("exp_avg_sq") is not None:
                state["exp_avg_sq"] = entry["exp_avg_sq"].to(param.dtype).clone()
            if entry.get("step") is not None:
                state["step"] = entry["step"].to(torch.float32).clone()


def _restore_torch_rng(rng_state: Dict[str, Any]) -> None:
    torch_values = rng_state.get("torch") if isinstance(rng_state, dict) else None
    if torch_values:
        torch.set_rng_state(torch.tensor(torch_values, dtype=torch.uint8))


def evaluate_windows(
    engine: OffloadedGemma4Engine,
    windows: List[torch.Tensor],
    aux_loss_coef: float,
) -> Dict[str, Any]:
    """Measured validation loss / perplexity over held-out windows."""
    if not windows:
        raise ValueError("Validation requires at least one held-out window")
    was_training = bool(engine.training)
    if engine.trainable is not None:
        engine.trainable.eval()
    engine.training = False
    losses = []
    with torch.inference_mode():
        for window in windows:
            ids = window[:-1].unsqueeze(0)
            labels = window[1:].unsqueeze(0)
            logits, aux, _ = engine.forward(ids, training=False, return_aux_loss=True)
            loss = F.cross_entropy(logits[0].float(), labels[0], ignore_index=-100)
            total = loss + aux_loss_coef * aux.detach().float()
            losses.append(float(total.item()))
    if engine.trainable is not None and was_training:
        engine.trainable.train()
    engine.training = was_training
    mean_loss = sum(losses) / max(len(losses), 1)
    return {
        "val_loss": round(mean_loss, 6),
        "val_perplexity": round(math.exp(mean_loss), 4)
        if math.isfinite(mean_loss) and mean_loss < 700
        else None,
        "val_windows": len(windows),
        "all_finite": all(math.isfinite(x) for x in losses),
    }


def train_gemma4(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    data_dir: str | Path = "data",
    config: Optional[Gemma4TrainingConfig] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run real bounded-memory training and write honest reports."""
    from .cpu import configure_cpu_threads, memory_snapshot

    config = config or Gemma4TrainingConfig()
    if int(config.batch_size) != 1:
        raise ValueError("Bounded-memory Gemma-4 training supports batch_size=1 only")
    if int(config.max_steps) < 1:
        raise ValueError("max_steps must be >= 1")
    if int(config.val_windows) < 1:
        raise ValueError("val_windows must be >= 1")
    configure_cpu_threads(config.threads)
    torch.manual_seed(config.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()

    engine = OffloadedGemma4Engine(
        checkpoint_dir,
        dtype=torch.bfloat16,
        lora_rank=config.lora_rank,
        seed=config.seed,
        cache_recurrent_blocks=config.cache_recurrent_blocks,
    )
    aux_coef = (
        config.aux_loss_coef
        if config.aux_loss_coef is not None
        else engine.config.router_aux_loss_coef
    )
    param_names = [name for name, _ in engine.trainable_parameters()]
    trainable_params = sum(
        int(p.numel()) for _, p in engine.trainable_parameters()
    )
    optimizer = torch.optim.AdamW(
        [p for _, p in engine.trainable_parameters()],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    corpus = CodeCorpus(
        data_dir,
        checkpoint_dir,
        config.sequence_length,
        seed=config.seed,
        max_corpus_bytes=config.max_corpus_bytes,
        val_windows=config.val_windows,
    )

    start_step, cursor, rng_state = 0, 0, {}
    prior_history: List[Dict[str, Any]] = []
    prior_total_time = 0.0
    prior_val_before: Optional[Dict[str, Any]] = None
    prior_sessions = 0
    resumed_from_state = False
    if resume and (output_dir / "training_state.safetensors").exists():
        start_step, cursor, rng_state = _load_training_state(
            output_dir, engine, optimizer
        )
        _restore_torch_rng(rng_state)
        resumed_from_state = True
        prior_sessions = 0
        report_path = output_dir / "training_report.json"
        if report_path.exists():
            try:
                prior_report = json.loads(report_path.read_text(encoding="utf-8"))
                prior_training = prior_report.get("training", {})
                prior_history = [
                    entry
                    for entry in prior_training.get("history", [])
                    if isinstance(entry, dict)
                    and int(entry.get("step", 0)) <= start_step
                ]
                prior_total_time = float(
                    prior_training.get("total_time_seconds") or 0.0
                )
                prior_val_before = (
                    (prior_training.get("evaluation") or {}).get("before")
                )
                prior_sessions = int(prior_training.get("sessions") or 1)
            except Exception:
                prior_history = []
        if prior_sessions <= 0:
            prior_sessions = 1
        print(
            f"Resuming from step {start_step}, cursor {cursor} "
            f"(prior history entries: {len(prior_history)})",
            flush=True,
        )

    history: List[Dict[str, Any]] = list(prior_history)
    val_before = evaluate_windows(engine, corpus.val_windows, aux_coef)
    print("Validation before training:", val_before, flush=True)
    evaluation = {
        "before": prior_val_before if prior_val_before is not None else val_before,
        "after": None,
    }
    if resumed_from_state:
        evaluation["resumed_check"] = val_before

    step = start_step
    while step < config.max_steps:
        step_start = time.time()
        window = corpus.train_window(cursor)
        cursor += 1
        ids = window[:-1].unsqueeze(0)
        labels = window[1:].unsqueeze(0)

        engine.train()
        engine.trainable.train()
        optimizer.zero_grad(set_to_none=True)
        logits, aux, router_logits = engine.forward(
            ids, training=True, return_aux_loss=True
        )
        loss = F.cross_entropy(logits[0].float(), labels[0], ignore_index=-100)
        total_loss = loss + aux_coef * aux
        total_loss.backward()

        grad_norm = 0.0
        if config.grad_clip and config.grad_clip > 0:
            grads = [
                p.grad
                for _, p in engine.trainable_parameters()
                if p.grad is not None
            ]
            if grads:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for _, p in engine.trainable_parameters()],
                        config.grad_clip,
                    ).item()
                )
        optimizer.step()
        step += 1

        entry = {
            "step": step,
            "loss": round(float(loss.item()), 6),
            "total_loss": round(float(total_loss.item()), 6),
            "aux_loss": round(float(aux.item()), 6),
            "grad_norm": round(grad_norm, 6),
            "seconds": round(time.time() - step_start, 2),
            "router": _router_statistics(
                router_logits, engine.spec.num_routed_experts_recurrent or 1
            ),
            "rss_mb": round(memory_snapshot()["current_rss_mb"], 1),
        }
        history.append(entry)
        print(
            f"step {step}/{config.max_steps} loss={entry['loss']:.4f} "
            f"aux={entry['aux_loss']:.4f} grad={entry['grad_norm']:.3f} "
            f"({entry['seconds']}s, {entry['rss_mb']} MB RSS)",
            flush=True,
        )

        if step % config.eval_every == 0 or step == config.max_steps:
            val = evaluate_windows(engine, corpus.val_windows, aux_coef)
            entry["validation"] = val
            print("  validation:", val, flush=True)
        if step % config.save_every == 0 and step < config.max_steps:
            _persist(
                output_dir,
                engine,
                optimizer,
                step,
                cursor,
                param_names,
                history,
                evaluation,
                corpus,
                config,
                aux_coef,
                start_time,
                start_step=start_step,
                prior_total_time=prior_total_time,
                prior_sessions=prior_sessions,
                final=False,
                val_after=None,
            )

    val_after = evaluate_windows(engine, corpus.val_windows, aux_coef)
    evaluation["after"] = val_after
    report = _persist(
        output_dir,
        engine,
        optimizer,
        step,
        cursor,
        param_names,
        history,
        evaluation,
        corpus,
        config,
        aux_coef,
        start_time,
        start_step=start_step,
        prior_total_time=prior_total_time,
        prior_sessions=prior_sessions,
        final=True,
        val_after=val_after,
    )
    engine.close()
    return report


def _persist(
    output_dir: Path,
    engine: OffloadedGemma4Engine,
    optimizer: torch.optim.Optimizer,
    step: int,
    cursor: int,
    param_names: List[str],
    history: List[Dict[str, Any]],
    evaluation: Dict[str, Any],
    corpus: CodeCorpus,
    config: Gemma4TrainingConfig,
    aux_coef: float,
    start_time: float,
    *,
    start_step: int,
    prior_total_time: float,
    prior_sessions: int,
    final: bool,
    val_after: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    rng_state = {"torch": torch.get_rng_state().tolist()}
    state_meta = _save_training_state(
        output_dir, engine, optimizer, step, cursor, rng_state, param_names
    )
    state = engine.trainable_state()
    trainable_snapshot = {}
    all_trainable_finite = True
    for name, t in state.named_tensors().items():
        finite = bool(torch.isfinite(t).all().item())
        all_trainable_finite = all_trainable_finite and finite
        trainable_snapshot[name] = {
            "numel": int(t.numel()),
            "abs_mean": round(float(t.abs().mean().item()), 8) if finite else None,
            "max_abs": round(float(t.abs().max().item()), 8) if finite else None,
            "finite": finite,
        }

    history_finite = bool(history) and all(
        all(
            math.isfinite(float(entry.get(key, float("nan"))))
            for key in ("loss", "total_loss", "aux_loss", "grad_norm")
        )
        for entry in history
    )
    def _validation_ok(value: Optional[Dict[str, Any]]) -> bool:
        return bool(
            isinstance(value, dict)
            and value.get("all_finite", False)
            and isinstance(value.get("val_loss"), (int, float))
            and math.isfinite(float(value["val_loss"]))
        )

    completed_this_run = max(0, int(step) - int(start_step))
    checks = {
        "history_nonempty": bool(history),
        "all_losses_finite": history_finite,
        "all_trainable_finite": all_trainable_finite,
        "trainable_parameters_positive": trainable_params_count(state) > 0,
        "validation_before_finite": _validation_ok(evaluation.get("before")),
        "validation_after_finite": _validation_ok(val_after),
        "final_step_reached": int(step) >= int(config.max_steps),
        "steps_completed_this_run_positive": completed_this_run > 0,
        "all_trainable_state_hashes_recorded": bool(
            state_meta.get("state_sha256") and state_meta.get("skeleton_sha256")
        ),
    }
    passed = bool(final and all(checks.values()))
    session_seconds = round(time.time() - start_time, 2)
    report = {
        "identity": {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
            "architecture": "KS AMC V1 Looping Flash (LoopMoE, Gemma-4 derived)",
        },
        "base_checkpoint": str(Path(engine.checkpoint_dir)),
        "converted_from": engine.conversion.get("source_repo"),
        "model": {
            "parameter_count": int(engine.parameter_count),
            "lora_rank": int(engine.lora_rank),
            "route_experts": int(engine.spec.num_routed_experts_recurrent),
            "shared_experts": int(engine.spec.num_shared_experts),
        },
        "training": {
            "method": (
                "Frozen pretrained weights (streamed block-by-block); trained "
                "routers, recurrent loop gates and expert LoRA deltas only"
            ),
            "config": dict(config.__dict__),
            "aux_loss_coef": aux_coef,
            "trainable_parameters": trainable_params_count(state),
            "trainable_snapshot": trainable_snapshot,
            "trainable_names": sorted(state.named_tensors().keys()),
            "corpus": corpus.stats(),
            "start_step": int(start_step),
            "steps_completed_this_run": completed_this_run,
            "final_step": int(step),
            "sessions": int(prior_sessions) + 1,
            "resumed_from_checkpoint": bool(start_step > 0),
            "history": history,
            "evaluation": evaluation,
            "total_time_seconds": round(
                float(prior_total_time) + session_seconds, 2
            ),
            "session_time_seconds": session_seconds,
            "state_sha256": state_meta.get("state_sha256"),
            "skeleton_sha256": state_meta.get("skeleton_sha256"),
            "state_files": {
                "trainable_state": "training_state.safetensors",
                "skeleton": "training_state_skeleton.json",
                "meta": "training_state_meta.json",
            },
        },
        "checks": checks,
        "status": "completed" if final else "in_progress",
        "passed": passed,
    }
    _atomic_write_json(output_dir / "training_report.json", report)
    return report


def trainable_params_count(state: TrainableState) -> int:
    return sum(int(t.numel()) for t in state.named_tensors().values())


def export_serving_overlay(
    training_dir: str | Path,
    export_dir: str | Path,
    checkpoint_dir: Optional[str | Path] = None,
    *,
    allow_unpassed: bool = False,
) -> Dict[str, Any]:
    """Copy trained trainable state into a serving overlay directory.

    The 19.3 GB base checkpoint is never modified.  The export directory gets
    ``serving_overlay.json`` plus the trainable state/skeleton/meta/report;
    :class:`OffloadedGemma4Engine(checkpoint_dir, overlay_dir=export_dir)`
    validates the manifest hashes and loads the trained routers, loop gates
    and LoRA deltas on top of the frozen base weights.
    """
    training_dir = Path(training_dir)
    export_dir = Path(export_dir)
    state_file = training_dir / "training_state.safetensors"
    skeleton_file = training_dir / "training_state_skeleton.json"
    meta_file = training_dir / "training_state_meta.json"
    report_file = training_dir / "training_report.json"
    for path in (state_file, skeleton_file, meta_file, report_file):
        if not path.exists():
            raise FileNotFoundError(f"Missing training artifact: {path}")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if not allow_unpassed and not bool(report.get("passed")):
        raise RuntimeError(
            "Refusing to export an unpassed/incomplete training report "
            f"({report_file}); set allow_unpassed=True only for diagnostics"
        )
    state_sha = compute_file_sha256(state_file)
    if meta.get("state_sha256") and state_sha != meta["state_sha256"]:
        raise ValueError(
            "Training state file does not match training_state_meta.json sha256"
        )
    skeleton_sha = compute_file_sha256(skeleton_file)
    if meta.get("skeleton_sha256") and skeleton_sha != meta["skeleton_sha256"]:
        raise ValueError(
            "Training state skeleton does not match training_state_meta.json sha256"
        )
    meta_sha = compute_file_sha256(meta_file)
    report_sha = compute_file_sha256(report_file)

    # Validate the state can be unpacked before exporting it.
    skeleton = json.loads(skeleton_file.read_text(encoding="utf-8"))
    restored = unpack_state_from_safetensors(state_file, skeleton)
    if not isinstance(restored, dict) or not isinstance(
        restored.get("trainable"), dict
    ):
        raise ValueError("Training state file lacks trainable tensors")

    base_checkpoint = Path(checkpoint_dir or meta.get("base_checkpoint") or "")
    if not str(base_checkpoint) or not base_checkpoint.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found for overlay provenance: {base_checkpoint}"
        )
    base_resolved = base_checkpoint.resolve()
    export_resolved = export_dir.resolve()
    if export_resolved == base_resolved:
        raise ValueError(
            "Export directory must be separate from the base checkpoint directory"
        )
    base_integrity = base_checkpoint / "integrity.json"
    base_sha = None
    if base_integrity.exists():
        base_sha = json.loads(
            base_integrity.read_text(encoding="utf-8")
        ).get("checkpoint_sha256")
    if not base_sha:
        weights = base_checkpoint / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"Missing base weights: {weights}")
        base_sha = compute_file_sha256(weights)

    export_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    for key, src, dst_name in (
        ("trainable_state_file", state_file, "training_state.safetensors"),
        ("training_state_skeleton_file", skeleton_file, "training_state_skeleton.json"),
        ("trainable_state_meta_file", meta_file, "training_state_meta.json"),
        ("training_report_file", report_file, "training_report.json"),
    ):
        dst = export_dir / dst_name
        tmp = export_dir / (dst_name + ".tmp")
        data = src.read_bytes()
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dst)
        copied[key] = dst_name

    evaluation = (report.get("training") or {}).get("evaluation") or {}
    before = evaluation.get("before") or {}
    after = evaluation.get("after") or {}
    overlay = {
        "format": SERVING_OVERLAY_FORMAT,
        "identity": report.get("identity")
        or {
            "full_name": FULL_MODEL_NAME,
            "ai_name": AI_NAME,
            "architecture": "KS AMC V1 Looping Flash (LoopMoE, Gemma-4 derived)",
        },
        "converted_from": report.get("converted_from")
        or meta.get("converted_from"),
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": base_sha,
        "lora_rank": int(meta.get("lora_rank", 0)),
        "trainable_parameters": int(meta.get("trainable_parameters", 0)),
        "trainable_state_file": copied["trainable_state_file"],
        "training_state_skeleton_file": copied["training_state_skeleton_file"],
        "trainable_state_meta_file": copied["trainable_state_meta_file"],
        "training_report_file": copied["training_report_file"],
        "trainable_state_sha256": state_sha,
        "training_state_skeleton_sha256": skeleton_sha,
        "trainable_state_meta_sha256": meta_sha,
        "training_report_sha256": report_sha,
        "training": {
            "final_step": (report.get("training") or {}).get("final_step"),
            "trainable_parameters": (report.get("training") or {}).get(
                "trainable_parameters"
            ),
            "method": (report.get("training") or {}).get("method"),
            "val_loss_before": before.get("val_loss"),
            "val_loss_after": after.get("val_loss"),
            "total_time_seconds": (report.get("training") or {}).get(
                "total_time_seconds"
            ),
            "sessions": (report.get("training") or {}).get("sessions"),
            "checkpoint_state_sha256": state_sha,
            "training_report": copied["training_report_file"],
        },
        "parameter_count": int(
            (report.get("model") or {}).get("parameter_count")
            or meta.get("parameter_count")
            or 0
        ),
    }
    _atomic_write_json(export_dir / "serving_overlay.json", overlay)
    return overlay
