---
name: KS Staged Training
description: Run staged frozen-pretrained training, LoRA/GaLore, gradient checkpointing, and checkpoint recovery for KS AMC Flash on CPU.
---

## When to use

Use for training KS AMC models: the general PyTorch training script
(`python/train.py`), tiny TinyStories training, or staged training/recovery of
converted checkpoints (`scripts/train_codeparrot_staged.py`).

## Workflow

1. Identify the checkpoint and whether it is converted-only or has real
   training state. Use `ks-amc` MCP `inspect_checkpoint` (or
   `list_checkpoints`). Do not assume training already happened.
2. Stage order for converted checkpoints is `new` (routers/residuals/LoRA) ->
   `experts` -> `attention` -> `full`. Use `--stage-plan` for a cumulative
   schedule.
3. Example CPU-safe staged run (real flags in
   `scripts/train_codeparrot_staged.py`):

   ```bash
   python scripts/train_codeparrot_staged.py \
     --checkpoint checkpoints/ks_amc_flash_codeparrot/model.safetensors \
     --output-dir checkpoints/ks_amc_flash_codeparrot_staged \
     --stage new --max-steps 2 --batch-size 1 --sequence-length 16 \
     --gradient-checkpointing --threads 4
   ```

   Optional memory-efficient variants:
   - `--optimizer galore --galore-rank 16`
   - `--lora-rank 8 --lora-alpha 16`

4. For the Qwen-derived Qwen2.5-Coder checkpoint, use the real-data masked
   assistant-token LoRA workflow. It trains LoRA adapters and MoE routers,
   records measured before/after validation and behavior reports, saves
   recovery checkpoints, and can merge LoRA into a new serving checkpoint:

   ```bash
   python scripts/train_qwen_agent_lora.py \
     --checkpoint checkpoints/ks_amc_flash_qwen_coder \
     --output-dir checkpoints/ks_amc_flash_qwen_coder_agent_train \
     --export-dir checkpoints/ks_amc_flash_qwen_coder_agent_serving \
     --max-steps 120 --sequence-length 128 --batch-size 1 \
     --learning-rate 2e-4 --lora-rank 8 --lora-alpha 16 \
     --eval-steps 16 --save-every 30 --threads 4
   ```

   The script refuses to overwrite an existing serving checkpoint unless
   `--overwrite-export` is explicitly supplied. The training directory keeps
   genuine `model_step_*.safetensors` / optimizer / state artifacts; the export
   directory is the clean LoRA-merged serving checkpoint.

   **Always keep general conversational data in the mix** (`--max-general`,
   backed by the real `tatsu-lab/alpaca` sample under `models/datasets`).
   Fine-tuning only on code/tool/JSON causes catastrophic forgetting: a prior
   run answered `"hi"` with a hallucinated tool call because no general chat
   data was present. After training, verify greeting/chat behavior, not just
   code/JSON/tool outputs.

5. Gemma-4-derived checkpoint training (`scripts/train_gemma4_agent.py`):
   pretrained weights stay frozen/streamed; only routers, recurrent loop gates
   and optional routed-expert LoRA deltas train on the real code/text corpus.
   State + optimizer + RNG + cursor are saved atomically for resume, and a
   small serving overlay can be exported without rewriting the base checkpoint:

   ```bash
   python scripts/train_gemma4_agent.py \
     --checkpoint checkpoints/ks_amc_flash_gemma4_maq \
     --output-dir checkpoints/ks_amc_flash_gemma4_maq_agent_train \
     --export-dir checkpoints/ks_amc_flash_gemma4_maq_agent_serving \
     --data-dir data --max-steps 2 --sequence-length 16 --batch-size 1 \
     --lora-rank 8 --threads 4 --val-windows 2 --eval-every 1 --save-every 1 \
     --max-corpus-mb 2 --seed 42
   ```

   On CPU, allow several minutes for the first forward that populates the
   ~7 GB recurrent-block cache; do not attach a short command timeout. Resume
   uses the saved state by default (`--no-resume` disables it). Training
   exposes `--export-dir` and `--export-only`; `--no-cache-recurrent` streams
   even recurrent blocks if RAM is tighter.

6. Recovery: training writes `model_step_XXXXXXXX.safetensors`,
   `optimizer_step_XXXXXXXX.safetensors`, `training_state_step_XXXXXXXX.json`,
   and atomic `latest.json`. On restart `auto_resume` uses `latest.json` when
   valid, otherwise falls back to the newest valid checkpoint. Inspect
   `latest.json` and training state files to report the actual resumed step.
6. CPU/memory constraints: keep threads at 4 and prefer short 16-128 token
   sequences on CPU; the documented budget is 12 GB RSS.
7. For from-scratch/full runs use `python/train.py --config <yaml> --data-dir
   <shards>`; distributed `torchrun` is only meaningful when GPUs are present.

## Honesty / anti-fake guardrails

- Never invent loss curves, step counts, eval metrics, or checkpoints. Quote
  values only from actual log lines / `training_state_*.json` / saved files.
- Distinguish conversion (step 0) from real training. If only conversion ran,
  do not describe the checkpoint as trained.
- Do not claim training of another real model (Qwen, CodeParrot, etc.). If
  asked to "train" one without a real pipeline, say what actually exists here:
  conversion of supported architectures plus staged training of the KS AMC
  LoopMoE checkpoint.
- Do not fabricate `latest.json`, integrity manifests, or identity metadata.

## Related skills

- `ks-model-conversion`
- `ks-verify-and-test`
- `ks-model-identity-integrity`
