# AGENTS.md — KS AMC V1 Looping Flash

Project guidance for coding agents working in this repository.

## Project summary

**KS AMC V1 Looping Flash** is a from-scratch PyTorch implementation of a
Looped Mixture-of-Experts Transformer (`LoopMoE`) with a Rust data engine. It
also supports converting pretrained GPT-2/Qwen-style checkpoints into the
LoopMoE architecture with preserved weights and tokenizer.

Current models / checkpoints:
- Identity: full name `KS AMC V1 Looping Flash`, AI name `KS AMC Flash`.
- `checkpoints/ks_amc_flash_codeparrot`: converted from
  `codeparrot/codeparrot-small-multi` (step 0 conversion).
- `checkpoints/ks_amc_flash_qwen_coder`: conversion workdir for
  `Qwen/Qwen2.5-Coder-0.5B-Instruct` (may be incomplete; inspect metadata
  rather than assuming weights exist).
- `checkpoints/ks_amc_tinystories.pt`: tiny TinyStories chat checkpoint.

## Agent skills and MCP servers

Project skills live in `.opencode/skills/` and are automatically discovered by
OpenCode:

- `ks-data-pipeline` — Rust data engine build/run and shard validation.
- `ks-model-conversion` — CodeParrot/Qwen conversion into LoopMoE safetensors.
- `ks-staged-training` — staged freezing, LoRA/GaLore, checkpoint recovery.
- `ks-inference-webui` — CPU/INT8 inference and `webtest/server.py` WebUI.
- `ks-verify-and-test` — `scripts/verify_checkpoint.py` and unittest suite.
- `ks-model-identity-integrity` — mandatory honesty/identity policy.

MCP servers are configured in `opencode.json`:

- `ks-amc` (local, stdlib-only, read-only): project/checkpoint/config/script
  inspection and identity audit tools from `.opencode/mcp/ks_amc_mcp.py`.
- `context7` (remote): library documentation lookup.

## Non-negotiable honesty and identity rules

1. **Never impersonate another real model.** Identify as KS AMC Flash / KS AMC
   V1 Looping Flash. Do not claim to be Qwen, CodeParrot, GPT, Claude, Gemini,
   DeepSeek, Llama, or any other real model.
2. **Never fake training of other real models.** Do not invent training runs,
   fine-tuning, datasets, step counts, losses, benchmarks, logs, checkpoint
   files, or "trained" claims for any other real model. If an artifact was not
   produced on disk by a real command, do not claim it exists.
3. **Disclose conversion provenance.** Converted checkpoints must keep and
   report `conversion.source_repo` / `identity.json:converted_from`. Conversion
   (step-0 weight mapping) is not training; never call a converted-only
   checkpoint "trained beyond conversion".
4. **Skills and MCP tools must stay truthful.** Tools must read real files and
   return real values or explicit errors. Never fabricate or alter metadata,
   integrity hashes, metrics, or test results to make something look complete.
5. **WebUI replies must stay in-character and factual.** Do not add canned
   replies claiming another model's lineage/training. Actual checkpoint source
   belongs in `converted_from` metadata.

Read `.opencode/skills/ks-model-identity-integrity/SKILL.md` for the full
policy and checklist before changing identity, conversion, training, or
inference behavior.

## Common commands

```bash
# Python tests (stdlib unittest; no GPU required)
python -m unittest discover -s tests -v

# Verify a safetensors checkpoint
python scripts/verify_checkpoint.py \
  --checkpoint checkpoints/ks_amc_flash_codeparrot \
  --generate --max-new-tokens 8 --threads 4

# Build Rust data engine
cargo build --release -p ks-data-engine

# Convert CodeParrot / Qwen coder
python scripts/convert_codeparrot.py --output-dir checkpoints/ks_amc_flash_codeparrot
python scripts/convert_qwen_coder.py --output-dir checkpoints/ks_amc_flash_qwen_coder

# Qwen-derived real-data masked LoRA/router training and clean serving export
python scripts/train_qwen_agent_lora.py \
  --checkpoint checkpoints/ks_amc_flash_qwen_coder \
  --output-dir checkpoints/ks_amc_flash_qwen_coder_agent_train \
  --export-dir checkpoints/ks_amc_flash_qwen_coder_agent_serving \
  --max-steps 120 --sequence-length 128 --batch-size 1 --threads 4

# Staged CPU training
python scripts/train_codeparrot_staged.py \
  --checkpoint checkpoints/ks_amc_flash_codeparrot/model.safetensors \
  --output-dir checkpoints/ks_amc_flash_codeparrot_staged \
  --stage new --max-steps 2 --sequence-length 16 --gradient-checkpointing --threads 4

# CPU inference / WebUI
python scripts/infer_codeparrot.py --prompt "def hello_world():" --max-new-tokens 48 --threads 4
python scripts/infer_qwen_agent.py --mode chat --prompt "Write a Python function add(a, b)." --threads 4
python webtest/server.py --port 8081 --checkpoint checkpoints/ks_amc_flash_codeparrot \
  --tokenizer checkpoints/ks_amc_flash_codeparrot --threads 4
```

## Environment and safety constraints

- CPU environment: use 4 threads (`--threads 4`, OMP/MKL configured by
  `ks_loopmoe.cpu`). Documented memory budget is 12 GB RSS; avoid loading
  multi-GB checkpoints unnecessarily and never build full Python state dicts
  for safetensors.
- Large artifacts (`checkpoints/`, `models/`, `data/`, `target/`) are ignored
  by git; do not commit them.
- Do not overwrite existing checkpoints or datasets without confirming; an
  interrupted conversion can leave `.tmp*` files and no final weights.
- Report actual command output/failures; do not claim tests or verifications
  passed unless they were run and passed.
