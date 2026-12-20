---
name: KS Model Conversion
description: Convert CodeParrot or Qwen2.5-Coder checkpoints into KS AMC V1 Looping Flash safetensors with preserved weights, tokenizer, and honest conversion provenance.
---

## When to use

Use when converting an existing pretrained source model into the KS AMC V1
Looping Flash LoopMoE architecture, inspecting conversion reports, or debugging
weight/tokenizer mapping.

## Supported entry points

```bash
# CodeParrot-small-multi -> checkpoints/ks_amc_flash_codeparrot
python scripts/convert_codeparrot.py \
  --source codeparrot/codeparrot-small-multi \
  --output-dir checkpoints/ks_amc_flash_codeparrot --threads 4

# Qwen2.5-Coder-0.5B-Instruct -> checkpoints/ks_amc_flash_qwen_coder
python scripts/convert_qwen_coder.py \
  --source Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --output-dir checkpoints/ks_amc_flash_qwen_coder \
  --config-out configs/qwen2.5_coder_0.5b_loopmoe.yaml --threads 4

# Gemma-4-derived WaylonJBrown/Maq-1.0-4B-SWE text backbone (streaming writer)
python scripts/convert_gemma4_maq.py \
  --source models/maq_1_0_4b_swe \
  --output-dir checkpoints/ks_amc_flash_gemma4_maq \
  --config-out configs/gemma4_maq_1_0_4b_swe_loopmoe.yaml --threads 4

# Optional truncated architecture/reference parity check before full conversion
python scripts/validate_gemma4_reference.py --source models/maq_1_0_4b_swe --threads 4
```

Check `--help` on each script for current flags (block counts, iterations,
expert counts, `--no-reference-validation`, repeatable `--prompt`, etc.) before
choosing non-defaults.

## Workflow

1. Check whether a source snapshot already exists under `models/` (local first)
   and check disk/memory headroom. The repo documents a 12 GB RSS budget and
   4 CPU threads.
2. Note what conversion actually does: it maps pretrained tensors into the
   LoopMoE structure, writes `model.safetensors`, `checkpoint_meta.json`,
   `integrity.json`, tokenizer/config/identity/conversion-report sidecars.
   It is **not** training.
3. Keep the canonical identity:
   - full name: `KS AMC V1 Looping Flash`
   - AI name: `KS AMC Flash`
   - record source repository in `conversion.source_repo` and
     `identity.json:converted_from`.
4. Inspect real outputs via `ks-amc` MCP `inspect_checkpoint` (preferred) or
   files on disk. Check:
   - `conversion_report.json` -> `passed`, mapping counts, reference logits
     diff if reference validation ran;
   - `integrity.json` -> file SHA-256, tensor count, sizes;
   - `identity.json` -> `converted_from` matches the real source.
5. Run verification:
   ```bash
   python scripts/verify_checkpoint.py --checkpoint <dir> --generate --threads 4
   ```

## Honesty / anti-fake guardrails

- Never present a converted checkpoint as "trained from scratch" or as a
  different real model (Qwen, CodeParrot, GPT, etc.). The model identity is
  KS AMC Flash; the source model is disclosed as conversion provenance.
- Do not fabricate conversion_report values, hashes, tensor counts, or logits
  agreement. Only quote what the tools wrote; if validation was skipped with
  `--no-reference-validation`, say so explicitly.
- Never claim another real model was trained/fine-tuned by this repo when only
  weight mapping/conversion occurred.
- An interrupted conversion may leave `.tmp*` files and no `model.safetensors`;
  report the checkpoint as incomplete, do not call it finished.

## Related files

- `python/ks_loopmoe/convert.py`, `python/ks_loopmoe/convert_qwen.py`
- `configs/codeparrot_small_multi_loopmoe.yaml`,
  `configs/qwen2.5_coder_0.5b_loopmoe.yaml`
- `.opencode/skills/ks-model-identity-integrity/SKILL.md`
