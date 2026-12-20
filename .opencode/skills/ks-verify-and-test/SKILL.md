---
name: KS Verify and Test
description: Verify KS AMC checkpoints, integrity manifests, identity/provenance, and run the Python unittest suite or optimization benchmarks.
---

## When to use

Use before reporting that a checkpoint, conversion, training step, or code
change works, or when asked to run the project's tests/verification.

## Workflow

1. Checkpoint verification (`scripts/verify_checkpoint.py`):

   ```bash
   python scripts/verify_checkpoint.py \
     --checkpoint checkpoints/ks_amc_flash_codeparrot \
     --generate --max-new-tokens 8 --threads 4 \
     --json-out checkpoints/ks_amc_flash_codeparrot/verify_report.json
   ```

   It checks path resolution, metadata/identity/config consistency, conversion
   report cross-checks, SHA-256 integrity manifest, tokenizer/EOS, tensor load,
   tied embeddings, parameter count, finiteness, and generation smoke test.
   During iteration you may use `--skip-integrity`, `--skip-tokenizer`, or
   `--skip-model`; state clearly which checks were skipped.

   Gemma-4-derived checkpoints are auto-detected and verified through the
   memory-bounded offloaded engine (not resident load). Add `--overlay-dir` to
   verify a trained serving overlay and report its provenance/hashes:

   ```bash
   python scripts/verify_checkpoint.py \
     --checkpoint checkpoints/ks_amc_flash_gemma4_maq \
     --overlay-dir checkpoints/ks_amc_flash_gemma4_maq_agent_serving \
     --generate --max-new-tokens 4 --threads 4 \
     --json-out checkpoints/ks_amc_flash_gemma4_maq/verify_report.json
   ```

2. Fast provenance/identity inspection without loading weights: use `ks-amc`
   MCP `audit_checkpoints` and `inspect_checkpoint`.
3. Run unit tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

   The suite covers conversion mapping, safetensors round-trip/corruption,
   gradient checkpointing, LoRA, masked assistant-token loss and selected
   logits, differentiable router auxiliary gradients, real Qwen-derived data
   provenance/chat-prefix checks, JSON/tool-call parsing, LoRA merge/export,
   dynamic INT8, GaLore, staged recovery, plus skills/MCP config checks.
   Report real pass/fail counts.
4. Optional benchmark (isolated child processes):

   ```bash
   python scripts/evaluate_optimizations.py --threads 4
   ```

5. If verification fails, report the exact failed check/error and do not
   summarize it as passed.

## Honesty / anti-fake guardrails

- Never fabricate test results, hashes, check counts, benchmark numbers, or
  verification reports. If a command was not run, say it was not run.
- Never edit `integrity.json`, `identity.json`, `conversion_report.json`, or
  training state to make checks pass falsely. Fix the actual artifact or report
  the failure.
- If a checkpoint is converted-only (step 0), verification does not turn it
  into a "trained" model; describe it accurately.
- Never claim another real model was trained based on tests or conversion
  reports.

## Related skills

- `ks-model-identity-integrity`
- `ks-model-conversion`
- `ks-staged-training`
