---
name: KS Data Pipeline
description: Build and run the Rust KS AMC data engine (ingest, clean, deduplicate, tokenize, pack, shard) and validate dataset outputs.
---

## When to use

Use when preparing or debugging training data for KS AMC V1 Looping Flash:
building `crates/data-engine`, converting raw code/text into binary shards,
or checking tokenizer/shard metadata.

## Workflow

1. Confirm inputs and output paths before running anything. Never overwrite an
   existing dataset directory without asking.
2. Build the Rust engine:

   ```bash
   cargo build --release -p ks-data-engine
   # binary: target/release/ks-data-engine
   ```

3. Run the pipeline. Real CLI flags live in `crates/data-engine/src/main.rs`
   (`--input`, `--output`, `--tokenizer`, `--seq-len`, `--vocab-size`,
   `--shards`, `--languages`, `--min-chars`, `--max-chars`, `--threads`).

   ```bash
   target/release/ks-data-engine \
     --input ./data/raw \
     --output ./data/processed \
     --tokenizer ./tokenizer.json \
     --seq-len 2048 --vocab-size 32768 --shards 1024 --threads 4
   ```

4. Validate artifacts on disk instead of assuming success:
   - shard files begin with magic `KSLOOPMOE` (64-byte header) and companion
     `.mask_XXXXX.bin` / `.docidx_XXXXX.bin` files exist;
   - `manifest.jsonl` provenance lines were written;
   - report actual counts/sizes read from files.

5. For quick CPU smoke workflows in this repo, `scripts/prepare_tinystories.py`
   and `scripts/convert_jsonl_to_text.py` prepare text/JSONL inputs; check their
   `--help` before use.

## Guardrails

- Do not fabricate dataset sizes, shard counts, or cleaning/dedup statistics.
  Read the files or rerun a command and report the real output.
- Do not claim other real models were trained on this data. This repository's
  data pipeline prepares shards for the KS AMC LoopMoE model and supported
  conversions only.
- Keep foreign datasets/provenance licenses intact; mention a license or
  download requirement when it applies.
- Prefer `--threads 4` on the 4-core CPU environment to stay within memory
  limits.

## Useful MCP tools

Use the `ks-amc` MCP server tools `project_status`, `list_configs`, and
`list_scripts` to confirm paths and configured vocab/sequence sizes.
