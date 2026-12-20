---
name: KS Inference and WebUI
description: Run CPU float32 or dynamic INT8 inference and serve the KS AMC Flash chat/code WebUI, including checkpoint selection and health checks.
---

## When to use

Use when generating text/code from a KS AMC checkpoint, benchmarking CPU
inference, or launching/debugging the `webtest` WebUI server.

## Workflow

1. Pick a real checkpoint via `ks-amc` MCP `list_checkpoints` /
   `inspect_checkpoint`. Note whether it is converted-only, and which tokenizer
   matches it.
2. CLI inference (`scripts/infer_codeparrot.py`):

   ```bash
   python scripts/infer_codeparrot.py \
     --checkpoint checkpoints/ks_amc_flash_codeparrot \
     --prompt "def hello_world():" \
     --max-new-tokens 48 --temperature 0.2 --threads 4 --verify-integrity

   # Dynamic INT8
   python scripts/infer_codeparrot.py \
     --checkpoint checkpoints/ks_amc_flash_codeparrot \
     --prompt "def hello_world():" --max-new-tokens 48 --threads 4 --int8
   ```

3. WebUI server (`webtest/server.py`):

   ```bash
   python webtest/server.py --host 0.0.0.0 --port 8081 \
     --checkpoint checkpoints/ks_amc_flash_codeparrot \
     --tokenizer checkpoints/ks_amc_flash_codeparrot --threads 4
   # optional: --int8 [--keep-lm-head-fp32]
   ```

   Check `GET /health` and `POST /api/chat`. Default checkpoint remains
   `checkpoints/ks_amc_tinystories.pt` with root `tokenizer.json`.

   For a Qwen-derived KS AMC checkpoint, pass its directory and optional
   `--mode qwen` (or rely on `auto` detection). The official Qwen chat
   tokenizer, KS AMC system prompt, structured-JSON validation, and
   `<tool_call>` parsing are then available:

   ```bash
   python webtest/server.py --host 0.0.0.0 --port 8082 \
     --checkpoint checkpoints/ks_amc_flash_qwen_coder_agent_serving \
     --mode qwen --threads 4
   ```

   `/api/chat` accepts optional `response_format: "json"` with `json_schema`,
   and optional `tools`; responses report `json_valid`/`json_errors` or
   `tool_calls`/`tool_parse_valid`/`tool_errors` truthfully. The `/api/chat/stream`
   SSE endpoint and WebUI agent options work for both Qwen-derived and
   Gemma-4-derived chat checkpoints.

   For a Gemma-4-derived KS AMC checkpoint (for example
   `checkpoints/ks_amc_flash_gemma4_maq`), `auto` and `gemma4` modes use the
   memory-bounded `OffloadedGemma4Engine` instead of materialising the ~19.3 GB
   checkpoint in RAM. Pass an optional trained serving overlay directory:

   ```bash
   python webtest/server.py --host 0.0.0.0 --port 8083 \
     --checkpoint checkpoints/ks_amc_flash_gemma4_maq \
     --overlay-dir checkpoints/ks_amc_flash_gemma4_maq_agent_serving \
     --mode gemma4 --threads 4
   ```

   The server loads the official Gemma tokenizer/chat template, preserves
   native `<|tool_call>...<tool_call|>` syntax while decoding, and reports
   `converted_from`, `training`, `overlay`, `lora_rank`, and
   `trainable_parameters` in `/health`. The first forward materialises the
   ~7 GB recurrent-block cache from disk; allow minutes on CPU. Do not use
   resident loading or `--int8` for these checkpoints.

4. CPU guidance: keep 4 threads; dynamic INT8 lowers RSS but may change greedy
   continuations compared with float32. Report measured values only.
5. For quick generation through Python, use
   `ks_loopmoe.inference.load_checkpoint`, `load_tokenizer`, `generate_text`.

## Honesty / anti-fake guardrails

- The assistant and WebUI model identity is **KS AMC Flash** (`KS AMC V1
  Looping Flash`). Never impersonate Qwen, CodeParrot, GPT, Claude, DeepSeek,
  or another real model in replies or labels.
- Small-talk / deterministic replies in `webtest/server.py` must remain
  truthful about being a local KS AMC model. When provenance is asked, refer to
  the checkpoint's real `converted_from` value; do not deny conversion or claim
  unrelated training.
- Never fake generation results, tok/s, latency, or RSS numbers. Run the
  command and report actual output, including failures or OOM.
- Do not add canned replies claiming another real model was trained here.

## Relevant MCP tools

`ks-amc` (`list_checkpoints`, `inspect_checkpoint`, `project_status`) and
`context7` for library/API docs if needed.
