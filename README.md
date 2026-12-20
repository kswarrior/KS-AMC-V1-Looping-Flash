# KS AMC V1 Looping Flash

**KS AMC V1 Looping Flash** is a from-scratch implementation of a **Looped Mixture-of-Experts (MoE) Transformer** specialized for code generation. It features a recurrent architecture where a set of Transformer blocks are shared across multiple iterations, enabling deeper effective models with fewer unique parameters.

## Architecture

```
Input → Prefix Blocks → [Recurrent Blocks] × N iterations → Suffix Blocks → Output
```

### Default Configuration (Experimental)

| Component | Value |
|-----------|-------|
| Hidden Dimensions | 512 |
| Attention Heads | 8 |
| KV Heads (GQA) | 4 |
| Prefix Blocks | 2 |
| Recurrent Blocks | 4 (shared) |
| Suffix Blocks | 2 |
| Recurrent Iterations | 3 |
| **Unique Blocks** | **8** |
| **Effective Depth** | **16** |
| Routed Experts | 8 |
| Shared Experts | 1 |
| Top-K Routing | 2 |
| MLP Ratio | 4 (SwiGLU) |
| Vocabulary | 32K BPE |
| Max Sequence | 2048 |

### Key Features

- **RMSNorm** — Root Mean Square normalization
- **RoPE** — Rotary Positional Embeddings (θ=100K)
- **GQA** — Grouped Query Attention (8 Q heads, 4 KV heads)
- **SwiGLU** — Swish-Gated Linear Units in experts
- **Top-K Router** — Learned routing with load balancing aux loss
- **Gradient Checkpointing** — Memory-efficient training

## Repository Structure

```
KS-AMC-V1-Looping-Flash/
├── Cargo.toml                    # Rust workspace
├── crates/
│   ├── data-engine/              # Dataset processing pipeline
│   │   ├── src/
│   │   │   ├── ingestion.rs      # File/directory ingestion
│   │   │   ├── cleaning.rs       # Code cleaning (tree-sitter)
│   │   │   ├── deduplication.rs  # Exact + MinHash LSH dedup
│   │   │   ├── language_id.rs    # Language detection
│   │   │   ├── tokenization.rs   # HF tokenizers integration
│   │   │   ├── packing.rs        # Best-fit sequence packing
│   │   │   ├── sharding.rs       # Binary shard writing
│   │   │   ├── provenance.rs     # License/metadata tracking
│   │   │   └── main.rs           # CLI entry point
│   │   └── Cargo.toml
│   └── tokenizer/                # Tokenizer utilities
├── python/
│   ├── ks_loopmoe/
│   │   ├── __init__.py
│   │   ├── config.py             # Model configuration
│   │   ├── model.py              # LoopMoE architecture, gradient checkpointing
│   │   ├── convert.py            # Memory-mapped CodeParrot conversion/validation
│   │   ├── checkpoint.py         # Safetensors mmap I/O, integrity, state packing
│   │   ├── inference.py          # .safetensors/.pt/directory loading & generation
│   │   ├── cpu.py                # OMP/MKL/PyTorch thread + RSS helpers
│   │   ├── quantization.py       # Dynamic INT8 CPU quantization
│   │   ├── optimizations.py      # Staged freeze, LoRA, GaLore-style AdamW
│   │   ├── training.py           # Masked training loop, staged schedule, recovery
│   │   ├── chat.py               # Qwen chat template, JSON schema, tool calls
│   │   ├── qwen_data.py          # Real CodeAlpaca/Hermes collection and packing
│   │   ├── qwen_training.py      # Training audit and LoRA-merged export helpers
│   │   ├── data.py               # Data loading (binary shards)
│   │   └── eval.py               # Evaluation utilities
│   ├── train.py                  # Main training script
│   └── pyproject.toml
├── scripts/
│   ├── convert_codeparrot.py     # Download/convert/validate/save/infer CodeParrot
│   ├── convert_qwen_coder.py     # Convert/validate Qwen2.5-Coder checkpoint
│   ├── infer_codeparrot.py       # CPU code inference (float32 or dynamic INT8)
│   ├── infer_qwen_agent.py       # Qwen-derived chat / JSON / tool inference
│   ├── train_codeparrot_staged.py # Frozen-pretrained staged training + recovery
│   ├── train_qwen_agent_lora.py  # Real masked LoRA/router training + export
│   └── evaluate_optimizations.py # Isolated CPU optimization/memory benchmarks
├── tests/
│   └── test_ks_loopmoe_pipeline.py # unittest suite for the CPU pipeline
├── webtest/
│   ├── server.py                  # Chat / JSON / tools WebUI and API server
│   └── index.html                 # WebUI client
├── configs/
│   ├── small.yaml                # Default config
│   ├── tiny_tinystories.yaml     # Tiny TinyStories chat model config
│   ├── codeparrot_small_multi_loopmoe.yaml  # Converted CodeParrot config
│   └── qwen2.5_coder_0.5b_loopmoe.yaml     # Converted Qwen2.5-Coder config
├── .opencode/
│   ├── skills/                   # Project agent skills (SKILL.md per skill)
│   └── mcp/ks_amc_mcp.py         # Local read-only project MCP server
├── opencode.json                 # Project MCP server configuration
├── AGENTS.md                     # Agent guide and honesty/identity rules
└── README.md
```

## Quick Start

### 1. Build Rust Data Engine

```bash
cd crates/data-engine
cargo build --release
# Binary at: target/release/ks-data-engine
```

### 2. Prepare Data

```bash
# Ingest, clean, deduplicate, tokenize, and shard code data
ks-data-engine \
  --input /path/to/code \
  --output ./data/processed \
  --tokenizer ./tokenizer.json \
  --seq-len 2048 \
  --vocab-size 32768 \
  --shards 1024
```

### 3. Train Tokenizer

```bash
cd python
uv sync --extra gpu
python -m ks_loopmoe.tokenizer train \
  --input ./data/raw/*.txt \
  --output ./tokenizer.json \
  --vocab-size 32768
```

### 4. Train Model

```bash
# Single GPU
python train.py --config configs/small.yaml --data-dir ./data/processed

# Multi-GPU (8 GPUs)
torchrun --nproc_per_node=8 python train.py --config configs/small.yaml --data-dir ./data/processed
```

## Pretrained CodeParrot Conversion (KS AMC Flash)

The repository can convert `codeparrot/codeparrot-small-multi` (GPT-2, 12 layers,
hidden size 768, 12 heads, vocabulary 32,768) into **KS AMC V1 Looping Flash**
with AI identity **KS AMC Flash**, preserving the pretrained weights and the
original CodeParrot tokenizer/vocabulary.

### Converted Architecture

| Component | Value |
|-----------|-------|
| Source | `codeparrot/codeparrot-small-multi` |
| Unique blocks | 12 (5 prefix / 2 recurrent / 5 suffix) |
| Recurrent iterations | 2 |
| Effective depth | 14 (5 + 2×2 + 5) |
| Routed / shared experts | 4 routed + 1 shared, top-k = 2 |
| Attention | 12 heads, 12 KV heads (full MHA), biases preserved |
| MLP | GELU-fast (`gelu_fast`), hidden 3072 |
| Normalization | LayerNorm (ε = 1e-5) |
| Positions | Learned absolute embeddings, max sequence 1024 |
| Vocabulary | 32,768 (CodeParrot BPE, `<|endoftext|>` id = 0) |
| Precision / device | float32, CPU |
| Parameters | 337.72M (1.23 GiB `model.safetensors`) |
| Measured peak RSS | 3051.5 MB (conversion + validation + inference; budget 12 GB) |
| Inference threads | 4 intra-op, 1 inter-op (OMP/MKL bounded) |

### Conversion Mapping

- `transformer.wte.weight` → `tok_emb.weight` and tied `lm_head.weight`
- `transformer.wpe.weight` → `pos_emb.weight`
- `transformer.ln_f` → `final_norm`
- Each GPT-2 layer's `ln_1`/`ln_2`, fused `c_attn` (split into Q/K/V with
  Conv1D→Linear transpose), `c_proj`→`o_proj`, and MLP weights/biases are mapped
  in order into the 12 unique LoopMoE blocks.
- Each block's pretrained MLP is copied to its shared and routed experts with the
  down-projection scaled by 0.5. Since top-k routing weights sum to 1, the
  combined experts exactly reproduce the original MLP before training.
- Routers are newly initialized (`normal(0, 0.02)`); residual scales are ones.
- All 149 source parameter tensors are mapped; 24 GPT-2 causal-mask buffers are
  ignored because causal masks are computed analytically.

### Memory-Efficient Conversion and Safetensors Loading

- **Source memory mapping**: `pytorch_model.bin` is opened with
  `torch.load(..., map_location="cpu", weights_only=True, mmap=True)`; 149
  float16 parameter tensors are touched layer-by-layer (24 GPT-2 causal-mask
  buffers are ignored/recomputed).
- **Meta construction**: the 337.72M target model is built on `meta`, moved to
  CPU with `to_empty` (no random re-initialization of pretrained slots), tied
  `lm_head`/`tok_emb` storage is restored, non-persistent buffers (causal
  masks/router counters) are recomputed, and only genuinely new components
  (routers, residual scales) are initialized.
- **Safetensors checkpoint**: `save_model_safetensors` streams live model
  tensors atomically to `model.safetensors`, dropping the shared-storage
  `lm_head.weight` alias and recording it in metadata. Metadata (model config,
  identity, source hashes, conversion info) is embedded in the safetensors
  header (`ks_amc_meta`) and mirrored in `checkpoint_meta.json`.
- **Memory-mapped tensor-by-tensor loading**: `safe_open` maps the file and
  copies one tensor at a time into a meta-initialized model; no full Python
  state dict is built. The load report records 412 tensors, 1288.3 MB loaded,
  and per-layer group byte counts.
- **Integrity manifests**: `integrity.json` stores the checkpoint file size,
  file SHA-256, and per-tensor SHA-256/shape/dtype/byte count. Conversion also
  verifies all 388 mapped target tensors exactly match source transforms
  (max abs diff `0.0`), and hashes all 149 source tensors plus the source file.
- **CPU thread control**: `ks_loopmoe/cpu.py` sets `OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and
  `NUMEXPR_NUM_THREADS` before PyTorch is imported in all entry scripts, then
  configures `torch.set_num_threads(4)` and inter-op threads `1`.

Validation on the restored checkpoint: weight mapping max abs diff `0.0` (388
tensors), end-to-end reference logits max abs diff `8.58e-6`, cosine similarity
`1.00000000`, top-1 agreement `100%`, tokenizer vocab 32,768 and byte-identical
tokenizer vocabulary files, EOS id `0`.

### CPU Inference (Float32 and Dynamic INT8)

```bash
# Float32 CPU code generation (checkpoint directory resolves model.safetensors)
python scripts/infer_codeparrot.py \
  --prompt "def hello_world():" \
  --max-new-tokens 48 --temperature 0.2 --threads 4 --verify-integrity

# Dynamic INT8 inference (181 Linear layers quantized to qint8 weights)
python scripts/infer_codeparrot.py \
  --prompt "def hello_world():" \
  --max-new-tokens 48 --threads 4 --int8
# Optional: --keep-lm-head-fp32 to preserve higher logit fidelity on output head

# Serve the converted code model in the WebUI
python webtest/server.py --port 8081 \
  --checkpoint checkpoints/ks_amc_flash_codeparrot \
  --tokenizer checkpoints/ks_amc_flash_codeparrot --threads 4
# Add --int8 for dynamic INT8 serving
```

`load_checkpoint` accepts `.safetensors`, legacy `.pt`, or a checkpoint
directory. The WebUI defaults remain the tiny TinyStories chat checkpoint
(`checkpoints/ks_amc_tinystories.pt` + root `tokenizer.json`), and that legacy
`.pt` checkpoint remains loadable/generatable.

### Standalone Checkpoint Verification

`scripts/verify_checkpoint.py` validates a converted checkpoint without the
training pipeline. It checks path resolution, embedded/sidecar metadata and
identity, config consistency, conversion-report cross-checks, the SHA-256
integrity manifest (or training-state SHA-256 for staged training checkpoints),
tokenizer vocabulary/EOS, tensor-by-tensor model load, tied embeddings,
parameter count, weight finiteness, and an optional deterministic generation
smoke test. It exits non-zero if any check fails.

```bash
python scripts/verify_checkpoint.py \
  --checkpoint checkpoints/ks_amc_flash_codeparrot \
  --generate --max-new-tokens 8 --threads 4 \
  --json-out checkpoints/ks_amc_flash_codeparrot/verify_report.json
```

Use `--skip-integrity`, `--skip-tokenizer`, or `--skip-model` to shorten runs
during development.

### Conversion Memory Stages (Measured)

Peak conversion/validation/inference RSS is 3132.9 MB (25% of the 12 GB budget):

| Stage | Current RSS (MB) | Peak RSS (MB) |
|-------|------------------|---------------|
| Source mmap loaded | 306.8 | 306.6 |
| Meta model materialized | 420.1 | 419.7 |
| Weights mapped layer-by-layer | 1920.2 | 1962.2 |
| Integrity hashes computed | 1928.2 | 2207.9 |
| Source mmap released | 1715.7 | 2207.9 |
| Validation complete | 1844.7 | 2555.2 |
| Safetensors saved | 1844.7 | 2555.2 |
| Integrity verified | 1844.8 | 3132.9 |
| Model freed before reload | 559.4 | 3132.9 |
| Inference complete | 1681.2 | 3132.9 |

Float32 inference after load uses ~1658 MB RSS (1726.7 MB with integrity
verification); dynamic INT8 drops post-quantization RSS to ~986-1050 MB.
Staged training with gradient checkpointing on the `new` stage stays well
under the 12 GB budget for 16-token sequences on 4 CPU cores.

### Staged Freezing, LoRA, GaLore, and Recovery

Pretrained weights are frozen initially; only new router/residual parameters
(36,876 params, 0.011% of the model) are trained in the `new` stage. Later
stages can unfreeze `experts` (283.38M, 83.91%), `attention` (311.73M, 92.30%),
or the `full` model via `--stage-plan`.

```bash
# Train new components first, save safetensors training checkpoints,
# and automatically resume/fall back to the newest valid checkpoint.
python scripts/train_codeparrot_staged.py \
  --checkpoint checkpoints/ks_amc_flash_codeparrot/model.safetensors \
  --output-dir checkpoints/ks_amc_flash_codeparrot_staged \
  --stage new --stage-plan new:100,experts:500 \
  --max-steps 500 --sequence-length 128 --gradient-checkpointing \
  --threads 4

# Optional memory-efficient training variants:
#   --optimizer galore --galore-rank 16   (low-rank projected optimizer states)
#   --lora-rank 8 --lora-alpha 16         (frozen base + trainable adapters)
```

Training checkpoints write `model_step_XXXXXXXX.safetensors`,
`optimizer_step_XXXXXXXX.safetensors`, JSON skeleton/metadata
`training_state_step_XXXXXXXX.json`, and an atomic `latest.json` pointer (plus
`model_latest.safetensors`/`optimizer_latest.safetensors` convenience links).
`save_on_interrupt` handles `KeyboardInterrupt`/`SIGTERM` and exception exit
paths. On restart, `auto_resume` uses `latest.json` when valid, otherwise
scans newest-to-oldest and falls back to the newest checkpoint whose size,
SHA-256, metadata, and safetensors headers validate. `keep_last_n` controls
retention.

### Optimization Evaluation (4 CPU cores, 12 GB budget)

Run each measurement in an isolated child process:

```bash
python scripts/evaluate_optimizations.py --threads 4 \
  --keep-lm-head-fp32   # optional INT8 variant flag
```

Measured results from `checkpoints/ks_amc_flash_codeparrot/optimization_eval.json`:

| Technique | Result |
|-----------|--------|
| Float32 baseline | 16.9 tok/s; 1288.3 MB model tensors; 1.30 s load; RSS after load 1658 MB; peak RSS 2925 MB |
| Dynamic INT8 | 181 Linear layers; 421.2 MB tensors (3.06× reduction); RSS after quantization 1050 MB; 39.3 tok/s (2.33×); cosine 0.9952; top-1 92.3%; top-5 90.8%; greedy continuation differs |
| Gradient checkpointing | Exact loss/grad equivalence (max abs diff 0.0 across 24 trainable router/residual tensors); 1.70× forward+backward time (0.308 s → 0.524 s), trading activation memory for recompute |
| Staged freezing | `new` 36,876 trainable (0.011%) → `experts` 283.38M (83.91%) → `attention` 311.73M (92.30%) → `full` 337.72M |
| LoRA (rank 4, alpha 8) | 168 Linear modules wrapped, 2.14M adapter params (0.629%); initial logit diff 0.0; one step 0.38 s; frozen base unchanged, adapters updated |
| GaLore-style AdamW (rank 16) | On 768×3072 weight: optimizer state 18.87 MB → 0.44 MB (42.67× reduction); 1.54× step time overhead; finite updates |

Dynamic INT8 is implemented with direct
`torch.ao.nn.quantized.dynamic.Linear.from_float` replacement because this
PyTorch CPU build's `quantize_dynamic` path left modules unquantized.

### Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers synthetic GPT-2→LoopMoE conversion mapping, safetensors
round-trip/tied-alias/integrity corruption detection, nested optimizer state
packing, exact gradient checkpointing, LoRA identity/frozen-base updates,
masked assistant-token loss and selected-logit equivalence, differentiable
router auxiliary gradients, real Qwen-derived data provenance and exact chat
prefixes, JSON/tool-call parsing, LoRA merge/export, dynamic INT8, GaLore state
reduction, staged checkpoint fallback/recovery, generated code continuation
using the converted checkpoint when present, and skills/MCP configuration plus
identity/provenance audit checks.

The converter writes `model.safetensors`, `checkpoint_meta.json`,
`integrity.json`, `tokenizer.json`, `tokenizer_config.json`, byte-identical
`vocab.json`/`merges.txt`, `config.json`/`config.yaml`, `identity.json`,
`conversion_report.json`, and `sample_outputs.txt` into the checkpoint
directory. Converting all 12 layers with `num_recurrent_iterations=1`
reproduces the original CodeParrot logits to a max absolute difference of
`8.6e-6` with cosine similarity `1.00000000` and 100% top-1/top-5 agreement.
The default WebUI remains compatible with the tiny TinyStories chat
checkpoint; the converted code model can be served on another port with
`--checkpoint checkpoints/ks_amc_flash_codeparrot`.

## Qwen2.5-Coder Conversion and Agent Training (KS AMC Flash)

The repository also converts `Qwen/Qwen2.5-Coder-0.5B-Instruct` into the same
canonical **KS AMC V1 Looping Flash** / **KS AMC Flash** identity. The
conversion is weight mapping only: it is not training of Qwen or any other
vendor model, and the checkpoint retains `converted_from` /
`conversion.source_repo` provenance.

### Converted Architecture

| Component | Value |
|-----------|-------|
| Source | `Qwen/Qwen2.5-Coder-0.5B-Instruct` |
| Source layers | 24 |
| Unique blocks | 24 (8 prefix / 8 recurrent / 8 suffix) |
| Recurrent iterations | 2 |
| Effective depth | 32 (8 + 2×8 + 8) |
| Routed / shared experts | 2 routed + 1 shared, top-k = 1 |
| Attention | 14 query heads, 2 KV heads, head dim 64; QKV biases preserved |
| MLP | SwiGLU, hidden 4864 |
| Normalization / positions | RMSNorm ε=1e-6; RoPE θ=1e6, `hf_rotate_half` |
| Vocabulary / context | 151,936 config rows / 151,665 tokenizer tokens; 4096 |
| Precision / device | float32, CPU |
| Parameters | 1,121.649M (4278.8 MB `model.safetensors`) |
| Measured peak RSS | 10,182.3 MB during conversion/validation (12 GB budget) |

Each source SwiGLU MLP is reused by the block's shared and routed experts:
`gate_up_proj=[up_proj; gate_proj]` and `down_proj×0.5`. At conversion time,
the shared average plus the top-k weighted routed experts reconstruct the
original MLP. Routers and residual scales are the newly introduced trainable
components.

Measured conversion checks from
`checkpoints/ks_amc_flash_qwen_coder/conversion_report.json`:

- all 290 source tensors mapped;
- 362 target tensors exactly match the mapped source transforms
  (`max_abs_diff=0.0`);
- reference comparison with official Qwen2 at `num_recurrent_iterations=1`:
  max abs diff `3.62396240234375e-05`, cosine similarity `1.00000000`,
  top-1/top-5 agreement `1.0`;
- saved checkpoint uses `num_recurrent_iterations=2`, so it intentionally does
  not match a single-pass Qwen forward at every layer.

### Real Agent Data and Masked Training

`python/ks_loopmoe/qwen_data.py` filters and hashes real public examples from:

- `sahil2801/CodeAlpaca-20k` (code instructions)
- `NousResearch/hermes-function-calling-v1` function-calling single-turn
- `NousResearch/hermes-function-calling-v1` JSON-mode single-turn
- `tatsu-lab/alpaca` (general natural-language instructions; a 1,800-row sample
  fetched via the HuggingFace datasets-server, stored with its own SHA-256)

**Why the general Alpaca data matters:** an earlier run fine-tuned only on
code/tool/JSON data and the model forgot everyday chat — it answered `"hi"`
with a hallucinated tool call. That is catastrophic forgetting. Mixing general
conversational examples (≈38% of the balanced training set) keeps greeting and
general instruction behavior intact while the code/JSON/tool skills are learned.

The official Qwen tokenizer/chat template is reused unchanged. Assistant turns
alone are supervised; prompts and document separators are masked out. Every
collected example records whether its rendered generation prompt is an exact
token prefix of the full example.

The training script trains LoRA adapters and MoE routers with an
assistant-token-only cross-entropy loss plus the differentiable MoE
load-balancing auxiliary loss. It writes real recovery checkpoints, measured
before/after validation and fixed JSON/tool/code behavior reports, parameter
update summaries, and router utilization. It then merges LoRA into a new clean
serving checkpoint; existing checkpoints are never overwritten unless
`--overwrite-export` is explicitly supplied.

```bash
python scripts/train_qwen_agent_lora.py \
  --checkpoint checkpoints/ks_amc_flash_qwen_coder \
  --output-dir checkpoints/ks_amc_flash_qwen_coder_agent_train \
  --export-dir checkpoints/ks_amc_flash_qwen_coder_agent_serving \
  --max-steps 200 --sequence-length 128 --batch-size 1 \
  --learning-rate 2e-4 --lora-rank 8 --lora-alpha 16 \
  --max-general 1500 --max-general-tokens 256 \
  --eval-steps 16 --save-every 50 --threads 4
```

### Measured Balanced-Data Training Run (v2, chat-preserving fix)

A first fine-tune (v1, `..._agent_train/` + `..._agent_serving/`) used only
code/tool/JSON data and caused **catastrophic forgetting**: it answered `"hi"`
with a hallucinated tool call. The v2 run below adds general Alpaca chat data,
which restores everyday conversation while keeping the code/JSON/tool skills.
Real artifacts:

- `checkpoints/ks_amc_flash_qwen_coder_agent_train_v2/`
- `checkpoints/ks_amc_flash_qwen_coder_agent_serving_v2/`

Measured values from `training_report.json`:

| Measurement | Result |
|-------------|--------|
| Filtered examples | 3,806 total; 3,425 train / 381 validation |
| Train examples by kind | 1,295 general (Alpaca), 1,127 code, 632 JSON, 371 tools |
| Validation examples by kind | 159 general, 121 code, 67 JSON, 34 tools |
| Supervised assistant tokens | 158,487 train / 17,928 validation |
| Exact chat-prefix checks | 3,425/3,425 train and 381/381 validation |
| Trainable parameters | 10,561,560 (0.9329%); 240 LoRA modules, 24 routers, 24 residual scales |
| Steps / wall time | 200 steps in 2,159.5 s; 9,230 supervised tokens seen |
| Masked validation (first 16 windows) | loss 1.499156 → 1.127410; PPL 4.478 → 3.088 |
| Parameter updates | 10,561,559 / 10,561,560 trainable elements changed; max abs delta 0.01266664 |
| Router utilization (first validation window) | mean max top-1 fraction 0.669922 → 0.549316; normalized entropy 0.980323 → 0.998472 |
| Peak RSS | 9,646.4 MB |
| Serving checkpoint | 1,121.649M parameters; 4,278.9 MB; SHA-256 `a21a778cec54c83382c4f98d6fa40887e09949858b39a7523bd2a4b1be492736` |

Behavior probes on the v2 serving checkpoint (`verify_v2_behavior.json`):

- **Chat/greeting (the fixed regression):** `"hi"` →
  `"Hello! How can I assist you today?"`; `"hello"` → same;
  `"what is 2+2?"` → `"2+2 equals 4."`. (v1 returned a hallucinated tool call
  for `"hi"`; the base step-0 checkpoint also greeted correctly, confirming the
  regression came from the narrow v1 fine-tune, not the conversion.)
- Code: `def add_two_numbers(a, b):\n    return a + b`.
- Structured JSON: bare valid `{"name":"Alice","age":30}` (`json_valid=true`).
- Tools: the first `get_weather` call is correct, but the model still continues
  with extra non-call text, so the strict parser reports
  `tool_parse_valid=false`
  (`unexpected trailing content after raw JSON tool call`) while exposing the
  first parsed call. This trailing-continuation limitation remains and is not
  silently accepted as success.

The run is deliberately small for the 4-core/12 GB CPU budget (about 6% of the
available supervised tokens). It demonstrates real masked LoRA/router training,
recovery checkpoints, export, and — importantly — that general chat behavior is
preserved when general data is in the training mix. It is not a claim of
full Qwen-scale training or broad benchmark improvement.

### Qwen-Derived Chat, JSON, and Tool Inference

The current/fixed serving checkpoint is
`checkpoints/ks_amc_flash_qwen_coder_agent_serving_v2` (the earlier
`..._agent_serving` is the v1 attempt that lost general chat behavior).

```bash
python scripts/infer_qwen_agent.py \
  --checkpoint checkpoints/ks_amc_flash_qwen_coder_agent_serving_v2 \
  --mode chat --prompt "Write a Python function add(a, b)." --threads 4

python scripts/infer_qwen_agent.py \
  --checkpoint checkpoints/ks_amc_flash_qwen_coder_agent_serving_v2 \
  --mode json --prompt "Create a JSON object for Alice age 30." \
  --schema '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}' \
  --threads 4

python webtest/server.py --host 0.0.0.0 --port 8080 \
  --checkpoint checkpoints/ks_amc_flash_qwen_coder_agent_serving_v2 \
  --mode qwen --threads 4
```

The WebUI automatically detects Qwen-derived checkpoints in `--mode auto`. Its
`/api/chat` endpoint accepts optional `response_format: "json"` with
`json_schema`, and optional `tools`; responses include real validation and tool
parse details rather than pretending every output is valid. The v2 checkpoint
was exercised through `/health`, text chat, structured JSON, and tools
endpoints; health reported step 200, `"hi"` returned a normal greeting, the
JSON endpoint returned valid data, and the tools endpoint returned the first
call plus the honest trailing content error described above.

## Agent Skills, MCP Servers, and Identity Integrity

Project-level OpenCode configuration lives in `opencode.json` and
`AGENTS.md`, with reusable skills under `.opencode/skills/`:

| Skill | Purpose |
|-------|---------|
| `ks-data-pipeline` | Build/run the Rust data engine and validate shards |
| `ks-model-conversion` | Convert CodeParrot/Qwen checkpoints with real provenance |
| `ks-staged-training` | Staged freezing, LoRA/GaLore, gradient checkpointing, recovery |
| `ks-inference-webui` | CPU/INT8 inference and WebUI serving |
| `ks-verify-and-test` | Checkpoint verification, integrity checks, unittest suite |
| `ks-model-identity-integrity` | Mandatory anti-impersonation / no-fake-training policy |

Configured MCP servers:

- **`ks-amc`** — local, dependency-free read-only stdio MCP server
  (`.opencode/mcp/ks_amc_mcp.py`) exposing `list_configs`,
  `list_checkpoints`, `inspect_checkpoint`, `list_scripts`, `project_status`,
  `identity_policy`, and `audit_checkpoints`. It reads actual files on disk and
  reports missing/partial artifacts rather than inventing results.
- **`context7`** — remote documentation MCP server
  (`https://mcp.context7.com/mcp`).

**Identity and honesty policy:** the model identity is **KS AMC Flash**
(**KS AMC V1 Looping Flash**). Skills, MCP tools, and WebUI replies must never
impersonate another real model (Qwen, CodeParrot, GPT, etc.) and must never
fake or claim training of other real models. Converted checkpoints must
disclose their real `converted_from` source; weight conversion (step 0) is not
training and must not be described as such. See
`.opencode/skills/ks-model-identity-integrity/SKILL.md` and `AGENTS.md`.

## Data Pipeline (Rust)

The Rust data engine handles the full preprocessing pipeline:

1. **Ingestion** — Recursive directory walk, extension filtering, size limits
2. **Cleaning** — Tree-sitter AST-based comment removal, whitespace normalization, boilerplate stripping
3. **Language ID** — Extension + content-based detection (whatlang)
4. **Exact Deduplication** — Blake3 content hashing
5. **Near-Deduplication** — MinHash LSH (64 hashes, 16 bands, 4 rows/band)
6. **Tokenization** — Hugging Face tokenizers (BPE, byte-level)
7. **Packing** — BOS-aligned best-fit (like nanochat)
8. **Sharding** — Memory-mapped binary format with auxiliary mask/docidx files
9. **Provenance** — JSONL manifest with license, source, language metadata

### Binary Shard Format

```
Header (64 bytes):
  - Magic: "KSLOOPMOE"
  - Version, num_sequences, seq_len, vocab_size, num_shards, shard_id, flags

Token Data: u32[num_sequences × seq_len]
Mask Data:  u8[num_sequences × seq_len]     (in .mask_XXXXX.bin)
DocIdx:     i32[num_sequences × seq_len]    (in .docidx_XXXXX.bin)
```

## Model Details

### LoopMoE Forward Pass

```python
model = LoopMoEModel(config)
outputs = model(
    input_ids,           # [batch, seq]
    attention_mask,      # [batch, seq] optional
    return_aux_loss=True,
)
logits = outputs.logits          # [batch, seq, vocab]
aux_loss = outputs.aux_loss      # Load balancing loss
```

### Recurrent Computation

The recurrent blocks are executed `num_recurrent_iterations` times with **shared weights**:

```python
for iteration in range(config.num_recurrent_iterations):
    for block in recurrent_blocks:
        x = block(x)  # Same weights each iteration
```

This gives effective depth = prefix + recurrent×iterations + suffix = 2 + 4×3 + 2 = 16

### MoE Layer

Each MoE layer has:
- **TopKRouter** — Linear projection → top-k → softmax
- **Routed Experts** — 8 SwiGLU MLPs (selected by router)
- **Shared Experts** — 1 always-active SwiGLU MLP
- **Aux Loss** — Load balancing: `num_experts × Σ(fraction_e × |fraction_e - 1/num_experts|)`

## Training

### Optimizer

- **AdamW** with separate weight decay for decay/no-decay params
- **Cosine schedule** with linear warmup
- **Gradient clipping** (max_norm=1.0)
- **Mixed precision** (bf16 recommended)

### Checkpointing

```python
# Atomic safetensors training checkpoint (model + optimizer/scaler/RNG state)
save_checkpoint(model, optimizer, scaler, step, config, metrics, checkpoint_dir)

# Resume from explicit path/directory or auto-recover newest valid checkpoint
step, metrics = load_checkpoint(checkpoint_path, model, optimizer, scaler, device)
```

### Distributed Training

Uses `torch.distributed` with DDP. Launch with `torchrun`:

```bash
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
  --master_addr=10.0.0.1 --master_port=29500 \
  python train.py --config configs/small.yaml
```

## Evaluation

```python
from ks_loopmoe.eval import comprehensive_eval, evaluate_perplexity

results = comprehensive_eval(model, tokenizer, "./data", config)
# Includes measured perplexity and generation samples. HumanEval/MBPP/code
# benchmark helpers intentionally raise NotImplementedError instead of
# returning fabricated placeholder scores.
```

## Configurations

Predefined configs in `configs/`:

| Name | Hidden | Heads | Blocks | Iter | Experts | Params |
|------|--------|-------|--------|------|---------|--------|
| tiny | 256 | 4 | 1/2/1 | 2 | 4 | ~20M |
| small | 512 | 8 | 2/4/2 | 3 | 8 | ~100M |
| medium | 768 | 12 | 2/6/2 | 4 | 16 | ~300M |
| large | 1024 | 16 | 3/8/2 | 4 | 32 | ~1B |

## Requirements

### Rust
- Rust 1.75+
- `cargo build --release` in `crates/data-engine/`

### Python
- Python 3.10+
- PyTorch 2.9+ (CUDA 12.8 or CPU)
- `uv sync --extra gpu` in `python/`

## License

MIT License — see LICENSE file.

## Citation

```bibtex
@software{ks_loopmoe,
  title = {KS LoopMoE: Looped Mixture-of-Experts for Code},
  author = {KS LoopMoE Team},
  year = {2025},
}
```