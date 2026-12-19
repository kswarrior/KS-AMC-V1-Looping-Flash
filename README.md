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
│   │   ├── model.py              # LoopMoE architecture
│   │   ├── convert.py            # CodeParrot -> KS AMC conversion/validation
│   │   ├── inference.py          # Checkpoint loading and generation helpers
│   │   ├── training.py           # Training loop
│   │   ├── data.py               # Data loading (binary shards)
│   │   └── eval.py               # Evaluation utilities
│   ├── train.py                  # Main training script
│   └── pyproject.toml
├── scripts/
│   ├── convert_codeparrot.py     # Download/convert/validate/save/infer CodeParrot
│   └── infer_codeparrot.py       # CPU inference with converted KS AMC Flash
├── configs/
│   ├── small.yaml                # Default config
│   ├── tiny_tinystories.yaml     # Tiny TinyStories chat model config
│   └── codeparrot_small_multi_loopmoe.yaml  # Converted CodeParrot config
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
| Parameters | 337.72M (1.29 GB checkpoint) |
| Measured peak RSS | ~3.1 GB (conversion + validation + inference, budget 12 GB) |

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

### Commands

```bash
# Convert, validate, save, and run inference tests (uses local snapshot if present)
python scripts/convert_codeparrot.py \
  --source /tmp/opencode/models/codeparrot-small-multi \
  --output-dir checkpoints/ks_amc_flash_codeparrot \
  --config-out configs/codeparrot_small_multi_loopmoe.yaml \
  --threads 4

# CPU code generation with the saved checkpoint
python scripts/infer_codeparrot.py \
  --prompt "def hello_world():" \
  --max-new-tokens 48 --temperature 0.2 --threads 4

# Serve the converted code model in the WebUI on a separate port
python webtest/server.py --port 8081 \
  --checkpoint checkpoints/ks_amc_flash_codeparrot/model.pt \
  --tokenizer checkpoints/ks_amc_flash_codeparrot
```

The converter writes `model.pt`, `tokenizer.json`, `tokenizer_config.json`,
byte-identical `vocab.json`/`merges.txt`, `config.json`/`config.yaml`,
`identity.json`, `conversion_report.json`, and `sample_outputs.txt` into the
checkpoint directory. Converting all 12 layers with
`num_recurrent_iterations=1` reproduces the original CodeParrot logits to a max
absolute difference of `7.6e-6` with cosine similarity `1.00000000` and 100%
top-1/top-5 agreement. The default port 8080 WebUI remains on the tiny
TinyStories chat checkpoint; the converted code model can be served on port 8081
as shown above.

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
# Auto-saves every N steps
save_checkpoint(model, optimizer, scaler, step, config, metrics, checkpoint_dir)

# Resume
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
# Includes: perplexity, generation samples, code benchmarks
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