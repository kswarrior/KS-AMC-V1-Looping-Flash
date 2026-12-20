# Gemma 4 E4B Architecture Inspection — `WaylonJBrown/Maq-1.0-4B-SWE`

Inspection performed before any modification, on 2026-12-20, for the KS AMC
V1 Looping Flash conversion. Everything below was read from real artifacts:

- Hugging Face API + raw `config.json`, `generation_config.json`,
  `tokenizer_config.json`, `processor_config.json`, `chat_template.jinja`
- The safetensors **header** fetched via HTTP range request (bytes 8..273896),
  i.e. the complete tensor inventory *before* downloading weights
- The downloaded 15.88 GB BF16 checkpoint (memory-mapped tensor inspection)
- `transformers` v5.16.1 `src/transformers/models/gemma4/modeling_gemma4.py`
  (and the locally installed transformers 5.27.1 for cross-checking)

## 1. Source identity and provenance

| Field | Value |
| --- | --- |
| Repo | `WaylonJBrown/Maq-1.0-4B-SWE` |
| Revision | `f703e1c2cb0c9b8e25e0426ef42e853c7fa27d92` |
| Base model | `google/gemma-4-E4B-it` (LoRA/SFT merge, Apache-2.0) |
| Architecture | `Gemma4ForConditionalGeneration` (multimodal: text + vision + audio) |
| Weights file | single `model.safetensors`, 15,882,477,500 bytes, BF16 |
| SHA-256 | `3ae7f97e87afb4ad52abb662df193dc1db26dd2860faf7df860f8a5024e0dbd1` |
| Total parameters | 7,941,100,874 (text 7,463.0M / vision 167.4M / audio 304.8M / multimodal embedders 5.9M) |
| Tensors | 2,076 |

The conversion source is the **merged BF16 safetensors** checkpoint (GGUF was
not used anywhere).

## 2. Text backbone (`model.language_model.*`) — the part that converts

This is **not** an ordinary 4B transformer. Confirmed features:

### 2.1 Dimensions

- `hidden_size = 2560`, `intermediate_size = 10240`, `vocab_size = 262144`
- `tie_word_embeddings = true` (`lm_head.weight` ← `embed_tokens.weight`)
- 42 decoder layers; `max_position_embeddings = 131072`
- `hidden_activation = gelu_pytorch_tanh` (GELU-MLP, **not** SwiGLU)
- `rms_norm_eps = 1e-6`, `final_logit_softcapping = 30.0`
- `enable_moe_block = false`, `num_experts/top_k_experts/moe_intermediate_size = null`
  (the source has **no** MoE; LoopMoE experts are introduced by this project)
- `use_double_wide_mlp = false`, `attention_k_eq_v = false`,
  `use_bidirectional_attention = null` (plain causal), `attention_bias = false`

### 2.2 Per-layer attention geometry (MatFormer-style)

- 8 query heads, 2 KV heads (GQA, 4 groups)
- `head_dim = 256` for sliding-attention layers, but
  `per_layer_config` overrides `head_dim = 512` for the full-attention layers
  `5, 11, 17, 23, 29, 35, 41` (pattern: one full-attention layer every 6)
- `layer_types`: `sliding_attention` (window 512) / `full_attention`
- QK norm: per-head RMSNorm on Q and K (`q_norm`/`k_norm`, sized head_dim);
  **V is RMSNormed without scale** (`v_norm`, `with_scale=False`, no weight
  tensor in the checkpoint)
- Attention `scaling = 1.0` (no 1/√head_dim — the norms absorb it);
  softmax upcast to fp32 in eager attention

### 2.3 Two RoPE regimes

- `sliding_attention`: standard RoPE, `rope_theta = 1e4`, full rotation
  (head_dim 256)
- `full_attention`: `rope_type = "proportional"`, `rope_theta = 1e6`,
  `partial_rotary_factor = 0.25`. Per
  `_compute_proportional_rope_parameters`: `rope_angles = int(0.25*512//2) = 64`
  real frequencies `1/(1e6^(arange(0,128,2)/512))`, followed by 192 **zero**
  frequencies (NoPE passthrough dims). The zero-padding makes `cos=1, sin=0`
  for those pairs, so full-head_dim `rotate_half` application reproduces
  partial rotary exactly.
- Rotation convention: HF `rotate_half` (`x*cos + rotate_half(x)*sin`),
  cos/sin built as `cat(freqs, freqs)`.

### 2.4 KV sharing (`num_kv_shared_layers = 18`)

- `first_kv_shared_layer_idx = 42 - 18 = 24`. Layers 24..41 have **no**
  `k_proj`/`v_proj`/`k_norm` tensors (verified in the header: 17 tensors for
  layers 0..23, 14 for layers 24..41).
- Sharing is keyed by **layer type**, not layer index. A non-shared layer
  stores its post-norm/post-rope K/V into `shared_kv_states[layer_type]` when
  it is the **last layer of its type among non-shared layers**
  (`store_full_length_kv` rule). For this model:
  - sliding provider = layer **22** (last sliding layer < 24)
  - full provider = layer **23** (last full layer < 24)
- Every KV-shared layer reads `shared_kv_states[its own layer_type]`:
  sliding-shared layers use layer 22's K/V, full-shared layers (29, 35, 41)
  use layer 23's K/V. Shared layers still have their own `q_proj`/`q_norm`/
  `o_proj` and their own attention mask (sliding window for sliding types).
- The stored K/V is full-length (not window-truncated), because sliding caches
  forget old keys.

### 2.5 Per-Layer Embeddings (PLE, MatFormer-style)

Tensors:

- `embed_tokens_per_layer.weight` `[262144, 10752]` — packed table,
  `10752 = 42 layers × 256`; runtime scale `sqrt(256) = 16`
  (`Gemma4TextScaledWordEmbedding`)
- `per_layer_model_projection.weight` `[10752, 2560]` + scale `1/sqrt(2560)`
- `per_layer_projection_norm.weight` `[256]` (RMSNorm over the per-layer dim)
- Per layer: `per_layer_input_gate.weight` `[256, 2560]`,
  `per_layer_projection.weight` `[2560, 256]`,
  `post_per_layer_input_norm.weight` `[2560]`

Pipeline (exact, from `Gemma4TextModel.forward`):

1. `x = embed_tokens(ids) * sqrt(2560)` (main embedding is also scaled at
   runtime; stored weights are raw — verified std ≈ 0.0239)
2. Token-identity PLE: `ple_id = embed_tokens_per_layer(ids) * 16` reshaped
   `[B, T, 42, 256]`
3. Context PLE: `ple_ctx = per_layer_model_projection(x) / sqrt(2560)` →
   reshape `[B, T, 42, 256]` → `per_layer_projection_norm`
4. Combine: `ple = (ple_ctx + ple_id) * 2^(-0.5)`
5. Inside each decoder layer, **after** the FFN residual:
   `x += post_per_layer_input_norm(per_layer_projection(gelu_tanh(per_layer_input_gate(x)) * ple[:,:,layer]))`
6. Then `x *= layer_scalar` (per-layer buffer; **real trained values** in this
   checkpoint, range 0.0610..0.8867 — preserved exactly, not re-initialized)

### 2.6 Decoder layer flow (exact, `Gemma4TextDecoderLayer.forward`)

```
res = x;  x = input_layernorm(x);            x = self_attn(x);      x = post_attention_layernorm(x); x = res + x
res = x;  x = pre_feedforward_layernorm(x);  x = mlp(x);            x = post_feedforward_layernorm(x); x = res + x
res = x;  g = gelu_tanh(per_layer_input_gate(x)); g = per_layer_projection(g * ple_i);
          x = res + post_per_layer_input_norm(g)
x = x * layer_scalar
```

MLP: `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`, all bias-free.
Final: `norm(x)` → `lm_head` → `logits = 30 * tanh(logits / 30)`.

### 2.7 Tokenizer / chat

- `tokenizer.json` (32 MB, byte-preserved), `<bos>=2 <eos>=1 <pad>=0 <unk>=3`
- `eos_token_id = [1, 106, 50]` (multiple EOS), `pad_token_id = 0`
- Canonical Gemma 4 chat template in `chat_template.jinja` (tool calling,
  thinking channels, turn closures) — byte-preserved for chat inference

## 3. Multimodal parts (NOT converted)

- `model.vision_tower.*` (167.4M) and `model.audio_tower.*` (304.8M)
- `model.embed_vision.embedding_projection.weight` `[2560, 768]`
- `model.embed_audio.embedding_projection.weight` `[2560, 1536]`

The target is a **text-only coding-agent** model; these towers have no
LoopMoE counterpart. They are excluded and the exclusion is recorded in the
conversion report and identity metadata. No text-backbone tensor is dropped.

## 4. Conversion design (KS AMC V1 Looping Flash)

- All 42 source layers map in order to 42 unique LoopMoE blocks
  (prefix + recurrent + suffix, contiguous source order preserved), so **no
  pretrained layer is dropped**. Recurrent blocks are executed
  `num_recurrent_iterations` times with shared weights (real recurrence).
- Each block's FFN initializes **1 shared expert + 2 routed experts** with
  `down_proj × 0.5`; routed experts only exist on recurrent blocks (size
  control). Because top-k softmax weights sum to 1, at step 0
  `0.5·FFN + 0.5·Σ wᵢ·FFN = FFN` exactly — the converted model reproduces the
  source MLP output before any training.
- Routers (`Linear(2560, 2)`, normal(0, 0.02)) and recurrent `loop_gate`
  scalars (ones) are the only newly introduced parameters at step 0.
- `layer_scalar` buffers, both embedding tables (with runtime scales),
  `per_layer_model_projection`, all norms, PLE gate/projection, attention
  (including proportional RoPE geometry, sliding windows, KV-sharing
  provider/consumer structure), and the 30.0 logit softcap are preserved
  exactly.
- Vision/audio towers excluded (text-only target), recorded as provenance.

### Storage format

The converted text backbone is ≈ 9.8B parameters (BF16 ≈ 19.5 GB) because the
262,144 × 10,752 PLE table alone is 5.6 GB. It **cannot** be materialized in
this machine's RAM, so the converter writes a single standard
`model.safetensors` with a streaming writer (header planned from shapes, then
tensors streamed from the memory-mapped source in chunks). The file is
validated by read-back through `safetensors`, full SHA-256 integrity
manifests, and loader round-trips.

## 5. Memory reality check (12 GB CPU machine)

| Operation | Fits in 12 GB? | Method |
| --- | --- | --- |
| Download + header inspection | yes | range requests / mmap |
| Conversion | yes | streaming writer, O(largest chunk) RAM |
| Integrity verification | yes | tensor-by-tensor mmap hashing |
| Full-model BF16 resident inference | **no** (≈19.5 GB) | block-offload engine (embeddings + small tensors resident, blocks streamed per execution) |
| Full-model training | **no** | frozen pretrained weights streamed; only routers / loop gates / optional expert-LoRA deltas resident and trained; gradient checkpointing with weight re-fetch; resumable state |
| HF reference equivalence | partial | truncated N-layer reference models (N=8 fp32; N=26 bf16 for KV sharing), sequential build/run/free |

These limitations are enforced by RSS guards in the scripts; nothing is
pretended to run full-model training on this hardware.
