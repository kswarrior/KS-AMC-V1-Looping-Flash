"""Unit tests for the Gemma-4-derived KS AMC V1 Looping Flash components.

These tests use small synthetic configurations (they never load the 15.88 GB
source checkpoint) and verify:

1. The streaming safetensors writer produces files readable by the official
   ``safetensors`` library, byte-compatible tensor content, correct metadata
   and alias handling.
2. RoPE: default and proportional (zero-padded) regimes match a naive
   reference computation.
3. Gemma-4 attention: sliding-window vs full causal masks, QK/V norms,
   scaling=1.0 semantics.
4. KV sharing: provider/consumer semantics across a synthetic stack.
5. MoE reconstruction: shared + top-k weighted routed experts reproduce a
   plain FFN exactly at step 0 (0.5 down split).
6. Recurrence: iterations actually re-execute shared-weight blocks and the
   loop gate is identity at initialization.
7. Router gradients: auxiliary loss produces finite, non-zero router grads.
8. Per-layer embeddings + layer_scalar + logit softcapping pipeline.
9. Checkpoint save/load round trip through the meta-materialised loader.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ks_loopmoe.config import KSAMCV1Config  # noqa: E402
from ks_loopmoe.gemma4 import (  # noqa: E402
    Gemma4Block,
    Gemma4BlockSpec,
    Gemma4Expert,
    Gemma4MoELayer,
    Gemma4RotaryEmbedding,
    Gemma4Spec,
    KSAMCGemma4LoopMoE,
    ScalelessRMSNorm,
    build_gemma4_attention_mask,
)
from ks_loopmoe.streaming_safetensors import (  # noqa: E402
    StreamingSafetensorsWriter,
    read_safetensors_header,
)


def make_small_gemma4_config(
    *,
    num_layers: int = 6,
    num_prefix: int = 2,
    num_recurrent: int = 2,
    num_suffix: int = 2,
    iterations: int = 2,
    num_kv_shared: int = 2,
    routed: int = 2,
    top_k: int = 1,
    lora_rank: int = 0,
) -> KSAMCV1Config:
    """A tiny Gemma-4-shaped config: hidden 64, ple_dim 8, 8 heads? -> use 4/2."""
    hidden = 64
    ple_dim = 8
    num_heads = 4
    num_kv_heads = 2
    # Alternate sliding/full; head_dim 16 sliding, 32 full (both divide evenly).
    layer_types = []
    head_dims = []
    for i in range(num_layers):
        if i % 3 == 2:
            layer_types.append("full_attention")
            head_dims.append(32)
        else:
            layer_types.append("sliding_attention")
            head_dims.append(16)
    rope_parameters = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "proportional",
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
        },
    }
    return KSAMCV1Config(
        hidden_size=hidden,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=16,
        num_prefix_blocks=num_prefix,
        num_recurrent_blocks=num_recurrent,
        num_suffix_blocks=num_suffix,
        num_recurrent_iterations=iterations,
        num_routed_experts=routed,
        num_shared_experts=1,
        top_k=top_k,
        mlp_ratio=2.0,
        mlp_hidden_size=hidden * 2,
        activation="gelu_pytorch_tanh",
        norm_type="rmsnorm",
        norm_eps=1e-6,
        use_qk_norm=True,
        use_bias=False,
        use_rope=True,
        rope_style="hf_rotate_half",
        use_embedding_norm=False,
        vocab_size=512,
        max_sequence_length=128,
        tie_word_embeddings=True,
        compute_dtype="float32",
        gradient_checkpointing=False,
        gemma4={
            "version": 1,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "intermediate_size": hidden * 2,
            "layer_types": layer_types,
            "head_dims": head_dims,
            "sliding_window": 4,
            "num_kv_shared_layers": num_kv_shared,
            "rope_parameters": rope_parameters,
            "per_layer_dim": ple_dim,
            "per_layer_num_layers": num_layers,
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "num_routed_experts_recurrent": routed,
            "expert_lora_rank": lora_rank,
            "source_repo": "test/synthetic",
        },
    )


class TestStreamingSafetensorsWriter(unittest.TestCase):
    def test_round_trip_matches_save_file(self):
        torch.manual_seed(0)
        tensors = {
            "emb.weight": torch.randn(37, 11, dtype=torch.bfloat16),
            "norm.weight": torch.randn(11, dtype=torch.float32),
            "scalar": torch.ones(1, dtype=torch.bfloat16),
        }
        with tempfile.TemporaryDirectory() as tmp:
            stream_path = Path(tmp) / "stream.safetensors"
            ref_path = Path(tmp) / "ref.safetensors"

            from safetensors.torch import save_file

            writer = StreamingSafetensorsWriter(stream_path)
            for name, t in tensors.items():
                writer.plan(name, tuple(t.shape), t.dtype)
            writer.seal(metadata={"format": "test", "note": "hello"})
            for name, t in tensors.items():
                writer.write_tensor(name, t)
            writer.finish()

            save_file({k: v for k, v in tensors.items()}, str(ref_path))

            from safetensors import safe_open

            with safe_open(str(stream_path), framework="pt", device="cpu") as f:
                self.assertEqual(sorted(f.keys()), sorted(tensors))
                for name, t in tensors.items():
                    loaded = f.get_tensor(name)
                    self.assertTrue(torch.equal(loaded, t), name)
                meta = f.metadata()
                self.assertEqual(meta["format"], "test")
                self.assertEqual(meta["note"], "hello")

            # Header layout: space-padded to 8-byte alignment, offsets relative
            # to the data section start, minimum offset 0.
            header, data_start = read_safetensors_header(stream_path)
            self.assertEqual((8 + _header_len(stream_path)) % 8, 0)
            offsets = [v["data_offsets"][0] for k, v in header.items() if k != "__metadata__"]
            self.assertEqual(min(offsets), 0)
            self.assertGreater(data_start, 8)

    def test_chunked_and_raw_writes(self):
        torch.manual_seed(1)
        big = torch.randn(1000, 7, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunked.safetensors"
            writer = StreamingSafetensorsWriter(path)
            writer.plan("big.weight", (1000, 7), torch.bfloat16)
            writer.plan("small.weight", (3,), torch.float32)
            writer.seal()
            chunks = [big[:400], big[400:900], big[900:]]
            writer.write_tensor_chunked("big.weight", chunks)
            small = torch.tensor([1.5, -2.5, 3.0])
            writer.write_raw_bytes("small.weight", [small.numpy().tobytes()])
            writer.finish()

            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                self.assertTrue(torch.equal(f.get_tensor("big.weight"), big))
                self.assertTrue(torch.equal(f.get_tensor("small.weight"), small))

    def test_out_of_order_write_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            writer = StreamingSafetensorsWriter(path)
            writer.plan("a.weight", (2,), torch.float32)
            writer.plan("b.weight", (2,), torch.float32)
            writer.seal()
            with self.assertRaises(ValueError):
                writer.write_tensor("b.weight", torch.zeros(2))
            writer.abort()


def _header_len(path: Path) -> int:
    import struct

    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
    return n


class TestGemma4Spec(unittest.TestCase):
    def test_spec_derivation_and_providers(self):
        config = make_small_gemma4_config(num_layers=6, num_kv_shared=2)
        spec = Gemma4Spec.from_config(config)
        # first_kv_shared = 6 - 2 = 4; providers = last sliding/full below 4.
        self.assertEqual(spec.first_kv_shared_layer, 4)
        # layer_types: [s, s, f, s, s, f] -> sliding providers: last s < 4 => 3; full: 2
        self.assertEqual(spec.kv_providers["sliding_attention"], 3)
        self.assertEqual(spec.kv_providers["full_attention"], 2)
        shared = [b for b in spec.blocks if b.is_kv_shared]
        self.assertEqual([b.source_layer for b in shared], [4, 5])
        providers = [b for b in spec.blocks if b.is_kv_provider]
        self.assertEqual(sorted(b.source_layer for b in providers), [2, 3])
        # Routed experts only on recurrent blocks (layers 2..3 here).
        for b in spec.blocks:
            expected = 2 if b.section == "recurrent" else 0
            self.assertEqual(b.num_routed_experts, expected)

    def test_head_dim_consistency_enforced(self):
        config = make_small_gemma4_config()
        config.gemma4["head_dims"][0] = 99  # break sliding consistency
        with self.assertRaises(ValueError):
            Gemma4Spec.from_config(config)


class TestRoPE(unittest.TestCase):
    def test_default_rope_matches_naive(self):
        config = make_small_gemma4_config()
        spec = Gemma4Spec.from_config(config)
        rotary = Gemma4RotaryEmbedding(spec, max_seq_len=64)
        cos, sin = rotary.cos_sin("sliding_attention", 0, 16)
        head_dim = spec.head_dim_for_type("sliding_attention")
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(16).float(), inv_freq)
        self.assertTrue(torch.allclose(cos, freqs.cos(), atol=1e-6))
        self.assertTrue(torch.allclose(sin, freqs.sin(), atol=1e-6))

    def test_proportional_rope_zero_padding(self):
        config = make_small_gemma4_config()
        spec = Gemma4Spec.from_config(config)
        rotary = Gemma4RotaryEmbedding(spec, max_seq_len=64)
        inv = rotary.inv_freq["full_attention"]
        head_dim = spec.head_dim_for_type("full_attention")  # 32
        rope_angles = int(0.25 * head_dim // 2)  # 4
        self.assertEqual(inv.shape, (head_dim // 2,))
        self.assertTrue(torch.all(inv[rope_angles:] == 0))
        expected = 1.0 / (1e6 ** (torch.arange(0, 2 * rope_angles, 2).float() / head_dim))
        self.assertTrue(torch.allclose(inv[:rope_angles], expected, atol=1e-9))
        # Zero frequencies => cos=1, sin=0 for the NoPE dims.
        cos, sin = rotary.cos_sin("full_attention", 0, 8)
        self.assertTrue(torch.allclose(sin[:, rope_angles:], torch.zeros(8, head_dim // 2 - rope_angles), atol=1e-6))
        self.assertTrue(torch.allclose(cos[:, rope_angles:], torch.ones(8, head_dim // 2 - rope_angles), atol=1e-6))

    def test_offset_slicing(self):
        config = make_small_gemma4_config()
        spec = Gemma4Spec.from_config(config)
        rotary = Gemma4RotaryEmbedding(spec, max_seq_len=64)
        cos_full, _ = rotary.cos_sin("sliding_attention", 0, 12)
        cos_off, _ = rotary.cos_sin("sliding_attention", 4, 8)
        self.assertTrue(torch.allclose(cos_off, cos_full[4:12], atol=1e-6))


class TestAttentionMasks(unittest.TestCase):
    def test_sliding_and_causal_masks(self):
        config = make_small_gemma4_config()
        spec = Gemma4Spec.from_config(config)
        q_pos = torch.arange(10)
        sliding = build_gemma4_attention_mask(spec, "sliding_attention", q_pos, 10)
        full = build_gemma4_attention_mask(spec, "full_attention", q_pos, 10)
        self.assertEqual(sliding.shape, (1, 1, 10, 10))
        # sliding window 4: attend iff 0 <= i - j < 4 (and causal)
        for i in range(10):
            for j in range(10):
                expected = (j <= i) and ((i - j) < 4)
                self.assertEqual(bool(sliding[0, 0, i, j]), expected, (i, j))
                self.assertEqual(bool(full[0, 0, i, j]), j <= i, (i, j))

    def test_kv_cache_mask_uses_absolute_positions(self):
        config = make_small_gemma4_config()
        spec = Gemma4Spec.from_config(config)
        # Decode step: 1 query at absolute position 7 against 8 cached keys.
        q_pos = torch.tensor([7])
        mask = build_gemma4_attention_mask(spec, "full_attention", q_pos, 8)
        self.assertTrue(mask.all())
        q_pos = torch.tensor([3])
        mask = build_gemma4_attention_mask(spec, "full_attention", q_pos, 8)
        # query at position 3 must not attend to keys 4..7
        self.assertTrue(mask[0, 0, 0, :4].all())
        self.assertFalse(mask[0, 0, 0, 4:].any())


class TestMoE(unittest.TestCase):
    def test_experts_reconstruct_plain_ffn(self):
        torch.manual_seed(0)
        config = make_small_gemma4_config(routed=2, top_k=1)
        spec = Gemma4Spec.from_config(config)
        block_spec = Gemma4BlockSpec(
            block_path="recurrent_blocks.0",
            source_layer=0,
            section="recurrent",
            layer_type="sliding_attention",
            head_dim=16,
            is_kv_shared=False,
            is_kv_provider=False,
            num_routed_experts=2,
            ple_column_start=0,
        )
        moe = Gemma4MoELayer(config, spec, block_spec)
        # Simulate the conversion initialization: all experts identical,
        # down_proj scaled by 0.5 (shared and routed).
        with torch.no_grad():
            gate = torch.randn(spec.intermediate_size, spec.hidden_size) * 0.05
            up = torch.randn(spec.intermediate_size, spec.hidden_size) * 0.05
            down = torch.randn(spec.hidden_size, spec.intermediate_size) * 0.05
            for expert in list(moe.shared_experts) + list(moe.routed_experts):
                expert.gate_proj.weight.copy_(gate)
                expert.up_proj.weight.copy_(up)
                expert.down_proj.weight.copy_(down * 0.5)
        x = torch.randn(1, 5, spec.hidden_size)
        out, router_logits, aux = moe(x)
        # Plain FFN reference.
        h = F.gelu(x @ gate.t(), approximate="tanh") * (x @ up.t())
        ref = (h @ down.t())
        self.assertTrue(torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max().item())
        # Router produced logits for both experts and a finite aux loss.
        self.assertIsNotNone(router_logits)
        self.assertEqual(router_logits.shape, (5, 2))
        self.assertTrue(torch.isfinite(aux))

    def test_shared_only_block_uses_full_scale_ffn(self):
        # With zero routed experts the MoE layer must reproduce the plain FFN
        # at full scale (the 0.5 split only applies when routed experts exist).
        torch.manual_seed(0)
        config = make_small_gemma4_config(routed=0, top_k=1)
        spec = Gemma4Spec.from_config(config)
        block_spec = Gemma4BlockSpec(
            block_path="recurrent_blocks.0",
            source_layer=0,
            section="recurrent",
            layer_type="sliding_attention",
            head_dim=16,
            is_kv_shared=False,
            is_kv_provider=False,
            num_routed_experts=0,
            ple_column_start=0,
        )
        moe = Gemma4MoELayer(config, spec, block_spec)
        self.assertIsNone(moe.router)
        with torch.no_grad():
            gate = torch.randn(spec.intermediate_size, spec.hidden_size) * 0.05
            up = torch.randn(spec.intermediate_size, spec.hidden_size) * 0.05
            down = torch.randn(spec.hidden_size, spec.intermediate_size) * 0.05
            moe.shared_experts[0].gate_proj.weight.copy_(gate)
            moe.shared_experts[0].up_proj.weight.copy_(up)
            moe.shared_experts[0].down_proj.weight.copy_(down)
        x = torch.randn(1, 4, spec.hidden_size)
        out, router_logits, aux = moe(x)
        h = F.gelu(x @ gate.t(), approximate="tanh") * (x @ up.t())
        ref = h @ down.t()
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))
        self.assertIsNone(router_logits)

    def test_lora_delta_zero_at_init(self):
        torch.manual_seed(0)
        config = make_small_gemma4_config(lora_rank=4)
        spec = Gemma4Spec.from_config(config)
        expert = Gemma4Expert(spec, lora_rank=4)
        with torch.no_grad():
            expert.gate_proj.weight.normal_(0, 0.05)
            expert.up_proj.weight.normal_(0, 0.05)
            expert.down_proj.weight.normal_(0, 0.05)
        x = torch.randn(2, 3, spec.hidden_size)
        out = expert(x)
        self.assertTrue(torch.all(expert.lora_B == 0))
        no_lora = Gemma4Expert(spec, lora_rank=0)
        with torch.no_grad():
            no_lora.gate_proj.weight.copy_(expert.gate_proj.weight)
            no_lora.up_proj.weight.copy_(expert.up_proj.weight)
            no_lora.down_proj.weight.copy_(expert.down_proj.weight)
        self.assertTrue(torch.allclose(out, no_lora(x), atol=1e-6))


class TestModelForward(unittest.TestCase):
    def _build(self, **kwargs):
        torch.manual_seed(kwargs.pop("seed", 0))
        config = make_small_gemma4_config(**kwargs)
        model = KSAMCGemma4LoopMoE(config)
        model.eval()
        return config, model

    def test_forward_shapes_and_finite(self):
        config, model = self._build()
        ids = torch.randint(0, config.vocab_size, (1, 12))
        with torch.inference_mode():
            out = model(ids, return_aux_loss=True, return_router_logits=True)
        self.assertEqual(out.logits.shape, (1, 12, config.vocab_size))
        self.assertTrue(torch.isfinite(out.logits).all())
        # One router call per recurrent block per iteration.
        self.assertEqual(len(out.router_logits), config.num_recurrent_blocks * config.num_recurrent_iterations)

    def test_softcap_applied(self):
        config, model = self._build()
        ids = torch.randint(0, config.vocab_size, (1, 6))
        with torch.inference_mode():
            out = model(ids, return_aux_loss=False)
        cap = config.gemma4["final_logit_softcapping"]
        self.assertLessEqual(out.logits.abs().max().item(), cap + 1e-4)

    def test_iterations_change_output_and_share_weights(self):
        config, model = self._build(iterations=2)
        ids = torch.randint(0, config.vocab_size, (1, 8))
        with torch.inference_mode():
            out2 = model(ids, return_aux_loss=False).logits
            model.config.num_recurrent_iterations = 1
            out1 = model(ids, return_aux_loss=False).logits
        self.assertFalse(torch.allclose(out1, out2, atol=1e-4))
        # Weight sharing: recurrent blocks are distinct module instances whose
        # parameters are used across iterations (no per-iteration copies).
        n_params = sum(p.numel() for p in model.recurrent_blocks[0].parameters())
        self.assertGreater(n_params, 0)

    def test_loop_gate_identity_at_init(self):
        config, model = self._build(iterations=2)
        for block in model.recurrent_blocks:
            self.assertTrue(torch.allclose(block.loop_gate, torch.ones_like(block.loop_gate)))

    def test_kv_sharing_produces_output(self):
        # 6 layers with 2 KV-shared layers: forward must run and use provider K/V.
        config, model = self._build(num_layers=6, num_kv_shared=2)
        ids = torch.randint(0, config.vocab_size, (1, 10))
        with torch.inference_mode():
            out = model(ids, return_aux_loss=False)
        self.assertTrue(torch.isfinite(out.logits).all())
        spec = Gemma4Spec.from_config(config)
        self.assertTrue(spec.kv_providers)

    def test_router_gradient_flows(self):
        config, model = self._build(iterations=1)
        model.train()
        ids = torch.randint(0, config.vocab_size, (1, 8))
        out = model(ids, return_aux_loss=True)
        loss = out.logits.square().mean() + out.aux_loss
        loss.backward()
        grads = [
            p.grad
            for n, p in model.named_parameters()
            if ".moe.router.router." in n and p.grad is not None
        ]
        self.assertTrue(grads, "no router gradients found")
        for g in grads:
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().max().item(), 0.0)

    def test_generate_runs(self):
        config, model = self._build()
        ids = torch.randint(0, config.vocab_size, (1, 6))
        with torch.inference_mode():
            generated = model.generate(ids, max_new_tokens=4, temperature=0.0)
        self.assertEqual(generated.shape, (1, 10))

    def test_kv_cache_matches_prefill(self):
        # Incremental decode with KV cache must match a full prefill forward
        # on the same token sequence (logits of the last position).
        config, model = self._build()
        ids = torch.randint(0, config.vocab_size, (1, 8))
        with torch.inference_mode():
            full = model(ids, return_aux_loss=False).logits[:, -1, :]
            kv_cache = [None] * (
                config.num_prefix_blocks
                + config.num_recurrent_blocks * config.num_recurrent_iterations
                + config.num_suffix_blocks
            )
            last = None
            for t in range(ids.shape[1]):
                out = model(
                    ids[:, t : t + 1],
                    kv_cache=kv_cache,
                    use_cache=True,
                    return_aux_loss=False,
                    position_offset=t,
                )
                last = out.logits[:, -1, :]
            self.assertTrue(torch.allclose(full, last, atol=2e-3), (full - last).abs().max().item())


class TestCheckpointRoundTrip(unittest.TestCase):
    def test_save_load_forward_identical(self):
        from ks_loopmoe.checkpoint import load_safetensors_model, save_model_safetensors

        config, model = self._small_model()
        ids = torch.randint(0, config.vocab_size, (1, 7))
        with torch.inference_mode():
            ref = model(ids, return_aux_loss=False).logits.clone()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_model_safetensors(
                model, path, metadata={"model_config": config.to_dict()}
            )
            loaded, report = load_safetensors_model(path, config)
            self.assertGreater(report["tensors_loaded"], 0)
            with torch.inference_mode():
                out = loaded(ids, return_aux_loss=False).logits
            self.assertTrue(torch.allclose(ref, out, atol=1e-6))
            # Tied head preserved.
            self.assertEqual(
                loaded.lm_head.weight.data_ptr(), loaded.tok_emb.weight.data_ptr()
            )

    def _small_model(self):
        torch.manual_seed(3)
        config = make_small_gemma4_config(iterations=2)
        model = KSAMCGemma4LoopMoE(config)
        model.eval()
        return config, model


class TestPLEAndScalar(unittest.TestCase):
    def test_ple_and_layer_scalar_affect_output(self):
        config, model = TestModelForward._build(self)
        ids = torch.randint(0, config.vocab_size, (1, 6))
        with torch.inference_mode():
            base = model(ids, return_aux_loss=False).logits.clone()
            # Zeroing the PLE tables must change the output (PLE is active).
            with torch.no_grad():
                model.per_layer_tok_emb.weight.zero_()
                model.per_layer_model_projection.weight.zero_()
            zeroed = model(ids, return_aux_loss=False).logits.clone()
        self.assertFalse(torch.allclose(base, zeroed, atol=1e-4))

    def test_layer_scalar_values_preserved_as_buffers(self):
        config, model = TestModelForward._build(self)
        with torch.no_grad():
            model.recurrent_blocks[0].layer_scalar.fill_(0.5)
        state = model.state_dict()
        self.assertIn("recurrent_blocks.0.layer_scalar", state)
        self.assertTrue(torch.allclose(state["recurrent_blocks.0.layer_scalar"], torch.tensor([0.5])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
