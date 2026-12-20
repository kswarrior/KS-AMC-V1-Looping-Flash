"""CPU pipeline tests for KS AMC V1 Looping Flash (stdlib unittest only).

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import torch
import torch.nn.functional as F

from ks_loopmoe.checkpoint import (
    build_integrity_manifest,
    load_model_state_safetensors,
    load_safetensors_model,
    pack_state_to_safetensors,
    read_safetensors_metadata,
    save_model_safetensors,
    unpack_state_from_safetensors,
    verify_checkpoint_integrity,
    write_integrity_manifest,
    write_checkpoint_metadata,
)
from ks_loopmoe.config import KSAMCV1Config
from ks_loopmoe.convert import (
    build_target_config,
    convert_weights,
    create_conversion_model,
    validate_weight_mapping_integrity,
)
from ks_loopmoe.chat import (
    DEFAULT_SYSTEM_PROMPT,
    extract_json_value,
    format_tool_call,
    normalize_messages,
    parse_tool_calls,
    validate_json_schema,
)
from ks_loopmoe.inference import generate_text, load_checkpoint, load_tokenizer
from ks_loopmoe.model import KSAMCV1Model, create_model
from ks_loopmoe.optimizations import (
    GaLoreAdamW,
    configure_trainable_parameters,
    inject_lora,
    optimizer_state_nbytes,
)
from ks_loopmoe.qwen_data import (
    AssistantPackedDataset,
    build_qwen_agent_data,
    pack_examples_with_mask,
    select_split,
)
from ks_loopmoe.qwen_training import (
    export_trained_serving_checkpoint,
    snapshot_trainable_parameters,
    summarize_parameter_updates,
)
from ks_loopmoe.quantization import estimate_model_bytes, quantize_dynamic_int8
from ks_loopmoe.training import (
    TrainingConfig,
    create_optimizer,
    find_latest_valid_checkpoint,
    load_checkpoint as load_training_checkpoint,
    masked_lm_loss,
    save_checkpoint,
    stage_for_step,
    supervised_positions_and_labels,
    train_step,
)

CONVERTED_CHECKPOINT = ROOT / "checkpoints" / "ks_amc_flash_codeparrot" / "model.safetensors"
CONVERTED_TOKENIZER = ROOT / "checkpoints" / "ks_amc_flash_codeparrot"
QWEN_CHECKPOINT = ROOT / "checkpoints" / "ks_amc_flash_qwen_coder"
QWEN_TOKENIZER = ROOT / "checkpoints" / "ks_amc_flash_qwen_coder"


def tiny_config(**overrides) -> KSAMCV1Config:
    params = dict(
        hidden_size=64,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=32,
        num_prefix_blocks=1,
        num_recurrent_blocks=1,
        num_suffix_blocks=1,
        num_recurrent_iterations=1,
        num_routed_experts=2,
        num_shared_experts=1,
        top_k=1,
        mlp_ratio=2.0,
        mlp_hidden_size=128,
        vocab_size=128,
        max_sequence_length=32,
        activation="gelu_fast",
        norm_type="layernorm",
        use_bias=True,
        use_qk_norm=False,
        use_rope=False,
        use_learned_positions=True,
        use_embedding_norm=False,
        tie_word_embeddings=True,
        gradient_checkpointing=False,
        router_jitter_noise=0.01,
    )
    params.update(overrides)
    return KSAMCV1Config(**params)


def disable_router_jitter(model: torch.nn.Module) -> None:
    model.config.router_jitter_noise = 0.0
    for module in model.modules():
        if hasattr(module, "jitter_noise"):
            module.jitter_noise = 0.0


class SafetensorsCheckpointTests(unittest.TestCase):
    def test_roundtrip_tied_alias_integrity_and_corruption_detection(self):
        torch.manual_seed(0)
        cfg = tiny_config()
        model = create_model(cfg)
        model.eval()
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.inference_mode():
            expected = model(input_ids, return_aux_loss=False).logits.clone()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            metadata = {
                "format": "ks_amc_v1_loopmoe",
                "model_config": cfg.to_dict(),
                "identity": {"full_name": "KS AMC V1 Looping Flash", "ai_name": "KS AMC Flash"},
                "step": 0,
            }
            _, payload = save_model_safetensors(
                model,
                path,
                metadata=metadata,
                metadata_path=Path(tmp) / "checkpoint_meta.json",
            )
            self.assertIn("lm_head.weight", payload["shared_aliases"])
            self.assertEqual(payload["shared_aliases"]["lm_head.weight"], "tok_emb.weight")

            embedded = read_safetensors_metadata(path)
            self.assertEqual(embedded["model_config"], cfg.to_dict())
            self.assertEqual(embedded["identity"]["ai_name"], "KS AMC Flash")

            loaded, report = load_safetensors_model(path, cfg)
            self.assertTrue(
                loaded.lm_head.weight.data_ptr() == loaded.tok_emb.weight.data_ptr()
            )
            self.assertEqual(report["loading"], "memory_mapped_tensor_by_tensor")
            self.assertGreater(report["tensors_loaded"], 0)
            self.assertEqual(len(report["layer_groups"]), 6)
            with torch.inference_mode():
                actual = loaded(input_ids, return_aux_loss=False).logits
            self.assertTrue(torch.equal(expected, actual))

            manifest = build_integrity_manifest(path)
            manifest_path = write_integrity_manifest(path, manifest)
            self.assertTrue(manifest_path.exists())
            verified = verify_checkpoint_integrity(path, deep=True)
            self.assertTrue(verified["passed"])
            self.assertEqual(verified["tensors_checked"], manifest["tensor_count"])

            # Flip a byte in the weight payload; deep SHA-256 verification must fail.
            with open(path, "r+b") as fh:
                fh.seek(-8, os.SEEK_END)
                original = fh.read(1)
                fh.seek(-1, os.SEEK_CUR)
                fh.write(bytes([original[0] ^ 0xFF]))
            with self.assertRaises(RuntimeError):
                verify_checkpoint_integrity(path, deep=True)

    def test_nested_optimizer_state_packing_roundtrip(self):
        state = {
            "optimizer": {
                "state": {0: {"step": 3, "exp_avg": torch.randn(4, 2), "exp_avg_sq": torch.ones(4, 2)}},
                "param_groups": [{"params": [0], "lr": 1e-3, "betas": (0.9, 0.95)}],
            },
            "scaler": {"scale": 1.0, "is_enabled": True},
            "rng_torch": torch.arange(10, dtype=torch.uint8),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "optimizer.safetensors"
            skeleton = pack_state_to_safetensors(state, path)
            json.loads(json.dumps(skeleton))
            restored = unpack_state_from_safetensors(path, skeleton)
        self.assertTrue(torch.equal(restored["rng_torch"], state["rng_torch"]))
        self.assertTrue(
            torch.equal(
                restored["optimizer"]["state"][0]["exp_avg"],
                state["optimizer"]["state"][0]["exp_avg"],
            )
        )
        self.assertEqual(restored["optimizer"]["param_groups"][0]["betas"], (0.9, 0.95))
        self.assertEqual(restored["optimizer"]["state"][0]["step"], 3)


class OptimizationTests(unittest.TestCase):
    def test_gradient_checkpointing_exact_and_lora_frozen_step(self):
        torch.manual_seed(7)
        cfg = tiny_config()
        model = create_model(cfg)
        disable_router_jitter(model)
        model.train()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
        targets = torch.randint(0, cfg.vocab_size, (2, 8))

        def run_grads(checkpointing: bool):
            model.gradient_checkpointing = checkpointing
            model.reinitialize_non_persistent_buffers()
            model.zero_grad(set_to_none=True)
            torch.manual_seed(99)
            logits = model(input_ids, return_aux_loss=False).logits
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), targets.view(-1))
            loss.backward()
            grads = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            return float(loss.item()), grads

        loss_off, grads_off = run_grads(False)
        loss_on, grads_on = run_grads(True)
        self.assertEqual(loss_off, loss_on)
        self.assertEqual(set(grads_off), set(grads_on))
        self.assertGreater(len(grads_off), 0)
        for name in grads_off:
            self.assertTrue(torch.equal(grads_off[name], grads_on[name]), name)

        # LoRA with zero-initialised B is an exact identity at injection time.
        model.gradient_checkpointing = False
        model.zero_grad(set_to_none=True)
        disable_router_jitter(model)
        model.eval()
        with torch.inference_mode():
            before = model(input_ids, return_aux_loss=False).logits.clone()
        lora_report = inject_lora(model, rank=4, alpha=8.0)
        model.eval()
        with torch.inference_mode():
            after = model(input_ids, return_aux_loss=False).logits
        self.assertGreater(lora_report["replaced_linear_count"], 0)
        self.assertTrue(torch.equal(before, after))

        stage = configure_trainable_parameters(model, "new")
        self.assertTrue(stage["has_lora"])
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        for name in trainable:
            self.assertTrue(
                "lora_" in name
                or ".moe.router.router." in name
                or name.endswith(".residual_scale"),
                name,
            )

        train_cfg = TrainingConfig(
            learning_rate=1e-3,
            warmup_steps=1,
            max_steps=1,
            batch_size=2,
            sequence_length=8,
            gradient_accumulation_steps=1,
            mixed_precision="fp32",
            optimizer="adamw",
            stage="new",
            num_threads=1,
        )
        optimizer = create_optimizer(model, train_cfg)
        base_name = "prefix_blocks.0.attention.q_proj.base.weight"
        lora_name = "prefix_blocks.0.attention.q_proj.lora_B"
        base_before = model.get_parameter(base_name).detach().clone()
        lora_before = model.get_parameter(lora_name).detach().clone()
        model.train()
        train_step(
            model,
            (input_ids, targets),
            optimizer,
            None,
            train_cfg,
            0,
            torch.device("cpu"),
        )
        self.assertTrue(
            torch.equal(model.get_parameter(base_name).detach(), base_before)
        )
        self.assertFalse(
            torch.equal(model.get_parameter(lora_name).detach(), lora_before)
        )

    def test_dynamic_int8_and_galore_state_reduction(self):
        torch.manual_seed(3)
        cfg = tiny_config()
        model = create_model(cfg)
        model.eval()
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.inference_mode():
            float_logits = model(input_ids, return_aux_loss=False).logits
        before_bytes = estimate_model_bytes(model)
        qmodel, report = quantize_dynamic_int8(
            model, exclude_names=("lm_head",), inplace=True
        )
        self.assertGreater(report["quantized_linear_count"], 0)
        self.assertIn("lm_head", report["skipped_layers"])
        self.assertLess(estimate_model_bytes(qmodel), before_bytes)
        with torch.inference_mode():
            qlogits = qmodel(input_ids, return_aux_loss=False).logits
        self.assertEqual(tuple(qlogits.shape), tuple(float_logits.shape))
        self.assertTrue(torch.isfinite(qlogits).all())

        # GaLore-style projected AdamW stores smaller moments for a 2D weight.
        torch.manual_seed(5)
        shape = (64, 128)
        p_adam = torch.nn.Parameter(torch.randn(shape))
        opt_adam = torch.optim.AdamW([p_adam], lr=1e-3)
        p_galore = torch.nn.Parameter(torch.randn(shape))
        opt_galore = GaLoreAdamW(
            [p_galore], lr=1e-3, rank=8, update_proj_gap=1, scale=0.25
        )
        for _ in range(2):
            g = torch.randn(shape)
            opt_adam.zero_grad(set_to_none=True)
            p_adam.grad = g.clone()
            opt_adam.step()
            opt_galore.zero_grad(set_to_none=True)
            p_galore.grad = g.clone()
            opt_galore.step()
        adam_bytes = optimizer_state_nbytes(opt_adam)
        galore_bytes = optimizer_state_nbytes(opt_galore)
        self.assertLess(galore_bytes, adam_bytes)
        self.assertTrue(torch.isfinite(p_galore).all())
        state = opt_galore.state[p_galore]
        self.assertTrue(state["projected"])
        self.assertEqual(tuple(state["basis"].shape), (64, 8))


class TrainingRecoveryTests(unittest.TestCase):
    def test_staged_checkpoint_save_corruption_fallback_and_resume(self):
        torch.manual_seed(11)
        cfg = tiny_config()
        model = create_model(cfg)
        disable_router_jitter(model)
        stage_report = configure_trainable_parameters(model, "new")
        self.assertEqual(stage_report["trainable_percent"] > 0, True)
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        targets = torch.randint(0, cfg.vocab_size, (1, 8))

        with tempfile.TemporaryDirectory() as tmp:
            train_cfg = TrainingConfig(
                learning_rate=1e-3,
                warmup_steps=1,
                max_steps=2,
                batch_size=1,
                sequence_length=8,
                gradient_accumulation_steps=1,
                mixed_precision="fp32",
                optimizer="adamw",
                stage="new",
                stage_schedule={"new": 1, "experts": 2},
                checkpoint_dir=tmp,
                keep_last_n=3,
                num_threads=1,
            )
            self.assertEqual(stage_for_step(train_cfg, 0), "new")
            self.assertEqual(stage_for_step(train_cfg, 1), "experts")
            self.assertEqual(stage_for_step(train_cfg, 2), "full")

            optimizer = create_optimizer(model, train_cfg, include_frozen=True)
            model.train()
            train_step(
                model,
                (input_ids, targets),
                optimizer,
                None,
                train_cfg,
                0,
                torch.device("cpu"),
            )
            metrics = {"loss": 1.0}
            save_checkpoint(model, optimizer, None, 1, train_cfg, metrics, Path(tmp))
            model_step1_logits = model(input_ids, return_aux_loss=False).logits.detach().clone()

            train_step(
                model,
                (input_ids, targets),
                optimizer,
                None,
                train_cfg,
                1,
                torch.device("cpu"),
            )
            save_checkpoint(model, optimizer, None, 2, train_cfg, metrics, Path(tmp))
            step2_model = Path(tmp) / "model_step_00000002.safetensors"
            self.assertTrue(step2_model.exists())

            # Corrupt newest checkpoint payload; recovery should pick step 1.
            with open(step2_model, "r+b") as fh:
                fh.seek(step2_model.stat().st_size // 2)
                b = fh.read(1)
                fh.seek(-1, os.SEEK_CUR)
                fh.write(bytes([b[0] ^ 0xFF]))

            candidate = find_latest_valid_checkpoint(tmp, verify_checksum=True)
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate["step"], 1)
            self.assertTrue(candidate.get("recovery_notes"))

            torch.manual_seed(999)
            fresh = create_model(cfg)
            disable_router_jitter(fresh)
            configure_trainable_parameters(fresh, "new")
            fresh_opt = create_optimizer(fresh, train_cfg, include_frozen=True)
            step, _metrics = load_training_checkpoint(
                candidate, fresh, fresh_opt, None, torch.device("cpu")
            )
            self.assertEqual(step, 1)
            self.assertGreater(len(fresh_opt.state), 0)
            fresh.eval()
            with torch.inference_mode():
                loaded_logits = fresh(input_ids, return_aux_loss=False).logits
            self.assertTrue(torch.equal(model_step1_logits, loaded_logits))


class ConversionMappingTests(unittest.TestCase):
    def test_synthetic_gpt2_conversion_integrity_and_forward(self):
        torch.manual_seed(21)
        hidden = 32
        vocab = 64
        max_len = 32
        num_layers = 3
        source_config = {
            "n_embd": hidden,
            "n_head": 2,
            "n_layer": num_layers,
            "n_positions": max_len,
            "vocab_size": vocab,
            "n_inner": hidden * 4,
            "activation_function": "gelu_fast",
            "layer_norm_epsilon": 1e-5,
            "initializer_range": 0.02,
        }
        cfg = build_target_config(
            source_config,
            num_prefix_blocks=1,
            num_recurrent_blocks=1,
            num_suffix_blocks=1,
            num_recurrent_iterations=1,
            num_routed_experts=2,
            num_shared_experts=1,
            top_k=1,
        )

        state = {}
        wte = torch.randn(vocab, hidden, dtype=torch.float16)
        state["transformer.wte.weight"] = wte
        state["lm_head.weight"] = wte
        state["transformer.wpe.weight"] = torch.randn(max_len, hidden, dtype=torch.float16)
        state["transformer.ln_f.weight"] = torch.randn(hidden, dtype=torch.float16)
        state["transformer.ln_f.bias"] = torch.randn(hidden, dtype=torch.float16)
        for layer in range(num_layers):
            prefix = f"transformer.h.{layer}"
            for name in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"):
                state[f"{prefix}.{name}"] = torch.randn(hidden, dtype=torch.float16)
            state[f"{prefix}.attn.c_attn.weight"] = torch.randn(
                hidden, 3 * hidden, dtype=torch.float16
            )
            state[f"{prefix}.attn.c_attn.bias"] = torch.randn(3 * hidden, dtype=torch.float16)
            state[f"{prefix}.attn.c_proj.weight"] = torch.randn(
                hidden, hidden, dtype=torch.float16
            )
            state[f"{prefix}.attn.c_proj.bias"] = torch.randn(hidden, dtype=torch.float16)
            state[f"{prefix}.mlp.c_fc.weight"] = torch.randn(
                hidden, 4 * hidden, dtype=torch.float16
            )
            state[f"{prefix}.mlp.c_fc.bias"] = torch.randn(4 * hidden, dtype=torch.float16)
            state[f"{prefix}.mlp.c_proj.weight"] = torch.randn(
                4 * hidden, hidden, dtype=torch.float16
            )
            state[f"{prefix}.mlp.c_proj.bias"] = torch.randn(hidden, dtype=torch.float16)
            state[f"{prefix}.attn.bias"] = torch.tril(
                torch.ones(1, 1, max_len, max_len, dtype=torch.bool)
            )
            state[f"{prefix}.attn.masked_bias"] = torch.tensor(-1e4, dtype=torch.float32)

        model = create_conversion_model(cfg, seed=42)
        mapping = convert_weights(model, state, cfg)
        # 5 shared source tensors (wte/lm_head alias, wpe, ln_f weight+bias)
        # plus 12 tensors per layer (norms, attention, MLP weights/biases).
        self.assertEqual(mapping["mapped_source_tensors"], 5 + 12 * num_layers)
        self.assertEqual(mapping["target_unique_blocks"], 3)
        self.assertEqual(mapping["unmapped_source_keys"], [])
        self.assertEqual(mapping["source_layer_count"], num_layers)

        integrity = validate_weight_mapping_integrity(model, state, cfg)
        self.assertTrue(integrity["exact_match"])
        self.assertEqual(integrity["max_abs_diff"], 0.0)
        self.assertGreater(integrity["checked_target_tensors"], 0)

        model.eval()
        ids = torch.randint(0, vocab, (1, 8))
        with torch.inference_mode():
            logits = model(ids, return_aux_loss=False).logits
        self.assertEqual(tuple(logits.shape), (1, 8, vocab))
        self.assertTrue(torch.isfinite(logits).all())


class _FakeEncode:
    def __init__(self, ids):
        self.ids = ids


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return _FakeEncode([1, 2, 3])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"<{int(i)}>" for i in ids)


class GenerationTests(unittest.TestCase):
    def test_generate_text_helper(self):
        torch.manual_seed(0)
        cfg = tiny_config()
        model = create_model(cfg)
        result = generate_text(
            model,
            _FakeTokenizer(),
            "prompt",
            max_new_tokens=4,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            eos_token_id=None,
        )
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertEqual(result["tokens_generated"], 4)
        self.assertGreater(len(result["continuation"]), 0)
        self.assertIn("tokens_per_second", result)

    @unittest.skipUnless(
        CONVERTED_CHECKPOINT.exists(),
        "Converted CodeParrot safetensors checkpoint not present",
    )
    def test_real_flash_checkpoint_integrity_and_code_generation(self):
        verify = verify_checkpoint_integrity(CONVERTED_CHECKPOINT, deep=True)
        self.assertTrue(verify["passed"])
        model, config, ckpt = load_checkpoint(
            str(CONVERTED_CHECKPOINT.parent), device="cpu", verify_integrity=True
        )
        self.assertEqual(ckpt["identity"]["ai_name"], "KS AMC Flash")
        self.assertEqual(ckpt["identity"]["full_name"], "KS AMC V1 Looping Flash")
        self.assertEqual(ckpt["checkpoint_format"], "safetensors")
        self.assertEqual(config.vocab_size, 32768)
        self.assertEqual(config.effective_depth, 14)
        self.assertEqual(config.num_routed_experts, 4)
        self.assertEqual(config.num_shared_experts, 1)
        tokenizer, eos_id = load_tokenizer(str(CONVERTED_TOKENIZER))
        self.assertEqual(tokenizer.get_vocab_size(), 32768)
        self.assertEqual(eos_id, 0)
        result = generate_text(
            model,
            tokenizer,
            "def hello_world():",
            max_new_tokens=8,
            temperature=0.0,
            top_k=None,
            top_p=1.0,
            eos_token_id=eos_id,
        )
        self.assertEqual(result["tokens_generated"], 8)
        self.assertGreater(len(result["continuation"].strip()), 0)

    @unittest.skipUnless(
        CONVERTED_CHECKPOINT.exists(),
        "Converted CodeParrot safetensors checkpoint not present",
    )
    def test_verify_checkpoint_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "verify.json"
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "verify_checkpoint.py"),
                    "--checkpoint",
                    str(CONVERTED_CHECKPOINT.parent),
                    "--skip-tokenizer",
                    "--skip-model",
                    "--threads",
                    "2",
                    "--json-out",
                    str(json_out),
                    "--quiet",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("RESULT: PASSED", proc.stdout)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            names = {check["name"] for check in report["checks"]}
            self.assertIn("integrity_sha256", names)
            self.assertIn("conversion_report", names)
            self.assertIn("config_sidecar_matches_metadata", names)


if __name__ == "__main__":
    unittest.main()
