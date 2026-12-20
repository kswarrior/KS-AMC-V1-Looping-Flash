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


class MaskedTrainingTests(unittest.TestCase):
    def test_selected_logits_masked_loss_and_router_aux_gradients(self):
        torch.manual_seed(17)
        cfg = tiny_config()
        model = create_model(cfg)
        disable_router_jitter(model)
        model.train()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
        targets = torch.randint(0, cfg.vocab_size, (2, 8))
        label_mask = torch.zeros(2, 8, dtype=torch.bool)
        label_mask[:, 3:] = True
        positions, labels, token_count = supervised_positions_and_labels(
            targets, label_mask
        )
        self.assertEqual(token_count, int(label_mask.sum().item()))
        self.assertEqual(labels.shape, (token_count,))

        dense = model(input_ids, return_aux_loss=False).logits
        selected = model(
            input_ids,
            return_aux_loss=True,
            logits_positions=positions,
        ).logits
        dense_bool = model(
            input_ids,
            return_aux_loss=False,
            logits_positions=label_mask,
        ).logits
        self.assertTrue(
            torch.allclose(
                selected,
                dense.reshape(-1, cfg.vocab_size)[positions],
                atol=2e-6,
                rtol=0.0,
            )
        )
        self.assertTrue(torch.allclose(selected, dense_bool, atol=2e-6, rtol=0.0))

        expected_loss = F.cross_entropy(
            dense.view(-1, cfg.vocab_size),
            targets.masked_fill(~label_mask, -100).view(-1),
            ignore_index=-100,
        )
        legacy_loss, legacy_count = masked_lm_loss(dense, targets, label_mask)
        self.assertEqual(legacy_count, token_count)
        self.assertTrue(torch.allclose(expected_loss, legacy_loss))
        self.assertTrue(torch.allclose(expected_loss, F.cross_entropy(selected, labels)))

        def run_aux_grads(checkpointing: bool):
            model.gradient_checkpointing = checkpointing
            model.reinitialize_non_persistent_buffers()
            model.zero_grad(set_to_none=True)
            outputs = model(input_ids, return_aux_loss=True)
            self.assertTrue(outputs.aux_loss.requires_grad)
            loss = outputs.aux_loss
            loss.backward()
            grads = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            return float(loss.detach().item()), grads

        loss_off, grads_off = run_aux_grads(False)
        loss_on, grads_on = run_aux_grads(True)
        self.assertAlmostEqual(loss_off, loss_on, places=7)
        self.assertEqual(set(grads_off), set(grads_on))
        for name in grads_off:
            self.assertTrue(torch.equal(grads_off[name], grads_on[name]), name)
        router_grads = [
            name for name in grads_off if ".moe.router.router." in name
        ]
        self.assertTrue(router_grads)
        self.assertTrue(any(torch.count_nonzero(grads_off[n]) > 0 for n in router_grads))

        model.eval()
        model.reset_router_counters()
        with torch.inference_mode():
            eval_outputs = model(input_ids, return_aux_loss=True)
        self.assertEqual(float(eval_outputs.aux_loss.detach()), 0.0)

    def test_masked_train_step_updates_only_trainable_components(self):
        torch.manual_seed(19)
        cfg = tiny_config()
        model = create_model(cfg)
        disable_router_jitter(model)
        inject_lora(model, rank=4, alpha=8.0)
        configure_trainable_parameters(model, "new")
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        targets = torch.randint(0, cfg.vocab_size, (1, 8))
        label_mask = torch.zeros(1, 8, dtype=torch.bool)
        label_mask[:, 5:] = True
        train_cfg = TrainingConfig(
            learning_rate=1e-3,
            warmup_steps=1,
            max_steps=1,
            batch_size=1,
            sequence_length=8,
            gradient_accumulation_steps=1,
            mixed_precision="fp32",
            optimizer="adamw",
            stage="new",
            num_threads=1,
        )
        optimizer = create_optimizer(model, train_cfg)
        initial_trainable = snapshot_trainable_parameters(model)
        base_name = "prefix_blocks.0.attention.q_proj.base.weight"
        q_lora_name = "prefix_blocks.0.attention.q_proj.lora_B"
        base_before = model.get_parameter(base_name).detach().clone()
        model.train()
        metrics = train_step(
            model,
            (input_ids, targets, label_mask),
            optimizer,
            None,
            train_cfg,
            0,
            torch.device("cpu"),
        )
        self.assertEqual(metrics["supervised_tokens"], 3)
        self.assertTrue(torch.equal(model.get_parameter(base_name).detach(), base_before))
        updates = summarize_parameter_updates(initial_trainable, model)
        self.assertEqual(updates["missing_or_reshaped"], [])
        self.assertGreater(updates["groups"]["lora_B"]["changed_elements"], 0)
        self.assertGreater(updates["groups"]["routers"]["changed_elements"], 0)
        self.assertGreater(updates["groups"]["residual_scales"]["changed_elements"], 0)


class AgentParsingTests(unittest.TestCase):
    def test_chat_system_prompt_and_tool_call_roundtrip(self):
        messages = normalize_messages([{"role": "user", "content": "hi"}])
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], DEFAULT_SYSTEM_PROMPT)
        call_text = format_tool_call("get_weather", {"city": "Paris"})
        parsed = parse_tool_calls(call_text)
        self.assertTrue(parsed["valid"])
        self.assertTrue(parsed["used_tool_call_tags"])
        self.assertFalse(parsed["raw_json_fallback"])
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "get_weather")

        raw = parse_tool_calls('{"name": "get_weather", "arguments": {"city": "Paris"}}')
        self.assertTrue(raw["valid"])
        self.assertFalse(raw["used_tool_call_tags"])
        self.assertTrue(raw["raw_json_fallback"])

        trailing = parse_tool_calls(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}\n{"extra": 1}'
        )
        self.assertFalse(trailing["valid"])
        self.assertEqual(len(trailing["tool_calls"]), 1)
        self.assertEqual(
            trailing["tool_calls"][0]["function"]["name"], "get_weather"
        )
        self.assertIn(
            "unexpected trailing content after raw JSON tool call",
            trailing["errors"],
        )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        invalid = parse_tool_calls('{"name": "unknown", "arguments": {}}', tools=tools)
        self.assertFalse(invalid["valid"])
        self.assertTrue(invalid["errors"])

    def test_json_schema_validation_and_extraction(self):
        schema = {
            "type": "object",
            "properties": {"age": {"type": "integer"}},
            "required": ["age"],
        }
        self.assertEqual(validate_json_schema({"age": 3}, schema), [])
        self.assertTrue(validate_json_schema({"age": True}, schema))
        self.assertTrue(validate_json_schema({}, schema))
        value, errors = extract_json_value('```json\n{"age": 3}\n```')
        self.assertEqual(errors, [])
        self.assertEqual(value, {"age": 3})

    def test_packed_dataset_mask_alignment_and_split(self):
        tokens = list(range(20))
        mask = [0] * 7 + [1] * 13
        train, val, train_indices, val_indices = select_split(
            [{"id": i} for i in range(10)], val_fraction=0.3, seed=5
        )
        self.assertEqual(len(train) + len(val), 10)
        self.assertEqual(len(train), 7)
        self.assertEqual(len(val), 3)
        self.assertEqual(
            (train_indices, val_indices),
            ([i for i in range(10) if i not in set(val_indices)], val_indices),
        )

        packed_tokens, packed_mask = pack_examples_with_mask(
            [{"token_ids": [1, 2, 3, 4], "prompt_tokens": 2}]
        )
        self.assertEqual(packed_tokens, [1, 2, 3, 4, 151643])
        self.assertEqual(packed_mask, [0, 0, 1, 1, 0])

        dataset = AssistantPackedDataset(
            packed_tokens,
            packed_mask,
            4,
            min_supervised_tokens=2,
        )
        self.assertEqual(len(dataset), 1)
        inputs, labels, labels_mask = dataset[0]
        self.assertTrue(torch.equal(inputs, torch.tensor([1, 2, 3, 4])))
        self.assertTrue(torch.equal(labels, torch.tensor([2, 3, 4, 151643])))
        self.assertTrue(torch.equal(labels_mask, torch.tensor([False, True, True, False])))

        filtered = AssistantPackedDataset(
            packed_tokens,
            packed_mask,
            4,
            min_supervised_tokens=4,
        )
        self.assertEqual(len(filtered), 0)


@unittest.skipUnless(
    QWEN_CHECKPOINT.exists(),
    "Converted Qwen checkpoint not present",
)
class QwenAgentDataTests(unittest.TestCase):
    def test_real_collectors_report_hashes_and_exact_chat_prefixes(self):
        from ks_loopmoe.chat import load_chat_tokenizer

        tokenizer = load_chat_tokenizer(str(QWEN_TOKENIZER))
        data = build_qwen_agent_data(
            tokenizer,
            datasets_dir=ROOT / "models" / "datasets",
            max_code=20,
            max_tools=30,
            max_json=20,
            max_general=20,
            min_tokens=12,
            max_tokens=128,
            max_code_tokens=160,
            max_tool_tokens=768,
            max_json_tokens=384,
            max_general_tokens=256,
            seed=42,
            val_fraction=0.1,
        )
        report = data["report"]
        for source in ("codealpaca", "hermes_tools", "hermes_json", "alpaca_general"):
            self.assertEqual(len(report["datasets"][source]["sha256"]), 64)
            self.assertGreaterEqual(report["datasets"][source]["rows_total"], 0)
            self.assertLessEqual(
                report["datasets"][source]["kept"],
                report["datasets"][source]["examined"],
            )
        # General conversational data must be present so chat behavior is not
        # forgotten when fine-tuning on code/tool/JSON data.
        self.assertGreater(report["examples_by_kind"].get("general_instruction", 0), 0)
        split = report["split"]
        self.assertEqual(
            split["train_prefix_exact"]["exact"], split["train_prefix_exact"]["total"]
        )
        self.assertEqual(
            split["val_prefix_exact"]["exact"], split["val_prefix_exact"]["total"]
        )
        self.assertEqual(
            split["train_examples"] + split["val_examples"],
            report["examples_total_after_filter"],
        )
        for example in data["train_examples"] + data["val_examples"]:
            self.assertTrue(example["prompt_prefix_exact"])
            self.assertGreaterEqual(len(example["token_ids"]), example["prompt_tokens"])


class TrainedServingExportTests(unittest.TestCase):
    def test_lora_merge_export_integrity_and_metadata(self):
        torch.manual_seed(23)
        cfg = tiny_config()
        model = create_model(cfg)
        disable_router_jitter(model)
        expected_parameter_count = model.num_parameters()
        inject_lora(model, rank=2, alpha=4.0)
        configure_trainable_parameters(model, "new")
        snapshot = snapshot_trainable_parameters(model)
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        targets = torch.randint(0, cfg.vocab_size, (1, 8))
        label_mask = torch.zeros(1, 8, dtype=torch.bool)
        label_mask[:, 4:] = True
        train_cfg = TrainingConfig(
            learning_rate=1e-3,
            warmup_steps=1,
            max_steps=1,
            batch_size=1,
            sequence_length=8,
            gradient_accumulation_steps=1,
            mixed_precision="fp32",
            optimizer="adamw",
            stage="new",
            num_threads=1,
        )
        optimizer = create_optimizer(model, train_cfg)
        model.train()
        train_step(
            model,
            (input_ids, targets, label_mask),
            optimizer,
            None,
            train_cfg,
            0,
            torch.device("cpu"),
        )
        updates = summarize_parameter_updates(snapshot, model)
        self.assertGreater(updates["changed_elements"], 0)
        self.assertEqual(updates["missing_or_reshaped"], [])

        training_summary = {
            "final_step": 1,
            "train_loss_last": 1.25,
            "evaluation": {
                "before": {"val_loss": 2.0},
                "after": {"val_loss": 1.5},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            export_dir = Path(tmp) / "export"
            base_dir.mkdir()
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            base_metadata = {
                "step": 0,
                "conversion": {
                    "source_repo": "tests/synthetic-source",
                    "source_weights_sha256": "a" * 64,
                },
            }
            base_conversion_report = {
                "checkpoint": {"sha256": "b" * 64},
                "source": {"repo": "tests/synthetic-source", "weights_sha256": "a" * 64},
            }
            report = export_trained_serving_checkpoint(
                model,
                cfg,
                base_dir,
                training_summary,
                export_dir,
                base_metadata=base_metadata,
                base_conversion_report=base_conversion_report,
            )
            with self.assertRaises(FileExistsError):
                export_trained_serving_checkpoint(
                    model,
                    cfg,
                    base_dir,
                    training_summary,
                    export_dir,
                    base_metadata=base_metadata,
                    base_conversion_report=base_conversion_report,
                )
            self.assertTrue(report["integrity_verification"]["passed"])
            self.assertEqual(report["parameter_count"], expected_parameter_count)
            self.assertFalse(
                any("lora_A" in name or "lora_B" in name for name, _ in model.named_parameters())
            )
            self.assertTrue((export_dir / "tokenizer.json").exists())
            self.assertTrue((export_dir / "identity.json").exists())
            self.assertTrue((export_dir / "training_report.json").exists())

            loaded, loaded_config, loaded_metadata = load_checkpoint(
                str(export_dir), device="cpu", verify_integrity=True
            )
            self.assertEqual(loaded_config.to_dict(), cfg.to_dict())
            self.assertEqual(loaded_metadata["identity"]["ai_name"], "KS AMC Flash")
            self.assertEqual(
                loaded_metadata["conversion"]["source_repo"], "tests/synthetic-source"
            )
            self.assertEqual(loaded_metadata["step"], 1)
            self.assertFalse(
                any("lora_A" in name or "lora_B" in name for name, _ in loaded.named_parameters())
            )
            with torch.inference_mode():
                output = loaded(input_ids, return_aux_loss=False)
            self.assertEqual(tuple(output.logits.shape), (1, 8, cfg.vocab_size))


if __name__ == "__main__":
    unittest.main()
