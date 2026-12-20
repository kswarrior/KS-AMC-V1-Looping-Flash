"""CPU tests for Gemma-4 offloaded engine, real training/resume/export, and chat.

Uses tiny synthetic Gemma-4-shaped checkpoints so the suite stays fast; the
real 19.3 GB converted checkpoint is exercised separately by
``scripts/verify_checkpoint.py`` / ``scripts/train_gemma4_agent.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from test_gemma4_loopmoe import make_small_gemma4_config
from ks_loopmoe.chat import (
    decode_chat_visible,
    normalize_tool_definitions,
    parse_tool_calls,
)
from ks_loopmoe.gemma4 import KSAMCGemma4LoopMoE
from ks_loopmoe.gemma4_offload import OffloadedGemma4Engine, TrainableState
from ks_loopmoe.gemma4_training import (
    Gemma4TrainingConfig,
    export_serving_overlay,
    train_gemma4,
)


def make_tiny_gemma4_checkpoint(root: Path) -> tuple[Path, Path]:
    """Create a tiny Gemma-4 checkpoint, tokenizer, and code corpus."""
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg = make_small_gemma4_config(
        num_layers=6,
        num_prefix=2,
        num_recurrent=2,
        num_suffix=2,
        iterations=2,
        num_kv_shared=2,
        routed=2,
        top_k=1,
    )
    cfg.max_sequence_length = 64
    torch.manual_seed(0)
    ref = KSAMCGemma4LoopMoE(cfg).eval()
    state = {
        k: v.to(torch.bfloat16).contiguous() for k, v in ref.state_dict().items()
    }
    meta = {
        "format": "ks_amc_v1_loopmoe",
        "identity": {
            "full_name": "KS AMC V1 Looping Flash",
            "ai_name": "KS AMC Flash",
        },
        "model_config": cfg.to_dict(),
        "step": 0,
        "conversion": {"source_repo": "test/synthetic"},
    }
    save_file(
        state,
        str(ckpt / "model.safetensors"),
        metadata={"ks_amc_meta": json.dumps(meta)},
    )
    (ckpt / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    (ckpt / "checkpoint_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (ckpt / "identity.json").write_text(
        json.dumps(meta["identity"]), encoding="utf-8"
    )
    alphabet = list("abcdefghijklmnopqrstuvwxyz")
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        **{w: i + 2 for i, w in enumerate(alphabet)},
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(ckpt / "tokenizer.json"))

    data = root / "data"
    (data / "text").mkdir(parents=True, exist_ok=True)
    text = " ".join(["a", "b", "c", "d", "e", "f", "g", "h"] * 12)
    text_path = data / "text" / "one.txt"
    text_path.write_text(text, encoding="utf-8")
    record = {
        "hash": "0" * 64,
        "path": "./data/text/one.txt",
        "language": "python",
        "size_bytes": text_path.stat().st_size,
    }
    (data / "manifest.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )
    return ckpt, data


class Gemma4TrainingPersistenceTests(unittest.TestCase):
    def test_training_resume_overlay_and_inference_mode_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, data = make_tiny_gemma4_checkpoint(root)
            outdir = root / "train"

            # Validation runs under torch.inference_mode() before training;
            # cached blocks must still be usable in autograd afterwards.
            engine = OffloadedGemma4Engine(ckpt, dtype=torch.bfloat16, lora_rank=4)
            ids = torch.tensor([[2, 3, 4, 5]])
            with torch.inference_mode():
                base_logits, _, _ = engine.forward(ids, return_aux_loss=False)
            engine.close()

            config = Gemma4TrainingConfig(
                sequence_length=8,
                max_steps=2,
                lora_rank=4,
                val_windows=2,
                eval_every=1,
                save_every=1,
                threads=2,
                seed=42,
            )
            report = train_gemma4(ckpt, outdir, data, config, resume=False)
            self.assertTrue(report["passed"], report["checks"])
            self.assertEqual(report["status"], "completed")
            history = report["training"]["history"]
            self.assertEqual([h["step"] for h in history], [1, 2])
            for entry in history:
                self.assertTrue(torch.isfinite(torch.tensor(entry["loss"])))
                self.assertGreater(entry["grad_norm"], 0.0)
            self.assertTrue(
                (outdir / "training_state.safetensors").exists()
            )
            self.assertTrue(
                (outdir / "training_state_skeleton.json").exists()
            )
            self.assertTrue((outdir / "training_state_meta.json").exists())
            meta = json.loads(
                (outdir / "training_state_meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["step"], 2)
            self.assertTrue(meta["state_sha256"])
            self.assertTrue(meta["skeleton_sha256"])

            # Resume for one more real step.
            config2 = Gemma4TrainingConfig(
                sequence_length=8,
                max_steps=3,
                lora_rank=4,
                val_windows=2,
                eval_every=3,
                save_every=10,
                threads=2,
                seed=42,
            )
            report2 = train_gemma4(ckpt, outdir, data, config2, resume=True)
            self.assertTrue(report2["passed"], report2["checks"])
            self.assertEqual(report2["training"]["sessions"], 2)
            self.assertEqual(report2["training"]["steps_completed_this_run"], 1)
            self.assertEqual(
                [h["step"] for h in report2["training"]["history"]],
                [1, 2, 3],
            )
            self.assertIn("resumed_check", report2["training"]["evaluation"])
            self.assertEqual(
                report2["training"]["evaluation"]["before"]["val_loss"],
                report["training"]["evaluation"]["before"]["val_loss"],
            )

            # Export overlay and verify the base checkpoint file is untouched.
            base_bytes = (ckpt / "model.safetensors").read_bytes()
            export_dir = root / "export"
            overlay = export_serving_overlay(
                outdir, export_dir, checkpoint_dir=ckpt
            )
            self.assertEqual(overlay["format"], "ks_amc_v1_gemma4_overlay_v1")
            self.assertEqual(overlay["lora_rank"], 4)
            self.assertEqual(overlay["training"]["final_step"], 3)
            self.assertTrue((export_dir / "serving_overlay.json").exists())
            self.assertEqual((ckpt / "model.safetensors").read_bytes(), base_bytes)

            trained_engine = OffloadedGemma4Engine(
                ckpt, dtype=torch.bfloat16, overlay_dir=export_dir
            )
            self.assertEqual(trained_engine.lora_rank, 4)
            self.assertEqual(
                trained_engine.training_metadata.get("final_step"), 3
            )
            with torch.inference_mode():
                trained_logits, _, _ = trained_engine.forward(
                    ids, return_aux_loss=False
                )
            self.assertTrue(torch.isfinite(trained_logits).all().item())
            self.assertGreater(
                float((trained_logits.float() - base_logits.float()).abs().max()),
                0.0,
            )
            trained_engine.close()

            # Tampered overlay state must be rejected by SHA-256 validation.
            state_path = export_dir / "training_state.safetensors"
            original = state_path.read_bytes()
            state_path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
            with self.assertRaises(ValueError):
                OffloadedGemma4Engine(
                    ckpt, dtype=torch.bfloat16, overlay_dir=export_dir
                )
            state_path.write_bytes(original)
            trained_engine = OffloadedGemma4Engine(
                ckpt, dtype=torch.bfloat16, overlay_dir=export_dir
            )
            with self.assertRaises(ValueError):
                trained_engine.load_trainable_state(
                    TrainableState(loop_gates={0: torch.nn.Parameter(torch.ones(2))})
                )
            trained_engine.close()

    def test_export_refuses_unpassed_report_unless_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, data = make_tiny_gemma4_checkpoint(root)
            outdir = root / "train"
            config = Gemma4TrainingConfig(
                sequence_length=8,
                max_steps=1,
                lora_rank=0,
                val_windows=2,
                eval_every=1,
                save_every=1,
                threads=2,
                seed=7,
            )
            report = train_gemma4(ckpt, outdir, data, config, resume=False)
            self.assertTrue(report["passed"], report["checks"])
            report_path = outdir / "training_report.json"
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            saved["passed"] = False
            report_path.write_text(json.dumps(saved), encoding="utf-8")
            export_dir = root / "export"
            with self.assertRaises(RuntimeError):
                export_serving_overlay(outdir, export_dir, checkpoint_dir=ckpt)
            overlay = export_serving_overlay(
                outdir,
                export_dir,
                checkpoint_dir=ckpt,
                allow_unpassed=True,
            )
            self.assertEqual(overlay["format"], "ks_amc_v1_gemma4_overlay_v1")


class Gemma4ChatDecodingTests(unittest.TestCase):
    def test_decode_chat_visible_preserves_gemma_tool_markers(self):
        class FakeGemmaTokenizer:
            all_special_tokens = [
                "<eos>",
                "<|tool_call>",
                "<tool_call|>",
                '<|"|>',
                "<turn|>",
            ]
            table = {
                1: "<eos>",
                48: "<|tool_call>",
                49: "<tool_call|>",
                52: '<|"|>',
                106: "<turn|>",
                200: "call:get_weather{location:",
                201: "Paris",
                202: ",unit:",
                203: "C",
                204: "}",
            }

            def decode(self, ids, skip_special_tokens=True):
                return "".join(self.table.get(int(i), "?") for i in ids)

        tok = FakeGemmaTokenizer()
        ids = [48, 200, 52, 201, 52, 202, 52, 203, 52, 204, 49, 106]
        visible = decode_chat_visible(tok, ids)
        self.assertEqual(
            visible,
            '<|tool_call>call:get_weather{location:<|"|>Paris<|"|>,unit:<|"|>C<|"|>}<tool_call|>',
        )
        # Non-tool control tokens (here <turn|>) are stripped for display.
        cleaned = decode_chat_visible(tok, [i for i in ids if i != 106])
        parsed = parse_tool_calls(
            cleaned,
            tools=normalize_tool_definitions(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Weather",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "location": {"type": "string"},
                                    "unit": {"type": "string"},
                                },
                                "required": ["location"],
                                "additionalProperties": False,
                            },
                        },
                    }
                ]
            ),
        )
        self.assertTrue(parsed["valid"], parsed)
        self.assertEqual(parsed["tool_call_format"], "gemma4_native")
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(
            parsed["tool_calls"][0]["function"]["arguments"],
            {"location": "Paris", "unit": "C"},
        )


class Gemma4VerifyAndServerTests(unittest.TestCase):
    def test_verify_checkpoint_gemma4_branch(self):
        spec = importlib.util.spec_from_file_location(
            "verify_checkpoint_gemma4_test",
            ROOT / "scripts" / "verify_checkpoint.py",
        )
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, _ = make_tiny_gemma4_checkpoint(root)
            report = module.verify_checkpoint(
                str(ckpt),
                skip_integrity=True,
                skip_tokenizer=True,
                skip_model=False,
                generate=True,
                max_new_tokens=2,
                threads=2,
            )
            self.assertTrue(report["passed"], report["checks"])
            by_name = {c["name"]: c for c in report["checks"]}
            self.assertEqual(
                by_name["model_load"]["loading"], "offloaded_gemma4_streaming"
            )
            self.assertTrue(by_name["forward_smoke"]["passed"])
            self.assertTrue(by_name["generation_smoke"]["passed"])
            self.assertLess(by_name["forward_smoke"]["peak_rss_mb"], 12000)

    def test_webui_engine_detects_gemma4_and_streams(self):
        spec = importlib.util.spec_from_file_location(
            "webtest_server_gemma4_test", ROOT / "webtest" / "server.py"
        )
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)

        class FakeTokenizer:
            eos_token_id = 1
            all_special_tokens: list[str] = []

            def __len__(self):
                return 512

            def get_vocab_size(self):
                return 512

            def apply_chat_template(
                self, messages, tokenize=False, add_generation_prompt=True, tools=None
            ):
                text = "\n".join(
                    f"{m['role']}:{m['content']}" for m in messages
                )
                if tools:
                    text += "\ntools=" + ",".join(
                        t["function"]["name"] for t in tools
                    )
                return text + ("\nmodel:" if add_generation_prompt else "")

            def encode(self, text, add_special_tokens=False):
                encoded = types.SimpleNamespace(
                    ids=[2, 3, 4] * 4
                )
                return encoded

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(str(int(i)) for i in ids)

            def convert_tokens_to_ids(self, token):
                return None

            def convert_ids_to_tokens(self, idx):
                return None

        original_loader = module.load_chat_tokenizer
        module.load_chat_tokenizer = lambda path: FakeTokenizer()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ckpt, _ = make_tiny_gemma4_checkpoint(root)
                engine = module.KSAMCEngine(
                    str(ckpt), mode="auto", overlay_dir=None
                )
                self.assertTrue(engine.is_gemma4_chat)
                self.assertEqual(engine.mode, "gemma4_chat")
                self.assertEqual(
                    engine.checkpoint_format, "safetensors_offloaded_gemma4"
                )
                self.assertEqual(engine.conversion.get("source_repo"), "test/synthetic")

                text, token_count, details = engine.generate(
                    "hello", max_new_tokens=2, temperature=0.0
                )
                self.assertIsInstance(text, str)
                self.assertGreaterEqual(token_count, 1)
                self.assertEqual(details["mode"], "chat")

                events = list(
                    engine.generate_stream(
                        "hello", max_new_tokens=2, temperature=0.0
                    )
                )
                self.assertTrue(events)
                self.assertTrue(events[-1]["done"])
                self.assertEqual(events[-1]["mode"], "chat")
                self.assertIn("tokens_generated", events[-1])
                engine.model.close()
        finally:
            module.load_chat_tokenizer = original_loader

    def test_webui_http_health_chat_stream_and_frontend_modes(self):
        spec = importlib.util.spec_from_file_location(
            "webtest_server_http_gemma4_test", ROOT / "webtest" / "server.py"
        )
        module = importlib.util.module_from_spec(spec)
        self.assertIsNotNone(spec.loader)
        spec.loader.exec_module(module)

        class FakeTokenizer:
            eos_token_id = 1
            all_special_tokens: list[str] = []

            def __len__(self):
                return 512

            def get_vocab_size(self):
                return 512

            def apply_chat_template(
                self, messages, tokenize=False, add_generation_prompt=True, tools=None
            ):
                text = "\n".join(
                    f"{m['role']}:{m['content']}" for m in messages
                )
                if tools:
                    text += "\ntools=" + ",".join(
                        t["function"]["name"] for t in tools
                    )
                return text + ("\nmodel:" if add_generation_prompt else "")

            def encode(self, text, add_special_tokens=False):
                return types.SimpleNamespace(ids=[2, 3, 4] * 4)

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(str(int(i)) for i in ids)

            def convert_tokens_to_ids(self, token):
                return None

            def convert_ids_to_tokens(self, idx):
                return None

        original_loader = module.load_chat_tokenizer
        original_engine = module.ChatHandler.engine
        module.load_chat_tokenizer = lambda path: FakeTokenizer()
        httpd = None
        engine = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt, _ = make_tiny_gemma4_checkpoint(Path(tmp))
                engine = module.KSAMCEngine(str(ckpt), mode="auto", overlay_dir=None)
                module.ChatHandler.engine = engine
                httpd = ThreadingHTTPServer(("127.0.0.1", 0), module.ChatHandler)
                httpd.daemon_threads = True
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{httpd.server_address[1]}"

                with urllib.request.urlopen(base + "/health", timeout=30) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["mode"], "gemma4_chat")
                self.assertEqual(health["model"], "KS AMC V1 Looping Flash")
                self.assertEqual(health["ai_name"], "KS AMC Flash")
                self.assertEqual(health["converted_from"], "test/synthetic")
                self.assertEqual(health["overlay"], None)

                body = json.dumps(
                    {"message": "hello", "max_tokens": 2, "temperature": 0.0}
                ).encode("utf-8")
                req = urllib.request.Request(
                    base + "/api/chat",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    chat = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(chat["mode"], "chat")
                self.assertEqual(chat["model"], "KS AMC V1 Looping Flash")
                self.assertGreaterEqual(chat["tokens_generated"], 1)
                self.assertIsInstance(chat["response"], str)

                req = urllib.request.Request(
                    base + "/api/chat/stream",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    stream_text = resp.read().decode("utf-8")
                events = []
                for line in stream_text.splitlines():
                    if line.startswith("data: "):
                        events.append(json.loads(line[len("data: "):]))
                self.assertTrue(events)
                self.assertTrue(events[-1]["done"])
                self.assertEqual(events[-1]["mode"], "chat")
                self.assertGreaterEqual(events[-1]["tokens_generated"], 1)

                with urllib.request.urlopen(base + "/", timeout=30) as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("gemma4_chat", html)
                self.assertIn("supportsAgentChat", html)
                self.assertIn("'gemma4_chat'", html)
        finally:
            if httpd is not None:
                httpd.shutdown()
                httpd.server_close()
            if engine is not None:
                engine.model.close()
            module.ChatHandler.engine = original_engine
            module.load_chat_tokenizer = original_loader


if __name__ == "__main__":
    unittest.main()
