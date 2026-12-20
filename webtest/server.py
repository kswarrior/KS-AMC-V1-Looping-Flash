#!/usr/bin/env python3
"""
Chat web server for the KS AMC V1 Looping Flash WebUI.

Serves the chat UI and /api/chat using a KS AMC V1 checkpoint. Supports the
tiny TinyStories chat model, the converted CodeParrot code model, Qwen-derived
KS AMC checkpoints, and Gemma-4-derived KS AMC checkpoints served with the
memory-bounded offloaded engine plus optional trained serving overlays.  Chat-
template, structured-JSON, streaming, and native tool calls are supported.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

# Set thread environment before importing torch.
from ks_loopmoe.cpu import configure_cpu_threads, set_cpu_env

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads", type=int, default=4)
_pre_args, _ = _pre.parse_known_args()
set_cpu_env(_pre_args.threads)

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ks_loopmoe.chat import (
    DEFAULT_SYSTEM_PROMPT,
    extract_json_value,
    generate_chat,
    generate_chat_stream,
    generate_structured_json,
    generate_with_tools,
    load_chat_tokenizer,
    normalize_messages,
    normalize_tool_definitions,
    parse_tool_calls,
    validate_json_schema,
)
from ks_loopmoe.inference import load_checkpoint, load_tokenizer
from ks_loopmoe.quantization import quantize_dynamic_int8

PORT = 8080
DIRECTORY = Path(__file__).parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "ks_amc_tinystories.pt"
DEFAULT_TOKENIZER = ROOT / "tokenizer.json"


def _peek_checkpoint_metadata(checkpoint_path: Path):
    """Read safetensors header/config without loading any weight tensors."""
    weight_path = None
    if checkpoint_path.is_dir():
        candidate = checkpoint_path / "model.safetensors"
        if candidate.exists():
            weight_path = candidate
    elif checkpoint_path.suffix == ".safetensors" and checkpoint_path.exists():
        weight_path = checkpoint_path
    if weight_path is None:
        return None, None, {}
    try:
        from ks_loopmoe.checkpoint import read_safetensors_metadata

        metadata = read_safetensors_metadata(weight_path)
    except Exception:
        metadata = {}
    config_dict = metadata.get("model_config") or metadata.get("config")
    if config_dict is None:
        config_path = weight_path.parent / "config.json"
        if config_path.exists():
            try:
                config_dict = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                config_dict = None
    return weight_path, config_dict, metadata


class KSAMCEngine:
    """Loads a KS AMC V1 checkpoint and generates replies/code on CPU."""

    def __init__(
        self,
        checkpoint_path=None,
        tokenizer_path=None,
        int8=False,
        keep_lm_head_fp32=False,
        mode="auto",
        overlay_dir=None,
    ):
        if mode not in ("auto", "legacy", "qwen", "gemma4"):
            raise ValueError("mode must be one of: auto, legacy, qwen, gemma4")
        checkpoint_path = Path(checkpoint_path or os.environ.get("KS_CHECKPOINT") or DEFAULT_CHECKPOINT)
        tokenizer_path = Path(tokenizer_path or os.environ.get("KS_TOKENIZER") or DEFAULT_TOKENIZER)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained KS AMC checkpoint not found: {checkpoint_path}. "
                "Run python/train_tinystories.py first."
            )

        weight_path, peek_config, peek_metadata = _peek_checkpoint_metadata(checkpoint_path)
        detected_gemma4 = bool(
            isinstance(peek_config, dict) and peek_config.get("gemma4")
        )
        if mode == "gemma4" and not detected_gemma4:
            raise ValueError(
                f"mode='gemma4' requested but checkpoint is not Gemma-4-derived: {checkpoint_path}"
            )
        if detected_gemma4 and mode not in ("auto", "gemma4"):
            raise ValueError(
                "Gemma-4-derived checkpoints must be served through the "
                "memory-bounded offloaded engine (use mode='auto' or 'gemma4')"
            )

        if detected_gemma4:
            if int8:
                raise ValueError(
                    "--int8 is not supported for offloaded Gemma-4 checkpoints"
                )
            from ks_loopmoe.gemma4_offload import OffloadedGemma4Engine

            checkpoint_dir = weight_path.parent
            if overlay_dir is None:
                overlay_dir = os.environ.get("KS_OVERLAY_DIR") or None
            resolved_overlay = Path(overlay_dir) if overlay_dir else None
            engine = OffloadedGemma4Engine(
                checkpoint_dir,
                dtype=torch.bfloat16,
                overlay_dir=resolved_overlay,
            )
            self.model = engine
            self.config = engine.config
            self.parameter_count = int(engine.parameter_count)
            self.checkpoint_path = weight_path
            self.checkpoint_dir = checkpoint_dir
            self.checkpoint_format = "safetensors_offloaded_gemma4"
            self.load_report = {
                "loading": "offloaded_gemma4_streaming",
                "tensors_loaded": len(engine.source_keys),
                "cache_recurrent_blocks": bool(engine.cache_recurrent_blocks),
            }
            metadata = engine.metadata or peek_metadata
            identity = metadata.get("identity") or {}
            identity_path = checkpoint_dir / "identity.json"
            if identity_path.exists():
                try:
                    identity_file = json.loads(
                        identity_path.read_text(encoding="utf-8")
                    )
                    if not identity.get("full_name"):
                        identity = identity_file
                except Exception:
                    pass
            self.full_name = identity.get("full_name", "KS AMC V1 Looping Flash")
            self.ai_name = identity.get("ai_name", "KS AMC Flash")
            conversion = dict(engine.conversion or metadata.get("conversion") or {})
            if not conversion.get("source_repo") and identity.get("converted_from"):
                conversion["source_repo"] = identity["converted_from"]
            self.conversion = conversion
            training_meta = dict(engine.training_metadata or {})
            state_meta = engine.trainable_state_meta or {}
            if (
                training_meta.get("final_step") is None
                and state_meta.get("step") is not None
            ):
                training_meta["final_step"] = state_meta["step"]
            self.training_metadata = training_meta
            self.step = int(
                training_meta.get("final_step")
                or state_meta.get("step")
                or metadata.get("step")
                or 0
            )
            self.overlay_meta = engine.overlay_meta
            self.overlay_dir = str(resolved_overlay) if resolved_overlay else None
            self.lora_rank = int(engine.lora_rank)
            self.trainable_parameters = int(engine.trainable_state().total_params())
            self.quantized_int8 = False
            self.int8_report = None
            if tokenizer_path == DEFAULT_TOKENIZER or not tokenizer_path.exists():
                tokenizer_path = checkpoint_dir
            self.chat_tokenizer = load_chat_tokenizer(str(tokenizer_path))
            tok_path = Path(tokenizer_path)
            self.tokenizer_path = str(tok_path.parent if tok_path.is_file() else tok_path)
            self.tokenizer = None
            self.eos_id = None
            self.max_context = self.config.max_sequence_length
            self.is_qwen_chat = False
            self.is_gemma4_chat = True
            self.is_code_model = False
            self.mode = "gemma4_chat"
            self.lock = threading.Lock()
            vocab_size = len(self.chat_tokenizer)
            print(
                f"KS AMC model loaded (offloaded Gemma-4): {self.full_name} / "
                f"{self.ai_name} | {self.parameter_count / 1e6:.2f}M params, "
                f"step {self.step}, vocab {vocab_size}, "
                f"context {self.max_context}, "
                f"effective_depth {self.config.effective_depth}, "
                f"format {self.checkpoint_format}, mode {self.mode}, "
                f"lora_rank {self.lora_rank}, trainable {self.trainable_parameters}"
                + (f", overlay {resolved_overlay}" if resolved_overlay else ""),
                flush=True,
            )
            return

        print(f"Loading KS AMC checkpoint: {checkpoint_path}", flush=True)
        self.is_gemma4_chat = False
        self.overlay_meta = None
        self.overlay_dir = None
        self.lora_rank = 0
        self.trainable_parameters = 0
        self.model, self.config, ckpt = load_checkpoint(
            str(checkpoint_path), device="cpu"
        )
        self.parameter_count = int(self.model.num_parameters())
        self.checkpoint_path = Path(ckpt.get("checkpoint_path", checkpoint_path))
        self.checkpoint_format = ckpt.get("checkpoint_format", "pytorch_pickle")
        self.load_report = ckpt.get("load_report", {})
        self.step = int(ckpt.get("step", 0))
        identity = ckpt.get("identity", {})
        self.full_name = identity.get("full_name", "KS AMC V1 Looping Flash")
        self.ai_name = identity.get("ai_name", "KS AMC Flash")
        self.conversion = ckpt.get("conversion", {})
        training = ckpt.get("training", {})
        training_eval = training.get("evaluation", {}) if isinstance(training, dict) else {}
        self.training_metadata = {
            "final_step": (training.get("training", {}) or {}).get("final_step")
            if isinstance(training, dict)
            else None,
            "steps_completed": (training.get("training", {}) or {}).get("steps_completed")
            if isinstance(training, dict)
            else None,
            "train_loss_last": training.get("train_loss_last")
            if isinstance(training, dict)
            else None,
            "val_loss_before": (training_eval.get("before") or {}).get("val_loss"),
            "val_loss_after": (training_eval.get("after") or {}).get("val_loss"),
        }
        self.quantized_int8 = bool(int8)
        self.int8_report = None
        if int8:
            exclude = ("lm_head",) if keep_lm_head_fp32 else ()
            self.model, self.int8_report = quantize_dynamic_int8(
                self.model, exclude_names=exclude, inplace=True
            )

        checkpoint_dir = (
            self.checkpoint_path
            if self.checkpoint_path.is_dir()
            else self.checkpoint_path.parent
        )
        source_repo = str(self.conversion.get("source_repo", ""))
        detected_qwen = (
            "qwen" in source_repo.lower()
            or bool(getattr(self.config, "qkv_bias", False))
            and int(getattr(self.config, "vocab_size", 0)) >= 150000
        )
        if mode == "qwen":
            self.is_qwen_chat = True
        elif mode == "legacy":
            self.is_qwen_chat = False
        else:
            self.is_qwen_chat = detected_qwen

        if self.is_qwen_chat:
            # The default legacy tokenizer.json path is not applicable to
            # Qwen checkpoints; use the checkpoint's official chat tokenizer
            # unless an explicit tokenizer path was supplied.
            if tokenizer_path == DEFAULT_TOKENIZER or not tokenizer_path.exists():
                tokenizer_path = checkpoint_dir
            self.chat_tokenizer = load_chat_tokenizer(str(tokenizer_path))
            self.tokenizer_path = str(
                tokenizer_path if tokenizer_path.is_dir() else tokenizer_path.parent
            )
            self.tokenizer = None
            self.eos_id = None
            self.max_context = self.config.max_sequence_length
            self.is_code_model = False
        else:
            self.chat_tokenizer = None
            self.tokenizer_path = str(tokenizer_path)
            if tokenizer_path.is_dir():
                tokenizer_path = tokenizer_path / "tokenizer.json"
            self.tokenizer, self.eos_id = load_tokenizer(str(tokenizer_path))
            self.max_context = self.config.max_sequence_length
            self.is_code_model = (
                ckpt.get("format") == "ks_amc_v1_loopmoe"
                or "codeparrot" in source_repo.lower()
                or bool(getattr(self.config, "use_learned_positions", False))
            )

        self.mode = "qwen_chat" if self.is_qwen_chat else (
            "code" if self.is_code_model else "chat"
        )
        self.lock = threading.Lock()
        vocab_size = (
            len(self.chat_tokenizer)
            if self.chat_tokenizer is not None
            else self.tokenizer.get_vocab_size()
        )
        print(
            f"KS AMC model loaded: {self.full_name} / {self.ai_name} | "
            f"{self.parameter_count / 1e6:.2f}M params, "
            f"step {self.step}, vocab {vocab_size}, "
            f"context {self.max_context}, effective_depth {self.config.effective_depth}, "
            f"format {self.checkpoint_format}, mode {self.mode}"
            + (f", dynamic INT8 ({self.int8_report['quantized_linear_count']} layers)" if self.int8_report else ""),
            flush=True,
        )

    def _prompt_for(self, message):
        # TinyStories was trained on simple story/dialogue text. Wrap the user
        # message in a dialogue prompt so the model answers in English rather
        # than merely echoing or continuing the raw input.
        safe = message.strip().replace('"', "'")
        return f'Lily said, "{safe}" and her mom said, "'

    @staticmethod
    def _small_talk_reply(message):
        """Return a friendly reply for conversational messages, or None.

        The converted CodeParrot model is a code-completion LM, not an
        instruction-tuned chat model. Passing a greeting such as "Hi" directly
        to it makes it complete arbitrary code, so common small-talk inputs
        are handled with deterministic in-character replies instead.
        """
        normalized = re.sub(r"\s+", " ", message.strip()).strip(" \t\r\n!.,?;:")
        normalized = re.sub(
            r"[\s,]+(?:ks[ -]?amc(?:\s+v1)?(?:\s+looping)?(?:\s+flash)?|flash)$",
            "",
            normalized,
            flags=re.IGNORECASE,
        ).strip()
        lowered = normalized.lower()
        if not lowered:
            return None

        if re.fullmatch(
            r"(?:hi|hello|hey|hiya|hola|yo|hi there|hello there|"
            r"good (?:morning|afternoon|evening))",
            lowered,
        ):
            return (
                "Hi! I'm KS AMC Flash, the KS AMC V1 Looping Flash code model. "
                "I can help continue or generate code — send me a function "
                "signature, class header, or code snippet to get started."
            )
        if re.fullmatch(r"(?:how are you(?: doing)?|how'?s it going|how are things)", lowered):
            return "I'm ready to help with your code! Send me a function signature or snippet to continue."
        if re.fullmatch(
            r"(?:what(?:'s|s| is)?\s+your\s+name|what\s+are\s+you\s+called|"
            r"(?:tell me|say)\s+your\s+name|your\s+name(?:\s+is)?|name(?:\s+is)?)(?:\s+please)?",
            lowered,
        ):
            return "My name is KS AMC Flash."
        if re.fullmatch(
            r"(?:who are you|what are you|introduce yourself|tell me about yourself)",
            lowered,
        ):
            return "I'm KS AMC Flash, a local code-completion model."
        if re.fullmatch(
            r"(?:what can you do|what do you do|help|capabilities|what are your capabilities)",
            lowered,
        ):
            return (
                "I'm a code-completion model. Give me a function signature, class "
                "header, or code snippet (Python, JavaScript, C#, C++, and more) and "
                "I'll continue it. For example, try: def hello_world():"
            )
        if re.fullmatch(r"(?:thanks|thank you|thx|ty)", lowered):
            return "You're welcome! Let me know if you'd like help with some code."
        if re.fullmatch(r"(?:bye|goodbye|see you|good night|goodnight)", lowered):
            return "Goodbye! Come back whenever you need help with code."
        return None

    @torch.inference_mode()
    def _generate_code(self, prompt, max_new_tokens=96, temperature=0.2, top_p=0.95):
        """Generate a code continuation with the converted CodeParrot LoopMoE model."""
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            return "", 0
        max_new = max(1, min(int(max_new_tokens), 256))
        if len(ids) >= self.max_context:
            ids = ids[-(self.max_context - 1):]
        max_new = min(max_new, self.max_context - len(ids))
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with self.lock:
            output = self.model.generate(
                input_ids,
                max_new_tokens=max_new,
                temperature=float(temperature),
                top_k=50,
                top_p=float(top_p),
                eos_token_id=self.eos_id,
            )
        new_ids = output[0, len(ids):].tolist()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        text = text.strip("\n").rstrip()
        if not text:
            text = (
                "I couldn't complete that prompt — try sharing a function "
                "signature or a few lines of code."
            )
        return text, len(new_ids)

    @torch.inference_mode()
    def _generate_qwen(
        self,
        message,
        history=None,
        max_new_tokens=96,
        temperature=0.2,
        top_p=0.95,
        response_format="text",
        json_schema=None,
        tools=None,
    ):
        """Generate through the official Qwen chat template and agent helpers."""
        messages = [dict(item) for item in (history or []) if isinstance(item, dict)]
        messages.append({"role": "user", "content": message})
        common = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": None,
            "top_p": float(top_p),
            "tokenizer_path": self.tokenizer_path,
        }

        if response_format == "json":
            if not isinstance(json_schema, dict):
                raise ValueError("response_format=json requires a json_schema object")
            result = generate_structured_json(
                self.model,
                self.chat_tokenizer,
                message,
                json_schema,
                history=messages[:-1],
                **common,
            )
            return result["response"], int(result["tokens_generated"]), {
                "mode": "structured_json",
                "json_valid": result["valid"],
                "json_data": result["data"],
                "json_errors": result["errors"],
                "prompt_tokens": result["prompt_tokens"],
                "result": result,
            }

        if tools:
            result = generate_with_tools(
                self.model,
                self.chat_tokenizer,
                messages,
                tools,
                **common,
            )
            return result["response"], int(result["tokens_generated"]), {
                "mode": "tools",
                "tool_calls": result["tool_calls"],
                "tool_parse_valid": result["tool_parse_valid"],
                "tool_errors": result["tool_errors"],
                "tool_used_tags": result["tool_used_tags"],
                "tool_raw_json_fallback": result["tool_raw_json_fallback"],
                "tool_call_format": result.get("tool_call_format"),
                "tool_results": result["tool_results"],
                "prompt_tokens": result["prompt_tokens"],
                "result": result,
            }

        result = generate_chat(
            self.model,
            self.chat_tokenizer,
            messages,
            **common,
        )
        return result["response"], int(result["tokens_generated"]), {
            "mode": "chat",
            "prompt_tokens": result["prompt_tokens"],
            "result": result,
        }

    def _generate_gemma4(
        self,
        message,
        history=None,
        max_new_tokens=96,
        temperature=0.2,
        top_p=0.95,
        response_format="text",
        json_schema=None,
        tools=None,
    ):
        """Generate through the official Gemma-4 chat template and helpers."""
        messages = [dict(item) for item in (history or []) if isinstance(item, dict)]
        messages.append({"role": "user", "content": message})
        common = {
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_k": None,
            "top_p": float(top_p),
            "tokenizer_path": self.tokenizer_path,
        }

        if response_format == "json":
            if not isinstance(json_schema, dict):
                raise ValueError("response_format=json requires a json_schema object")
            result = generate_structured_json(
                self.model,
                self.chat_tokenizer,
                message,
                json_schema,
                history=messages[:-1],
                **common,
            )
            return result["response"], int(result["tokens_generated"]), {
                "mode": "structured_json",
                "json_valid": result["valid"],
                "json_data": result["data"],
                "json_errors": result["errors"],
                "prompt_tokens": result["prompt_tokens"],
                "result": result,
            }

        if tools:
            result = generate_with_tools(
                self.model,
                self.chat_tokenizer,
                messages,
                tools,
                **common,
            )
            return result["response"], int(result["tokens_generated"]), {
                "mode": "tools",
                "tool_calls": result["tool_calls"],
                "tool_parse_valid": result["tool_parse_valid"],
                "tool_errors": result["tool_errors"],
                "tool_used_tags": result["tool_used_tags"],
                "tool_raw_json_fallback": result["tool_raw_json_fallback"],
                "tool_call_format": result.get("tool_call_format"),
                "tool_results": result["tool_results"],
                "prompt_tokens": result["prompt_tokens"],
                "result": result,
            }

        result = generate_chat(
            self.model,
            self.chat_tokenizer,
            messages,
            **common,
        )
        return result["response"], int(result["tokens_generated"]), {
            "mode": "chat",
            "prompt_tokens": result["prompt_tokens"],
            "result": result,
        }

    def generate_stream(
        self,
        message,
        history=None,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.95,
        response_format="text",
        json_schema=None,
        tools=None,
    ):
        """Serialize streamed generation and yield SSE-ready event dicts."""
        if not (self.is_qwen_chat or self.is_gemma4_chat):
            raise NotImplementedError(
                "Streaming is only available for chat-template checkpoints"
            )
        self.lock.acquire()
        try:
            yield from self._generate_stream_impl(
                message,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                json_schema=json_schema,
                tools=tools,
            )
        finally:
            self.lock.release()

    @torch.inference_mode()
    def _generate_stream_impl(
        self,
        message,
        history=None,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.95,
        response_format="text",
        json_schema=None,
        tools=None,
    ):
        """Stream a chat-template reply, yielding SSE-ready event dicts.

        Intermediate events carry ``{"text": <decoded so far>, "done": False}``.
        The final event (``done=True``) adds metadata plus mode-specific
        post-processing: JSON validation results or parsed tool calls.
        """
        history_msgs = [dict(m) for m in (history or []) if isinstance(m, dict)]
        normalized_tools = None
        if tools:
            normalized_tools = normalize_tool_definitions(tools)

        if response_format == "json":
            if not isinstance(json_schema, dict):
                raise ValueError("response_format='json' requires a json_schema object")
            schema_text = json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))
            system = (
                f"{DEFAULT_SYSTEM_PROMPT}\n\n"
                "Return ONLY one valid JSON value (no Markdown fences or explanation) "
                "that conforms to this JSON Schema:\n<json_schema>\n"
                f"{schema_text}\n</json_schema>"
            )
            messages = normalize_messages(
                history_msgs + [{"role": "user", "content": message}],
                system_prompt=system,
            )
            stream_tools = None
            mode = "structured_json"
        elif normalized_tools:
            messages = history_msgs + [{"role": "user", "content": message}]
            stream_tools = normalized_tools
            mode = "tools"
        else:
            messages = history_msgs + [{"role": "user", "content": message}]
            stream_tools = None
            mode = "chat"

        for event in generate_chat_stream(
            self.model,
            self.chat_tokenizer,
            messages,
            tools=stream_tools,
            system_prompt=None,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=None,
            top_p=float(top_p),
            tokenizer_path=self.tokenizer_path,
        ):
            if event.get("done"):
                text = event.get("text", "")
                event["mode"] = mode
                event["model"] = self.full_name
                event["ai_name"] = self.ai_name
                event["step"] = self.step
                if response_format == "json":
                    value, parse_errors = extract_json_value(text)
                    schema_errors = (
                        validate_json_schema(value, json_schema) if not parse_errors else []
                    )
                    all_errors = parse_errors + schema_errors
                    event["json_valid"] = not all_errors
                    event["json_data"] = value if not all_errors else None
                    event["json_errors"] = all_errors
                elif normalized_tools:
                    parsed = parse_tool_calls(text, tools=normalized_tools)
                    event["tool_calls"] = parsed["tool_calls"]
                    event["tool_parse_valid"] = parsed["valid"]
                    event["tool_errors"] = parsed["errors"]
                    event["tool_used_tags"] = parsed["used_tool_call_tags"]
                    event["tool_raw_json_fallback"] = parsed["raw_json_fallback"]
                    event["tool_call_format"] = parsed.get("tool_call_format")
            yield event

    @torch.inference_mode()
    def generate(
        self,
        message,
        history=None,
        max_new_tokens=80,
        temperature=0.7,
        top_p=0.9,
        response_format="text",
        json_schema=None,
        tools=None,
    ):
        if self.is_gemma4_chat:
            with self.lock:
                return self._generate_gemma4(
                    message,
                    history=history,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    response_format=response_format,
                    json_schema=json_schema,
                    tools=tools,
                )
        if self.is_qwen_chat:
            return self._generate_qwen(
                message,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                json_schema=json_schema,
                tools=tools,
            )

        small_talk = self._small_talk_reply(message)
        if small_talk is not None:
            token_count = len(
                self.tokenizer.encode(small_talk, add_special_tokens=False).ids
            )
            return small_talk, token_count, {"mode": "small_talk"}

        if self.is_code_model:
            text, token_count = self._generate_code(
                message,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return text, token_count, {"mode": "code"}

        prompt = self._prompt_for(message)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        max_new_tokens = max(1, min(int(max_new_tokens), 160))
        # Leave enough room for the prompt within the model context window.
        max_prompt_len = max(32, self.max_context - max_new_tokens)
        if len(ids) > max_prompt_len:
            ids = ids[-max_prompt_len:]

        generated = torch.tensor([ids], dtype=torch.long)
        prompt_len = len(ids)
        new_tokens = []
        do_sample = temperature is not None and float(temperature) > 0

        with self.lock:
            for _ in range(max_new_tokens):
                outputs = self.model(generated, return_aux_loss=False)
                logits = outputs.logits[:, -1, :]

                if do_sample:
                    logits = logits / float(temperature)
                    top_k = 40
                    if top_k > 0:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float("inf")
                    if top_p and float(top_p) < 1.0:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cumprobs > float(top_p)
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        indices_to_remove = remove.scatter(1, sorted_indices, remove)
                        logits[indices_to_remove] = -float("inf")
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)

                token_id = next_token.item()
                if token_id == self.eos_id:
                    break
                generated = torch.cat([generated, next_token], dim=1)
                new_tokens.append(token_id)

                # Stop at the end of the spoken reply or paragraph.
                if len(new_tokens) >= 4 and len(new_tokens) % 4 == 0:
                    partial = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                    if '"' in partial or "\n" in partial:
                        break

        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Keep only the spoken reply before a closing quote/newline.
        for stop in ('"', "\n"):
            if stop in text:
                text = text.split(stop, 1)[0]
        text = text.strip().strip('"').strip()
        if not text:
            text = (
                "I'm still learning to chat — try asking me about your code "
                "or for a short story."
            )
        return text, len(new_tokens), {"mode": "chat"}


class ChatHandler(SimpleHTTPRequestHandler):
    engine = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json({
                "status": "ok",
                "model": self.engine.full_name,
                "ai_name": self.engine.ai_name,
                "backend": "ks-amc",
                "mode": self.engine.mode,
                "checkpoint": str(self.engine.checkpoint_path),
                "step": self.engine.step,
                "parameters": self.engine.parameter_count,
                "effective_depth": self.engine.config.effective_depth,
                "vocab_size": self.engine.config.vocab_size,
                "converted_from": self.engine.conversion.get("source_repo"),
                "training": self.engine.training_metadata,
                "checkpoint_format": self.engine.checkpoint_format,
                "int8": self.engine.quantized_int8,
                "lora_rank": getattr(self.engine, "lora_rank", 0),
                "trainable_parameters": getattr(self.engine, "trainable_parameters", 0),
                "overlay": getattr(self.engine, "overlay_meta", None),
                "overlay_dir": getattr(self.engine, "overlay_dir", None),
            })
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/chat/stream":
            self._handle_chat_stream()
            return
        if self.path != "/api/chat":
            self._send_json({"error": "Not found"}, 404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, 400)
            return

        message = str(data.get("message", "")).strip()
        if not message:
            self._send_json({"error": "Empty message"}, 400)
            return

        history = data.get("history", [])
        response_format = str(data.get("response_format", "text")).lower()
        json_schema = data.get("json_schema")
        tools = data.get("tools")
        if response_format not in ("text", "json"):
            self._send_json({"error": "response_format must be 'text' or 'json'"}, 400)
            return
        if response_format == "json" and not isinstance(json_schema, dict):
            self._send_json({"error": "response_format='json' requires json_schema object"}, 400)
            return
        if tools is not None and not isinstance(tools, list):
            self._send_json({"error": "tools must be a list"}, 400)
            return

        default_tokens = 96 if self.engine.is_code_model else 80
        if self.engine.is_qwen_chat or self.engine.is_gemma4_chat:
            default_tokens = 96
            default_temperature = 0.2
            default_top_p = 0.95
        elif self.engine.is_code_model:
            default_temperature = 0.2
            default_top_p = 0.95
        else:
            default_temperature = 0.7
            default_top_p = 0.9
        max_tokens = data.get("max_tokens", default_tokens)
        temperature = data.get("temperature", default_temperature)
        top_p = data.get("top_p", default_top_p)

        try:
            start_time = time.time()
            response, tokens_generated, details = self.engine.generate(
                message,
                history=history,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                json_schema=json_schema,
                tools=tools,
            )
            elapsed = time.time() - start_time
            payload = {
                "response": response,
                "model": self.engine.full_name,
                "ai_name": self.engine.ai_name,
                "mode": self.engine.mode,
                "tokens_generated": tokens_generated,
                "time_seconds": round(elapsed, 3),
                "step": self.engine.step,
            }
            payload.update(details)
            self._send_json(payload)
        except ValueError as e:
            self._send_json({"error": f"Invalid request: {e}"}, 400)
        except Exception as e:
            self._send_json({"error": f"Generation failed: {e}"}, 500)

    def _handle_chat_stream(self):
        """Server-Sent Events streaming chat for Qwen-derived checkpoints."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, 400)
            return

        message = str(data.get("message", "")).strip()
        if not message:
            self._send_json({"error": "Empty message"}, 400)
            return

        history = data.get("history", [])
        response_format = str(data.get("response_format", "text")).lower()
        json_schema = data.get("json_schema")
        tools = data.get("tools")
        if response_format not in ("text", "json"):
            self._send_json({"error": "response_format must be 'text' or 'json'"}, 400)
            return
        if response_format == "json" and not isinstance(json_schema, dict):
            self._send_json(
                {"error": "response_format='json' requires json_schema object"}, 400
            )
            return
        if tools is not None and not isinstance(tools, list):
            self._send_json({"error": "tools must be a list"}, 400)
            return
        if not (self.engine.is_qwen_chat or self.engine.is_gemma4_chat):
            self._send_json(
                {"error": "Streaming is only available for chat-template checkpoints"},
                400,
            )
            return

        max_tokens = data.get("max_tokens", 96)
        temperature = data.get("temperature", 0.2)
        top_p = data.get("top_p", 0.95)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.close_connection = True

        try:
            for event in self.engine.generate_stream(
                message,
                history=history,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                response_format=response_format,
                json_schema=json_schema,
                tools=tools,
            ):
                self._sse_write(event)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client disconnected mid-stream
        except Exception as e:  # noqa: BLE001 - report streaming failures in-band
            try:
                self._sse_write({"error": f"Generation failed: {e}"})
            except Exception:
                pass

    def _sse_write(self, data):
        payload = json.dumps(data).encode("utf-8")
        self.wfile.write(b"data: " + payload + b"\n\n")
        self.wfile.flush()

    def _send_json(self, data, status=200):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {format % args}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="KS AMC V1 Chat WebUI server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to KS AMC checkpoint (.safetensors, .pt, or checkpoint directory)",
    )
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json or tokenizer directory")
    parser.add_argument(
        "--overlay-dir",
        default=None,
        help="Optional trained serving overlay directory for Gemma-4 checkpoints",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "legacy", "qwen", "gemma4"],
        default="auto",
        help="Generation mode; auto detects Qwen/Gemma-4 chat checkpoints",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for inference")
    parser.add_argument("--int8", action="store_true", help="Dynamic INT8 quantize Linear layers")
    parser.add_argument(
        "--keep-lm-head-fp32",
        action="store_true",
        help="With --int8, keep lm_head in float32",
    )
    args = parser.parse_args()

    configure_cpu_threads(args.threads)
    print("Initializing KS AMC V1 Chat WebUI...", flush=True)
    engine = KSAMCEngine(
        args.checkpoint,
        args.tokenizer,
        int8=args.int8,
        keep_lm_head_fp32=args.keep_lm_head_fp32,
        mode=args.mode,
        overlay_dir=args.overlay_dir,
    )
    ChatHandler.engine = engine

    server = ThreadingHTTPServer((args.host, args.port), ChatHandler)
    print(f"WebUI serving on http://{args.host}:{args.port}", flush=True)
    print(f"  GET  /        - Chat UI", flush=True)
    print(f"  POST /api/chat - KS AMC chat inference", flush=True)
    print(f"  GET  /health  - Health check", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        server.server_close()
        close_fn = getattr(engine.model, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


if __name__ == "__main__":
    main()
