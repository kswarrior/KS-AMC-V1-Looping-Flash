#!/usr/bin/env python3
"""
Chat web server for the KS AMC V1 Looping Flash WebUI.

Serves the chat UI and a real model-backed /api/chat endpoint on port 8080.
The repository does not contain a trained KS AMC checkpoint, so this server
uses a local instruction-tuned chat model (Qwen2.5-0.5B-Instruct) for actual
conversational inference.
"""

import argparse
import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PORT = 8080
DIRECTORY = Path(__file__).parent
DEFAULT_MODEL_PATH = "/tmp/opencode/models/Qwen2.5-0.5B-Instruct"
FALLBACK_HF_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You are a helpful, friendly AI assistant in the KS AMC V1 chat interface. "
    "Reply naturally and concisely like ChatGPT. When greeted, greet the user back "
    "and ask how you can help."
)


class ChatEngine:
    """Loads a local chat model and generates replies."""

    def __init__(self, model_path=None):
        model_path = model_path or os.environ.get("CHAT_MODEL_PATH") or DEFAULT_MODEL_PATH
        if not Path(model_path).exists():
            model_path = FALLBACK_HF_ID

        print(f"Loading chat model: {model_path}", flush=True)
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.lock = threading.Lock()
        print("Chat model loaded and ready.", flush=True)

    def _build_messages(self, message, history):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Keep only valid user/assistant turns from recent history.
        for item in (history or [])[-12:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
        messages.append({"role": "user", "content": message})
        return messages

    @torch.inference_mode()
    def generate(self, message, history=None, max_new_tokens=256, temperature=0.7, top_p=0.9):
        messages = self._build_messages(message, history)
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        input_len = inputs["input_ids"].shape[1]

        max_new_tokens = max(1, min(int(max_new_tokens), 1024))
        do_sample = temperature is not None and float(temperature) > 0

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
            gen_kwargs["top_k"] = 50
            gen_kwargs["repetition_penalty"] = 1.05

        with self.lock:
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][input_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, len(new_tokens)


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
                "model": Path(str(self.engine.model_path)).name,
                "backend": "transformers",
            })
            return
        if self.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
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
        max_tokens = data.get("max_tokens", 256)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)

        try:
            start_time = time.time()
            response, tokens_generated = self.engine.generate(
                message,
                history=history,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            elapsed = time.time() - start_time
            self._send_json({
                "response": response or "Hello! How can I help you?",
                "model": "Qwen2.5-0.5B-Instruct (local)",
                "tokens_generated": tokens_generated,
                "time_seconds": round(elapsed, 3),
            })
        except Exception as e:
            self._send_json({"error": f"Generation failed: {e}"}, 500)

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
    parser.add_argument("--model", default=None, help="Local model path or Hugging Face model id")
    args = parser.parse_args()

    print("Initializing KS AMC V1 Chat WebUI...", flush=True)
    engine = ChatEngine(args.model)
    ChatHandler.engine = engine

    server = ThreadingHTTPServer((args.host, args.port), ChatHandler)
    print(f"WebUI serving on http://{args.host}:{args.port}", flush=True)
    print(f"  GET  /        - Chat UI", flush=True)
    print(f"  POST /api/chat - Chat inference", flush=True)
    print(f"  GET  /health  - Health check", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
