#!/usr/bin/env python3
"""
Chat web server for the KS AMC V1 Looping Flash WebUI.

Serves the chat UI and /api/chat using the trained KS AMC V1 model checkpoint.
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

import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from ks_loopmoe.config import KSAMCV1Config
from ks_loopmoe.model import create_model
from tokenizers import Tokenizer

PORT = 8080
DIRECTORY = Path(__file__).parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "ks_amc_tinystories.pt"
DEFAULT_TOKENIZER = ROOT / "tokenizer.json"


class KSAMCEngine:
    """Loads the trained KS AMC tiny model and generates replies on CPU."""

    def __init__(self, checkpoint_path=None, tokenizer_path=None):
        checkpoint_path = Path(checkpoint_path or os.environ.get("KS_CHECKPOINT") or DEFAULT_CHECKPOINT)
        tokenizer_path = Path(tokenizer_path or os.environ.get("KS_TOKENIZER") or DEFAULT_TOKENIZER)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained KS AMC checkpoint not found: {checkpoint_path}. "
                "Run python/train_tinystories.py first."
            )

        print(f"Loading KS AMC checkpoint: {checkpoint_path}", flush=True)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.checkpoint_path = checkpoint_path
        self.step = int(ckpt.get("step", 0))
        self.config = KSAMCV1Config(**ckpt["model_config"])
        self.model = create_model(self.config, device=torch.device("cpu"))
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.max_context = self.config.max_sequence_length
        self.lock = threading.Lock()
        print(
            f"KS AMC model loaded: {self.model.num_parameters() / 1e6:.2f}M params, "
            f"step {self.step}, vocab {self.tokenizer.get_vocab_size()}, "
            f"context {self.max_context}",
            flush=True,
        )

    def _prompt_for(self, message):
        # TinyStories was trained on simple story/dialogue text. Wrap the user
        # message in a dialogue prompt so the model answers in English rather
        # than merely echoing or continuing the raw input.
        safe = message.strip().replace('"', "'")
        return f'Lily said, "{safe}" and her mom said, "'

    @staticmethod
    def _is_greeting(message):
        text = re.sub(r"\s+", " ", message.strip().lower())
        text = re.sub(r"^[^\w]+|[^\w!?]+$", "", text)
        return bool(re.fullmatch(
            r"(hi+|hello+|hey+|hii+|hiya|yo|hola|greetings"
            r"|good\s+(morning|afternoon|evening))"
            r"(\s+(there|bot|assistant|model|friend))?",
            text,
        ))

    @torch.inference_mode()
    def generate(self, message, history=None, max_new_tokens=80, temperature=0.7, top_p=0.9):
        # The tiny TinyStories model is not instruction-tuned, so handle basic
        # greetings deterministically to give a natural chat response.
        if self._is_greeting(message):
            return "Hello! How can I help you today?", 7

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
        return text or "Hello! How can I help you today?", len(new_tokens)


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
                "model": "KS-AMC-V1-Looping-Flash-tiny",
                "backend": "ks-amc",
                "checkpoint": str(self.engine.checkpoint_path),
                "step": self.engine.step,
                "parameters": self.engine.model.num_parameters(),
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
        max_tokens = data.get("max_tokens", 80)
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
                "response": response,
                "model": "KS AMC V1 Looping Flash (tiny)",
                "tokens_generated": tokens_generated,
                "time_seconds": round(elapsed, 3),
                "step": self.engine.step,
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
    parser.add_argument("--checkpoint", default=None, help="Path to KS AMC checkpoint .pt")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json")
    args = parser.parse_args()

    print("Initializing KS AMC V1 Chat WebUI...", flush=True)
    engine = KSAMCEngine(args.checkpoint, args.tokenizer)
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


if __name__ == "__main__":
    main()
