#!/usr/bin/env python3
"""
Simple inference server for KS AMC V1 Looping Flash.
Uses GPT-2 tokenizer from tokenizer.json and the trained model for real inference.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

# Add python path
sys.path.insert(0, str(Path(__file__).parent.parent / "python"))

from ks_loopmoe.config import KSAMCV1Config, get_config
from ks_loopmoe.model import KSAMCV1Model, create_model

from http.server import HTTPServer, BaseHTTPRequestHandler


class SimpleTokenizer:
    """Simple tokenizer using tokenizer.json directly."""
    
    def __init__(self, tokenizer_path):
        with open(tokenizer_path) as f:
            self.tok = json.load(f)
        
        self.vocab = self.tok.get('model', {}).get('vocab', {})
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        
        # Special tokens
        self.added_tokens = self.tok.get('added_tokens', [])
        self.special_tokens = {t['content']: t['id'] for t in self.added_tokens}
        
        # BOS/EOS tokens
        self.bos_token = self.special_tokens.get("<|bos|>", "<|endoftext|>")
        self.eos_token = self.special_tokens.get("<|eos|>", "<|endoftext|>")
        self.pad_token = self.special_tokens.get("<|pad|>", "<|endoftext|>")
        
        self._bos_id = self.vocab.get(self.bos_token, 50256)
        self._eos_id = self.vocab.get(self.eos_token, 50256)
        self._pad_id = self.vocab.get(self.pad_token, self._eos_id)
        
        # Pre-tokenizer info
        self.pre_tokenizer = self.tok.get('pre_tokenizer', {})
        
        # Build BPE merges
        self.merges = self.tok.get('model', {}).get('merges', [])
        self.merge_ranks = {tuple(m): i for i, m in enumerate(self.merges)}
        
        print(f"Tokenizer loaded: vocab_size={len(self.vocab)}, bos={self.bos_token}({self._bos_id}), eos={self.eos_token}({self._eos_id})")
    
    @property
    def bos_id(self):
        return self._bos_id
    
    @property
    def eos_id(self):
        return self._eos_id
    
    @property
    def pad_id(self):
        return self._pad_id
    
    def encode(self, text, add_special=True):
        """Simple BPE encoding - fallback to character-level for unknown tokens."""
        # Very simple encoding: just use the vocab directly for known tokens
        # For unknown, fall back to character-level
        ids = []
        
        # Very simple tokenization - split on whitespace and punctuation
        import re
        tokens = re.findall(r'\w+|[^\w\s]', text)
        
        for token in tokens:
            if token in self.vocab:
                token_id = self.vocab[token]
                # Map to model vocab size using modulo
                token_id = token_id % 32768
                ids.append(token_id)
            else:
                # Fallback: encode character by character
                for ch in token:
                    if ch in self.vocab:
                        token_id = self.vocab[ch] % 32768
                        ids.append(token_id)
                    else:
                        ids.append(self.vocab.get('Ġ', self.vocab.get(' ', 0)) % 32768)
        
        if add_special:
            ids = [self._bos_id % 32768] + ids
        
        return ids
        
        return ids
    
    def decode(self, ids, skip_special=True):
        if skip_special:
            special = {self.bos_id, self.eos_id, self.pad_id}
            ids = [i for i in ids if i not in special]
        return ''.join(self.id_to_token.get(i, '') for i in ids)
    
    @property
    def bos_id(self):
        return self._bos_id
    
    @property
    def eos_id(self):
        return self._eos_id
    
    @property
    def pad_id(self):
        return self._pad_id
    
    @property
    def vocab_size(self):
        return len(self.vocab)


class InferenceServer:
    def __init__(self, config_name='small', checkpoint_path=None, tokenizer_path=None, device='cpu'):
        self.device = torch.device(device)
        print(f"Loading model on {self.device}...")
        
        # Load config
        if config_name.endswith('.yaml') or config_name.endswith('.yml'):
            self.config = KSAMCV1Config.from_yaml(config_name)
        else:
            self.config = get_config(config_name)
        
        # Load tokenizer
        if tokenizer_path is None:
            tokenizer_path = str(Path(__file__).parent.parent / "tokenizer.json")
        
        self.tokenizer = SimpleTokenizer(tokenizer_path)
        
        # Create model
        self.model = create_model(self.config, device=self.device)
        print(f"Model created: {self.model.num_parameters() / 1e6:.2f}M parameters")
        
        # Load checkpoint if provided
        if checkpoint_path and Path(checkpoint_path).exists():
            print(f"Loading checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if 'model' in checkpoint:
                self.model.load_state_dict(checkpoint['model'])
            else:
                self.model.load_state_dict(checkpoint)
            print("Checkpoint loaded successfully")
        else:
            print("WARNING: No checkpoint loaded - using random weights!")
        
        self.model.eval()
        
        # Generation parameters
        self.max_new_tokens = 512
        self.temperature = 0.8
        self.top_k = 50
        self.top_p = 0.95
        self.repetition_penalty = 1.1
    
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=None, temperature=None, top_k=None, top_p=None):
        """Generate response from prompt."""
        max_new_tokens = max_new_tokens or self.max_new_tokens
        temperature = temperature or self.temperature
        top_k = top_k or self.top_k
        top_p = top_p or self.top_p
        
        print(f"DEBUG generate: prompt={prompt[:50]}...")
        
        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        print(f"DEBUG generate: input_ids={input_ids[:10]}...")
        input_ids = torch.tensor([input_ids], device=self.device, dtype=torch.long)
        print(f"DEBUG generate: input_ids tensor shape={input_ids.shape}")
        
        generated = input_ids
        
        for step in range(max_new_tokens or self.max_new_tokens):
            print(f"DEBUG generate: step={step}, generated shape={generated.shape}")
            outputs = self.model(generated)
            print(f"DEBUG generate: outputs type={type(outputs)}")
            logits = outputs.logits[:, -1, :] / (temperature or self.temperature)
            print(f"DEBUG generate: logits shape={logits.shape}")
            
            # Top-k filtering
            top_k = top_k or self.top_k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            
            # Top-p filtering
            top_p = top_p or self.top_p
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumprobs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('inf')
            
            # Repetition penalty
            if self.repetition_penalty != 1.0:
                for i in range(generated.size(0)):
                    for token_id in set(generated[i].tolist()):
                        logits[i, token_id] /= self.repetition_penalty
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            print(f"DEBUG generate: next_token={next_token}")
            generated = torch.cat([generated, next_token], dim=1)
            print(f"DEBUG generate: after cat, generated shape={generated.shape}")
            
            # Stop on EOS
            if next_token.item() == self.tokenizer.eos_id:
                break
        
        # Decode only new tokens
        new_tokens = generated[0, input_ids.size(1):].tolist()
        print(f"DEBUG generate: new_tokens={new_tokens[:10]}...")
        decoded = self.tokenizer.decode(new_tokens)
        print(f"DEBUG generate: decoded={decoded[:50]}...")
        return decoded


class InferenceHandler(BaseHTTPRequestHandler):
    def __init__(self, server, *args, **kwargs):
        self.inference_server = server
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'status': 'ok'}).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/api/chat':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length).decode('utf-8')
            try:
                data = json.loads(body)
                message = str(data.get('message', '')).strip()
                max_tokens = int(data.get('max_tokens', 512))
                temperature = float(data.get('temperature', 0.8))
                top_k = int(data.get('top_k', 50))
                top_p = float(data.get('top_p', 0.95))
            except:
                message = ''
            
            if not message:
                self._send_error('Empty message', 400)
                return
            
            try:
                # Format prompt with chat template
                prompt = f"<|bos|>User: {message}<|eos|><|bos|>Assistant:"
                
                start_time = time.time()
                print(f"DEBUG: Calling generate with prompt={prompt[:50]}...")
                response = self.inference_server.generate(
                    prompt,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p
                )
                print(f"DEBUG: generate returned: type={type(response)}, len={len(response) if hasattr(response, '__len__') else 'N/A'}")
                elapsed = time.time() - start_time
                
                result = {
                    'response': response.strip(),
                    'model': 'KS AMC V1 Looping Flash',
                    'tokens_generated': len(response.strip().split()),
                    'time_seconds': round(elapsed, 3)
                }
                
                self._send_json(result)
                
            except Exception as e:
                self._send_error(f'Generation failed: {str(e)}', 500)
        else:
            self.send_response(404)
            self.end_headers()
    
    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))
    
    def _send_error(self, msg, status):
        self._send_json({'error': msg}, status)
    
    def log_message(self, format, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {format % args}")


def make_handler(inference_server):
    class Handler(InferenceHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(inference_server, *args, **kwargs)
    return Handler


def main():
    parser = argparse.ArgumentParser(description='KS AMC V1 Looping Flash Inference Server')
    parser.add_argument('--config', default='small', help='Model config name or YAML path')
    parser.add_argument('--checkpoint', help='Path to model checkpoint (.pt)')
    parser.add_argument('--tokenizer', help='Path to tokenizer.json')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'], help='Device to run on')
    parser.add_argument('--port', type=int, default=8081, help='Port to serve on')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    args = parser.parse_args()
    
    # Initialize inference server
    print("Initializing KS AMC V1 Looping Flash Inference Server...")
    inference_server = InferenceServer(
        config_name=args.config,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device
    )
    
    # Create HTTP server
    handler = make_handler(inference_server)
    server = HTTPServer((args.host, args.port), handler)
    
    print(f"\nServer running on http://{args.host}:{args.port}")
    print(f"  POST /api/chat - Generate response")
    print(f"  GET  /health   - Health check")
    print(f"\nExample request:")
    print(f'  curl -X POST http://localhost:{args.port}/api/chat \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"message": "Hello, how are you?"}}\'')
    print(f"\nPress Ctrl+C to stop\n")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == '__main__':
    import json
    import time
    from http.server import HTTPServer, BaseHTTPRequestHandler
    from pathlib import Path
    
    main()