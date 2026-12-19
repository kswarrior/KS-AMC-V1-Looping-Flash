"""Inference helpers for KS AMC V1 Looping Flash checkpoints."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from tokenizers import Tokenizer

from .config import KSAMCV1Config
from .model import KSAMCV1Model, create_model

FULL_MODEL_NAME = "KS AMC V1 Looping Flash"
AI_NAME = "KS AMC Flash"


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
) -> Tuple[KSAMCV1Model, KSAMCV1Config, Dict]:
    """Load a KS AMC V1 checkpoint (.pt) for inference/training."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    config_dict = ckpt.get("model_config")
    if config_dict is None:
        raise ValueError(f"Checkpoint has no model_config: {path}")
    config = KSAMCV1Config(**config_dict)
    model = create_model(config, device=torch.device(device))
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt


def load_tokenizer(tokenizer_path: str) -> Tuple[Tokenizer, Optional[int]]:
    """Load a saved tokenizer.json and resolve its EOS token id."""
    path = Path(tokenizer_path)
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {path}")

    tokenizer = Tokenizer.from_file(str(path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = tokenizer.token_to_id("</s>")
    return tokenizer, eos_id


def generate_text(
    model: KSAMCV1Model,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.2,
    top_k: Optional[int] = 50,
    top_p: float = 0.95,
    eos_token_id: Optional[int] = None,
) -> Dict:
    """Generate a continuation for a code/text prompt and return timing stats."""
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Prompt tokenized to zero tokens")

    max_context = model.config.max_sequence_length
    if len(ids) >= max_context:
        ids = ids[-(max_context - 1):]

    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    try:
        import time
        start = time.time()
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
        )
        elapsed = time.time() - start
    finally:
        if was_training:
            model.train()

    new_ids = output_ids[0, len(ids):].tolist()
    continuation = tokenizer.decode(new_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "full_text": full_text,
        "prompt_tokens": len(ids),
        "tokens_generated": len(new_ids),
        "time_seconds": round(elapsed, 3),
        "tokens_per_second": round(len(new_ids) / max(elapsed, 1e-6), 1),
    }
