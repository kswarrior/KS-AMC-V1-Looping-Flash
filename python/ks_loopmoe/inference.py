"""Inference helpers for KS AMC V1 Looping Flash checkpoints."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from tokenizers import Tokenizer

from .checkpoint import (
    SAFETENSORS_NAME,
    load_safetensors_model,
    read_safetensors_metadata,
    resolve_checkpoint_path,
    verify_checkpoint_integrity,
)
from .config import KSAMCV1Config
from .model import KSAMCV1Model, create_model

FULL_MODEL_NAME = "KS AMC V1 Looping Flash"
AI_NAME = "KS AMC Flash"


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
    *,
    verify_integrity: bool = False,
    progress_callback=None,
) -> Tuple[KSAMCV1Model, KSAMCV1Config, Dict]:
    """Load a KS AMC V1 checkpoint for inference/training.

    Supports both the new memory-mapped safetensors format
    (``model.safetensors`` / checkpoint directory) and legacy ``.pt`` files.
    For safetensors, parameters are copied tensor-by-tensor from the mmap
    without building a full Python state dict.
    """
    path = resolve_checkpoint_path(checkpoint_path)

    if path.suffix == ".safetensors":
        if verify_integrity:
            verify_result = verify_checkpoint_integrity(path, raise_on_error=True)
        meta = read_safetensors_metadata(path)
        config_dict = meta.get("model_config") or meta.get("config")
        if config_dict is None:
            # Fall back to config.json next to the weights.
            config_path = path.parent / "config.json"
            if config_path.exists():
                import json

                with open(config_path, "r", encoding="utf-8") as fh:
                    config_dict = json.load(fh)
        if config_dict is None:
            raise ValueError(f"Checkpoint has no model_config metadata: {path}")
        config = KSAMCV1Config(**config_dict)
        model, load_report = load_safetensors_model(
            path,
            config,
            device=device,
            metadata=meta,
            progress_callback=progress_callback,
        )
        ckpt = dict(meta)
        ckpt["model_config"] = config_dict
        ckpt["checkpoint_path"] = str(path)
        ckpt["checkpoint_format"] = "safetensors"
        ckpt["load_report"] = load_report
        ckpt.setdefault(
            "identity",
            {"full_name": FULL_MODEL_NAME, "ai_name": AI_NAME},
        )
        if verify_integrity:
            ckpt["integrity_verification"] = verify_result
        return model, config, ckpt

    # Legacy PyTorch pickle checkpoint (kept for existing TinyStories/tiny files).
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config_dict = ckpt.get("model_config")
    if config_dict is None:
        raise ValueError(f"Checkpoint has no model_config: {path}")
    config = KSAMCV1Config(**config_dict)
    model = create_model(config, device=torch.device(device))
    model.load_state_dict(ckpt["model"])
    model.eval()
    ckpt["checkpoint_path"] = str(path)
    ckpt["checkpoint_format"] = "pytorch_pickle"
    return model, config, ckpt


def load_tokenizer(tokenizer_path: str) -> Tuple[Tokenizer, Optional[int]]:
    """Load a saved tokenizer.json and resolve its EOS token id.

    ``tokenizer_config.json`` (when present) is authoritative for the EOS
    token, which matters for ChatML models such as Qwen2.5 where
    ``<|endoftext|>`` is the padding token and ``<|im_end|>`` is the EOS token.
    Older GPT-2/TinyStories checkpoints continue to resolve ``<|endoftext|>``.
    """
    path = Path(tokenizer_path)
    if path.is_dir():
        directory = path
        path = path / "tokenizer.json"
    else:
        directory = path.parent
    if not path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {path}")

    tokenizer = Tokenizer.from_file(str(path))
    config_path = directory / "tokenizer_config.json"
    if config_path.exists():
        try:
            import json

            config = json.loads(config_path.read_text(encoding="utf-8"))
            eos_value = config.get("eos_token")
            if isinstance(eos_value, dict):
                eos_value = eos_value.get("content")
            if isinstance(eos_value, str):
                eos_id = tokenizer.token_to_id(eos_value)
                if eos_id is not None:
                    return tokenizer, eos_id
            if isinstance(eos_value, list):
                for item in eos_value:
                    if isinstance(item, dict):
                        item = item.get("content")
                    if isinstance(item, str):
                        eos_id = tokenizer.token_to_id(item)
                        if eos_id is not None:
                            return tokenizer, eos_id
        except Exception:
            pass

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = tokenizer.token_to_id("<|im_end|>")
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
