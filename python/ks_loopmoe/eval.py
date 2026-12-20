"""
Evaluation utilities for KS AMC V1 Looping Flash.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import KSAMCV1Model, KSAMCV1Output
from .config import KSAMCV1Config
from .data import create_dataloader


@torch.no_grad()
def evaluate_perplexity(
    model: KSAMCV1Model,
    data_dir: str,
    config: KSAMCV1Config,
    batch_size: int = 32,
    max_batches: Optional[int] = None,
    device: Optional[torch.device] = None,
    split: str = "val",
) -> Dict[str, float]:
    """Evaluate perplexity on validation set."""
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    
    dataloader = create_dataloader(
        data_dir=data_dir,
        sequence_length=config.max_sequence_length,
        batch_size=batch_size,
        shuffle=False,
        split=split,
    )
    
    total_loss = 0.0
    total_tokens = 0
    total_aux_loss = 0.0
    batches = 0
    
    if config.compute_dtype == "bfloat16":
        dtype = torch.bfloat16
    elif config.compute_dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    
    for batch in tqdm(dataloader, desc="Evaluating", total=max_batches):
        if len(batch) == 3:
            input_ids, target_ids, attention_mask = batch
        else:
            input_ids, target_ids = batch
            attention_mask = None
        
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device, non_blocking=True)
        
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=config.compute_dtype != "float32"):
            outputs: KSAMCV1Output = model(
                input_ids,
                attention_mask=attention_mask,
                return_aux_loss=True,
            )
            
            loss = F.cross_entropy(
                outputs.logits.view(-1, outputs.logits.size(-1)),
                target_ids.view(-1),
                ignore_index=-1,
            )
            
            if outputs.aux_loss is not None:
                total_aux_loss += outputs.aux_loss.item() * input_ids.numel()
        
        total_loss += loss.item() * input_ids.numel()
        total_tokens += input_ids.numel()
        batches += 1
        
        if max_batches and batches >= max_batches:
            break
    
    model.train()
    
    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    avg_aux = total_aux_loss / max(total_tokens, 1)
    bpb = avg_loss / math.log(2)  # bits per byte
    
    return {
        "loss": avg_loss,
        "perplexity": ppl,
        "bpb": bpb,
        "aux_loss": avg_aux,
        "tokens": total_tokens,
    }


@torch.no_grad()
def evaluate_generation(
    model: KSAMCV1Model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    device: Optional[torch.device] = None,
) -> List[str]:
    """Generate text for qualitative evaluation."""
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    generations = []
    
    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, add_special=True)
        input_ids = torch.tensor([input_ids], device=device)
        
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        
        generated_text = tokenizer.decode(output_ids[0].tolist(), skip_special=True)
        generations.append(generated_text)
    
    model.train()
    return generations


def run_humaneval(
    model: KSAMCV1Model,
    tokenizer,
    data_dir: str,
    device: Optional[torch.device] = None,
    max_samples: int = 100,
) -> Dict[str, float]:
    """HumanEval evaluation is not implemented; never return placeholder scores."""
    raise NotImplementedError(
        "HumanEval evaluation is not implemented in this repository; "
        "refusing to return fabricated metrics"
    )


def run_mbpp(
    model: KSAMCV1Model,
    tokenizer,
    data_dir: str,
    device: Optional[torch.device] = None,
    max_samples: int = 100,
) -> Dict[str, float]:
    """MBPP evaluation is not implemented; never return placeholder scores."""
    raise NotImplementedError(
        "MBPP evaluation is not implemented in this repository; "
        "refusing to return fabricated metrics"
    )


def run_code_completion(
    model: KSAMCV1Model,
    tokenizer,
    data_dir: str,
    device: Optional[torch.device] = None,
    max_samples: int = 100,
) -> Dict[str, float]:
    """CodeXGLUE-style evaluation is not implemented; no placeholder scores."""
    raise NotImplementedError(
        "Code completion benchmark evaluation is not implemented in this "
        "repository; refusing to return fabricated metrics"
    )


def comprehensive_eval(
    model: KSAMCV1Model,
    tokenizer,
    data_dir: str,
    config: KSAMCV1Config,
    device: Optional[torch.device] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run comprehensive evaluation suite."""
    results = {}
    
    # Perplexity
    print("Evaluating perplexity...")
    results["perplexity"] = evaluate_perplexity(model, data_dir, config, device=device)
    print(f"  Val loss: {results['perplexity']['loss']:.4f}")
    print(f"  Perplexity: {results['perplexity']['perplexity']:.2f}")
    print(f"  BPB: {results['perplexity']['bpb']:.4f}")
    
    # Generation samples
    print("\nGenerating samples...")
    prompts = [
        "def fibonacci(n):",
        "class NeuralNetwork:",
        "import torch\n\n# Train a model",
        "async def fetch_data(url):",
        "// Recursive function to",
        "fn main() {\n    println!",
        "public class HelloWorld {",
        "SELECT * FROM users WHERE",
    ]
    generations = evaluate_generation(model, tokenizer, prompts, device=device)
    results["generations"] = list(zip(prompts, generations))
    for prompt, gen in zip(prompts, generations):
        print(f"\nPrompt: {prompt}")
        print(f"Generated: {gen[:200]}...")
    
    # Save results
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")
    
    return results


if __name__ == "__main__":
    print("Evaluation module loaded")