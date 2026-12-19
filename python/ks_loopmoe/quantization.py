"""Dynamic INT8 inference support and lightweight model memory accounting.

PyTorch 2.16 marks ``torch.ao.quantization.quantize_dynamic`` deprecated and in
this CPU build it leaves ``nn.Linear`` modules unquantized.  We therefore
replace eligible ``nn.Linear`` layers directly with
``torch.ao.nn.quantized.dynamic.Linear.from_float`` modules (weights stored as
qint8, activations quantized dynamically at runtime).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn


def _excluded(name: str, exclude_names: Iterable[str]) -> bool:
    for pattern in exclude_names:
        if name == pattern or name.endswith("." + pattern):
            return True
    return False


def quantize_dynamic_int8(
    model: nn.Module,
    *,
    exclude_names: Iterable[str] = (),
    per_channel: bool = False,
    inplace: bool = True,
) -> tuple[nn.Module, Dict[str, Any]]:
    """Replace float ``nn.Linear`` layers with dynamic INT8 quantized layers.

    The model is put in eval mode.  With ``inplace=False`` the model is deep
    copied first (requires additional memory, but the original stays usable).
    """
    if not inplace:
        import copy

        model = copy.deepcopy(model)
    model.eval()
    exclude = tuple(exclude_names)
    if per_channel:
        qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
    else:
        qconfig = torch.ao.quantization.default_dynamic_qconfig
    quantized_cls = torch.ao.nn.quantized.dynamic.Linear

    quantized_layers = []
    skipped_layers = []

    def replace_children(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if _excluded(full_name, exclude):
                    skipped_layers.append(full_name)
                    continue
                old_weight_bytes = child.weight.numel() * child.weight.element_size()
                bias_bytes = (
                    child.bias.numel() * child.bias.element_size()
                    if child.bias is not None
                    else 0
                )
                child.qconfig = qconfig
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    qlayer = quantized_cls.from_float(child)
                qlayer.eval()
                setattr(parent, child_name, qlayer)
                quantized_layers.append(
                    {
                        "name": full_name,
                        "in_features": int(child.in_features),
                        "out_features": int(child.out_features),
                        "float_weight_bytes": int(old_weight_bytes + bias_bytes),
                    }
                )
            else:
                replace_children(child, full_name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replace_children(model)
    model.eval()
    report = {
        "enabled": True,
        "method": "torch.ao.nn.quantized.dynamic.Linear (qint8 weights, dynamic activations)",
        "dtype": "qint8",
        "per_channel": bool(per_channel),
        "exclude_names": list(exclude),
        "quantized_linear_count": len(quantized_layers),
        "skipped_linear_count": len(skipped_layers),
        "skipped_layers": skipped_layers,
        "quantized_layers": quantized_layers,
        "estimated_model_bytes": estimate_model_bytes(model),
        "estimated_model_mb": round(estimate_model_bytes(model) / (1024 * 1024), 2),
    }
    return model, report


def _sum_tensor_bytes(value: Any, seen: set) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return 0
        ptr = (value.data_ptr(), value.numel(), value.element_size())
        if ptr in seen:
            return 0
        seen.add(ptr)
        return int(value.numel() * value.element_size())
    if isinstance(value, dict):
        return sum(_sum_tensor_bytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_sum_tensor_bytes(v, seen) for v in value)
    return 0


def estimate_model_bytes(model: nn.Module) -> int:
    """Estimate unique tensor bytes held by a model (including qint8 weights)."""
    seen: set = set()
    return _sum_tensor_bytes(model.state_dict(), seen)


def summarize_model_memory(model: nn.Module) -> Dict[str, Any]:
    total = estimate_model_bytes(model)
    quantized = sum(
        1
        for m in model.modules()
        if isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
    )
    parameters = sum(p.numel() for p in model.parameters())
    return {
        "estimated_tensor_bytes": int(total),
        "estimated_tensor_mb": round(total / (1024 * 1024), 2),
        "quantized_dynamic_linear_modules": int(quantized),
        "parameter_elements_fp_buffers": int(parameters),
    }
