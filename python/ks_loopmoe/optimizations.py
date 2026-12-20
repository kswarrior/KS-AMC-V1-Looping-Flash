"""Lightweight training optimizations: staged freeze, LoRA, and GaLore-style updates.

Everything here is implemented with plain PyTorch so it runs on CPU without
optional packages (``peft``, ``galore_torch``, or ``bitsandbytes``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Staged freezing / trainable parameter selection
# ---------------------------------------------------------------------------
STAGE_ALIASES = {
    "new": "new",
    "new_components": "new",
    "router": "new",
    "routers": "new",
    "experts": "experts",
    "attention": "attention",
    "full": "full",
    "all": "full",
}


def parameter_group(name: str) -> str:
    """Classify a parameter name into architecture groups."""
    if "lora_A" in name or "lora_B" in name:
        return "new"
    if ".moe.router.router." in name or name.endswith(".residual_scale"):
        return "new"
    if ".base." in name:
        return "lora_base"
    if ".moe.shared_experts." in name or ".moe.routed_experts." in name:
        return "experts"
    if ".attention." in name:
        return "attention"
    if any(
        token in name
        for token in (
            "tok_emb",
            "lm_head",
            "pos_emb",
            "final_norm",
            "attn_norm",
            "moe_norm",
            "emb_norm",
        )
    ):
        return "embeddings_norms"
    return "other"


def configure_trainable_parameters(
    model: nn.Module,
    stage: str = "new",
    *,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Freeze pretrained weights and expose trainable groups for a stage.

    Stages:
      - ``new`` / ``router``: train newly added components (routers, residual
        scales, LoRA adapters) while all pretrained weights stay frozen.
      - ``experts``: additionally unfreeze shared/routed MoE experts.
      - ``attention``: additionally unfreeze attention projections.
      - ``full``: unfreeze all legacy parameters (LoRA base weights stay frozen
        when LoRA adapters are present).
    """
    key = STAGE_ALIASES.get(stage.lower())
    if key is None:
        raise ValueError(
            f"Unknown training stage {stage!r}; expected one of {sorted(STAGE_ALIASES)}"
        )
    has_lora = any(
        ("lora_A" in n or "lora_B" in n) for n, _ in model.named_parameters()
    )
    if key == "new":
        allowed = {"new"}
    elif key == "experts":
        allowed = {"new", "experts"}
    elif key == "attention":
        allowed = {"new", "experts", "attention"}
    else:
        allowed = {"new", "experts", "attention", "embeddings_norms", "other"}

    group_stats: Dict[str, Dict[str, int]] = {}
    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        group = parameter_group(name)
        trainable = group in allowed
        if has_lora and group == "lora_base":
            trainable = False
        param.requires_grad_(trainable)
        n = int(param.numel())
        total_params += n
        if trainable:
            trainable_params += n
        stats = group_stats.setdefault(group, {"parameters": 0, "trainable_parameters": 0})
        stats["parameters"] += n
        stats["trainable_parameters"] += n if trainable else 0

    report = {
        "stage": key,
        "requested_stage": stage,
        "has_lora": has_lora,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": total_params - trainable_params,
        "trainable_percent": round(100.0 * trainable_params / max(total_params, 1), 4),
        "groups": group_stats,
        "trainable_groups": sorted(allowed),
    }
    if verbose:
        print(
            f"Stage {key}: trainable {trainable_params / 1e6:.3f}M / "
            f"{total_params / 1e6:.3f}M ({report['trainable_percent']:.3f}%)"
        )
    return report


# ---------------------------------------------------------------------------
# LoRA adapters
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, self.rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        if self.rank == 0:
            return result
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return result + delta * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta.to(dtype=self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.sub_(delta.to(dtype=self.base.weight.dtype))
        self.merged = False


DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "gate_up_proj",
    "down_proj",
)


def _matches_target(full_name: str, local_name: str, targets: Sequence[str]) -> bool:
    for target in targets:
        if full_name == target or local_name == target or full_name.endswith("." + target):
            return True
    return False


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    targets: Sequence[str] = DEFAULT_LORA_TARGETS,
    exclude: Sequence[str] = ("lm_head",),
) -> Dict[str, Any]:
    """Replace matching ``nn.Linear`` modules with frozen-base ``LoRALinear``."""
    replaced: List[str] = []

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if any(full_name == e or full_name.endswith("." + e) for e in exclude):
                    continue
                if _matches_target(full_name, child_name, targets):
                    setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                    replaced.append(full_name)
                continue
            visit(child, full_name)

    visit(model)
    trainable = sum(
        p.numel() for n, p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)
    )
    total = sum(p.numel() for p in model.parameters())
    return {
        "enabled": True,
        "rank": int(rank),
        "alpha": float(alpha),
        "targets": list(targets),
        "replaced_linear_count": len(replaced),
        "replaced_modules": replaced,
        "lora_parameters": int(trainable),
        "lora_parameter_percent": round(100.0 * trainable / max(total, 1), 4),
        "total_parameters": int(total),
    }


def merge_and_unwrap_lora(model: nn.Module) -> Dict[str, Any]:
    """Merge every ``LoRALinear`` adapter into its frozen base and unwrap.

    After this call the model has only the original architecture keys/parameters
    (``...q_proj.weight`` instead of ``...q_proj.base.weight`` plus adapters),
    so the resulting weights can be saved as a normal serving checkpoint.
    """
    merged: List[str] = []
    merged_parameters = 0

    def visit(parent: nn.Module, prefix: str = "") -> None:
        nonlocal merged_parameters
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                if not child.merged:
                    child.merge()
                merged.append(full_name)
                merged_parameters += int(
                    sum(p.numel() for p in child.parameters())
                    - sum(p.numel() for p in child.base.parameters())
                )
                setattr(parent, child_name, child.base)
                continue
            visit(child, full_name)

    visit(model)
    return {
        "merged_lora_modules": len(merged),
        "merged_modules": merged,
        "merged_lora_parameters": merged_parameters,
        "remaining_lora_modules": sum(
            1 for m in model.modules() if isinstance(m, LoRALinear)
        ),
    }


# ---------------------------------------------------------------------------
# GaLore-style low-rank AdamW
# ---------------------------------------------------------------------------
class GaLoreAdamW(torch.optim.Optimizer):
    """AdamW with low-rank gradient projection and low-rank optimizer states.

    For 2D parameters, gradients are projected through a left or right
    singular subspace computed periodically (``update_proj_gap`` steps), Adam
    moments are stored in the projected shape, and the update is lifted back
    to the full parameter.  1D/tiny parameters use standard AdamW updates.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank: int = 16,
        update_proj_gap: int = 50,
        scale: float = 0.25,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            rank=int(rank),
            update_proj_gap=int(update_proj_gap),
            scale=float(scale),
        )
        super().__init__(params, defaults)

    @staticmethod
    def _compute_basis(grad: torch.Tensor, rank: int) -> Tuple[torch.Tensor, str]:
        g = grad.float()
        q = max(1, min(int(rank), min(g.shape)))
        try:
            u, _s, v = torch.svd_lowrank(g, q=q, niter=2)
        except Exception:
            # Robust fallback: QR of the smaller side of the gradient.
            if g.shape[0] <= g.shape[1]:
                u, _ = torch.linalg.qr(g.transpose(0, 1))
                u = u[:, :q]
                u = torch.linalg.qr(g @ u)[0][:, :q]
            else:
                v, _ = torch.linalg.qr(g)
                v = torch.linalg.qr(g.transpose(0, 1) @ v[:, :q])[0][:, :q]
        else:
            v = v[:, :q]
        if g.shape[0] <= g.shape[1]:
            return u[:, :q].contiguous(), "left"
        return v[:, :q].contiguous(), "right"

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank = int(group["rank"])
            gap = max(1, int(group["update_proj_gap"]))
            scale = float(group["scale"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("GaLoreAdamW does not support sparse gradients")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if grad.dim() == 2 and min(grad.shape) > 1 and rank > 0:
                        state["rank"] = min(rank, min(grad.shape))
                        state["basis"] = None
                        state["side"] = None
                        state["projected"] = True
                    else:
                        state["projected"] = False
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                step = state["step"]

                if state.get("projected"):
                    g = grad.float()
                    refresh = state["basis"] is None or ((step - 1) % gap == 0)
                    if refresh:
                        basis, side = self._compute_basis(grad, state["rank"])
                        state["basis"] = basis
                        state["side"] = side
                    basis = state["basis"]
                    side = state["side"]
                    if side == "left":
                        proj_grad = basis.transpose(0, 1).matmul(g)
                    else:
                        proj_grad = g.matmul(basis)
                    if (
                        "exp_avg" not in state
                        or state["exp_avg"].shape != proj_grad.shape
                    ):
                        state["exp_avg"] = torch.zeros_like(proj_grad)
                        state["exp_avg_sq"] = torch.zeros_like(proj_grad)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(proj_grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        proj_grad, proj_grad, value=1.0 - beta2
                    )
                    bias_correction1 = 1.0 - beta1 ** step
                    bias_correction2 = 1.0 - beta2 ** step
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    update_low = exp_avg / denom
                    if side == "left":
                        update = basis.matmul(update_low)
                    else:
                        update = update_low.matmul(basis.transpose(0, 1))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    step_size = lr * scale / bias_correction1
                    p.add_(update.to(dtype=p.dtype), alpha=-step_size)
                else:
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        grad, grad, value=1.0 - beta2
                    )
                    bias_correction1 = 1.0 - beta1 ** step
                    bias_correction2 = 1.0 - beta2 ** step
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    step_size = lr / bias_correction1
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


def optimizer_state_nbytes(optimizer: torch.optim.Optimizer) -> int:
    """Total bytes of tensor state currently allocated by an optimizer."""
    seen: set = set()
    total = 0

    def walk(v):
        nonlocal total
        if isinstance(v, torch.Tensor):
            if v.numel() == 0:
                return
            key = (v.data_ptr(), v.numel(), v.element_size())
            if key in seen:
                return
            seen.add(key)
            total += int(v.numel() * v.element_size())
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(optimizer.state_dict())
    return total
