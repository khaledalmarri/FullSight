"""LoRA voice adapters for Chatterbox's T3 (text-to-speech-token) model.

Zero-shot cloning takes the timbre from the reference clip but the accent and
delivery from the base model. Fine-tuning T3 on one speaker's recordings moves
those too. Only low-rank deltas on the Llama backbone's linear layers train, so
an adapter is a few tens of MB; `apply_adapter` folds it into the weights of a
freshly loaded base model, after which inference runs exactly as before.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
WEIGHTS, CONFIG = "adapter.safetensors", "adapter.json"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.dropout(x).to(self.lora_a.dtype) @ self.lora_a.T @ self.lora_b.T
        return self.base(x) + (delta * self.scale).to(x.dtype)

    def delta(self) -> torch.Tensor:
        return (self.lora_b @ self.lora_a) * self.scale


def add_lora(tfmr: nn.Module, rank: int = 16, alpha: float = 32, dropout: float = 0.05) -> list[nn.Parameter]:
    """Wrap every target linear layer of `tfmr` in place; returns the trainable parameters."""
    for p in tfmr.parameters():
        p.requires_grad_(False)
    params: list[nn.Parameter] = []
    for name, module in list(tfmr.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, rank, alpha, dropout).to(child.weight.device)
                setattr(module, child_name, wrapped)
                params += [wrapped.lora_a, wrapped.lora_b]
    return params


def save_adapter(tfmr: nn.Module, out_dir: Path, info: dict) -> None:
    """Save the deltas, keyed by the base model's own weight names."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    deltas = {f"{name}.weight": m.delta().detach().to(torch.bfloat16).cpu().contiguous()
              for name, m in tfmr.named_modules() if isinstance(m, LoRALinear)}
    save_file(deltas, str(out_dir / WEIGHTS))
    (out_dir / CONFIG).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_adapter(tfmr: nn.Module, adapter_dir: str | Path) -> dict:
    """Add a saved adapter's deltas to `tfmr`'s weights in place; returns its info."""
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    deltas = load_file(str(adapter_dir / WEIGHTS))
    params = dict(tfmr.named_parameters())
    missing = [k for k in deltas if k not in params]
    if missing:
        raise ValueError(f"adapter {adapter_dir} does not match this model: {missing[:3]}")
    with torch.no_grad():
        for key, delta in deltas.items():
            params[key].add_(delta.to(params[key].device, params[key].dtype))
    return json.loads((adapter_dir / CONFIG).read_text(encoding="utf-8"))
