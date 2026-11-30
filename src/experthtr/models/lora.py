"""Minimal LoRA without peft: merge a saved adapter, add trainable branches, fold them for evaluation.

A branch lives on the original nn.Linear as children `lora_A`, `lora_B` (float32), and a
forward hook adds  (alpha / r) * B(A(dropout(x)))  to the output, so the weight keys of the
backbone never change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import torch
from torch import nn

from .install import is_new_parameter


def _module_path(adapter_key: str) -> str:
    """peft key -> module path, for adapters saved with transformers 4.x or 5.x."""
    path = adapter_key.split(".lora_")[0].removeprefix("base_model.model.")
    if path.startswith("model.layers."):
        return "model.language_model." + path[len("model."):]
    if path.startswith("visual."):
        return "model." + path
    return path


@torch.no_grad()
def merge_adapter(model: nn.Module, adapter_dir: Path) -> int:
    """W += (alpha / r) B A for every module of a saved plain-LoRA peft adapter."""
    from safetensors.torch import load_file

    config = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(config["lora_alpha"]) / float(config["r"])
    pairs = {}
    for key, value in load_file(str(Path(adapter_dir) / "adapter_model.safetensors")).items():
        pairs.setdefault(_module_path(key), {})["A" if ".lora_A." in key else "B"] = value
    modules = dict(model.named_modules())
    for path, ab in pairs.items():
        module = modules[path]
        delta = (ab["B"].float() @ ab["A"].float()) * scale
        module.weight.copy_((module.weight.float() + delta.to(module.weight.device)).to(module.weight.dtype))
    if not pairs:
        raise RuntimeError(f"Adapter {adapter_dir} contains no LoRA weights")
    return len(pairs)


def _hook(module, args, output):
    x = args[0]
    with torch.autocast(x.device.type, enabled=False):
        update = module.lora_B(module.lora_A(module.lora_dropout(x.float())))
    return output + (update * module.lora_scale).to(output.dtype)


def add_lora(model: nn.Module, r: int, alpha: float, dropout: float, targets: Iterable[str],
             scope: str = "language_model.") -> List[str]:
    """Freeze the backbone and add LoRA branches to the target Linears of the language model.

    PF-MoE parameters stay trainable and get no branches."""
    targets = tuple(targets)
    for name, parameter in model.named_parameters():
        if not is_new_parameter(name):
            parameter.requires_grad_(False)
    chosen = []
    for name, module in list(model.named_modules()):
        if (not isinstance(module, nn.Linear) or scope not in name or is_new_parameter(name + ".")
                or name.split(".")[-1] not in targets):
            continue
        device = module.weight.device
        module.lora_A = nn.Linear(module.in_features, r, bias=False).to(device=device, dtype=torch.float32)
        module.lora_B = nn.Linear(r, module.out_features, bias=False).to(device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(module.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(module.lora_B.weight)
        module.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        module.lora_scale = float(alpha) / float(r)
        module.lora_handle = module.register_forward_hook(_hook)
        chosen.append(name)
    return chosen


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold the trained branches into the weights and remove them (faster generation)."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Linear) and hasattr(module, "lora_handle"):
            delta = (module.lora_B.weight.float() @ module.lora_A.weight.float()) * module.lora_scale
            module.weight.copy_((module.weight.float() + delta).to(module.weight.dtype))
            module.lora_handle.remove()
            for attr in ("lora_A", "lora_B", "lora_dropout", "lora_handle", "lora_scale"):
                delattr(module, attr)
            count += 1
    return count
