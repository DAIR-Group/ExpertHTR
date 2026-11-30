"""AdamW with one learning rate for the backbone (or its LoRA branches) and one for PF-MoE.

With train.fp32_master the optimizer updates float32 copies of the bf16 backbone weights and
copies them back after every step; otherwise updates far below half a bf16 spacing are lost.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import AdamW

from ..models import is_new_parameter


class MasterWeights:
    def __init__(self, parameters: List[nn.Parameter]):
        self.pairs = [(p, nn.Parameter(p.detach().float().clone())) for p in parameters]
        self.masters = [master for _, master in self.pairs]

    def collect_gradients(self) -> None:
        for parameter, master in self.pairs:
            if parameter.grad is not None:
                master.grad = parameter.grad.float()
                parameter.grad = None

    @torch.no_grad()
    def copy_to_model(self) -> None:
        for parameter, master in self.pairs:
            parameter.copy_(master)


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> Tuple[AdamW, Optional[MasterWeights]]:
    backbone, new = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (new if is_new_parameter(name) else backbone).append(parameter)
    train = cfg["train"]
    master = None
    if train["fp32_master"]:
        master = MasterWeights([p for p in backbone if p.dtype != torch.float32])
        backbone = [p for p in backbone if p.dtype == torch.float32] + master.masters
    groups = [{"params": backbone, "lr": float(train["lr_backbone"])},
              {"params": new, "lr": float(train["lr_new"])}]
    return AdamW(groups, weight_decay=float(train["weight_decay"])), master
