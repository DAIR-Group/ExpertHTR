"""ExpertHTR model: backbone + PF-MoE, training loss and generation, built from a config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from ..config import resolve_path
from ..data import load_processor
from ..runtime import DTYPES
from .backbone import STATE_FILE, configure_generation, load_backbone, read_state_dict
from .install import install_pfmoe, new_parameter_count
from .lora import add_lora, merge_lora
from .loss import answer_loss
from .state import PFMoEState


class ExpertHTR(nn.Module):
    """State-dict keys keep the `base_model.` prefix of the stage-1 checkpoints."""

    def __init__(self, base_model, state: PFMoEState, terminal_id: int, eos_weight: float):
        super().__init__()
        self.base_model = base_model
        self.pfmoe_state = state
        self.terminal_id = int(terminal_id)
        self.eos_weight = float(eos_weight)

    def forward(self, labels: torch.Tensor, page_htr_mask: torch.Tensor, **inputs) -> Dict[str, torch.Tensor]:
        outputs = self.base_model.model(**inputs, use_cache=False, return_dict=True)
        loss = answer_loss(outputs.last_hidden_state, self.base_model.lm_head, labels, page_htr_mask,
                           self.terminal_id, self.eos_weight)
        normalizer = loss["normalizer"]
        balance = self.pfmoe_state.balance_loss(normalizer.device) if self.training else normalizer.new_zeros(())
        # Summed over micro-batches and divided by the summed normaliser in the trainer.
        return {
            "loss_sum": loss["loss_sum"] + balance * normalizer,
            "normalizer": normalizer.detach(),
            "lm_loss_sum": loss["loss_sum"].detach(),
            "balance_loss": balance.detach(),
        }

    @torch.no_grad()
    def generate(self, **kwargs):
        try:
            return self.base_model.generate(**kwargs)
        finally:
            self.pfmoe_state.reset()


@dataclass
class Bundle:
    model: ExpertHTR
    processor: Any
    stop_ids: List[int]
    device: torch.device
    dtype: torch.dtype
    new_parameters: int


def build_model(cfg: Dict[str, Any], weights: Optional[Path] = None, device: Optional[str] = None,
                for_inference: bool = False) -> Bundle:
    """Backbone -> PF-MoE -> (LoRA) -> optional trained weights.

    weights: a checkpoint directory written by `experthtr train`.
    for_inference: fold trained LoRA branches into the weights."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = DTYPES[cfg["model"]["dtype"]]
    family = cfg["model"]["family"]
    path = resolve_path(cfg["model"]["checkpoint"] if family == "qwen3_5" else cfg["model"]["hf_dir"])
    adapter = cfg["model"]["adapter"]
    processor = load_processor(path, cfg["data"]["min_pixels"], cfg["data"]["max_pixels"])
    base = load_backbone(family, path, dtype, cfg["model"]["attn_implementation"],
                         None if adapter is None else resolve_path(adapter))
    stop_ids = configure_generation(base, processor.tokenizer)
    base.to(device)

    pixel_mean = pixel_std = None
    if family != "qwen3_5":         # Hugging Face processors carry their own normalisation
        pixel_mean, pixel_std = processor.image_processor.image_mean, processor.image_processor.image_std
    state = install_pfmoe(base, cfg, pixel_mean, pixel_std)
    new_parameters = new_parameter_count(base)
    lora = cfg["train"]["lora"]
    if lora:
        add_lora(base, int(lora["r"]), float(lora["alpha"]), float(lora["dropout"]), lora["targets"])
    model = ExpertHTR(base, state, processor.tokenizer.eos_token_id, cfg["loss"]["eos_weight"])
    if weights is not None:
        model.load_state_dict(read_state_dict(Path(weights) / STATE_FILE), strict=True)
    if lora and for_inference:
        merge_lora(model)
    model.eval()
    return Bundle(model, processor, stop_ids, device, dtype, new_parameters)


# Parameter names of checkpoints trained with the research code (before the public release).
LEGACY_RENAMES = ((".model.scale_moe.tiers.", ".model.cell_encoder.stages."),
                  (".model.scale_moe.", ".model.cell_encoder."),
                  (".mlp.look.", ".mlp.evidence."),
                  (".mlp.correction.", ".mlp.gate."))


def convert_legacy_state_dict(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    converted = {}
    for key, value in state.items():
        for old, new in LEGACY_RENAMES:
            if old in key:
                key = key.replace(old, new)
                break
        converted[key] = value
    return converted
