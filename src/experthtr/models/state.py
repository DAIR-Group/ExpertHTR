"""Per-forward context shared by the hooks and the PF-MoE layers.

A training forward (or a generation prefill) describes every page: the sequence positions of
its visual tokens, the text positions after the image, and its cells. Cached decoding keeps the
page and the per-layer image keys of the prefill.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


@dataclass
class Page:
    image_pos: torch.Tensor                 # [N] sequence positions of the visual tokens
    height: int                             # visual-token grid
    width: int
    seed: int                               # seeds the pointer noise of this page
    pixels: Optional[torch.Tensor] = None   # pixel_values rows of this page (dropped after encoding)
    patch_h: int = 0
    patch_w: int = 0
    cells: Optional[torch.Tensor] = None    # [N, C, cell_dim] float32
    image_keys: Dict[int, torch.Tensor] = field(default_factory=dict)    # generation caches, per layer
    cell_keys: Dict[int, torch.Tensor] = field(default_factory=dict)
    evidence_kv: Dict[int, tuple] = field(default_factory=dict)


@dataclass
class Selection:
    """Pointer result of one batch row at one layer."""

    row: int
    cols: torch.Tensor                      # [M] text positions in the current forward
    indices: Optional[torch.Tensor] = None  # [M, k] chosen cells (flat index into N * C)
    prior: Optional[torch.Tensor] = None    # [M, k] log attention of their visual tokens
    hidden: Optional[torch.Tensor] = None   # [M, d] pointer input (detached)


class PFMoEState:
    def __init__(self, load_balance: float, pointer_noise: float):
        self.load_balance = float(load_balance)
        self.load_balance_scale = 1.0           # linear warm-up, set by the trainer
        self.pointer_noise = float(pointer_noise)
        self.recomputing = False                # inside a gradient-checkpointing recomputation
        self.forward_count = 0
        self.cell_stride: Optional[torch.Tensor] = None     # stride index of each cell of a token
        self.expert_count = defaultdict(float)
        self.stride_count = defaultdict(float)
        self.gate_sum = defaultdict(float)
        self.gate_count = defaultdict(float)
        self.reset()

    def reset(self) -> None:
        self.pages: List[Optional[Page]] = []
        self.text_cols: List[torch.Tensor] = []
        self.first_image: List[int] = []
        self.decoding = False
        self.cache = None
        self.next_column = 0
        self.selections: Dict[int, List[Selection]] = {}
        self.balance_terms: List[torch.Tensor] = []

    def begin_full(self, pages, first_image, text_cols, length: int) -> None:
        self.reset()
        self.forward_count += 1
        self.pages, self.first_image, self.text_cols = pages, first_image, text_cols
        self.next_column = length

    def begin_step(self, batch: int, length: int, device: torch.device) -> None:
        """One cached decoding step: every new position is a text token."""
        if batch != len(self.pages):
            raise ValueError("Cached decoding must keep the batch of the prefill.")
        columns = torch.arange(length, device=device)
        self.decoding = True
        self.text_cols = [columns if page is not None else columns[:0] for page in self.pages]
        self.next_column += length
        self.selections = {}
        self.balance_terms = []

    @property
    def active(self) -> bool:
        return any(page is not None for page in self.pages)

    def checkpoint_contexts(self):
        """`context_fn` for non-reentrant gradient checkpointing."""

        @contextmanager
        def recompute():
            previous, self.recomputing = self.recomputing, True
            try:
                yield
            finally:
                self.recomputing = previous

        return nullcontext(), recompute()

    def balance_loss(self, device: torch.device) -> torch.Tensor:
        """Mean over the PF-MoE layers of the Switch loss  N_e * sum_e f_e P_e, times its weight."""
        weight = self.load_balance * self.load_balance_scale
        if not self.balance_terms or weight <= 0:
            return torch.zeros((), device=device)
        return torch.stack(self.balance_terms).mean() * weight

    def pop_statistics(self) -> Dict[str, float]:
        """Expert share, mean correction gate and stride share per layer since the last call."""
        stats: Dict[str, float] = {}
        for name, counts in (("expert_share", self.expert_count), ("stride_share", self.stride_count)):
            totals = defaultdict(float)
            for (layer, _), count in counts.items():
                totals[layer] += count
            for (layer, index), count in sorted(counts.items()):
                stats[f"{name}/layer{layer}_{index}"] = count / max(totals[layer], 1.0)
            counts.clear()
        for layer, value in sorted(self.gate_sum.items()):
            stats[f"gate/layer{layer}"] = value / max(self.gate_count[layer], 1.0)
        self.gate_sum.clear()
        self.gate_count.clear()
        return stats
