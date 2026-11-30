"""Answer-token cross-entropy, with weight `eos_weight` on the end token of page transcriptions.

Only supervised positions go through the LM head, so the B x T x vocabulary tensor is never
built. The loss is returned as a weighted sum and its normaliser (sum of weights), so the
trainer can normalise over all target tokens of the effective batch.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from ..data.collator import IGNORE_INDEX


def answer_loss(hidden: torch.Tensor, lm_head, labels: torch.Tensor, page_htr_mask: torch.Tensor,
                terminal_id: int, eos_weight: float) -> Dict[str, torch.Tensor]:
    targets_all = labels[:, 1:]
    valid = targets_all.ne(IGNORE_INDEX)
    logits = lm_head(hidden[:, :-1][valid])
    losses = F.cross_entropy(logits.float(), targets_all[valid], reduction="none")
    page_rows = page_htr_mask.to(labels.device, dtype=torch.bool).view(-1, 1)
    is_page_eos = valid & page_rows & targets_all.eq(int(terminal_id))
    weights = 1.0 + is_page_eos[valid].float() * (float(eos_weight) - 1.0)
    return {"loss_sum": (losses * weights).sum(), "normalizer": weights.sum().clamp_min(1.0)}
