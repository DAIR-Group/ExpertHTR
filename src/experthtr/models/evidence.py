"""Evidence attention: a small cross-attention from a text token to the cells chosen by the pointer.

    alpha_c = softmax_c( q_e(x_t) . k_c / sqrt(d_head) + log w_c )
    u_t     = W_O [ sum_c alpha_c v_c ]_heads

q_e is the query projection of the expert chosen by the router, so every expert learns what to
look for; w are the pointer weights. Keys and values depend only on the page and the layer and
are projected once per page during generation.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn


class EvidenceAttention(nn.Module):
    def __init__(self, dim: int, cell_dim: int, heads: int, experts: int):
        super().__init__()
        self.heads, self.head_dim, self.experts = heads, cell_dim // heads, experts
        self.query = nn.Linear(dim, experts * cell_dim, bias=False)
        self.key = nn.Linear(cell_dim, cell_dim, bias=False)
        self.value = nn.Linear(cell_dim, cell_dim, bias=False)
        self.out = nn.Linear(cell_dim, dim, bias=False)
        # Unit-variance signals; the zero expert output already makes step 0 equal to the backbone.
        for module in (self.query, self.key, self.value, self.out):
            nn.init.normal_(module.weight, std=module.in_features ** -0.5)

    def project(self, cells: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """cells [N, C, cell_dim] -> keys, values [N, C, heads, head_dim]."""
        shape = (*cells.shape[:2], self.heads, self.head_dim)
        return self.key(cells).view(shape), self.value(cells).view(shape)

    def forward(self, text: torch.Tensor, expert: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                log_prior: torch.Tensor) -> torch.Tensor:
        """text [M, d], expert [M]; keys, values [M, K, heads, head_dim]; log_prior [M, K] -> u [M, d]."""
        count = text.shape[0]
        query = self.query(text).view(count, self.experts, -1)
        query = query.gather(1, expert[:, None, None].expand(-1, 1, query.shape[-1]))
        query = query.reshape(count, self.heads, self.head_dim)
        scores = torch.einsum("mhd,mkhd->mhk", query, keys) / math.sqrt(self.head_dim) + log_prior[:, None, :]
        alpha = torch.softmax(scores, dim=-1)
        return self.out(torch.einsum("mhk,mkhd->mhd", alpha, values).reshape(count, -1))
