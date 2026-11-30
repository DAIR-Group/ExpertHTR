"""Attention-guided pointer.

For text token t and cell c owned by visual token i(c):

    s(t, c) = log a(t, i(c)) + (P_q h_t) . (P_k z_c) / sqrt(pointer.dim)

a is the head-averaged attention of the same decoder layer over the visual tokens (no
gradient), so the pointer starts where the decoder reads; the learned term chooses among the
cells, and thereby among the strides. The top-k cells are selected (Gumbel noise during
training); softmax_k(s) over them carries the gradient into P_q and P_k inside the PF-MoE layer.

Qwen3_5Attention (transformers 5.x): q_proj outputs, per head, a query and an output gate of
head_dim each, and queries/keys are RMS-normalised. Qwen2_5_VLAttention has neither.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


def _is_qwen3_5(attn) -> bool:
    return hasattr(attn, "q_norm")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate(attn, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, which: str) -> torch.Tensor:
    """states [heads, positions, d]; cos / sin [positions, rotary_d]."""
    if not _is_qwen3_5(attn):                       # Qwen2.5-VL: full-width rotary
        return states * cos.unsqueeze(0) + _rotate_half(states) * sin.unsqueeze(0)
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    batched = states.unsqueeze(0)
    q, k = apply_rotary_pos_emb(batched, batched, cos.unsqueeze(0), sin.unsqueeze(0))
    return (q if which == "q" else k).squeeze(0)


def merge_mrope(attn, cos: torch.Tensor, sin: torch.Tensor):
    """Qwen2.5-VL passes M-RoPE tables [3, B, L, d]; build the per-position tables [B, L, d]."""
    if cos.ndim != 4:
        return cos, sin
    section = list(attn.config.rope_parameters["mrope_section"]) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(section, dim=-1))], dim=-1)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(section, dim=-1))], dim=-1)
    return cos, sin


@torch.no_grad()
def text_queries(attn, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """hidden [M, d] -> rotated queries [heads, M, head_dim], float32."""
    head_dim = attn.head_dim
    if not _is_qwen3_5(attn):
        query = attn.q_proj(hidden).view(hidden.shape[0], -1, head_dim).transpose(0, 1)
        return _rotate(attn, query, cos, sin, "q").float()
    query = attn.q_proj(hidden).view(hidden.shape[0], -1, 2 * head_dim)[..., :head_dim]
    return _rotate(attn, attn.q_norm(query).transpose(0, 1), cos, sin, "q").float()


@torch.no_grad()
def image_keys(attn, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """hidden [N, d] -> rotated keys [kv_heads, N, head_dim], float32."""
    key = attn.k_proj(hidden).view(hidden.shape[0], -1, attn.head_dim)
    if _is_qwen3_5(attn):
        key = attn.k_norm(key)
    return _rotate(attn, key.transpose(0, 1), cos, sin, "k").float()


@torch.no_grad()
def log_attention(query: torch.Tensor, keys: torch.Tensor, scaling: float, chunk: int = 256) -> torch.Tensor:
    """log of the head-averaged softmax attention over the visual tokens: [M, N]."""
    heads, kv_heads = query.shape[0], keys.shape[0]
    keys = keys.repeat_interleave(heads // kv_heads, dim=0)
    pieces = [torch.softmax(torch.matmul(part, keys.transpose(1, 2)) * scaling, dim=-1)
              for part in query.split(chunk, dim=1)]
    return torch.cat(pieces, dim=1).mean(dim=0).clamp_min(1e-20).log()


class Pointer(nn.Module):
    """P_q and P_k. P_q starts near zero, so at step 0 the choice follows the decoder's attention."""

    def __init__(self, dim: int, cell_dim: int, pointer_dim: int):
        super().__init__()
        self.scale = float(pointer_dim) ** -0.5
        self.query = nn.Linear(dim, pointer_dim, bias=False)
        self.key = nn.Linear(cell_dim, pointer_dim, bias=False)
        nn.init.normal_(self.query.weight, std=1e-3)
        nn.init.normal_(self.key.weight, std=cell_dim ** -0.5)

    def keys(self, cells: torch.Tensor) -> torch.Tensor:
        with torch.autocast(cells.device.type, enabled=False):
            return self.key(cells.float())

    def queries(self, hidden: torch.Tensor) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            return self.query(hidden.float())

    @torch.no_grad()
    def select(self, hidden: torch.Tensor, cell_keys: torch.Tensor, log_token: torch.Tensor, cells_per_token: int,
               top_k: int, noise: float = 0.0, generator: torch.Generator | None = None,
               chunk: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        """hidden [M, d]; cell_keys [N * C, p]; log_token [M, N].

        Returns the chosen cell indices [M, k] and their prior log a(t, i(c)) [M, k]."""
        k = min(int(top_k), cell_keys.shape[0])
        picked, priors = [], []
        query = self.queries(hidden)
        for start in range(0, hidden.shape[0], chunk):
            prior = log_token[start: start + chunk].repeat_interleave(cells_per_token, dim=1)
            scores = prior + (query[start: start + chunk] @ cell_keys.T) * self.scale
            if noise > 0:
                uniform = torch.rand(scores.shape, generator=generator, device=scores.device)
                scores = scores - noise * torch.log(-torch.log(uniform.clamp(1e-9, 1 - 1e-9)))
            index = scores.topk(k, dim=-1).indices
            picked.append(index)
            priors.append(prior.gather(1, index))
        return torch.cat(picked), torch.cat(priors)
