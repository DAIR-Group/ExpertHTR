"""One PF-MoE layer: the original FFN plus a gated, routed, evidence-augmented expert update.

For every text token t after the image (other tokens use only the FFN):

    w_t        = softmax over the 16 cells chosen by the pointer
    u_bar_t    = sum_c w_c z_c                               evidence summary
    p_t        = softmax(W_r [x_t ; u_bar_t]),  e_t = argmax  top-1 router
    gamma_t    = sigmoid(w_g . [x_t ; u_bar_t] + b_g)         correction gate (b_g = 2: open)
    u_t        = EvidenceAttention(x_t, e_t, cells, log w)
    o_t        = FFN(x_t) + p_{t,e_t} gamma_t E_{e_t}([x_t ; u_t])

The expert down-projection starts at zero, so the layer equals the backbone FFN at step 0.
New parameters stay in float32.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from torch import nn

from .evidence import EvidenceAttention
from .pointer import Pointer
from .state import PFMoEState, Selection


class Expert(nn.Module):
    """Bias-free SwiGLU MLP: [x ; u] (2d) -> hidden -> d."""

    def __init__(self, dim: int, hidden: int, init_std: float):
        super().__init__()
        self.gate_proj = nn.Linear(2 * dim, hidden, bias=False)
        self.up_proj = nn.Linear(2 * dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        nn.init.normal_(self.gate_proj.weight, std=init_std)
        nn.init.normal_(self.up_proj.weight, std=init_std)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PFMoELayer(nn.Module):
    def __init__(self, ffn: nn.Module, state: PFMoEState, layer: int, dim: int, experts: int, expert_hidden: int,
                 cell_dim: int, evidence_heads: int, pointer_dim: int, gate_bias: float, init_std: float):
        super().__init__()
        self.ffn = ffn
        self.state = state              # plain object, not a submodule
        self.layer = int(layer)
        # Creation order fixes the random initialisation; keep it.
        self.router = nn.Linear(dim + cell_dim, experts, bias=False)
        nn.init.normal_(self.router.weight, std=init_std)
        self.experts = nn.ModuleList(Expert(dim, expert_hidden, init_std) for _ in range(experts))
        self.evidence = EvidenceAttention(dim, cell_dim, evidence_heads, experts)
        self.gate = nn.Linear(dim + cell_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)
        self.pointer = Pointer(dim, cell_dim, pointer_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.ffn(x)
        selections = [s for s in self.state.selections.get(self.layer, []) if s.cols.numel() > 0]
        if not selections:
            return base
        rows = torch.cat([torch.full_like(s.cols, s.row) for s in selections])
        cols = torch.cat([s.cols for s in selections])
        with torch.autocast(x.device.type, enabled=False):
            routed = self._route(x[rows, cols].float(), selections)
            update = torch.zeros_like(base)
            update[rows, cols] = routed.to(base.dtype)
        return base + update

    def _route(self, text: torch.Tensor, selections: List[Selection]) -> torch.Tensor:
        log_w = self._pointer_weights(selections)
        summary = torch.cat([
            (self._cells(s)[s.indices] * lw.exp()[..., None]).sum(dim=1) for s, lw in zip(selections, log_w)
        ])
        features = torch.cat([text, summary], dim=-1)
        probs = torch.softmax(self.router(features), dim=-1)
        chosen = probs.argmax(dim=-1)
        correction = torch.sigmoid(self.gate(features))
        gate = probs.gather(1, chosen[:, None]) * correction
        evidence = self._evidence(text, chosen, selections, log_w)

        out = torch.zeros_like(text)
        for index, expert in enumerate(self.experts):
            selected = (chosen == index).nonzero(as_tuple=True)[0]
            if selected.numel():
                value = expert(torch.cat([text[selected], evidence[selected]], dim=-1)) * gate[selected]
                out = out.index_copy(0, selected, value)
        self._record(probs, chosen, correction, selections)
        return out

    def _cells(self, selection: Selection) -> torch.Tensor:
        cells = self.state.pages[selection.row].cells
        return cells.reshape(-1, cells.shape[-1])

    def _pointer_weights(self, selections: List[Selection]) -> List[torch.Tensor]:
        """log softmax_k of the pointer scores of the chosen cells, with gradient: [M, k] per row."""
        out = []
        for s in selections:
            keys = self.pointer.keys(self._cells(s)[s.indices])                 # [M, k, p]
            scores = s.prior + torch.einsum("mp,mkp->mk", self.pointer.queries(s.hidden), keys) * self.pointer.scale
            out.append(torch.log_softmax(scores, dim=-1))
        return out

    def _evidence(self, text, chosen, selections: List[Selection], log_w: List[torch.Tensor]) -> torch.Tensor:
        width = max(s.indices.shape[1] for s in selections)
        keys, values, priors = [], [], []
        for s, prior in zip(selections, log_w):
            page_keys, page_values = self._projected(s.row)                     # [N, C, H, hd]
            k, v = page_keys.flatten(0, 1)[s.indices], page_values.flatten(0, 1)[s.indices]
            missing = width - s.indices.shape[1]
            if missing:                     # pages with fewer cells than top-k
                k, v = F.pad(k, (0, 0, 0, 0, 0, missing)), F.pad(v, (0, 0, 0, 0, 0, missing))
                prior = F.pad(prior, (0, missing), value=-1e4)
            keys.append(k)
            values.append(v)
            priors.append(prior)
        return self.evidence(text, chosen, torch.cat(keys), torch.cat(values), torch.cat(priors))

    def _projected(self, row: int):
        """Evidence keys and values of one page: every pass in training, once per page in generation."""
        page = self.state.pages[row]
        if self.training:
            return self.evidence.project(page.cells)
        if self.layer not in page.evidence_kv:
            page.evidence_kv[self.layer] = self.evidence.project(page.cells)
        return page.evidence_kv[self.layer]

    def _record(self, probs, chosen, correction, selections: List[Selection]) -> None:
        state = self.state
        balance = None
        if self.training:
            # Computed in both passes so that checkpoint recomputation saves the same tensors.
            dispatch = F.one_hot(chosen, probs.shape[1]).to(probs.dtype).mean(dim=0)
            balance = probs.shape[1] * (dispatch * probs.mean(dim=0)).sum()
        if state.recomputing or not self.training:
            return
        state.balance_terms.append(balance)
        for index, count in enumerate(torch.bincount(chosen, minlength=probs.shape[1]).tolist()):
            state.expert_count[(self.layer, f"expert{index}")] += count
        state.gate_sum[self.layer] += float(correction.detach().sum())
        state.gate_count[self.layer] += float(chosen.numel())
        if state.cell_stride is not None:
            stride_types = int(state.cell_stride.max()) + 1
            for s in selections:
                per_token = state.pages[s.row].cells.shape[1]
                strides = state.cell_stride[s.indices % per_token].flatten()
                for index, count in enumerate(torch.bincount(strides, minlength=stride_types).tolist()):
                    state.stride_count[(self.layer, f"stride{index}")] += count
