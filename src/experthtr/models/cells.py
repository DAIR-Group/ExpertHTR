"""Multi-scale cells: a frozen ImageNet ConvNeXt-Tiny plus a small trainable local refinement.

The page image is rebuilt from the VLM's pixel_values, so the CNN sees exactly the image the
vision encoder sees. For every stride s in {8, 16, 32} px, on that stage's own grid:

    Z = W_s LN_s(F_s)                         projection to cells.dim
    Z = Z + PW(GELU(DW_3x3(Z)))               x cells.local_blocks (stroke neighbourhoods)
    Z = Z + PW(GELU(DW_1xk(Z)))               context along the text line
    z = Z[i, p] + e_stride + e_position       one cell, position p inside visual token i

A visual token of 32 px contains (32 / s)^2 cells per stride: 16 + 4 + 1 = 21 cells.
Output: [N visual tokens, 21, cells.dim], stride-major. Computed once per page.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

# stride -> (index of the stage in torchvision's convnext_tiny().features, channels)
CONVNEXT_STAGES = {4: (1, 96), 8: (3, 192), 16: (5, 384), 32: (7, 768)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def page_image(pixels: torch.Tensor, patch_h: int, patch_w: int, patch: int, temporal: int, merge: int,
               mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Qwen-VL pixel_values of one page [patch_h * patch_w, C * T * P * P] -> image [C, H, W] in [0, 1].

    The processor stores patches as (h / m, w / m, m, m) and each row as (C, T, P, P); the T
    frames of a still image are identical, so the first one is used.
    """
    channels = pixels.shape[1] // (temporal * patch * patch)
    x = pixels.float().reshape(patch_h // merge, patch_w // merge, merge, merge, channels, temporal, patch, patch)
    x = x[:, :, :, :, :, 0].permute(4, 0, 2, 5, 1, 3, 6).reshape(channels, patch_h * patch, patch_w * patch)
    mean_t = torch.tensor(mean, dtype=x.dtype, device=x.device)[:, None, None]
    std_t = torch.tensor(std, dtype=x.dtype, device=x.device)[:, None, None]
    return (x * std_t + mean_t).clamp(0.0, 1.0)


def to_cells(grid: torch.Tensor, height: int, width: int, side: int) -> torch.Tensor:
    """Stage grid [height * side, width * side, C] -> [height * width, side * side, C]."""
    channels = grid.shape[-1]
    x = grid.reshape(height, side, width, side, channels).permute(0, 2, 1, 3, 4)
    return x.reshape(height * width, side * side, channels)


class ConvBlock(nn.Module):
    """Residual depth-wise conv + GELU + point-wise conv. The point-wise conv starts at zero."""

    def __init__(self, channels: int, kernel: Tuple[int, int]):
        super().__init__()
        padding = (kernel[0] // 2, kernel[1] // 2)
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=kernel, padding=padding, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.pointwise.weight)
        nn.init.zeros_(self.pointwise.bias)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """grid [H, W, C] float32 -> [H, W, C]."""
        x = grid.permute(2, 0, 1).unsqueeze(0)
        with torch.autocast(x.device.type, enabled=False):
            x = x + self.pointwise(F.gelu(self.depthwise(x)))
        return x.squeeze(0).permute(1, 2, 0)


class StageRefiner(nn.Module):
    """LayerNorm + projection, `local_blocks` 3x3 blocks and one 1 x row_kernel block."""

    def __init__(self, channels: int, dim: int, local_blocks: int, row_kernel: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.proj = nn.Linear(channels, dim, bias=False)
        nn.init.normal_(self.proj.weight, std=channels ** -0.5)
        self.local = nn.ModuleList(ConvBlock(dim, (3, 3)) for _ in range(local_blocks))
        self.row = ConvBlock(dim, (1, row_kernel))

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        with torch.autocast(grid.device.type, enabled=False):
            z = self.proj(self.norm(grid.float()))
        for block in self.local:
            z = block(z)
        return self.row(z)


class CellEncoder(nn.Module):
    def __init__(self, strides: Sequence[int], token_px: int, dim: int, local_blocks: int, row_kernel: int,
                 weights: Optional[Path] = None, resample_px: Optional[int] = None):
        """token_px: pixels per visual token of the backbone (32 for Qwen3.5, 28 for Qwen2.5-VL).
        resample_px: resize the page so one visual token spans this many pixels before the CNN
        (churro-3B: 28 -> 32 px, so that every token holds whole cells)."""
        super().__init__()
        from torchvision.models import convnext_tiny

        self.token_px = int(token_px)
        self.cell_px = int(resample_px or token_px)
        self.strides = [int(s) for s in strides]
        self.cells = [(self.cell_px // s) ** 2 for s in self.strides]
        network = convnext_tiny(weights=None)
        if weights is not None:
            network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.backbone = network.features[: max(CONVNEXT_STAGES[s][0] for s in self.strides) + 1]
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.stages = nn.ModuleList(
            StageRefiner(CONVNEXT_STAGES[s][1], dim, local_blocks, row_kernel) for s in self.strides
        )
        self.stage_embed = nn.Parameter(torch.empty(len(self.strides), dim))
        self.pos = nn.ParameterList(nn.Parameter(torch.empty(c, dim)) for c in self.cells)
        nn.init.normal_(self.stage_embed, std=0.02)
        for pos in self.pos:
            nn.init.normal_(pos, std=0.02)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[:, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[:, None, None], persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()            # frozen: no stochastic depth
        return self

    @property
    def cell_stride_index(self) -> torch.Tensor:
        """Stride index (0, 1, 2) of each of the 21 cells of a visual token."""
        return torch.cat([torch.full((c,), i, dtype=torch.long) for i, c in enumerate(self.cells)])

    def forward(self, image: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """image [3, H, W] in [0, 1]; height x width visual tokens -> cells [N, 21, dim]."""
        wanted = {CONVNEXT_STAGES[s][0]: s for s in self.strides}
        maps = {}
        with torch.no_grad():
            x = ((image.float() - self.mean) / self.std)[None]
            if self.cell_px != self.token_px:
                x = F.interpolate(x, size=(height * self.cell_px, width * self.cell_px), mode="bilinear",
                                  align_corners=False)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                for index, layer in enumerate(self.backbone):
                    x = layer(x)
                    if index in wanted:
                        maps[wanted[index]] = x[0].float().permute(1, 2, 0)
        out = []
        for i, (stride, stage) in enumerate(zip(self.strides, self.stages)):
            side = self.cell_px // stride
            out.append(to_cells(stage(maps[stride]), height, width, side) + self.stage_embed[i] + self.pos[i])
        return torch.cat(out, dim=1)
