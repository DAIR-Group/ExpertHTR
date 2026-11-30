"""Attach PF-MoE to a Qwen3.5 / Qwen2.5-VL model in place.

Hooks on the backbone:
  model            forward pre-hook   locate the page (visual tokens, text after the image)
  model            forward hook       keep the KV cache of the prefill for cached decoding
  model.visual     forward hook       encode the page into multi-scale cells
  layers[l].self_attn  pre-hook       pointer: choose cells for every text token
  layers[l].mlp    replaced           PFMoELayer (the original FFN stays inside)
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict

import torch

from ..config import resolve_path
from .cells import CellEncoder, page_image
from .pfmoe import PFMoELayer
from .pointer import image_keys, log_attention, merge_mrope, text_queries
from .state import Page, PFMoEState, Selection

# Parameter-name markers of everything PF-MoE adds (new learning rate, excluded from LoRA).
NEW_PARAMETER_MARKERS = ("model.cell_encoder.", ".mlp.router.", ".mlp.experts.", ".mlp.evidence.",
                         ".mlp.gate.", ".mlp.pointer.")
# Image normalisation of the Qwen3.5 processor: (x / 255 - 0.5) / 0.5.
QWEN_PIXEL_MEAN = (0.5, 0.5, 0.5)
QWEN_PIXEL_STD = (0.5, 0.5, 0.5)


def is_new_parameter(name: str) -> bool:
    return any(marker in name for marker in NEW_PARAMETER_MARKERS)


class Controller:
    def __init__(self, model, cfg: Dict[str, Any], state: PFMoEState, pixel_mean, pixel_std):
        self.model = model
        self.state = state
        self.top_k = int(cfg["pointer"]["top_k"])
        self.pixel_mean = tuple(pixel_mean or QWEN_PIXEL_MEAN)
        self.pixel_std = tuple(pixel_std or QWEN_PIXEL_STD)
        self.image_token_id = int(model.config.image_token_id)
        self.merge = int(model.config.vision_config.spatial_merge_size)

    # -------------------------------------------------------------- page layout
    def before_model(self, module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        past = kwargs.get("past_key_values")
        state = self.state
        if past is not None and past.get_seq_length() > 0:          # cached decoding step
            if state.cache is None and not state.active:
                state.reset()
                return
            if past is not state.cache:
                raise ValueError("Cached decoding needs the page memory of the same prefill.")
            state.begin_step(input_ids.shape[0], input_ids.shape[1], input_ids.device)
            return

        state.reset()
        if input_ids is None or not bool((input_ids == self.image_token_id).any()):
            return
        grid, pixels = kwargs["image_grid_thw"], kwargs["pixel_values"]
        mask = kwargs.get("attention_mask")
        columns = torch.arange(input_ids.shape[1], device=input_ids.device)
        pages, firsts, text_cols = [], [], []
        image_index, patch_offset = 0, 0
        for row in range(input_ids.shape[0]):
            image_pos = (input_ids[row] == self.image_token_id).nonzero(as_tuple=True)[0]
            if image_pos.numel() == 0:
                pages.append(None)
                firsts.append(-1)
                text_cols.append(columns[:0])
                continue
            _, patch_h, patch_w = (int(v) for v in grid[image_index])
            patches = patch_h * patch_w
            page_pixels = pixels[patch_offset: patch_offset + patches]
            seed = int(page_pixels.double().abs().sum().item() * 1000.0) % (1 << 31)
            pages.append(Page(image_pos=image_pos, height=patch_h // self.merge, width=patch_w // self.merge,
                              seed=seed, pixels=page_pixels, patch_h=patch_h, patch_w=patch_w))
            text = columns > image_pos[-1]
            if mask is not None and mask.ndim == 2:
                text &= mask[row, : input_ids.shape[1]].bool()
            firsts.append(int(image_pos[0]))
            text_cols.append(columns[text])
            image_index += 1
            patch_offset += patches
        state.begin_full(pages, firsts, text_cols, input_ids.shape[1])

    def after_model(self, module, args, output):
        if not module.training and self.state.active and not self.state.decoding:
            self.state.cache = getattr(output, "past_key_values", None)

    # -------------------------------------------------------------- cells
    def after_vision(self, module, args, output):
        vision = self.model.config.vision_config
        for page in self.state.pages:
            if page is None:
                continue
            image = page_image(page.pixels, page.patch_h, page.patch_w, int(vision.patch_size),
                               int(vision.temporal_patch_size), self.merge, self.pixel_mean, self.pixel_std)
            page.cells = self.model.cell_encoder(image, page.height, page.width)
            page.pixels = None

    # -------------------------------------------------------------- pointer
    def pointer_hook(self, layer: int):
        def before_attention(module, args, kwargs):
            state = self.state
            if not state.active:
                return
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            cos, sin = merge_mrope(module, cos, sin)
            selections = []
            for row, page in enumerate(state.pages):
                if page is not None:
                    selections.append(self._select(module, layer, row, page, hidden, cos, sin))
            state.selections[layer] = selections

        return before_attention

    def _select(self, attn, layer: int, row: int, page: Page, hidden, cos, sin) -> Selection:
        state = self.state
        cols = state.text_cols[row]
        selection = Selection(row=row, cols=cols)
        row_cos, row_sin = cos[row if cos.shape[0] > 1 else 0], sin[row if sin.shape[0] > 1 else 0]
        if state.decoding:
            keys = page.image_keys[layer]
        else:
            pos = page.image_pos
            keys = image_keys(attn, hidden[row, pos].detach(), row_cos[pos], row_sin[pos])
            if not attn.training:
                page.image_keys[layer] = keys
        if cols.numel() == 0:
            return selection

        pointer = self.model.language_model.layers[layer].mlp.pointer
        cells = page.cells.reshape(-1, page.cells.shape[-1])
        if layer in page.cell_keys:
            cell_keys = page.cell_keys[layer]
        else:
            with torch.no_grad():
                cell_keys = pointer.keys(cells)
            if not attn.training:
                page.cell_keys[layer] = cell_keys
        inputs = hidden[row, cols].detach()
        log_token = log_attention(text_queries(attn, inputs, row_cos[cols], row_sin[cols]), keys, attn.scaling)
        noise = state.pointer_noise if attn.training else 0.0
        generator = None
        if noise > 0:       # same noise when gradient checkpointing recomputes this layer
            generator = torch.Generator(device=hidden.device)
            generator.manual_seed((page.seed * 1000003 + layer * 7919 + state.forward_count * 104729)
                                  % ((1 << 62) - 1))
        selection.indices, selection.prior = pointer.select(
            inputs, cell_keys, log_token, page.cells.shape[1], self.top_k, noise, generator,
        )
        selection.hidden = inputs
        return selection


def _seeded_init(seed: int, tag: str):
    """Fork the RNG so that a module gets the same initial weights in every run with this seed."""
    digest = int.from_bytes(hashlib.sha256(f"{seed}:{tag}".encode()).digest()[:6], "big")
    return torch.random.fork_rng(devices=[]), digest


def install_pfmoe(base_model, cfg: Dict[str, Any], pixel_mean=None, pixel_std=None) -> PFMoEState:
    """Add PF-MoE to `base_model` (Qwen3_5 / Qwen2_5_VL ForConditionalGeneration) and return its state."""
    pfmoe, cells, pointer = cfg["pfmoe"], cfg["cells"], cfg["pointer"]
    model = base_model.model
    text_model, config = model.language_model, model.config
    layer_types = getattr(config.text_config, "layer_types", None)     # Qwen2.5-VL: all full attention
    for index in pfmoe["layers"]:
        if layer_types is not None and layer_types[index] != "full_attention":
            raise ValueError(f"PF-MoE layer {index} is {layer_types[index]}; the pointer needs full attention.")

    state = PFMoEState(cfg["loss"]["load_balance"], pointer["noise"])
    controller = Controller(model, cfg, state, pixel_mean, pixel_std)
    device = next(text_model.parameters()).device
    dim = int(config.text_config.hidden_size)
    seed = int(pfmoe["init_seed"])

    fork, digest = _seeded_init(seed, "encoder")
    with fork:
        torch.manual_seed(digest)
        weights = cells["convnext_weights"]
        encoder = CellEncoder(
            cells["strides"], int(config.vision_config.patch_size) * controller.merge, int(cells["dim"]),
            int(cells["local_blocks"]), int(cells["row_kernel"]), None if weights is None else resolve_path(weights),
            resample_px=cells["resample_px"],
        )
    model.cell_encoder = encoder.to(device=device, dtype=torch.float32)
    state.cell_stride = encoder.cell_stride_index.to(device)

    handles = []
    for index in pfmoe["layers"]:
        layer = text_model.layers[index]
        fork, digest = _seeded_init(seed, f"layer{index}")
        with fork:
            torch.manual_seed(digest)
            wrapped = PFMoELayer(
                layer.mlp, state, index, dim, int(pfmoe["experts"]), int(pfmoe["expert_hidden"]),
                int(cells["dim"]), int(cfg["evidence"]["heads"]), int(pointer["dim"]),
                float(pfmoe["gate_bias"]), float(pfmoe["init_std"]),
            )
        for name, child in wrapped.named_children():
            if name != "ffn":
                child.to(device=device, dtype=torch.float32)
        wrapped.train(layer.training)
        layer.mlp = wrapped
        handles.append(layer.self_attn.register_forward_pre_hook(controller.pointer_hook(index), with_kwargs=True))

    handles.append(model.register_forward_pre_hook(controller.before_model, with_kwargs=True))
    handles.append(model.register_forward_hook(controller.after_model))
    handles.append(model.visual.register_forward_hook(controller.after_vision))
    base_model.pfmoe_controller = controller
    return state


def new_parameter_count(model) -> int:
    return sum(p.numel() for name, p in model.named_parameters() if is_new_parameter(name))
