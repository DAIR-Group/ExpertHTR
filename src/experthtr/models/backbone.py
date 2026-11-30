"""Load the backbone VLM.

qwen3_5     a full-fine-tuned Qwen3.5 checkpoint written by the dense multitask stage
            (directory with full_model_state.pt, config.json and the processor files)
qwen3_5_hf  a Hugging Face Qwen3.5 directory (e.g. Qwen/Qwen3.5-2B)
qwen2_5_vl  a Hugging Face Qwen2.5-VL directory (e.g. stanford-oval/churro-3B)

For the two Hugging Face families, `model.adapter` (a PEFT LoRA directory from the first
stage) is merged into the weights at load.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch

STATE_FILE = "full_model_state.pt"
STATE_PREFIX = "base_model."


def read_state_dict(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return payload.get("model_state_dict", payload)


def _check_loading(info: dict, source) -> None:
    problems = {name: sorted(info[name])[:8] for name in ("missing_keys", "unexpected_keys", "mismatched_keys")
                if info.get(name)}
    if problems:
        raise RuntimeError(f"{source} did not load strictly: {problems}")


def load_backbone(family: str, path: Path, dtype: torch.dtype, attn_implementation: str,
                  adapter: Optional[Path] = None):
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration, Qwen3_5ForConditionalGeneration

    if family == "qwen3_5":
        state = read_state_dict(path / STATE_FILE)
        state = {key[len(STATE_PREFIX):]: value for key, value in state.items()}
        config = AutoConfig.from_pretrained(str(path), local_files_only=True)
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            None, config=config, state_dict=state, dtype=dtype, attn_implementation=attn_implementation,
            output_loading_info=True,
        )
    else:
        model_cls = Qwen2_5_VLForConditionalGeneration if family == "qwen2_5_vl" else Qwen3_5ForConditionalGeneration
        model, info = model_cls.from_pretrained(
            str(path), dtype=dtype, attn_implementation=attn_implementation, local_files_only=True,
            output_loading_info=True,
        )
    _check_loading(info, path)
    if adapter is not None:
        from .lora import merge_adapter

        merge_adapter(model, adapter)
    return model


def configure_generation(model, tokenizer) -> List[int]:
    """Stop generation exactly at the terminal token that training supervised."""
    stop_id = int(tokenizer.eos_token_id)
    model.generation_config.eos_token_id = stop_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = stop_id
    return [stop_id]
