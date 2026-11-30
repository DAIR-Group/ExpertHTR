"""Greedy generation: evaluation over a split, and transcription of single page images."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

from ..data import chat_messages, chat_text, load_page, resize_factor, to_device
from ..runtime import autocast
from .metrics import edit_distance, page_htr_text, summarize


def repetition_start(token_ids: List[int], guard: Dict[str, Any]) -> Optional[int]:
    """Start of a highly repetitive suffix (a generation loop), or None."""
    n, window = int(guard["ngram"]), int(guard["window"])
    start = max(int(guard["min_tokens"]), window)
    streak = 0
    for end in range(start, len(token_ids) + 1):
        values = token_ids[end - window:end]
        grams = [tuple(values[i:i + n]) for i in range(len(values) - n + 1)]
        streak = streak + 1 if 1.0 - len(set(grams)) / max(1, len(grams)) >= float(guard["threshold"]) else 0
        if streak >= int(guard["consecutive"]):
            return max(0, end - window - int(guard["consecutive"]) + 1)
    return None


def _generate(bundle, inputs: Dict[str, torch.Tensor], max_new_tokens: int) -> List[List[int]]:
    """New token ids of every row, cut at the stop token or padding."""
    with autocast(bundle.device, bundle.dtype):
        generated = bundle.model.generate(
            **inputs, use_cache=True, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens,
            eos_token_id=bundle.stop_ids[0], pad_token_id=bundle.processor.tokenizer.pad_token_id,
        )
    stops = set(bundle.stop_ids) | {bundle.processor.tokenizer.pad_token_id}
    answers = []
    for sequence in generated[:, inputs["input_ids"].shape[1]:].tolist():
        answer = []
        for token in sequence:
            if token in stops:
                break
            answer.append(token)
        answers.append(answer)
    return answers


def _decode(bundle, ids: List[int]) -> str:
    return bundle.processor.tokenizer.decode(ids, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False).strip()


@torch.no_grad()
def evaluate(bundle, loader, cfg: Dict[str, Any], output_jsonl: Optional[Path] = None) -> Dict[str, Any]:
    """CER / WER overall and per dataset; writes one prediction row per page if `output_jsonl`."""
    bundle.model.eval()
    max_new = int(cfg["eval"]["max_new_tokens"])
    rows, seconds = [], 0.0
    for batch in tqdm(loader, desc="evaluate"):
        started = time.perf_counter()
        answers = _generate(bundle, to_device(batch, bundle.device, "prompt_"), max_new)
        seconds += time.perf_counter() - started
        for index, answer in enumerate(answers):
            prediction, reference = _decode(bundle, answer), batch["texts"][index].strip()
            is_page = batch["tasks"][index] == "page_htr"
            metric_prediction = page_htr_text(prediction) if is_page else prediction
            metric_reference = page_htr_text(reference) if is_page else reference
            rows.append({
                "id": batch["ids"][index], "source": batch["sources"][index], "task": batch["tasks"][index],
                "prediction": prediction, "reference": reference,
                "metric_prediction": metric_prediction, "metric_reference": metric_reference,
                "sample_cer": edit_distance(metric_reference, metric_prediction) / max(len(metric_reference), 1),
                "output_tokens": len(answer),
                "hit_max_new_tokens": len(answer) >= max_new,
                "loop_detected": repetition_start(answer, cfg["eval"]["loop_guard"]) is not None,
            })
    metrics = summarize(rows, ["hit_max_new_tokens", "loop_detected"])
    metrics["ms_per_page"] = 1000.0 * seconds / len(rows)
    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return metrics


@torch.no_grad()
def transcribe(bundle, cfg: Dict[str, Any], image_path: Path, prompt: str) -> str:
    """Transcribe one page image with the Page Transcription instruction."""
    data, processor = cfg["data"], bundle.processor
    image = load_page(image_path, resize_factor(processor), int(data["min_pixels"]), int(data["max_pixels"]),
                      float(data["max_aspect_ratio"]), data["thumbnail"])
    text = chat_text(processor, chat_messages(image, prompt), add_generation_prompt=True)
    inputs = processor(text=[text], images=[[image]], do_resize=False, return_tensors="pt").to(bundle.device)
    return _decode(bundle, _generate(bundle, dict(inputs), int(cfg["eval"]["max_new_tokens"]))[0])
