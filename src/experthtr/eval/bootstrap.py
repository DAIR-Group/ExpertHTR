"""Paired page-level bootstrap of micro CER / WER differences between two runs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from .metrics import error_counts


def _counts(rows: List[Dict[str, Any]], unit: str) -> np.ndarray:
    keys = ("char_errors", "chars") if unit == "cer" else ("word_errors", "words")
    out = np.zeros((len(rows), 2), dtype=np.float64)
    for index, row in enumerate(rows):
        counts = error_counts(row["metric_reference"], row["metric_prediction"])
        out[index] = counts[keys[0]], counts[keys[1]]
    return out


def paired_bootstrap(
    rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]], unit: str = "cer",
    samples: int = 10000, seed: int = 0,
) -> Dict[str, Any]:
    """Difference B - A (negative means B is better), overall and per source."""
    a_by_id = {row["id"]: row for row in rows_a}
    b_by_id = {row["id"]: row for row in rows_b}
    if set(a_by_id) != set(b_by_id) or len(a_by_id) != len(rows_a) or len(b_by_id) != len(rows_b):
        raise ValueError("Both runs must contain the same pages, each exactly once.")
    ids = sorted(a_by_id)
    for page in ids:
        if a_by_id[page]["metric_reference"] != b_by_id[page]["metric_reference"]:
            raise ValueError(f"Reference text differs between runs for {page}")

    groups = defaultdict(list)
    for page in ids:
        groups[a_by_id[page]["source"]].append(page)
    groups = dict(sorted(groups.items()))
    groups["ALL"] = ids
    rng = np.random.default_rng(seed)
    result: Dict[str, Any] = {}
    for name, pages in groups.items():
        a = _counts([a_by_id[p] for p in pages], unit)
        b = _counts([b_by_id[p] for p in pages], unit)
        observed = b[:, 0].sum() / b[:, 1].sum() - a[:, 0].sum() / a[:, 1].sum()
        draws = np.empty(samples)
        for start in range(0, samples, 500):
            size = min(500, samples - start)
            pick = rng.integers(0, len(pages), size=(size, len(pages)))
            draws[start:start + size] = (
                b[pick, 0].sum(1) / b[pick, 1].sum(1) - a[pick, 0].sum(1) / a[pick, 1].sum(1)
            )
        low, high = np.percentile(draws, [2.5, 97.5])
        result[name] = {
            "n": len(pages),
            "a": float(a[:, 0].sum() / a[:, 1].sum()),
            "b": float(b[:, 0].sum() / b[:, 1].sum()),
            "diff": float(observed),
            "ci_low": float(low),
            "ci_high": float(high),
        }
    return result
