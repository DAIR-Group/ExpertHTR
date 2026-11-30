"""CER / WER (micro-averaged), line skip/repeat rates and per-source summaries."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

from rapidfuzz.distance import Levenshtein

_STRUCTURE_PREFIX = re.compile(r"(?m)^[ \t]*\[(?:Para|R)\d+\]:[ \t]*")
_ATOMIC_MARKERS = {"<del>": "", "<gap>": ""}
_REGION_HEADER = re.compile(r"^\[R\d+\]:[ \t]*$")


def page_htr_text(text: str) -> str:
    """Remove synthetic region labels and count each OCR marker as one character."""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    value = _STRUCTURE_PREFIX.sub("", value)
    for marker, atom in _ATOMIC_MARKERS.items():
        value = value.replace(marker, atom)
    return value.strip()


def edit_distance(a, b) -> int:
    return int(Levenshtein.distance(a, b))


def error_counts(reference: str, prediction: str) -> Dict[str, int]:
    reference, prediction = reference.strip(), prediction.strip()
    ref_words = reference.split()
    return {
        "char_errors": edit_distance(reference, prediction),
        "chars": len(reference),
        "word_errors": edit_distance(ref_words, prediction.split()),
        "words": len(ref_words),
    }


def _text_lines(text: str) -> List[str]:
    lines = (_STRUCTURE_PREFIX.sub("", line).strip() for line in str(text).split("\n"))
    return [line for line in lines if line and not _REGION_HEADER.match(line)]


def line_skip_repeat(reference: str, prediction: str, threshold: float = 0.5) -> Dict[str, int]:
    """A reference line is skipped when no predicted line resembles it; repeated
    lines are predicted lines whose best reference line was already matched."""
    ref_lines, pred_lines = _text_lines(reference), _text_lines(prediction)
    matches = defaultdict(int)
    for line in pred_lines:
        scores = [Levenshtein.normalized_similarity(line, ref) for ref in ref_lines]
        if scores and max(scores) >= threshold:
            matches[scores.index(max(scores))] += 1
    # Identical reference lines legitimately attract several predictions.
    allowed = defaultdict(int)
    for index, ref in enumerate(ref_lines):
        allowed[ref_lines.index(ref)] += 1
    return {
        "ref_lines": len(ref_lines),
        "skipped_lines": sum(
            1 for index, ref in enumerate(ref_lines) if matches[ref_lines.index(ref)] == 0
        ),
        "repeated_lines": sum(max(0, count - allowed[index]) for index, count in matches.items()),
    }


def _rates(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    total = defaultdict(int)
    for row in rows:
        counts = error_counts(row["metric_reference"], row["metric_prediction"])
        counts.update(line_skip_repeat(row["reference"], row["prediction"]))
        for key, value in counts.items():
            total[key] += value
    return {
        "cer": total["char_errors"] / max(total["chars"], 1),
        "wer": total["word_errors"] / max(total["words"], 1),
        "line_skip_rate": total["skipped_lines"] / max(total["ref_lines"], 1),
        "line_repeat_rate": total["repeated_lines"] / max(total["ref_lines"], 1),
        "num_samples": len(rows),
    }


def summarize(rows: Iterable[Dict[str, Any]], extra_flags: Optional[List[str]] = None) -> Dict[str, Any]:
    rows = list(rows)
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    summary: Dict[str, Any] = _rates(rows)
    summary["by_source"] = {source: _rates(group) for source, group in sorted(by_source.items())}
    for key in ("cer", "wer"):
        values = [metrics[key] for metrics in summary["by_source"].values()]
        summary[f"macro_source_{key}"] = sum(values) / max(len(values), 1)
    for flag in extra_flags or []:
        summary[f"{flag}_rate"] = sum(bool(row.get(flag)) for row in rows) / max(len(rows), 1)
    return summary


def format_summary(summary: Dict[str, Any]) -> str:
    lines = [f"{'source':18s} {'n':>5s} {'CER%':>7s} {'WER%':>7s} {'skip%':>6s} {'rep%':>6s}"]
    table = list(summary["by_source"].items()) + [("ALL", summary)]
    for name, m in table:
        lines.append(
            f"{name:18s} {m['num_samples']:5d} {100 * m['cer']:7.2f} {100 * m['wer']:7.2f} "
            f"{100 * m['line_skip_rate']:6.2f} {100 * m['line_repeat_rate']:6.2f}"
        )
    lines.append(
        f"macro over sources: CER {100 * summary['macro_source_cer']:.2f}% "
        f"WER {100 * summary['macro_source_wer']:.2f}%"
    )
    return "\n".join(lines)
