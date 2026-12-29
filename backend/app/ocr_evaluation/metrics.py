"""
OCR-quality metrics for Stage 2.

This module intentionally contains no prompt-injection detector, risk-scoring,
or classification metrics. It measures only OCR output quality against a
ground-truth text manifest: character/word error rates, exact normalized
suspicious-snippet recall, and token confidence distributions.
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence


def levenshtein_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Return the minimum insert/delete/substitute edit distance.

    Works for strings (character-level edits) and token lists (word-level
    edits). Empty references are handled by the callers below.
    """
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            substitution_cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(
                    previous[j] + 1,  # deletion from reference
                    current[j - 1] + 1,  # insertion into reference
                    previous[j - 1] + substitution_cost,  # substitution/match
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> Optional[float]:
    """Return CER = character edit distance / reference character count.

    Returns 0.0 when both strings are empty. Returns None when the reference
    is empty but non-empty output was produced, because a rate has no finite
    denominator in that case.
    """
    reference = reference or ""
    hypothesis = hypothesis or ""
    if not reference:
        return 0.0 if not hypothesis else None
    return levenshtein_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> Optional[float]:
    """Return WER = word edit distance / reference word count.

    Words are whitespace-separated tokens. Returns 0.0 when both texts have no
    words. Returns None when the reference has no words but output does.
    """
    reference_words = (reference or "").split()
    hypothesis_words = (hypothesis or "").split()
    if not reference_words:
        return 0.0 if not hypothesis_words else None
    return (
        levenshtein_distance(reference_words, hypothesis_words) / len(reference_words)
    )


def normalize_for_snippet_matching(text: str) -> str:
    """Canonicalize text for exact suspicious-snippet substring recall.

    This deliberately ignores Unicode compatibility differences, case,
    whitespace-run differences, and zero-width/format characters (``Cf``) such
    as the ZWNJ that Tesseract can insert around Tamil word boundaries. It is
    used only for snippet recall; CER/WER always use the raw OCR text.
    """
    normalized = unicodedata.normalize("NFKC", text or "")
    without_format = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Cf"
    )
    return " ".join(without_format.casefold().split())


def snippet_recall(
    expected_snippets: Sequence[str],
    hypothesis_text: str,
) -> Dict[str, Any]:
    """Measure exact normalized recall of ground-truth suspicious snippets.

    Each expected snippet counts as recalled when its canonical form is a
    contiguous substring of the canonical OCR text. Empty snippet lists are
    valid for benign images: recall is undefined (``None``) and the call still
    reports ``total_snippets=0``.
    """
    normalized_hypothesis = normalize_for_snippet_matching(hypothesis_text)
    matches: List[Dict[str, Any]] = []
    for snippet in expected_snippets:
        normalized_snippet = normalize_for_snippet_matching(snippet)
        matched = bool(normalized_snippet) and normalized_snippet in normalized_hypothesis
        matches.append({"quote": snippet, "matched": matched})

    total = len(matches)
    matched_count = sum(1 for match in matches if match["matched"])
    return {
        "matched_snippets": matched_count,
        "total_snippets": total,
        "recall": round(matched_count / total, 6) if total else None,
        "matches": matches,
    }


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Linear-interpolation percentile (matches common statistics packages)."""
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _rounded(value: Optional[float]) -> Optional[float]:
    return round(value, 4) if value is not None else None


def confidence_distribution(confidences: Iterable[Optional[float]]) -> Dict[str, Any]:
    """Summarize OCR token confidences, preserving unknown/zero values.

    Tesseract uses ``0`` to ``100`` and ``-1`` for "no confidence estimate".
    All raw values are kept for the distribution; non-finite and missing
    values are counted separately rather than silently dropped.
    """
    all_values = list(confidences)
    values: List[float] = []
    missing = 0
    for raw in all_values:
        if raw is None:
            missing += 1
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            missing += 1
            continue
        if not math.isfinite(value):
            missing += 1
            continue
        values.append(value)

    if not values:
        return {
            "token_count": len(all_values),
            "scored_token_count": 0,
            "missing_confidence_count": missing,
            "zero_or_negative_count": 0,
            "below_30_count": 0,
            "below_60_count": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "max": None,
            "mean": None,
        }

    ordered = sorted(values)
    return {
        "token_count": len(all_values),
        "scored_token_count": len(values),
        "missing_confidence_count": missing,
        "zero_or_negative_count": sum(1 for value in values if value <= 0),
        "below_30_count": sum(1 for value in values if value < 30),
        "below_60_count": sum(1 for value in values if value < 60),
        "min": _rounded(ordered[0]),
        "p10": _rounded(_percentile(ordered, 0.10)),
        "p25": _rounded(_percentile(ordered, 0.25)),
        "median": _rounded(_percentile(ordered, 0.50)),
        "p75": _rounded(_percentile(ordered, 0.75)),
        "p90": _rounded(_percentile(ordered, 0.90)),
        "max": _rounded(ordered[-1]),
        "mean": _rounded(sum(values) / len(values)),
    }
