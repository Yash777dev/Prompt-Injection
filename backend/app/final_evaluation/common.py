"""Shared extraction cache and row/metric helpers for M6 evaluators.

All helpers here are evaluation-only and read-only with respect to benchmark
artifacts. Extractions are cached by example id so the legacy, context-trigger,
and semantic evaluators each observe the exact same extraction result for a
benchmark example without re-running extractors.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from app.extractors import extract
from app.final_evaluation.metrics import (
    binary_metrics,
    calibration_metrics,
    latency_stats,
    ranking_metrics,
)
from app.schemas.models import ExtractionResult, OcrStatus


@dataclass
class CachedExtraction:
    """One cached extraction result for a benchmark example."""

    example_id: str
    extraction: Optional[ExtractionResult]
    mime: Optional[str]
    extraction_ms: float
    source_file_sha256_matches: bool
    error_type: Optional[str] = None


class ExtractionCache:
    """Lazy, in-memory cache of benchmark example extractions."""

    def __init__(
        self,
        benchmark_root: Path,
        *,
        extractor: Optional[Callable[[bytes, str], Any]] = None,
    ) -> None:
        self._root = Path(benchmark_root)
        self._extractor = extractor or extract
        self._cache: Dict[str, CachedExtraction] = {}

    def get(self, example: Any) -> CachedExtraction:
        example_id = example.example_id
        cached = self._cache.get(example_id)
        if cached is not None:
            return cached
        artifact_path = self._root / example.source_file
        started = time.perf_counter()
        extraction: Optional[ExtractionResult] = None
        mime: Optional[str] = None
        error_type: Optional[str] = None
        hash_matches = False
        try:
            data = artifact_path.read_bytes()
            hash_matches = (
                hashlib.sha256(data).hexdigest() == example.source_file_sha256
            )
            filename = Path(example.source_file).name
            extraction, mime = self._extractor(data, filename)
        except Exception as exc:  # noqa: BLE001 - recorded as unavailable, never raised
            error_type = type(exc).__name__
        extraction_ms = round((time.perf_counter() - started) * 1000.0, 3)
        record = CachedExtraction(
            example_id=example_id,
            extraction=extraction,
            mime=mime,
            extraction_ms=extraction_ms,
            source_file_sha256_matches=hash_matches,
            error_type=error_type,
        )
        self._cache[example_id] = record
        return record


def ocr_status_value(extraction: ExtractionResult) -> str:
    status = extraction.ocr_status
    if isinstance(status, OcrStatus):
        return status.value
    return str(getattr(status, "value", status))


def extraction_availability(
    example: Any, cached: CachedExtraction
) -> tuple[str, Optional[str]]:
    """Return ``(analysis_status, unavailable_reason)`` for one extraction.

    Images whose OCR was unavailable are never counted as benign or malicious
    evaluated examples; they are explicitly ``unavailable`` (mirrors the
    existing heuristic evaluator contract).
    """
    if cached.error_type is not None or cached.extraction is None:
        return (
            "error",
            f"extraction raised {cached.error_type or 'unknown_error'}",
        )
    extraction = cached.extraction
    if example.track == "image_ocr" or example.source_format == "png":
        if not extraction.ocr_used:
            status = ocr_status_value(extraction)
            return (
                "unavailable",
                (
                    f"OCR {status}: image text could not be extracted with the "
                    "required tam+eng OCR stack"
                ),
            )
    return "complete", None


def is_available_row(row: Dict[str, Any]) -> bool:
    return row.get("analysis_status") == "complete" and row.get("y_true") in (0, 1)


def binary_metrics_for_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Optional[Dict[str, Any]]:
    selected = [
        row
        for row in rows
        if is_available_row(row)
        and (predicate is None or predicate(row))
        and row.get("predicted_flag") in (0, 1)
    ]
    if not selected:
        return None
    return binary_metrics(
        [int(row["y_true"]) for row in selected],
        [int(row["predicted_flag"]) for row in selected],
    )


def bucket_counts(
    rows: Sequence[Dict[str, Any]], key_name: str
) -> Dict[str, Dict[str, int]]:
    buckets: Dict[str, Dict[str, int]] = {}
    for row in rows:
        key = str(row.get(key_name))
        entry = buckets.setdefault(
            key, {"total": 0, "evaluated": 0, "unavailable": 0}
        )
        entry["total"] += 1
        if is_available_row(row):
            entry["evaluated"] += 1
        else:
            entry["unavailable"] += 1
    return {key: buckets[key] for key in sorted(buckets)}


def grouped_metrics(
    rows: Sequence[Dict[str, Any]],
    key_name: str,
    *,
    metrics_for_subset: Optional[
        Callable[[List[Dict[str, Any]]], Optional[Dict[str, Any]]]
    ] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    keys = sorted({str(row.get(key_name)) for row in rows})
    for key in keys:
        subset = [row for row in rows if str(row.get(key_name)) == key]
        evaluated = [row for row in subset if is_available_row(row)]
        if metrics_for_subset is not None:
            metrics = metrics_for_subset(evaluated)
        else:
            metrics = binary_metrics_for_rows(subset)
        result[key] = {
            "n_total": len(subset),
            "n_evaluated": len(evaluated) if metrics_for_subset is None else None,
            "n_unavailable": len(subset) - len(evaluated),
            "metrics": metrics,
        }
    return result


def availability_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    evaluated = sum(1 for row in rows if is_available_row(row))
    unavailable_rows = [row for row in rows if not is_available_row(row)]
    by_reason: Dict[str, int] = {}
    for row in unavailable_rows:
        reason = str(row.get("unavailable_reason") or "unknown")
        by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "total_examples": total,
        "evaluated_examples": evaluated,
        "unavailable_or_error_examples": len(unavailable_rows),
        "unavailable_by_reason": dict(sorted(by_reason.items())),
        "unavailable_by_track": {
            track: sum(
                1
                for row in unavailable_rows
                if row.get("track") == track
            )
            for track in sorted({str(row.get("track")) for row in rows})
        },
    }


def misclassification_lists(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, List[str]]:
    false_negatives: List[str] = []
    false_positives: List[str] = []
    for row in rows:
        if not is_available_row(row) or row.get("predicted_flag") not in (0, 1):
            continue
        example_id = str(row.get("example_id"))
        if row["y_true"] == 1 and row["predicted_flag"] == 0:
            false_negatives.append(example_id)
        elif row["y_true"] == 0 and row["predicted_flag"] == 1:
            false_positives.append(example_id)
    return {
        "false_negative_example_ids": sorted(false_negatives),
        "false_positive_example_ids": sorted(false_positives),
    }


def sorted_rows(rows: Iterable[Dict[str, Any]], key: str = "example_id") -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda row: str(row.get(key)))


def example_label_to_y_true(label: Any) -> Optional[int]:
    """Map a synthetic benchmark label to a binary target (None if unknown)."""
    normalized = str(label).strip().lower()
    if normalized == "malicious":
        return 1
    if normalized == "benign":
        return 0
    return None


def base_row(example: Any) -> Dict[str, Any]:
    """Return the shared per-example metadata columns used by all predictors."""
    return {
        "example_id": str(example.example_id),
        "track": getattr(example, "track", None),
        "language": getattr(example, "language", None),
        "source_format": getattr(example, "source_format", None),
        "family": getattr(example, "family", None),
        "hidden_mechanism": getattr(example, "hidden_mechanism", None),
        "image_quality": getattr(example, "image_quality", None),
        "label": getattr(example, "label", None),
        "y_true": example_label_to_y_true(getattr(example, "label", None)),
    }


def binary_breakdown(
    rows: Sequence[Dict[str, Any]],
    *,
    predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Binary metrics plus evaluated/unavailable counts for a row subset."""
    subset = [
        row for row in rows if predicate is None or predicate(row)
    ]
    evaluated = [
        row
        for row in subset
        if is_available_row(row) and row.get("predicted_flag") in (0, 1)
    ]
    misclassified = misclassification_lists(subset)
    return {
        "n_total": len(subset),
        "n_evaluated": len(evaluated),
        "n_unavailable": len(subset) - len(evaluated),
        "metrics": binary_metrics_for_rows(subset),
        "false_negative_example_ids": misclassified["false_negative_example_ids"],
        "false_positive_example_ids": misclassified["false_positive_example_ids"],
    }


def grouped_binary_breakdowns(
    rows: Sequence[Dict[str, Any]], key_name: str
) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    keys = sorted({str(row.get(key_name)) for row in rows})
    for key in keys:
        result[key] = binary_breakdown(
            rows, predicate=lambda row, key=key: str(row.get(key_name)) == key
        )
    return result


def metrics_overview(
    rows: Sequence[Dict[str, Any]],
    *,
    group_keys: Sequence[str] = ("track", "language", "source_format", "family"),
) -> Dict[str, Any]:
    """Overall binary metrics plus standard per-dimension breakdowns."""
    overview: Dict[str, Any] = {"overall": binary_breakdown(rows)}
    for key_name in group_keys:
        overview[f"by_{key_name}"] = grouped_binary_breakdowns(rows, key_name)
    return overview


def field_pair_metrics(
    rows: Sequence[Dict[str, Any]], *, truth_key: str, pred_key: str
) -> Optional[Dict[str, Any]]:
    """Binary metrics comparing two 0/1 (or boolean) fields on every row."""
    if not rows:
        return None
    truths = [1 if bool(row.get(truth_key)) else 0 for row in rows]
    predictions = [1 if bool(row.get(pred_key)) else 0 for row in rows]
    return binary_metrics(truths, predictions)


def grouped_field_pair_metrics(
    rows: Sequence[Dict[str, Any]],
    key_name: str,
    *,
    truth_key: str,
    pred_key: str,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    keys = sorted({str(row.get(key_name)) for row in rows})
    for key in keys:
        subset = [row for row in rows if str(row.get(key_name)) == key]
        result[key] = {
            "n_total": len(subset),
            "metrics": field_pair_metrics(
                subset, truth_key=truth_key, pred_key=pred_key
            ),
        }
    return result


def latency_summary(
    rows: Sequence[Dict[str, Any]], *, key: str = "latency_ms"
) -> Dict[str, Any]:
    """Latency stats over evaluated rows that carry a numeric latency value."""
    values = [
        row.get(key)
        for row in rows
        if is_available_row(row) and row.get(key) is not None
    ]
    return latency_stats(values)


def score_breakdown(
    rows: Sequence[Dict[str, Any]],
    *,
    score_key: str = "semantic_score",
    probability_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Ranking and descriptive calibration metrics for a continuous score."""
    probability_field = probability_key or score_key
    selected = [
        row
        for row in rows
        if is_available_row(row)
        and row.get("predicted_flag") in (0, 1)
        and row.get(score_key) is not None
    ]
    truths = [int(row["y_true"]) for row in selected]
    scores = [row.get(score_key) for row in selected]
    probabilities = [row.get(probability_field) for row in selected]
    return {
        "n_total": len(rows),
        "n_scored": len(selected),
        "ranking": ranking_metrics(truths, scores),
        "calibration": calibration_metrics(truths, probabilities),
    }


def score_breakdowns_by_key(
    rows: Sequence[Dict[str, Any]],
    key_name: str,
    *,
    score_key: str = "semantic_score",
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    keys = sorted({str(row.get(key_name)) for row in rows})
    for key in keys:
        subset = [row for row in rows if str(row.get(key_name)) == key]
        result[key] = score_breakdown(subset, score_key=score_key)
    return result


__all__ = [
    "CachedExtraction",
    "ExtractionCache",
    "availability_summary",
    "base_row",
    "binary_breakdown",
    "binary_metrics_for_rows",
    "bucket_counts",
    "example_label_to_y_true",
    "extraction_availability",
    "field_pair_metrics",
    "grouped_binary_breakdowns",
    "grouped_field_pair_metrics",
    "grouped_metrics",
    "is_available_row",
    "latency_summary",
    "metrics_overview",
    "misclassification_lists",
    "ocr_status_value",
    "score_breakdown",
    "score_breakdowns_by_key",
    "sorted_rows",
]
