"""Legacy heuristic detector evaluation for Stage 5 Milestone 6.

The legacy path is preserved exactly as the frozen repository baseline:

1. ``extract`` produces an :class:`ExtractionResult` (cached so every M6
   evaluator observes the same extraction for a benchmark example).
2. ``run_detection_pipeline(extraction, mime)`` runs the deterministic legacy
   detectors.
3. ``aggregate_risk(findings)`` produces the heuristic risk level/score.
4. An example is "flagged" when the aggregate risk level is ``medium``,
   ``high``, or ``critical`` (identical to ``app.services.evaluator``).

Image examples whose OCR did not run are reported as ``unavailable`` and are
excluded from binary metrics instead of being counted as benign or malicious.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.detectors import aggregate_risk, run_detection_pipeline
from app.final_evaluation.common import (
    ExtractionCache,
    availability_summary,
    base_row,
    bucket_counts,
    extraction_availability,
    latency_summary,
    metrics_overview,
    ocr_status_value,
    sorted_rows,
)
from app.schemas.models import RiskLevel

SYSTEM_NAME = "legacy_heuristic"
FLAGGED_RISK_LEVELS = frozenset(
    {
        RiskLevel.MEDIUM.value,
        RiskLevel.HIGH.value,
        RiskLevel.CRITICAL.value,
    }
)


def _risk_level_value(risk_level: Any) -> str:
    return getattr(risk_level, "value", str(risk_level))


def _risk_level_distribution(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        if row.get("analysis_status") != "complete":
            continue
        key = str(row.get("risk_level"))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def evaluate_legacy_heuristics(
    examples: Sequence[Any],
    cache: ExtractionCache,
    *,
    tracks: Optional[Sequence[str]] = None,
    pipeline: Callable[[Any, str], Any] = run_detection_pipeline,
    risk_aggregator: Callable[[Any], Any] = aggregate_risk,
) -> Dict[str, Any]:
    """Evaluate the legacy heuristic pipeline on the selected examples."""
    selected = sorted(
        (
            example
            for example in examples
            if tracks is None or example.track in tracks
        ),
        key=lambda example: example.example_id,
    )
    rows: List[Dict[str, Any]] = []
    for example in selected:
        cached = cache.get(example)
        analysis_status, unavailable_reason = extraction_availability(example, cached)
        extraction = cached.extraction if analysis_status == "complete" else None

        row = base_row(example)
        row.update(
            {
                "analysis_status": analysis_status,
                "unavailable_reason": unavailable_reason,
                "source_file_sha256_matches": bool(
                    cached.source_file_sha256_matches
                ),
                "extraction_ms": cached.extraction_ms,
                "extraction_method": (
                    extraction.method if extraction is not None else None
                ),
                "ocr_status": (
                    ocr_status_value(extraction) if extraction is not None else None
                ),
                "ocr_used": (
                    bool(extraction.ocr_used) if extraction is not None else None
                ),
                "segments_count": (
                    len(extraction.segments) if extraction is not None else None
                ),
                "predicted_flag": None,
                "risk_level": None,
                "risk_score": None,
                "finding_count": None,
                "heuristic_finding_count": None,
                "checks_performed": [],
                "checks_not_performed": [],
                "latency_ms": None,
                "total_ms": None,
            }
        )

        if analysis_status == "complete" and extraction is not None:
            started = time.perf_counter()
            try:
                findings, checks_done, checks_not = pipeline(
                    extraction, cached.mime or ""
                )
                risk_level, risk_score = risk_aggregator(findings)
            except Exception as exc:  # noqa: BLE001 - recorded as error row
                row["analysis_status"] = "error"
                row["unavailable_reason"] = (
                    f"legacy pipeline raised {type(exc).__name__}"
                )
            else:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                risk_value = _risk_level_value(risk_level)
                row.update(
                    {
                        "predicted_flag": 1 if risk_value in FLAGGED_RISK_LEVELS else 0,
                        "risk_level": risk_value,
                        "risk_score": float(risk_score),
                        "finding_count": len(findings),
                        "heuristic_finding_count": len(findings),
                        "checks_performed": list(checks_done),
                        "checks_not_performed": list(checks_not),
                        "latency_ms": latency_ms,
                        "total_ms": round(cached.extraction_ms + latency_ms, 3),
                    }
                )
        rows.append(row)

    rows = sorted_rows(rows)
    overview = metrics_overview(
        rows,
        group_keys=("track", "language", "source_format", "family"),
    )
    by_track_metrics = overview["by_track"]
    latency_by_track = {
        track: {
            "detection_ms": latency_summary(
                [row for row in rows if row.get("track") == track],
                key="latency_ms",
            ),
            "end_to_end_ms": latency_summary(
                [row for row in rows if row.get("track") == track],
                key="total_ms",
            ),
        }
        for track in sorted({str(row.get("track")) for row in rows})
    }
    error_rows = [row for row in rows if row.get("analysis_status") == "error"]
    summary: Dict[str, Any] = {
        "system": SYSTEM_NAME,
        "description": (
            "Frozen legacy deterministic heuristic pipeline evaluated through the "
            "same extraction cache as the other M6 systems. No legacy detector, "
            "threshold, or risk-aggregation rule was modified."
        ),
        "flagging_rule": (
            "predicted_flag=1 when legacy aggregate risk_level is one of "
            "medium/high/critical; predicted_flag=0 for benign/low. Matches "
            "app.services.evaluator.RISK_THRESHOLD_FOR_DETECTION."
        ),
        "tracks_evaluated": sorted({str(row.get("track")) for row in rows}),
        "metrics_overview": overview,
        "by_track_metrics": by_track_metrics,
        "availability": availability_summary(rows),
        "availability_by_track": bucket_counts(rows, "track"),
        "risk_level_distribution_overall": _risk_level_distribution(rows),
        "risk_level_distribution_by_track": {
            track: _risk_level_distribution(
                [row for row in rows if row.get("track") == track]
            )
            for track in sorted({str(row.get("track")) for row in rows})
        },
        "latency": {
            "detection_ms": latency_summary(rows, key="latency_ms"),
            "end_to_end_ms": latency_summary(rows, key="total_ms"),
            "by_track": latency_by_track,
            "notes": (
                "Detection latency covers legacy pipeline + risk aggregation only; "
                "end-to-end adds cached extraction time. Latency is host-specific."
            ),
        },
        "error_row_count": len(error_rows),
        "notes": [
            "All benchmark examples are synthetic_unreviewed (Stage 3 synthetic test split).",
            "Image/OCR examples without executed OCR are unavailable and excluded from metrics.",
            "Heuristic risk scores are not calibrated probabilities.",
        ],
    }
    return {"system": SYSTEM_NAME, "summary": summary, "predictions": rows}


__all__ = [
    "FLAGGED_RISK_LEVELS",
    "SYSTEM_NAME",
    "evaluate_legacy_heuristics",
]
