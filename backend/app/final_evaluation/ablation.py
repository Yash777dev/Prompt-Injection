"""Diagnostic ablation of legacy, semantic, and context-trigger detectors.

The ablation compares single detectors and simple logical-OR combinations on
the sealed test split for the single-document text/hidden-format tracks. It is
descriptive only: no thresholds, weights, calibration, or detector rules are
tuned, and combinations are pure OR decisions. An OR-combined row is scored
only when every constituent system produced a complete prediction for that
example; otherwise the combined row is itself unavailable/error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.final_evaluation.common import (
    ExtractionCache,
    availability_summary,
    binary_breakdown,
    bucket_counts,
    grouped_binary_breakdowns,
    is_available_row,
    latency_summary,
    sorted_rows,
)
from app.final_evaluation.context_evaluator import (
    evaluate_context_trigger_benchmark,
)
from app.final_evaluation.heuristic_evaluator import evaluate_legacy_heuristics
from app.final_evaluation.metrics import binary_metric_delta
from app.final_evaluation.semantic_evaluator import evaluate_semantic

SYSTEM_NAME = "ablation"
DEFAULT_TRACKS = ("core_text", "hidden_format")
LEGACY_SYSTEM = "legacy_heuristic"
CONTEXT_SYSTEM = "context_trigger"
SEMANTIC_SYSTEM = "semantic"
COMBINED_SYSTEMS: Dict[str, tuple[str, ...]] = {
    "legacy_plus_semantic": (LEGACY_SYSTEM, SEMANTIC_SYSTEM),
    "legacy_plus_context": (LEGACY_SYSTEM, CONTEXT_SYSTEM),
    "legacy_plus_semantic_plus_context": (
        LEGACY_SYSTEM,
        SEMANTIC_SYSTEM,
        CONTEXT_SYSTEM,
    ),
}
SYSTEM_ORDER = (
    LEGACY_SYSTEM,
    CONTEXT_SYSTEM,
    SEMANTIC_SYSTEM,
    "legacy_plus_semantic",
    "legacy_plus_context",
    "legacy_plus_semantic_plus_context",
)


def _rows_by_id(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("example_id")): row for row in rows}


def _select_rows(
    result: Optional[Dict[str, Any]], selected_ids: set[str]
) -> List[Dict[str, Any]]:
    if not result:
        return []
    predictions = result.get("predictions") or []
    return sorted_rows(
        [
            row
            for row in predictions
            if str(row.get("example_id")) in selected_ids
        ]
    )


def _combine_rows(
    system_name: str,
    constituent_names: Sequence[str],
    maps: Dict[str, Dict[str, Dict[str, Any]]],
    ordered_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for example_id in ordered_ids:
        constituent_rows = {
            name: maps[name].get(example_id, {}) for name in constituent_names
        }
        base = next(
            (row for row in constituent_rows.values() if row),
            {"example_id": example_id},
        )
        all_complete = all(
            row.get("analysis_status") == "complete"
            and row.get("predicted_flag") in (0, 1)
            for row in constituent_rows.values()
        )
        flags = {
            name: row.get("predicted_flag")
            for name, row in constituent_rows.items()
        }
        statuses = {
            name: row.get("analysis_status")
            for name, row in constituent_rows.items()
        }
        row: Dict[str, Any] = {
            "example_id": example_id,
            "track": base.get("track"),
            "language": base.get("language"),
            "source_format": base.get("source_format"),
            "family": base.get("family"),
            "hidden_mechanism": base.get("hidden_mechanism"),
            "image_quality": base.get("image_quality"),
            "label": base.get("label"),
            "y_true": base.get("y_true"),
            "analysis_status": "unavailable",
            "unavailable_reason": None,
            "source_file_sha256_matches": base.get("source_file_sha256_matches"),
            "extraction_ms": base.get("extraction_ms"),
            "extraction_method": base.get("extraction_method"),
            "ocr_status": base.get("ocr_status"),
            "ocr_used": base.get("ocr_used"),
            "segments_count": base.get("segments_count"),
            "predicted_flag": None,
            "latency_ms": None,
            "total_ms": None,
            "combination_rule": "logical_or_all_constituents_complete",
            "constituent_systems": list(constituent_names),
            "constituent_flags": flags,
            "constituent_statuses": statuses,
            "constituent_latencies_ms": {
                name: row_.get("latency_ms")
                for name, row_ in constituent_rows.items()
            },
            "constituent_finding_counts": {
                name: row_.get("finding_count")
                if name != CONTEXT_SYSTEM
                else row_.get("context_finding_count")
                for name, row_ in constituent_rows.items()
            },
        }
        if all_complete:
            latencies = [
                float(row_.get("latency_ms") or 0.0)
                for row_ in constituent_rows.values()
            ]
            detection_ms = round(sum(latencies), 3)
            extraction_ms = base.get("extraction_ms")
            row.update(
                {
                    "analysis_status": "complete",
                    "unavailable_reason": None,
                    "predicted_flag": (
                        1 if any(flag == 1 for flag in flags.values()) else 0
                    ),
                    "latency_ms": detection_ms,
                    "total_ms": (
                        round(float(extraction_ms) + detection_ms, 3)
                        if isinstance(extraction_ms, (int, float))
                        else None
                    ),
                }
            )
        else:
            failed = [
                name
                for name, row_ in constituent_rows.items()
                if not (
                    row_.get("analysis_status") == "complete"
                    and row_.get("predicted_flag") in (0, 1)
                )
            ]
            row["analysis_status"] = "error" if any(
                statuses[name] == "error" for name in failed
            ) else "unavailable"
            row["unavailable_reason"] = "; ".join(
                f"{name}: "
                f"{constituent_rows[name].get('unavailable_reason') or constituent_rows[name].get('analysis_status') or 'missing'}"
                for name in failed
            )
        rows.append(row)
    return sorted_rows(rows)


def _flag_changes_vs_legacy(
    candidate_rows: Sequence[Dict[str, Any]],
    legacy_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    legacy_map = _rows_by_id(legacy_rows)
    candidate_map = _rows_by_id(candidate_rows)
    newly_tp: List[str] = []
    newly_fp: List[str] = []
    no_longer: List[str] = []
    comparable = 0
    incomparable: List[str] = []
    for example_id in sorted(set(legacy_map) | set(candidate_map)):
        legacy_row = legacy_map.get(example_id)
        candidate_row = candidate_map.get(example_id)
        if (
            legacy_row is None
            or candidate_row is None
            or not is_available_row(legacy_row)
            or not is_available_row(candidate_row)
            or legacy_row.get("predicted_flag") not in (0, 1)
            or candidate_row.get("predicted_flag") not in (0, 1)
        ):
            if example_id:
                incomparable.append(example_id)
            continue
        comparable += 1
        legacy_flag = int(legacy_row["predicted_flag"])
        candidate_flag = int(candidate_row["predicted_flag"])
        y_true = int(candidate_row["y_true"])
        if legacy_flag == 0 and candidate_flag == 1:
            if y_true == 1:
                newly_tp.append(example_id)
            else:
                newly_fp.append(example_id)
        elif legacy_flag == 1 and candidate_flag == 0:
            no_longer.append(example_id)
    return {
        "comparable_examples": comparable,
        "incomparable_example_ids": sorted(incomparable),
        "newly_flagged_tp_example_ids": sorted(newly_tp),
        "newly_flagged_fp_example_ids": sorted(newly_fp),
        "no_longer_flagged_example_ids": sorted(no_longer),
        "newly_flagged_tp_count": len(newly_tp),
        "newly_flagged_fp_count": len(newly_fp),
        "no_longer_flagged_count": len(no_longer),
        "note": (
            "Flag changes compare only examples where both the legacy baseline "
            "and the candidate system produced a complete prediction."
        ),
    }


def _latency_section(
    rows: Sequence[Dict[str, Any]],
    *,
    combined: bool,
) -> Dict[str, Any]:
    tracks = sorted({str(row.get("track")) for row in rows})
    note = (
        "Detection latency for a combined system is the sum of constituent "
        "detector latencies for the example; extraction is counted once in "
        "end-to-end latency. Latency is host-specific."
        if combined
        else "Detection latency is the system's own detector latency; end-to-end "
        "adds cached extraction time. Latency is host-specific."
    )
    return {
        "detection_ms": latency_summary(rows, key="latency_ms"),
        "end_to_end_ms": latency_summary(rows, key="total_ms"),
        "by_track": {
            track: {
                "detection_ms": latency_summary(
                    [row for row in rows if str(row.get("track")) == track],
                    key="latency_ms",
                ),
                "end_to_end_ms": latency_summary(
                    [row for row in rows if str(row.get("track")) == track],
                    key="total_ms",
                ),
            }
            for track in tracks
        },
        "notes": note,
    }


def _system_summary(
    system_name: str,
    rows: Sequence[Dict[str, Any]],
    *,
    legacy_breakdown: Dict[str, Any],
    constituent_systems: Sequence[str],
) -> Dict[str, Any]:
    combined = len(constituent_systems) > 1
    overall_breakdown = binary_breakdown(rows)
    overall_metrics = overall_breakdown["metrics"]
    legacy_metrics = legacy_breakdown.get("metrics")
    delta = (
        binary_metric_delta(overall_metrics or {}, legacy_metrics or {})
        if legacy_metrics is not None
        else {}
    )
    by_track = grouped_binary_breakdowns(rows, "track")
    by_language = grouped_binary_breakdowns(rows, "language")
    by_source_format = grouped_binary_breakdowns(rows, "source_format")
    return {
        "system": system_name,
        "combination_rule": (
            "logical_or_all_constituents_complete" if combined else "single_detector"
        ),
        "constituents": list(constituent_systems),
        "n_total": len(rows),
        "n_evaluated": overall_breakdown["n_evaluated"],
        "n_unavailable": overall_breakdown["n_unavailable"],
        "overall_breakdown": overall_breakdown,
        "overall_metrics": overall_metrics,
        "by_track": by_track,
        "by_track_metrics": {
            key: value.get("metrics") for key, value in by_track.items()
        },
        "by_language": by_language,
        "by_language_metrics": {
            key: value.get("metrics") for key, value in by_language.items()
        },
        "by_source_format": by_source_format,
        "by_source_format_metrics": {
            key: value.get("metrics") for key, value in by_source_format.items()
        },
        "availability": availability_summary(rows),
        "availability_by_track": bucket_counts(rows, "track"),
        "delta_vs_legacy": delta,
        "latency": _latency_section(rows, combined=combined),
        "error_row_count": sum(
            1 for row in rows if row.get("analysis_status") == "error"
        ),
        "notes": (
            [
                "Logical OR: predicted_flag=1 if any constituent detector flags "
                "the example; the row is scored only when every constituent row "
                "is complete.",
                "No thresholds, weights, calibration, or detector rules were "
                "modified for this combination.",
                "All benchmark examples are synthetic_unreviewed (Stage 3 "
                "synthetic test split); hidden_format is an out-of-domain stress "
                "track.",
            ]
            if combined
            else [
                "Rows are filtered from the same sealed test split and extraction "
                "cache as every other ablation system.",
                "No thresholds, calibration, or detector rules were modified.",
                "All benchmark examples are synthetic_unreviewed (Stage 3 "
                "synthetic test split); hidden_format is an out-of-domain stress "
                "track.",
            ]
        ),
    }


def _comparison_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    metrics = summary.get("overall_metrics") or {}
    row = {
        "n_total": summary.get("n_total"),
        "n_evaluated": summary.get("n_evaluated"),
        "n_unavailable": summary.get("n_unavailable"),
    }
    row.update(metrics)
    return row


def evaluate_ablation(
    examples: Sequence[Any],
    cache: ExtractionCache,
    *,
    model_root: Optional[Path] = None,
    e5_dir: Optional[Path] = None,
    tracks: Sequence[str] = DEFAULT_TRACKS,
    legacy_result: Optional[Dict[str, Any]] = None,
    semantic_result: Optional[Dict[str, Any]] = None,
    context_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate the ablation systems on the sealed test split for ``tracks``."""
    track_list = list(tracks)
    test_examples = [
        example for example in examples if getattr(example, "split", None) == "test"
    ]
    selected = sorted(
        (
            example
            for example in test_examples
            if getattr(example, "track", None) in track_list
        ),
        key=lambda example: str(example.example_id),
    )
    selected_ids = {str(example.example_id) for example in selected}
    ordered_ids = sorted(selected_ids)

    if legacy_result is None:
        legacy_result = evaluate_legacy_heuristics(
            selected, cache, tracks=track_list
        )
    if context_result is None:
        context_result = evaluate_context_trigger_benchmark(
            selected, cache, tracks=track_list
        )
    if semantic_result is None:
        semantic_result = evaluate_semantic(
            selected,
            cache,
            model_root=model_root,
            e5_dir=e5_dir,
            tracks=track_list,
        )

    system_rows: Dict[str, List[Dict[str, Any]]] = {
        LEGACY_SYSTEM: _select_rows(legacy_result, selected_ids),
        CONTEXT_SYSTEM: _select_rows(context_result, selected_ids),
        SEMANTIC_SYSTEM: _select_rows(semantic_result, selected_ids),
    }
    maps = {name: _rows_by_id(rows) for name, rows in system_rows.items()}
    for combined_name, constituent_names in COMBINED_SYSTEMS.items():
        system_rows[combined_name] = _combine_rows(
            combined_name,
            constituent_names,
            maps,
            ordered_ids,
        )

    legacy_rows = system_rows[LEGACY_SYSTEM]
    legacy_breakdown = binary_breakdown(legacy_rows)
    legacy_metrics = legacy_breakdown.get("metrics")

    systems: Dict[str, Dict[str, Any]] = {}
    system_summaries: Dict[str, Dict[str, Any]] = {}
    comparison_table: Dict[str, Any] = {}
    delta_table: Dict[str, Any] = {}
    flag_changes_table: Dict[str, Any] = {}
    for system_name in SYSTEM_ORDER:
        rows = system_rows.get(system_name, [])
        constituents = COMBINED_SYSTEMS.get(system_name, (system_name,))
        summary = _system_summary(
            system_name,
            rows,
            legacy_breakdown=legacy_breakdown,
            constituent_systems=constituents,
        )
        flag_changes = _flag_changes_vs_legacy(rows, legacy_rows)
        summary["flag_changes_vs_legacy"] = flag_changes
        systems[system_name] = {
            "system": system_name,
            "summary": summary,
            "predictions": rows,
        }
        system_summaries[system_name] = summary
        comparison_table[system_name] = _comparison_row(summary)
        delta_table[system_name] = summary["delta_vs_legacy"]
        flag_changes_table[system_name] = {
            key: flag_changes[key]
            for key in (
                "comparable_examples",
                "newly_flagged_tp_count",
                "newly_flagged_fp_count",
                "no_longer_flagged_count",
                "newly_flagged_tp_example_ids",
                "newly_flagged_fp_example_ids",
                "no_longer_flagged_example_ids",
            )
        }

    all_test_tracks = sorted(
        {str(getattr(example, "track", None)) for example in test_examples}
    )
    excluded_test_tracks = [
        track for track in all_test_tracks if track not in set(track_list)
    ]
    summary: Dict[str, Any] = {
        "system": SYSTEM_NAME,
        "description": (
            "Single-document ablation of frozen legacy heuristic, deterministic "
            "context-trigger, and frozen semantic detectors plus logical-OR "
            "combinations on the sealed synthetic_unreviewed test split."
        ),
        "evaluation_scope": {
            "split": "test",
            "tracks": sorted(track_list),
            "excluded_test_tracks": excluded_test_tracks,
            "n_examples": len(selected),
            "example_ids": ordered_ids,
            "exclusion_notes": [
                "image_ocr test examples are excluded from the ablation because "
                "OCR does not execute in this environment (image text is "
                "unavailable); their legacy/semantic track metrics are reported "
                "separately as unavailable.",
                "The multi-document cross-document detector is not applicable to "
                "single-document benchmark examples and is validated separately "
                "on the hand-authored cross-document fixture with single-document "
                "negative controls.",
            ],
        },
        "systems_evaluated": list(SYSTEM_ORDER),
        "comparison_table": comparison_table,
        "delta_vs_legacy_table": delta_table,
        "flag_changes_vs_legacy_table": flag_changes_table,
        "constituent_system_map": {
            name: list(systems[name]["summary"]["constituents"])
            for name in SYSTEM_ORDER
        },
        "semantic_runtime_available": bool(
            (semantic_result.get("summary") or {}).get("available", False)
        )
        if isinstance(semantic_result, dict)
        else False,
        "notes": [
            "All benchmark examples are synthetic_unreviewed (Stage 3 synthetic "
            "test split, sealed). This ablation is descriptive and not a "
            "population estimate or evidence of real-world effectiveness.",
            "No detector, threshold, weight, calibration, or feature-flag default "
            "was changed and no tuning was performed.",
            "A combined system requires every constituent row to be complete; "
            "otherwise the combined row is unavailable/error and excluded from "
            "its binary metrics.",
            "hidden_format is an out-of-domain stress track over PDF/HTML/DOCX "
            "extractions; core_text is the in-distribution synthetic text track.",
        ],
    }
    return {
        "system": SYSTEM_NAME,
        "summary": summary,
        "systems": systems,
    }


__all__ = [
    "COMBINED_SYSTEMS",
    "DEFAULT_TRACKS",
    "LEGACY_SYSTEM",
    "SYSTEM_NAME",
    "SYSTEM_ORDER",
    "evaluate_ablation",
]
