"""Frozen Stage 4 semantic detector evaluation for Stage 5 Milestone 6.

The semantic evaluator runs the frozen Stage 4 E5-O4 embedding pipeline, L2
logistic-regression classifier, and global Platt calibrator *only* through the
existing verified runtime loader/detector contracts:

* no retraining, fine-tuning, recalibration, or threshold changes;
* the frozen manifest threshold (``0.8525644089349051``) is used verbatim;
* each benchmark example's score is the maximum calibrated chunk probability
  reported by ``SemanticDetector.detect``;
* an example is flagged when that score is greater than or equal to the frozen
  threshold (identical to the detector's own chunk decision rule);
* image/OCR examples without executed OCR remain ``unavailable`` and excluded
  from binary metrics rather than being counted as benign or malicious;
* the 400 ``core_text`` sealed test predictions are compared against the frozen
  Stage 4 ``artifacts/test_predictions.jsonl`` artifact to verify reproduction;
* ``hidden_format`` and ``image_ocr`` metrics are explicitly out-of-domain /
  unavailable and are reported separately.

All benchmark examples are synthetic_unreviewed; no metric here is a claim of
real-world effectiveness.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.final_evaluation.common import (
    ExtractionCache,
    availability_summary,
    base_row,
    bucket_counts,
    extraction_availability,
    is_available_row,
    latency_summary,
    metrics_overview,
    ocr_status_value,
    score_breakdown,
    score_breakdowns_by_key,
    sorted_rows,
)
from app.final_evaluation.fixtures import relative_path_string, sha256_file
from app.runtime import (
    RuntimeConfig,
    RuntimeFeatureFlags,
    SemanticDetector,
    SemanticRuntimeLoader,
)
from app.semantic import constants as semantic_constants

SYSTEM_NAME = "semantic"
DEFAULT_TRACKS = ("core_text", "hidden_format", "image_ocr")
REPRODUCTION_PROBABILITY_TOLERANCE = 1e-9


def _enum_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _availability_dict(availability: Any) -> Optional[Dict[str, Any]]:
    if availability is None:
        return None
    try:
        dump = getattr(availability, "model_dump", None)
        if callable(dump):
            return dump(mode="json")
    except Exception:  # noqa: BLE001 - availability reports must not crash
        pass
    if isinstance(availability, dict):
        return dict(availability)
    fields = (
        "state",
        "available",
        "enabled",
        "reason",
        "message",
        "model_id",
        "model_revision",
        "artifact_key",
        "artifact_filename",
        "artifact_sha256",
        "manifest_sha256",
        "classifier_sha256",
        "calibrator_sha256",
        "threshold",
        "cached",
        "checked_at_utc",
        "loaded_at_utc",
    )
    result: Dict[str, Any] = {}
    for field in fields:
        if hasattr(availability, field):
            value = getattr(availability, field)
            result[field] = _enum_value(value) if field in ("state", "reason") else value
    return result


def _runtime_identity(
    runtime: Any,
    availability: Any,
    *,
    model_root: Optional[Path],
    e5_dir: Optional[Path],
    max_length: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    if runtime is None:
        return None
    manifest = getattr(runtime, "manifest", None)
    manifest = manifest if isinstance(manifest, dict) else {}
    model_section = manifest.get("model")
    model_section = model_section if isinstance(model_section, dict) else {}
    selected_config = manifest.get("selected_config")
    selected_config = (
        dict(selected_config) if isinstance(selected_config, dict) else None
    )
    threshold = getattr(runtime, "threshold", None)
    if threshold is None:
        threshold = getattr(availability, "threshold", None)
    effective_max_length = max_length
    if effective_max_length is None:
        effective_max_length = getattr(runtime, "max_length", None)
    runtime_model_root = getattr(runtime, "model_root", None) or model_root
    runtime_e5_dir = getattr(runtime, "e5_dir", None) or e5_dir
    return {
        "model_id": str(
            model_section.get("model_id")
            or getattr(availability, "model_id", None)
            or semantic_constants.MODEL_ID
        ),
        "model_revision": str(
            model_section.get("model_revision")
            or getattr(availability, "model_revision", None)
            or semantic_constants.MODEL_REVISION
        ),
        "artifact_key": getattr(runtime, "artifact_key", None)
        or getattr(availability, "artifact_key", None),
        "artifact_filename": getattr(runtime, "artifact_filename", None)
        or getattr(availability, "artifact_filename", None),
        "artifact_sha256": getattr(runtime, "artifact_sha256", None)
        or getattr(availability, "artifact_sha256", None),
        "manifest_sha256": getattr(runtime, "manifest_sha256", None)
        or getattr(availability, "manifest_sha256", None),
        "classifier_sha256": getattr(runtime, "classifier_sha256", None)
        or getattr(availability, "classifier_sha256", None),
        "calibrator_sha256": getattr(runtime, "calibrator_sha256", None)
        or getattr(availability, "calibrator_sha256", None),
        "threshold": float(threshold) if threshold is not None else None,
        "prefix": getattr(runtime, "prefix", None),
        "prefix_value": getattr(runtime, "prefix_value", None),
        "pooling": getattr(runtime, "pooling", None),
        "max_length": (
            int(effective_max_length) if effective_max_length is not None else None
        ),
        "selected_config": selected_config,
        "model_root": (
            relative_path_string(Path(runtime_model_root))
            if runtime_model_root is not None
            else None
        ),
        "e5_assets_directory_label": (
            relative_path_string(Path(runtime_e5_dir))
            if runtime_e5_dir is not None
            else None
        ),
    }


def _frozen_reproduction_check(
    rows: Sequence[Dict[str, Any]],
    model_root: Optional[Path],
    threshold: Optional[float],
) -> Dict[str, Any]:
    """Compare core_text test outputs against frozen Stage 4 predictions."""
    base: Dict[str, Any] = {
        "available": False,
        "reproduced": False,
        "reason": None,
        "tolerance": REPRODUCTION_PROBABILITY_TOLERANCE,
    }
    if model_root is None:
        base["reason"] = "model_root was not provided"
        return base
    predictions_path = (
        Path(model_root) / "artifacts" / "test_predictions.jsonl"
    )
    base["frozen_predictions_path"] = relative_path_string(predictions_path)
    if not predictions_path.is_file():
        base["reason"] = "frozen test_predictions.jsonl artifact was not found"
        return base
    try:
        frozen_rows: Dict[str, Dict[str, Any]] = {}
        with predictions_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                example_id = str(item.get("example_id"))
                frozen_rows[example_id] = item
    except Exception as exc:  # noqa: BLE001 - report unavailable, do not crash
        base["reason"] = f"frozen predictions could not be read: {type(exc).__name__}"
        return base
    if not frozen_rows:
        base["reason"] = "frozen predictions artifact is empty"
        return base

    evaluated_core = {
        str(row.get("example_id")): row
        for row in rows
        if row.get("track") == "core_text"
        and is_available_row(row)
        and row.get("semantic_score") is not None
        and row.get("predicted_flag") in (0, 1)
    }
    frozen_ids = set(frozen_rows)
    evaluated_ids = set(evaluated_core)
    missing_from_evaluation = sorted(frozen_ids - evaluated_ids)
    extra_evaluated_core_ids = sorted(evaluated_ids - frozen_ids)

    diffs: List[float] = []
    flag_mismatch_ids: List[str] = []
    for example_id in sorted(frozen_ids & evaluated_ids):
        frozen = frozen_rows[example_id]
        row = evaluated_core[example_id]
        frozen_probability = float(frozen["calibrated_probability"])
        diff = abs(float(row["semantic_score"]) - frozen_probability)
        diffs.append(diff)
        frozen_flag = 1 if bool(frozen.get("predicted_malicious")) else 0
        if frozen_flag != int(row["predicted_flag"]):
            flag_mismatch_ids.append(example_id)

    frozen_threshold_values = sorted(
        {
            float(item["primary_threshold"])
            for item in frozen_rows.values()
            if item.get("primary_threshold") is not None
        }
    )
    threshold_matches = bool(frozen_threshold_values) and threshold is not None and all(
        abs(value - float(threshold)) <= 1e-12 for value in frozen_threshold_values
    )
    max_diff = max(diffs) if diffs else None
    mean_diff = (sum(diffs) / len(diffs)) if diffs else None
    probability_mismatch_count = sum(
        1 for diff in diffs if diff > REPRODUCTION_PROBABILITY_TOLERANCE
    )
    reproduced = bool(
        not missing_from_evaluation
        and len(diffs) == len(frozen_rows)
        and max_diff is not None
        and max_diff <= REPRODUCTION_PROBABILITY_TOLERANCE
        and not flag_mismatch_ids
        and threshold_matches
    )
    base.update(
        {
            "available": True,
            "frozen_predictions_sha256": sha256_file(predictions_path),
            "frozen_rows": len(frozen_rows),
            "evaluated_core_text_rows": len(evaluated_core),
            "compared_rows": len(diffs),
            "missing_from_evaluation_count": len(missing_from_evaluation),
            "missing_from_evaluation_preview": missing_from_evaluation[:20],
            "extra_evaluated_core_ids_count": len(extra_evaluated_core_ids),
            "extra_evaluated_core_ids_preview": extra_evaluated_core_ids[:20],
            "max_abs_probability_diff": (
                round(max_diff, 15) if max_diff is not None else None
            ),
            "mean_abs_probability_diff": (
                round(mean_diff, 15) if mean_diff is not None else None
            ),
            "probability_mismatch_count": probability_mismatch_count,
            "flag_mismatch_count": len(flag_mismatch_ids),
            "flag_mismatch_example_ids_preview": flag_mismatch_ids[:20],
            "frozen_thresholds": frozen_threshold_values,
            "runtime_threshold": threshold,
            "threshold_matches_frozen": threshold_matches,
            "reproduced": reproduced,
        }
    )
    return base


def _chunk_statistics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    scored_rows = [
        row
        for row in rows
        if is_available_row(row) and row.get("chunk_count") is not None
    ]
    chunk_counts = [int(row["chunk_count"]) for row in scored_rows]
    total_chunks = sum(chunk_counts)
    flagged_chunks = sum(int(row.get("flagged_chunk_count") or 0) for row in scored_rows)
    fallback_chunks = sum(
        int(row.get("normalization_fallback_chunk_count") or 0) for row in scored_rows
    )
    skipped_entries = sum(int(row.get("skipped_content_count") or 0) for row in scored_rows)
    return {
        "evaluated_examples_with_chunk_accounting": len(scored_rows),
        "total_chunks_scored": total_chunks,
        "total_flagged_chunks": flagged_chunks,
        "total_normalization_fallback_chunks": fallback_chunks,
        "total_skipped_content_entries": skipped_entries,
        "examples_with_multiple_chunks": sum(1 for count in chunk_counts if count > 1),
        "max_chunks_per_example": max(chunk_counts) if chunk_counts else None,
        "mean_chunks_per_evaluated_example": (
            round(total_chunks / len(chunk_counts), 4) if chunk_counts else None
        ),
        "truncated_examples": sum(1 for row in rows if row.get("truncated") is True),
        "notes": (
            "Chunk accounting covers evaluated rows only. A chunk can score below "
            "threshold while another chunk from the same segment scores above it; "
            "the example score is the maximum calibrated chunk probability."
        ),
    }


def _latency_section(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tracks = sorted({str(row.get("track")) for row in rows})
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
        "notes": (
            "Detection latency covers SemanticDetector.detect only; model verification/"
            "loading occurs once before the loop and is excluded. End-to-end adds cached "
            "extraction time. The first detect call includes ONNX runtime warm-up and "
            "loads the tokenizer inside the detector, so max/p95 may reflect warm-up. "
            "Latency is host-specific."
        ),
    }


def _build_summary(
    *,
    rows: List[Dict[str, Any]],
    tracks: Sequence[str],
    availability: Any,
    available: bool,
    unavailable_reason: Optional[str],
    runtime_identity: Optional[Dict[str, Any]],
    threshold: Optional[float],
    model_root: Optional[Path],
    e5_dir: Optional[Path],
    frozen_reproduction: Optional[Dict[str, Any]] = None,
    runtime_error_type: Optional[str] = None,
) -> Dict[str, Any]:
    overview = metrics_overview(
        rows, group_keys=("track", "language", "source_format", "family")
    )
    unavailable_rows = [
        row for row in rows if row.get("analysis_status") != "complete"
    ]
    error_rows = [row for row in rows if row.get("analysis_status") == "error"]
    if frozen_reproduction is None:
        frozen_reproduction = _frozen_reproduction_check(rows, model_root, threshold)
    notes = [
        "All benchmark examples are synthetic_unreviewed (Stage 3 synthetic test split).",
        "Scores are frozen Stage 4 Platt-calibrated probabilities; the frozen threshold "
        "is used verbatim and no recalibration or threshold selection is performed.",
        "core_text metrics describe the in-distribution synthetic test split; "
        "hidden_format metrics are an out-of-domain stress test and image_ocr metrics "
        "are unavailable when OCR did not execute.",
        "Image/OCR examples without executed OCR are unavailable and excluded from "
        "binary metrics; they are never counted as benign or malicious.",
        "The semantic probability is separate from the legacy heuristic risk score and "
        "is never combined into it.",
    ]
    if not available:
        notes.insert(
            0,
            "The semantic runtime was not available; no semantic prediction was made "
            "and every selected example is marked unavailable.",
        )
    return {
        "system": SYSTEM_NAME,
        "description": (
            "Frozen Stage 4 semantic detector evaluated through the verified "
            "SemanticRuntimeLoader and SemanticDetector contract on the sealed test "
            "split, read-only, without training/tuning/threshold changes."
        ),
        "available": bool(available),
        "unavailable_reason": unavailable_reason,
        "runtime_error_type": runtime_error_type,
        "runtime_availability": _availability_dict(availability),
        "model_identity": runtime_identity,
        "threshold": threshold,
        "tracks_evaluated": sorted({str(row.get("track")) for row in rows}),
        "metrics_overview": overview,
        "by_track_metrics": overview["by_track"],
        "score_breakdown": {
            "overall": score_breakdown(rows),
            "by_track": score_breakdowns_by_key(rows, "track"),
            "by_language": score_breakdowns_by_key(rows, "language"),
            "by_source_format": score_breakdowns_by_key(rows, "source_format"),
            "notes": (
                "Ranking metrics (ROC-AUC, average precision) and descriptive calibration "
                "(Brier, log loss, ECE, reliability bins) use the continuous max-chunk "
                "calibrated probability; they are reported for completeness and do not "
                "change the frozen threshold decision."
            ),
        },
        "availability": availability_summary(rows),
        "availability_by_track": bucket_counts(rows, "track"),
        "chunk_statistics": _chunk_statistics(rows),
        "latency": _latency_section(rows),
        "frozen_reproduction_check": frozen_reproduction,
        "error_row_count": len(error_rows),
        "unavailable_row_count": len(unavailable_rows),
        "notes": notes,
    }


def _mark_unavailable_rows(
    selected: Sequence[Any],
    cache: ExtractionCache,
    *,
    reason: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for example in selected:
        cached = cache.get(example)
        status, extraction_reason = extraction_availability(example, cached)
        extraction = cached.extraction if status == "complete" else None
        row = base_row(example)
        row.update(
            {
                "analysis_status": "unavailable",
                "unavailable_reason": reason,
                "extraction_status": status,
                "extraction_unavailable_reason": extraction_reason,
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
                "semantic_score": None,
                "semantic_probability": None,
                "semantic_threshold": None,
                "detection_state": None,
                "detection_completed": None,
                "detection_error_code": "runtime_unavailable",
                "finding_count": None,
                "chunk_count": None,
                "flagged_chunk_count": None,
                "skipped_content_count": None,
                "truncated": None,
                "normalization_fallback_chunk_count": None,
                "max_chunk_probability": None,
                "latency_ms": None,
                "total_ms": None,
            }
        )
        rows.append(row)
    return sorted_rows(rows)


def evaluate_semantic(
    examples: Sequence[Any],
    cache: ExtractionCache,
    *,
    model_root: Optional[Path] = None,
    e5_dir: Optional[Path] = None,
    tracks: Optional[Sequence[str]] = DEFAULT_TRACKS,
    config: Optional[RuntimeConfig] = None,
    loader: Optional[Any] = None,
    detector: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate the frozen semantic detector on the selected benchmark examples."""
    selected = sorted(
        (
            example
            for example in examples
            if tracks is None or example.track in tracks
        ),
        key=lambda example: example.example_id,
    )
    owns_loader = False
    runtime_error_type: Optional[str] = None
    availability: Any = None
    if detector is None:
        if config is None:
            config = RuntimeConfig(
                feature_flags=RuntimeFeatureFlags(semantic_detection=True),
                semantic_model_root=(
                    Path(model_root) if model_root is not None else None
                ),
                semantic_e5_dir=Path(e5_dir) if e5_dir is not None else None,
            )
        if loader is None:
            loader = SemanticRuntimeLoader(config)
            owns_loader = True
        detector = SemanticDetector(config=config, loader=loader)
    elif loader is None:
        loader = getattr(detector, "loader", None)

    try:
        try:
            if loader is not None and hasattr(loader, "load"):
                availability = loader.load()
            elif hasattr(detector, "status"):
                availability = detector.status()
        except Exception as exc:  # noqa: BLE001 - report unavailable, never crash
            availability = None
            runtime_error_type = type(exc).__name__

        state_value = _enum_value(getattr(availability, "state", None))
        available = bool(getattr(availability, "available", False)) and (
            state_value == "available"
        )
        if runtime_error_type is not None:
            available = False

        if not available:
            reason_value = _enum_value(getattr(availability, "reason", None))
            reason_label = reason_value or runtime_error_type or "unavailable"
            rows = _mark_unavailable_rows(
                selected,
                cache,
                reason=f"semantic runtime unavailable ({reason_label})",
            )
            threshold = getattr(availability, "threshold", None)
            threshold_value = float(threshold) if threshold is not None else None
            summary = _build_summary(
                rows=rows,
                tracks=tracks or (),
                availability=availability,
                available=False,
                unavailable_reason=reason_label,
                runtime_identity=None,
                threshold=threshold_value,
                model_root=model_root,
                e5_dir=e5_dir,
                frozen_reproduction={
                    "available": False,
                    "reproduced": False,
                    "reason": (
                        "semantic runtime unavailable ("
                        f"{reason_label}); frozen predictions were not reproduced"
                    ),
                },
                runtime_error_type=runtime_error_type,
            )
            return {"system": SYSTEM_NAME, "summary": summary, "predictions": rows}

        runtime = getattr(loader, "runtime", None) if loader is not None else None
        if runtime is None and hasattr(loader, "get_runtime"):
            try:
                runtime = loader.get_runtime()
            except Exception:  # noqa: BLE001
                runtime = None
        identity = _runtime_identity(
            runtime,
            availability,
            model_root=Path(model_root) if model_root is not None else None,
            e5_dir=Path(e5_dir) if e5_dir is not None else None,
        )
        threshold = identity.get("threshold") if identity else None
        if threshold is None:
            candidate = getattr(availability, "threshold", None)
            threshold = float(candidate) if candidate is not None else None
        threshold = float(threshold) if threshold is not None else None

        rows: List[Dict[str, Any]] = []
        for example in selected:
            cached = cache.get(example)
            analysis_status, unavailable_reason = extraction_availability(
                example, cached
            )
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
                    "semantic_score": None,
                    "semantic_probability": None,
                    "semantic_threshold": threshold,
                    "detection_state": None,
                    "detection_completed": None,
                    "detection_error_code": None,
                    "finding_count": None,
                    "chunk_count": None,
                    "flagged_chunk_count": None,
                    "skipped_content_count": None,
                    "truncated": None,
                    "normalization_fallback_chunk_count": None,
                    "max_chunk_probability": None,
                    "latency_ms": None,
                    "total_ms": None,
                }
            )
            if analysis_status == "complete" and extraction is not None:
                started = time.perf_counter()
                try:
                    result = detector.detect(extraction)
                except Exception as exc:  # noqa: BLE001 - recorded as error row
                    latency_ms = round(
                        (time.perf_counter() - started) * 1000.0, 3
                    )
                    row.update(
                        {
                            "analysis_status": "error",
                            "unavailable_reason": (
                                f"semantic detector raised {type(exc).__name__}"
                            ),
                            "detection_state": "error",
                            "detection_completed": False,
                            "detection_error_code": "detector_exception",
                            "latency_ms": latency_ms,
                            "total_ms": round(
                                cached.extraction_ms + latency_ms, 3
                            ),
                        }
                    )
                else:
                    latency_ms = round(
                        (time.perf_counter() - started) * 1000.0, 3
                    )
                    state_value = _enum_value(getattr(result, "state", None))
                    chunk_scores = list(getattr(result, "chunk_scores", None) or [])
                    result_identity = getattr(result, "model_identity", None)
                    if isinstance(result_identity, dict) and identity is None:
                        identity = dict(result_identity)
                    if (
                        isinstance(result_identity, dict)
                        and result_identity.get("threshold") is not None
                    ):
                        row["semantic_threshold"] = float(
                            result_identity["threshold"]
                        )
                    row.update(
                        {
                            "detection_state": state_value,
                            "detection_completed": bool(
                                getattr(result, "completed", False)
                            ),
                            "detection_error_code": getattr(
                                result, "error_code", None
                            ),
                            "finding_count": len(
                                getattr(result, "findings", None) or []
                            ),
                            "chunk_count": len(chunk_scores),
                            "flagged_chunk_count": sum(
                                1 for chunk in chunk_scores if chunk.get("flagged")
                            ),
                            "skipped_content_count": len(
                                getattr(result, "skipped_content", None) or []
                            ),
                            "truncated": bool(getattr(result, "truncated", False)),
                            "normalization_fallback_chunk_count": sum(
                                1
                                for chunk in chunk_scores
                                if chunk.get("normalization_fallback_used")
                            ),
                            "latency_ms": latency_ms,
                            "total_ms": round(cached.extraction_ms + latency_ms, 3),
                        }
                    )
                    if bool(getattr(result, "available", False)) and bool(
                        getattr(result, "completed", False)
                    ):
                        scores = [
                            float(chunk["calibrated_probability"])
                            for chunk in chunk_scores
                            if chunk.get("calibrated_probability") is not None
                        ]
                        if scores and threshold is not None:
                            score = max(scores)
                            row.update(
                                {
                                    "semantic_score": score,
                                    "semantic_probability": score,
                                    "max_chunk_probability": score,
                                    "predicted_flag": (
                                        1 if score >= threshold else 0
                                    ),
                                }
                            )
                        else:
                            row["analysis_status"] = "unavailable"
                            row["unavailable_reason"] = (
                                "semantic detector scored no chunks"
                                if threshold is not None
                                else "semantic threshold unavailable"
                            )
                    else:
                        row["analysis_status"] = (
                            "unavailable"
                            if state_value == "unavailable"
                            else "error"
                        )
                        row["unavailable_reason"] = (
                            f"semantic detector {state_value or 'unknown'}: "
                            f"{getattr(result, 'error_code', None) or 'unknown'}"
                        )
            rows.append(row)

        rows = sorted_rows(rows)
        summary = _build_summary(
            rows=rows,
            tracks=tracks or (),
            availability=availability,
            available=True,
            unavailable_reason=None,
            runtime_identity=identity,
            threshold=threshold,
            model_root=Path(model_root) if model_root is not None else None,
            e5_dir=Path(e5_dir) if e5_dir is not None else None,
        )
        return {"system": SYSTEM_NAME, "summary": summary, "predictions": rows}
    finally:
        if owns_loader and loader is not None:
            try:
                loader.shutdown()
            except Exception:  # noqa: BLE001 - cleanup must not raise
                pass


__all__ = [
    "DEFAULT_TRACKS",
    "REPRODUCTION_PROBABILITY_TOLERANCE",
    "SYSTEM_NAME",
    "_frozen_reproduction_check",
    "evaluate_semantic",
]
