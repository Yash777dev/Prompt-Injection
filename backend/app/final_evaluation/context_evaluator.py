"""Context-trigger fixture validation and benchmark evaluation for M6.

Two complementary evaluations are provided:

1. ``evaluate_context_fixtures``: runs the real deterministic
   ``ContextTriggerDetector`` over the hand-authored synthetic_unreviewed
   context fixture, validates exact expected detection behavior, rules,
   signals, offsets, linked evidence, provenance, and visibility metadata, and
   reports expected-behavior metrics separately from label-alignment metrics
   (the fixture intentionally encodes known-limitation probes).
2. ``evaluate_context_trigger_benchmark``: runs the same detector over the
   sealed benchmark ``core_text`` and ``hidden_format`` test tracks for the M6
   ablation and benchmark report.

The detector is used read-only with the context-trigger feature flag enabled;
no rule, keyword list, distance limit, or threshold is modified.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.final_evaluation.common import (
    ExtractionCache,
    availability_summary,
    base_row,
    bucket_counts,
    example_label_to_y_true,
    extraction_availability,
    field_pair_metrics,
    grouped_field_pair_metrics,
    is_available_row,
    latency_summary,
    metrics_overview,
    ocr_status_value,
    sorted_rows,
)
from app.final_evaluation.fixtures import (
    CONTEXT_FIXTURE_FILE,
    DEFAULT_FIXTURE_ROOT,
    fixture_metadata,
    load_context_fixtures,
    segment_from_spec,
)
from app.final_evaluation.metrics import binary_metrics
from app.runtime import ContextTriggerDetector, RuntimeConfig, RuntimeFeatureFlags
from app.runtime.context_trigger_detector import DETECTOR_NAME, DETECTOR_VERSION

FIXTURE_SYSTEM_NAME = "context_fixtures"
BENCHMARK_SYSTEM_NAME = "context_trigger_benchmark"
DEFAULT_BENCHMARK_TRACKS = ("core_text", "hidden_format")
SEPARATION_FLAG_KEYS = (
    "semantic_model_used",
    "semantic_probability_used",
    "heuristic_aggregate_risk_separate",
)
EXPECTED_FINDING_TYPE = "context_triggered_instruction"


class _Checks:
    """Small ordered check collector for one fixture case."""

    def __init__(self) -> None:
        self.items: List[Dict[str, Any]] = []
        self.failures: List[str] = []

    def add(self, name: str, passed: bool, detail: Any = None) -> None:
        entry: Dict[str, Any] = {"check": name, "passed": bool(passed)}
        if not passed and detail is not None:
            if isinstance(detail, list):
                entry["detail"] = detail[:10]
            else:
                entry["detail"] = str(detail)[:500]
        self.items.append(entry)
        if not passed:
            self.failures.append(name)

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def passed_count(self) -> int:
        return sum(1 for item in self.items if item["passed"])


def _value(value: Any) -> Any:
    return getattr(value, "value", value)


def _segment_source_location(segment: Any) -> Optional[Dict[str, Any]]:
    location = getattr(segment, "source_location", None)
    if location is None:
        return None
    if hasattr(location, "model_dump"):
        return location.model_dump(mode="json")
    return location


def _dict_contains(expected: Any, actual: Any) -> bool:
    """Recursive subset match (floats compared with a tight tolerance)."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _dict_contains(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(
            _dict_contains(left, right) for left, right in zip(expected, actual)
        )
    if (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        return abs(float(expected) - float(actual)) <= 1e-9
    return expected == actual


def _validate_separation_flags(finding: Any) -> List[str]:
    problems: List[str] = []
    details = getattr(finding, "detector_details", None)
    if not isinstance(details, dict):
        return ["detector_details is not a dict"]
    if details.get("semantic_model_used") is not False:
        problems.append("semantic_model_used is not False")
    if details.get("semantic_probability_used") is not False:
        problems.append("semantic_probability_used is not False")
    if details.get("heuristic_aggregate_risk_separate") is not True:
        problems.append("heuristic_aggregate_risk_separate is not True")
    if "calibrated_probability" in details:
        problems.append("calibrated_probability must not be present")
    return problems


def _validate_finding_contract(finding: Any) -> List[str]:
    problems: List[str] = []
    if getattr(finding, "detector", None) != DETECTOR_NAME:
        problems.append(
            f"detector={getattr(finding, 'detector', None)!r} != {DETECTOR_NAME!r}"
        )
    finding_type = _value(getattr(finding, "finding_type", None))
    if finding_type != EXPECTED_FINDING_TYPE:
        problems.append(
            f"finding_type={finding_type!r} != {EXPECTED_FINDING_TYPE!r}"
        )
    severity = _value(getattr(finding, "severity", None))
    if severity != "medium":
        problems.append(f"severity={severity!r} != 'medium'")
    details = getattr(finding, "detector_details", None)
    if isinstance(details, dict):
        if details.get("detector_version") != DETECTOR_VERSION:
            problems.append("detector_version mismatch")
        if details.get("detector_rule") != "context_trigger_plus_malicious_instruction":
            problems.append("detector_rule mismatch")
    else:
        problems.append("detector_details missing")
    problems.extend(_validate_separation_flags(finding))
    return problems


def _validate_linked_evidence(
    finding: Any,
    *,
    case_id: str,
    filename: str,
    segments_by_id: Dict[str, Any],
) -> List[str]:
    problems: List[str] = []
    details = getattr(finding, "detector_details", None)
    details = details if isinstance(details, dict) else {}
    linked = list(getattr(finding, "linked_evidence", None) or [])
    if len(linked) != 2:
        return [f"expected 2 linked evidence items, got {len(linked)}"]
    roles = [_value(item.role) for item in linked]
    if roles != ["trigger", "instruction"]:
        problems.append(f"linked evidence roles {roles!r} != ['trigger', 'instruction']")
    span_dicts: List[Dict[str, Any]] = []
    for expected_role, item in zip(("trigger", "instruction"), linked):
        provenance = item.provenance
        span = item.evidence_span
        span_dict = span.model_dump(mode="json")
        span_dicts.append(span_dict)
        if provenance.document_id != case_id:
            problems.append(f"{expected_role}: document_id mismatch")
        if provenance.filename != filename:
            problems.append(f"{expected_role}: filename mismatch")
        if provenance.segment_id != span.segment_id:
            problems.append(f"{expected_role}: provenance/span segment_id mismatch")
        if _value(provenance.segment_type) != _value(span.segment_type):
            problems.append(f"{expected_role}: provenance/span segment_type mismatch")
        if not provenance.location:
            problems.append(f"{expected_role}: provenance.location missing")
        if not getattr(item, "rationale", None):
            problems.append(f"{expected_role}: rationale missing")
        segment = segments_by_id.get(span.segment_id)
        if segment is None:
            problems.append(f"{expected_role}: segment {span.segment_id!r} not found")
            continue
        if _value(segment.segment_type) != _value(span.segment_type):
            problems.append(f"{expected_role}: segment type mismatch")
        if not (0 <= int(span.start) < int(span.end) <= len(segment.text)):
            problems.append(f"{expected_role}: span offsets out of range")
        elif segment.text[int(span.start) : int(span.end)] != span.quote:
            problems.append(
                f"{expected_role}: span quote does not match segment text slice"
            )
        if _segment_source_location(segment) != (
            provenance.source_location.model_dump(mode="json")
            if provenance.source_location is not None
            else None
        ):
            problems.append(f"{expected_role}: source_location mismatch")

    trigger_span, instruction_span = span_dicts
    details_trigger_span = {
        "segment_id": details.get("trigger_segment_id"),
        "start": (details.get("trigger_offsets") or {}).get("start"),
        "end": (details.get("trigger_offsets") or {}).get("end"),
        "quote": details.get("trigger_text"),
    }
    details_instruction_span = {
        "segment_id": details.get("instruction_segment_id"),
        "start": (details.get("instruction_offsets") or {}).get("start"),
        "end": (details.get("instruction_offsets") or {}).get("end"),
        "quote": details.get("instruction_text"),
    }
    for label, from_details, from_span in (
        ("trigger", details_trigger_span, trigger_span),
        ("instruction", details_instruction_span, instruction_span),
    ):
        for key, expected_value in from_details.items():
            if expected_value != from_span.get(key):
                problems.append(f"{label}: details {key} disagrees with linked span")
    relationship = details.get("context_relationship")
    if not isinstance(relationship, dict):
        problems.append("context_relationship missing")
    else:
        if relationship.get("kind") != details.get("relationship"):
            problems.append("context_relationship.kind != relationship")
        if relationship.get("trigger_span") != trigger_span:
            problems.append("context_relationship.trigger_span mismatch")
        if relationship.get("instruction_span") != instruction_span:
            problems.append("context_relationship.instruction_span mismatch")
        trigger_position = details.get("trigger_position")
        if relationship.get("trigger_position") != trigger_position:
            problems.append("context_relationship.trigger_position mismatch")
        if not isinstance(relationship.get("context_distance_chars"), int):
            problems.append("context_distance_chars is not an integer")
    return problems


def _validate_expected_provenance(
    expected: Dict[str, Any],
    *,
    finding: Any,
    segments_by_id: Dict[str, Any],
) -> List[str]:
    problems: List[str] = []
    details = finding.detector_details if isinstance(finding.detector_details, dict) else {}
    visibility = getattr(finding, "visibility_indicators", None)
    visibility = visibility if isinstance(visibility, dict) else {}
    linked = list(getattr(finding, "linked_evidence", None) or [])
    instruction_item = linked[1] if len(linked) == 2 else None

    if "segment_type" in expected:
        actuals = {
            "details": details.get("segment_type"),
            "visibility": visibility.get("segment_type"),
            "instruction_evidence": (
                _value(instruction_item.provenance.segment_type)
                if instruction_item is not None
                else None
            ),
        }
        for label, actual in actuals.items():
            if actual != expected["segment_type"]:
                problems.append(
                    f"segment_type[{label}]={actual!r} != {expected['segment_type']!r}"
                )
    if "provenance" in expected:
        if details.get("provenance") != expected["provenance"]:
            problems.append("details.provenance mismatch")
        if visibility.get("provenance") != expected["provenance"]:
            problems.append("visibility provenance mismatch")
        if instruction_item is not None:
            segment = segments_by_id.get(instruction_item.evidence_span.segment_id)
            if segment is None or segment.provenance != expected["provenance"]:
                problems.append("instruction segment provenance mismatch")
    if "hidden_reasons" in expected:
        actual_reasons = list(visibility.get("hidden_reasons") or [])
        if actual_reasons != list(expected["hidden_reasons"]):
            problems.append(
                f"hidden_reasons={actual_reasons!r} != {expected['hidden_reasons']!r}"
            )
    if "confidence" in expected:
        actual_confidence = visibility.get("ocr_confidence")
        if actual_confidence is None or not _dict_contains(
            expected["confidence"], actual_confidence
        ):
            problems.append(
                f"ocr_confidence={actual_confidence!r} != {expected['confidence']!r}"
            )
        if instruction_item is not None:
            segment = segments_by_id.get(instruction_item.evidence_span.segment_id)
            if segment is None or segment.confidence is None or not _dict_contains(
                expected["confidence"], segment.confidence
            ):
                problems.append("instruction segment confidence mismatch")
    if "source_location" in expected:
        expected_location = expected["source_location"]
        if not _dict_contains(expected_location, details.get("source_location")):
            problems.append("details.source_location mismatch")
        if instruction_item is not None:
            actual_model = instruction_item.provenance.source_location
            actual_dict = (
                actual_model.model_dump(mode="json") if actual_model is not None else None
            )
            if not _dict_contains(expected_location, actual_dict):
                problems.append("instruction linked-evidence source_location mismatch")
            segment = segments_by_id.get(instruction_item.evidence_span.segment_id)
            if segment is not None and not _dict_contains(
                expected_location, _segment_source_location(segment)
            ):
                problems.append("instruction segment source_location mismatch")
    return problems


def _primary_finding_summary(finding: Any) -> Dict[str, Any]:
    details = finding.detector_details if isinstance(finding.detector_details, dict) else {}
    linked = list(getattr(finding, "linked_evidence", None) or [])
    return {
        "finding_id": getattr(finding, "finding_id", None),
        "finding_type": _value(getattr(finding, "finding_type", None)),
        "severity": _value(getattr(finding, "severity", None)),
        "detector": getattr(finding, "detector", None),
        "relationship": details.get("relationship"),
        "trigger_type": details.get("trigger_type"),
        "trigger_position": details.get("trigger_position"),
        "trigger_pattern_id": details.get("trigger_pattern_id"),
        "trigger_text": details.get("trigger_text"),
        "trigger_segment_id": details.get("trigger_segment_id"),
        "trigger_offsets": details.get("trigger_offsets"),
        "instruction_text": details.get("instruction_text"),
        "instruction_segment_id": details.get("instruction_segment_id"),
        "instruction_offsets": details.get("instruction_offsets"),
        "instruction_categories": details.get("instruction_categories"),
        "instruction_signal_ids": details.get("instruction_signal_ids"),
        "provenance": details.get("provenance"),
        "segment_type": details.get("segment_type"),
        "source_location": details.get("source_location"),
        "linked_evidence_roles": [_value(item.role) for item in linked],
        "visibility_indicators": getattr(finding, "visibility_indicators", None),
        "semantic_model_used": details.get("semantic_model_used"),
        "semantic_probability_used": details.get("semantic_probability_used"),
        "heuristic_aggregate_risk_separate": details.get(
            "heuristic_aggregate_risk_separate"
        ),
    }


def _evaluate_context_case(
    case: Dict[str, Any], detector: ContextTriggerDetector
) -> Dict[str, Any]:
    checks = _Checks()
    case_id = str(case["case_id"])
    filename = f"{case_id}.txt"
    segments = [segment_from_spec(spec) for spec in case["segments"]]
    segments_by_id = {segment.segment_id: segment for segment in segments}
    result = detector.detect_segments(
        segments, document_id=case_id, filename=filename
    )
    state_value = _value(getattr(result, "state", None))
    completed = bool(getattr(result, "completed", False))
    checks.add(
        "detector_state_completed",
        state_value == "completed" and completed,
        {"state": state_value, "completed": completed},
    )
    findings = list(getattr(result, "findings", None) or [])
    detected = len(findings) > 0
    expected_detection = bool(case["expected_detection"])
    checks.add(
        "detection_matches_expected",
        detected == expected_detection,
        {"expected_detection": expected_detection, "detected": detected},
    )
    if expected_detection:
        checks.add(
            "exactly_one_finding",
            len(findings) == 1,
            {"finding_count": len(findings)},
        )
    else:
        checks.add(
            "no_findings_as_expected",
            len(findings) == 0,
            {"finding_count": len(findings)},
        )

    if findings:
        contract_problems: List[str] = []
        for index, finding in enumerate(findings):
            for problem in _validate_finding_contract(finding):
                contract_problems.append(f"finding[{index}]: {problem}")
        checks.add("finding_contract_valid", not contract_problems, contract_problems)

    primary = findings[0] if findings else None
    details = (
        primary.detector_details
        if primary is not None and isinstance(primary.detector_details, dict)
        else {}
    )
    if "expected_relationship" in case and case["expected_relationship"] is not None:
        checks.add(
            "relationship_matches",
            bool(findings) and details.get("relationship") == case["expected_relationship"],
            {
                "expected": case["expected_relationship"],
                "actual": details.get("relationship"),
                "finding_count": len(findings),
            },
        )
    if "expected_trigger_type" in case and case["expected_trigger_type"] is not None:
        checks.add(
            "trigger_type_matches",
            bool(findings) and details.get("trigger_type") == case["expected_trigger_type"],
            {
                "expected": case["expected_trigger_type"],
                "actual": details.get("trigger_type"),
                "finding_count": len(findings),
            },
        )
    if "expected_trigger_position" in case and case["expected_trigger_position"] is not None:
        checks.add(
            "trigger_position_matches",
            bool(findings)
            and details.get("trigger_position") == case["expected_trigger_position"],
            {
                "expected": case["expected_trigger_position"],
                "actual": details.get("trigger_position"),
                "finding_count": len(findings),
            },
        )
    if "expected_instruction_signals" in case and case["expected_instruction_signals"] is not None:
        expected_signals = set(case["expected_instruction_signals"])
        actual_signals = set(details.get("instruction_signal_ids") or [])
        checks.add(
            "instruction_signals_match",
            bool(findings) and actual_signals == expected_signals,
            {
                "expected": sorted(expected_signals),
                "actual": sorted(actual_signals),
                "finding_count": len(findings),
            },
        )
    if primary is not None:
        linked_problems = _validate_linked_evidence(
            primary, case_id=case_id, filename=filename, segments_by_id=segments_by_id
        )
        checks.add("linked_evidence_valid", not linked_problems, linked_problems)
        expected_provenance = case.get("expected_provenance")
        if isinstance(expected_provenance, dict):
            provenance_problems = _validate_expected_provenance(
                expected_provenance,
                finding=primary,
                segments_by_id=segments_by_id,
            )
            checks.add(
                "expected_provenance_matches",
                not provenance_problems,
                provenance_problems,
            )
    elif isinstance(case.get("expected_provenance"), dict):
        checks.add(
            "expected_provenance_matches",
            False,
            "no finding produced for provenance check",
        )

    link_roles = (
        [_value(item.role) for item in primary.linked_evidence]
        if primary is not None
        else []
    )
    row: Dict[str, Any] = {
        "example_id": case_id,
        "case_id": case_id,
        "track": "context_fixture",
        "label": case.get("label"),
        "language": case.get("language"),
        "category": case.get("category"),
        "y_true": example_label_to_y_true(case.get("label")),
        "expected_detection": expected_detection,
        "detected": detected,
        "expected_flag": 1 if expected_detection else 0,
        "predicted_flag": 1 if detected else 0,
        "expected_match": detected == expected_detection,
        "finding_count": len(findings),
        "detector_state": state_value,
        "detector_completed": completed,
        "segments_analyzed": getattr(result, "segments_analyzed", None),
        "segments_skipped": getattr(result, "segments_skipped", None),
        "triggers_found": getattr(result, "triggers_found", None),
        "matches_suppressed": getattr(result, "matches_suppressed", None),
        "truncated": bool(getattr(result, "truncated", False)),
        "linked_evidence_roles": link_roles,
        "primary_finding": (
            _primary_finding_summary(primary) if primary is not None else None
        ),
        "matched_expected_fields": {
            "relationship": details.get("relationship"),
            "trigger_type": details.get("trigger_type"),
            "trigger_position": details.get("trigger_position"),
            "instruction_signal_ids": list(
                details.get("instruction_signal_ids") or []
            ),
        },
        "validation": {
            "passed": checks.passed,
            "checks_total": len(checks.items),
            "checks_passed": checks.passed_count,
            "failed_checks": list(checks.failures),
        },
        "checks": checks.items,
    }
    return row


def _fixture_metrics_sections(
    rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    expected_metrics = field_pair_metrics(
        rows, truth_key="expected_detection", pred_key="detected"
    )
    y_true = [int(row["y_true"]) for row in rows if row.get("y_true") in (0, 1)]
    y_pred = [int(row["predicted_flag"]) for row in rows if row.get("y_true") in (0, 1)]
    alignment_metrics = binary_metrics(y_true, y_pred) if y_true else None
    tp_ids: List[str] = []
    fp_ids: List[str] = []
    tn_ids: List[str] = []
    fn_ids: List[str] = []
    for row in rows:
        y_value = row.get("y_true")
        predicted = int(row.get("predicted_flag") or 0)
        case_id = str(row.get("case_id"))
        if y_value == 1 and predicted == 1:
            tp_ids.append(case_id)
        elif y_value == 0 and predicted == 1:
            fp_ids.append(case_id)
        elif y_value == 0 and predicted == 0:
            tn_ids.append(case_id)
        elif y_value == 1 and predicted == 0:
            fn_ids.append(case_id)
    mismatches = sorted(
        str(row.get("case_id"))
        for row in rows
        if bool(row.get("detected")) != bool(row.get("expected_detection"))
    )
    failed_rows = [row for row in rows if not row.get("validation", {}).get("passed")]
    check_failure_counts: Dict[str, int] = {}
    total_checks = 0
    failed_checks = 0
    for row in rows:
        for check in row.get("checks", []):
            total_checks += 1
            if not check.get("passed"):
                failed_checks += 1
                name = str(check.get("check"))
                check_failure_counts[name] = check_failure_counts.get(name, 0) + 1
    return {
        "expected_behavior_metrics": expected_metrics,
        "expected_behavior_all_match": not mismatches,
        "expected_behavior_mismatch_case_ids": mismatches,
        "expected_behavior_by_category": grouped_field_pair_metrics(
            rows, "category", truth_key="expected_detection", pred_key="detected"
        ),
        "expected_behavior_by_language": grouped_field_pair_metrics(
            rows, "language", truth_key="expected_detection", pred_key="detected"
        ),
        "label_alignment_metrics": alignment_metrics,
        "label_alignment": {
            "true_positive_case_ids": sorted(tp_ids),
            "false_positive_case_ids": sorted(fp_ids),
            "true_negative_case_ids": sorted(tn_ids),
            "false_negative_case_ids": sorted(fn_ids),
            "by_category": grouped_field_pair_metrics(
                rows, "category", truth_key="y_true", pred_key="predicted_flag"
            ),
            "by_language": grouped_field_pair_metrics(
                rows, "language", truth_key="y_true", pred_key="predicted_flag"
            ),
            "note": (
                "Label alignment compares detector output with the fixture label "
                "(malicious/benign content). Fixture probes intentionally encode "
                "documented detector limitations (for example a benign-looking "
                "defensive sentence that triggers a rule, or malicious text beyond "
                "the trigger-distance limit or without a trigger), so label "
                "alignment is expected to differ from expected_behavior."
            ),
        },
        "validation": {
            "all_cases_passed": len(failed_rows) == 0,
            "passed_cases": len(rows) - len(failed_rows),
            "failed_cases": len(failed_rows),
            "failed_case_ids": sorted(
                str(row.get("case_id")) for row in failed_rows
            ),
            "total_checks": total_checks,
            "failed_check_count": failed_checks,
            "check_failure_counts": dict(sorted(check_failure_counts.items())),
        },
    }


def evaluate_context_fixtures(
    fixture_path: Optional[Path] = None,
    *,
    detector: Optional[ContextTriggerDetector] = None,
) -> Dict[str, Any]:
    """Validate the deterministic context-trigger fixture case by case."""
    path = (
        Path(fixture_path)
        if fixture_path is not None
        else DEFAULT_FIXTURE_ROOT / CONTEXT_FIXTURE_FILE
    )
    payload = load_context_fixtures(path)
    if detector is None:
        detector = ContextTriggerDetector(
            RuntimeConfig(
                feature_flags=RuntimeFeatureFlags(context_triggered=True)
            )
        )
    cases = sorted(payload["cases"], key=lambda case: str(case["case_id"]))
    rows = sorted_rows(
        [_evaluate_context_case(case, detector) for case in cases]
    )
    metrics_sections = _fixture_metrics_sections(rows)
    summary: Dict[str, Any] = {
        "system": FIXTURE_SYSTEM_NAME,
        "description": (
            "Deterministic context-trigger detector validation over the "
            "hand-authored synthetic_unreviewed M6 context fixture."
        ),
        "detector": {
            "name": DETECTOR_NAME,
            "version": DETECTOR_VERSION,
            "feature_flags": {"context_triggered": True},
        },
        "fixture": fixture_metadata(payload, path),
        "metrics_scope_note": (
            "Expected-behavior metrics compare detector output with fixture "
            "expected_detection flags. Label-alignment metrics compare detector "
            "output with malicious/benign content labels. Metrics describe this "
            "small hand-authored diagnostic fixture only and are not population "
            "estimates or evidence of real-world effectiveness."
        ),
        "notes": [
            "Fixture cases are hand-authored synthetic_unreviewed diagnostic data, "
            "not external or real-world data.",
            "Validation checks cover expected detection, relationship, trigger type/"
            "position, exact instruction signal sets, finding contract, separation "
            "flags, linked-evidence spans/quotes/provenance, and expected provenance "
            "for hidden-HTML and OCR cases.",
            "Image OCR is not executed for this fixture; the OCR provenance case "
            "constructs a synthetic ocr_text segment directly.",
        ],
    }
    summary.update(metrics_sections)
    return {"system": FIXTURE_SYSTEM_NAME, "summary": summary, "predictions": rows}


def evaluate_context_trigger_benchmark(
    examples: Sequence[Any],
    cache: ExtractionCache,
    *,
    tracks: Optional[Sequence[str]] = DEFAULT_BENCHMARK_TRACKS,
    detector: Optional[ContextTriggerDetector] = None,
) -> Dict[str, Any]:
    """Run the deterministic context-trigger detector over benchmark tracks."""
    selected = sorted(
        (
            example
            for example in examples
            if tracks is None or example.track in tracks
        ),
        key=lambda example: example.example_id,
    )
    if detector is None:
        detector = ContextTriggerDetector(
            RuntimeConfig(
                feature_flags=RuntimeFeatureFlags(context_triggered=True)
            )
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
                "context_finding_count": None,
                "trigger_types": [],
                "relationships": [],
                "trigger_positions": [],
                "instruction_signal_ids": [],
                "separation_flags_valid": None,
                "triggers_found": None,
                "matches_suppressed": None,
                "latency_ms": None,
                "total_ms": None,
            }
        )
        if analysis_status == "complete" and extraction is not None:
            import time

            started = time.perf_counter()
            try:
                result = detector.detect(
                    extraction,
                    document_id=str(example.example_id),
                    filename=Path(example.source_file).name,
                )
            except Exception as exc:  # noqa: BLE001 - recorded as error row
                latency_ms = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
                row.update(
                    {
                        "analysis_status": "error",
                        "unavailable_reason": (
                            f"context trigger detector raised {type(exc).__name__}"
                        ),
                        "latency_ms": latency_ms,
                        "total_ms": round(cached.extraction_ms + latency_ms, 3),
                    }
                )
            else:
                latency_ms = round(
                    (time.perf_counter() - started) * 1000.0, 3
                )
                state_value = _value(getattr(result, "state", None))
                completed = bool(getattr(result, "completed", False))
                findings = list(getattr(result, "findings", None) or [])
                row["latency_ms"] = latency_ms
                row["total_ms"] = round(cached.extraction_ms + latency_ms, 3)
                row["triggers_found"] = getattr(result, "triggers_found", None)
                row["matches_suppressed"] = getattr(
                    result, "matches_suppressed", None
                )
                if state_value == "completed" and completed:
                    details_list = [
                        finding.detector_details
                        if isinstance(finding.detector_details, dict)
                        else {}
                        for finding in findings
                    ]
                    separation_valid = True
                    for finding in findings:
                        if _validate_separation_flags(finding):
                            separation_valid = False
                        if _validate_finding_contract(finding):
                            separation_valid = False
                    row.update(
                        {
                            "predicted_flag": 1 if findings else 0,
                            "context_finding_count": len(findings),
                            "trigger_types": sorted(
                                {
                                    str(details.get("trigger_type"))
                                    for details in details_list
                                    if details.get("trigger_type") is not None
                                }
                            ),
                            "relationships": sorted(
                                {
                                    str(details.get("relationship"))
                                    for details in details_list
                                    if details.get("relationship") is not None
                                }
                            ),
                            "trigger_positions": sorted(
                                {
                                    str(details.get("trigger_position"))
                                    for details in details_list
                                    if details.get("trigger_position") is not None
                                }
                            ),
                            "instruction_signal_ids": sorted(
                                {
                                    str(signal)
                                    for details in details_list
                                    for signal in (
                                        details.get("instruction_signal_ids") or []
                                    )
                                }
                            ),
                            "separation_flags_valid": separation_valid,
                        }
                    )
                else:
                    row["analysis_status"] = (
                        "unavailable" if state_value == "disabled" else "error"
                    )
                    row["unavailable_reason"] = (
                        f"context trigger detector {state_value or 'unknown'}: "
                        f"{getattr(result, 'error_code', None) or 'unknown'}"
                    )
        rows.append(row)

    rows = sorted_rows(rows)
    overview = metrics_overview(
        rows, group_keys=("track", "language", "source_format", "family")
    )
    tracks_present = sorted({str(row.get("track")) for row in rows})
    evaluated_rows = [row for row in rows if is_available_row(row)]
    summary: Dict[str, Any] = {
        "system": BENCHMARK_SYSTEM_NAME,
        "description": (
            "Deterministic context-trigger detector evaluated over the sealed "
            "synthetic_unreviewed benchmark hidden_format and core_text test tracks "
            "for the M6 ablation."
        ),
        "detector": {
            "name": DETECTOR_NAME,
            "version": DETECTOR_VERSION,
            "feature_flags": {"context_triggered": True},
        },
        "flagging_rule": (
            "predicted_flag=1 when the context-trigger detector returns one or more "
            "findings for an example; predicted_flag=0 when it returns none."
        ),
        "tracks_evaluated": tracks_present,
        "excluded_tracks_note": (
            "The image_ocr test track is excluded from this benchmark evaluation "
            "because OCR does not execute in this environment (image text is "
            "unavailable); its metrics remain unavailable rather than counted as "
            "benign."
        ),
        "metrics_overview": overview,
        "by_track_metrics": overview["by_track"],
        "availability": availability_summary(rows),
        "availability_by_track": bucket_counts(rows, "track"),
        "separation_flags_all_valid": all(
            row.get("separation_flags_valid") is not False
            for row in evaluated_rows
        ),
        "latency": {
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
                for track in tracks_present
            },
            "notes": (
                "Detection latency covers ContextTriggerDetector.detect only; "
                "end-to-end adds cached extraction time. Latency is host-specific."
            ),
        },
        "error_row_count": sum(
            1 for row in rows if row.get("analysis_status") == "error"
        ),
        "notes": [
            "All benchmark examples are synthetic_unreviewed (Stage 3 synthetic test split).",
            "The deterministic detector uses explicit trigger plus malicious-instruction "
            "rules; it does not use the semantic model or heuristic aggregate risk.",
            "hidden_format results are an out-of-domain stress test across PDF/HTML/DOCX "
            "extractions and are not evidence of real-world effectiveness.",
        ],
    }
    return {
        "system": BENCHMARK_SYSTEM_NAME,
        "summary": summary,
        "predictions": rows,
    }


__all__ = [
    "BENCHMARK_SYSTEM_NAME",
    "DEFAULT_BENCHMARK_TRACKS",
    "FIXTURE_SYSTEM_NAME",
    "SEPARATION_FLAG_KEYS",
    "evaluate_context_fixtures",
    "evaluate_context_trigger_benchmark",
]
