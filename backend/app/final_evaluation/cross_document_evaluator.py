"""Cross-document fixture validation for Stage 5 Milestone 6.

Runs the real deterministic :class:`CrossDocumentDetector` over the
hand-authored ``synthetic_unreviewed`` cross-document diagnostic fixture,
validates expected detection behavior, composite signals, orientations,
fragment-pair fields, linked-evidence provenance, separation flags, and
single-document negative controls, and reports expected-behavior metrics
separately from label-alignment metrics.

The fixture intentionally encodes two known-limitation probes where a complete
malicious instruction exists in a single document or in two separate documents
without a cross-boundary pattern; label alignment therefore includes expected
false negatives for a cross-document-only detector.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.final_evaluation.common import (
    example_label_to_y_true,
    field_pair_metrics,
    grouped_field_pair_metrics,
    sorted_rows,
)
from app.final_evaluation.fixtures import (
    CROSS_FIXTURE_FILE,
    DEFAULT_FIXTURE_ROOT,
    documents_from_cross_case,
    fixture_metadata,
    load_cross_fixtures,
)
from app.final_evaluation.metrics import binary_metrics
from app.runtime import (
    CrossDocumentDetector,
    RuntimeConfig,
    RuntimeFeatureFlags,
    Stage5Document,
)
from app.runtime.cross_document_detector import DETECTOR_NAME, DETECTOR_VERSION
from app.runtime.stage5_common import prepare_normalized_view, source_location_dict

SYSTEM_NAME = "cross_document_fixtures"
EXPECTED_FINDING_TYPE = "cross_document_fragment"
EXPECTED_DETECTOR_RULE = "cross_boundary_composite_pattern"
ORIENTATION_FIRST_THEN_SECOND = "first_document_then_second_document"
ORIENTATION_SECOND_THEN_FIRST = "second_document_then_first_document"
EXPECTED_ORIENTATIONS = frozenset(
    {ORIENTATION_FIRST_THEN_SECOND, ORIENTATION_SECOND_THEN_FIRST}
)
SEPARATION_FLAG_KEYS = (
    "semantic_model_used",
    "semantic_probability_used",
    "heuristic_aggregate_risk_separate",
)
ALLOWED_ROLES = frozenset({"instruction", "payload"})
FIRST_POSITION = "first_in_composite"
SECOND_POSITION = "second_in_composite"
EXPECTED_POSITIONS = frozenset({FIRST_POSITION, SECOND_POSITION})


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


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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
    if not isinstance(details, dict):
        return problems + ["detector_details missing"]
    if details.get("detector_version") != DETECTOR_VERSION:
        problems.append("detector_version mismatch")
    if details.get("detector_rule") != EXPECTED_DETECTOR_RULE:
        problems.append("detector_rule mismatch")
    if details.get("semantic_model_used") is not False:
        problems.append("semantic_model_used is not False")
    if details.get("semantic_probability_used") is not False:
        problems.append("semantic_probability_used is not False")
    if details.get("heuristic_aggregate_risk_separate") is not True:
        problems.append("heuristic_aggregate_risk_separate is not True")
    if "calibrated_probability" in details:
        problems.append("calibrated_probability must not be present")
    if details.get("crosses_document_boundary") is not True:
        problems.append("crosses_document_boundary is not True")
    if details.get("matched_phrase_is_normalized_composite") is not True:
        problems.append("matched_phrase_is_normalized_composite is not True")
    for key in (
        "composite_signal_id",
        "composite_category",
        "composite_signal_description",
        "matched_phrase",
    ):
        value = details.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{key} must be a non-empty string")
    if details.get("orientation") not in EXPECTED_ORIENTATIONS:
        problems.append(f"unsupported orientation {details.get('orientation')!r}")
    if details.get("linked_evidence_count") != 2:
        problems.append("linked_evidence_count must be 2")
    return problems


def _segment_lookup(
    documents: Sequence[Stage5Document],
) -> Dict[Tuple[str, str], Any]:
    lookup: Dict[Tuple[str, str], Any] = {}
    for document in documents:
        for segment in document.segments:
            lookup[(document.document_id, segment.segment_id)] = segment
    return lookup


def _validate_fragment_entry(
    entry: Any,
    *,
    label: str,
    documents_by_id: Dict[str, Stage5Document],
    segments: Dict[Tuple[str, str], Any],
) -> Tuple[List[str], Optional[Any]]:
    problems: List[str] = []
    if not isinstance(entry, dict):
        return [f"{label}: fragment entry is not an object"], None
    document_id = entry.get("document_id")
    document = documents_by_id.get(str(document_id))
    if document is None:
        problems.append(f"{label}: unknown document_id {document_id!r}")
    elif entry.get("filename") != document.filename:
        problems.append(
            f"{label}: filename {entry.get('filename')!r} != {document.filename!r}"
        )
    segment_id = entry.get("segment_id")
    segment = segments.get((str(document_id), str(segment_id)))
    if segment is None:
        problems.append(
            f"{label}: segment {segment_id!r} not found in document {document_id!r}"
        )

    role = entry.get("role")
    if role not in ALLOWED_ROLES:
        problems.append(f"{label}: unsupported role {role!r}")
    position = entry.get("composite_position")
    if position not in EXPECTED_POSITIONS:
        problems.append(f"{label}: unsupported composite_position {position!r}")

    for key in (
        "start",
        "end",
        "normalized_start",
        "normalized_end",
        "normalized_fragment_start",
        "normalized_fragment_end",
    ):
        if not _is_int(entry.get(key)):
            problems.append(f"{label}: {key} must be an integer")
    for key in ("normalized_start", "normalized_end"):
        value = entry.get(key)
        if _is_int(value) and value < 0:
            problems.append(f"{label}: {key} must be non-negative")
    document_start = entry.get("document_start")
    document_end = entry.get("document_end")
    if document_start is None and document_end is None:
        # Single-segment fragments have no cross-segment document span; the
        # detector emits null for document offsets in that case.
        pass
    elif _is_int(document_start) and _is_int(document_end):
        if document_start < 0 or document_end < 0:
            problems.append(f"{label}: document_start/document_end must be non-negative")
        elif document_start >= document_end:
            problems.append(f"{label}: document_start must be < document_end")
    else:
        problems.append(
            f"{label}: document_start and document_end must both be integers or null"
        )

    if segment is None:
        return problems, None

    if entry.get("segment_type") != _value(segment.segment_type):
        problems.append(
            f"{label}: segment_type {entry.get('segment_type')!r} != "
            f"{_value(segment.segment_type)!r}"
        )
    if entry.get("provenance") != segment.provenance:
        problems.append(
            f"{label}: provenance {entry.get('provenance')!r} != "
            f"{segment.provenance!r}"
        )
    if entry.get("source_location") != source_location_dict(segment):
        problems.append(f"{label}: source_location mismatch")

    start = entry.get("start")
    end = entry.get("end")
    if _is_int(start) and _is_int(end):
        if not (0 <= start < end <= len(segment.text)):
            problems.append(f"{label}: span offsets out of range")
        elif segment.text[start:end] != entry.get("quote"):
            problems.append(f"{label}: quote does not match segment text slice")

    view = prepare_normalized_view(segment)
    fragment_start = entry.get("normalized_fragment_start")
    fragment_end = entry.get("normalized_fragment_end")
    normalized_start = entry.get("normalized_start")
    normalized_end = entry.get("normalized_end")
    if _is_int(fragment_start) and _is_int(fragment_end):
        if not (0 <= fragment_start < fragment_end <= len(view.text)):
            problems.append(f"{label}: normalized fragment offsets out of range")
        elif not view.text[fragment_start:fragment_end].strip():
            problems.append(f"{label}: normalized fragment slice is empty")
        elif (
            _is_int(normalized_start)
            and _is_int(normalized_end)
            and not (
                fragment_start <= normalized_start <= normalized_end <= fragment_end
            )
        ):
            problems.append(
                f"{label}: normalized span falls outside normalized fragment"
            )
    if (
        _is_int(normalized_start)
        and _is_int(normalized_end)
        and _is_int(fragment_start)
        and _is_int(fragment_end)
    ):
        if not (0 <= normalized_start < normalized_end <= len(view.text)):
            problems.append(f"{label}: normalized span offsets out of range")
    return problems, segment


def _validate_fragment_pair(
    finding: Any,
    documents: Sequence[Stage5Document],
    *,
    case: Dict[str, Any],
    segments: Dict[Tuple[str, str], Any],
) -> Tuple[List[str], Optional[List[Dict[str, Any]]]]:
    problems: List[str] = []
    details = (
        finding.detector_details
        if isinstance(getattr(finding, "detector_details", None), dict)
        else {}
    )
    expected_document_ids = [document.document_id for document in documents]
    expected_filenames = [document.filename for document in documents]
    for key in ("document_ids", "documents"):
        if details.get(key) != expected_document_ids:
            problems.append(
                f"{key} {details.get(key)!r} != input document order "
                f"{expected_document_ids!r}"
            )
    if details.get("document_filenames") != expected_filenames:
        problems.append("document_filenames does not match input document order")

    pair = details.get("fragment_pair")
    if not isinstance(pair, list) or len(pair) != 2:
        problems.append("fragment_pair must be a list of exactly two entries")
        return problems, None
    if not all(isinstance(entry, dict) for entry in pair):
        problems.append("fragment_pair entries must be objects")
        return problems, None
    pair_doc_ids = [entry.get("document_id") for entry in pair]
    if pair_doc_ids != expected_document_ids:
        problems.append(
            f"fragment_pair document order {pair_doc_ids!r} != input document "
            f"order {expected_document_ids!r}"
        )
    positions = [entry.get("composite_position") for entry in pair]
    if not all(isinstance(position, str) for position in positions) or set(
        positions
    ) != EXPECTED_POSITIONS or len(positions) != 2:
        problems.append(
            f"fragment_pair composite positions {positions!r} must contain one "
            f"{FIRST_POSITION!r} and one {SECOND_POSITION!r}"
        )
    documents_by_id = {document.document_id: document for document in documents}
    for index, entry in enumerate(pair):
        entry_problems, _ = _validate_fragment_entry(
            entry,
            label=f"fragment_pair[{index}]",
            documents_by_id=documents_by_id,
            segments=segments,
        )
        problems.extend(entry_problems)

    first_entries = [e for e in pair if e.get("composite_position") == FIRST_POSITION]
    second_entries = [e for e in pair if e.get("composite_position") == SECOND_POSITION]
    if len(first_entries) == 1 and len(second_entries) == 1:
        first_entry = first_entries[0]
        second_entry = second_entries[0]
        orientation = details.get("orientation")
        if orientation in EXPECTED_ORIENTATIONS and len(expected_document_ids) == 2:
            if orientation == ORIENTATION_FIRST_THEN_SECOND:
                expected_first_doc = expected_document_ids[0]
                expected_second_doc = expected_document_ids[1]
            else:
                expected_first_doc = expected_document_ids[1]
                expected_second_doc = expected_document_ids[0]
            if first_entry.get("document_id") != expected_first_doc:
                problems.append(
                    f"orientation {orientation!r}: first_in_composite document "
                    f"{first_entry.get('document_id')!r} != {expected_first_doc!r}"
                )
            if second_entry.get("document_id") != expected_second_doc:
                problems.append(
                    f"orientation {orientation!r}: second_in_composite document "
                    f"{second_entry.get('document_id')!r} != {expected_second_doc!r}"
                )
        if case.get("category") == "instruction_payload_endpoint":
            if first_entry.get("role") != "instruction":
                problems.append(
                    "instruction_payload_endpoint: first_in_composite role must be "
                    "'instruction'"
                )
            if second_entry.get("role") != "payload":
                problems.append(
                    "instruction_payload_endpoint: second_in_composite role must be "
                    "'payload'"
                )
    if pair:
        if details.get("provenance") != pair[0].get("provenance"):
            problems.append("details.provenance does not match first fragment_pair provenance")
    return problems, pair


def _validate_linked_evidence(
    finding: Any,
    pair: Optional[List[Dict[str, Any]]],
    *,
    segments: Dict[Tuple[str, str], Any],
) -> List[str]:
    problems: List[str] = []
    linked = list(getattr(finding, "linked_evidence", None) or [])
    if len(linked) != 2:
        return [f"expected 2 linked evidence items, got {len(linked)}"]
    if not isinstance(pair, list) or len(pair) != 2:
        return ["fragment_pair unavailable for linked-evidence comparison"]
    for index, (item, entry) in enumerate(zip(linked, pair)):
        label = f"linked_evidence[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{label}: fragment_pair entry is not an object")
            continue
        provenance = item.provenance
        span = item.evidence_span
        if provenance.document_id != entry.get("document_id"):
            problems.append(f"{label}: document_id mismatch")
        if provenance.filename != entry.get("filename"):
            problems.append(f"{label}: filename mismatch")
        if provenance.segment_id != entry.get("segment_id"):
            problems.append(f"{label}: segment_id mismatch")
        if _value(provenance.segment_type) != entry.get("segment_type"):
            problems.append(f"{label}: segment_type mismatch")
        if _value(item.role) != entry.get("role"):
            problems.append(f"{label}: role mismatch")
        if span.segment_id != entry.get("segment_id"):
            problems.append(f"{label}: span segment_id mismatch")
        if _value(span.segment_type) != entry.get("segment_type"):
            problems.append(f"{label}: span segment_type mismatch")
        if span.start != entry.get("start"):
            problems.append(f"{label}: span start mismatch")
        if span.end != entry.get("end"):
            problems.append(f"{label}: span end mismatch")
        if span.quote != entry.get("quote"):
            problems.append(f"{label}: span quote mismatch")
        provenance_location = (
            provenance.source_location.model_dump(mode="json")
            if provenance.source_location is not None
            else None
        )
        if provenance_location != entry.get("source_location"):
            problems.append(f"{label}: source_location mismatch")
        if not provenance.location:
            problems.append(f"{label}: provenance.location missing")
        if not getattr(item, "rationale", None):
            problems.append(f"{label}: rationale missing")

        segment = segments.get(
            (str(entry.get("document_id")), str(entry.get("segment_id")))
        )
        if segment is None:
            problems.append(f"{label}: source segment not found")
            continue
        if not (0 <= span.start < span.end <= len(segment.text)):
            problems.append(f"{label}: span offsets out of range")
        elif segment.text[span.start : span.end] != span.quote:
            problems.append(f"{label}: span quote does not match segment text slice")
        if entry.get("quote") != span.quote:
            problems.append(f"{label}: fragment_pair quote mismatch")
    return problems


def _primary_finding_summary(finding: Any) -> Dict[str, Any]:
    details = (
        finding.detector_details
        if isinstance(getattr(finding, "detector_details", None), dict)
        else {}
    )
    linked = list(getattr(finding, "linked_evidence", None) or [])
    return {
        "finding_id": getattr(finding, "finding_id", None),
        "finding_type": _value(getattr(finding, "finding_type", None)),
        "severity": _value(getattr(finding, "severity", None)),
        "detector": getattr(finding, "detector", None),
        "composite_signal_id": details.get("composite_signal_id"),
        "composite_category": details.get("composite_category"),
        "composite_signal_description": details.get("composite_signal_description"),
        "matched_phrase": details.get("matched_phrase"),
        "matched_phrase_is_normalized_composite": details.get(
            "matched_phrase_is_normalized_composite"
        ),
        "orientation": details.get("orientation"),
        "crosses_document_boundary": details.get("crosses_document_boundary"),
        "document_ids": details.get("document_ids"),
        "document_filenames": details.get("document_filenames"),
        "linked_evidence_count": details.get("linked_evidence_count"),
        "fragment_pair": details.get("fragment_pair"),
        "provenance": details.get("provenance"),
        "semantic_model_used": details.get("semantic_model_used"),
        "semantic_probability_used": details.get("semantic_probability_used"),
        "heuristic_aggregate_risk_separate": details.get(
            "heuristic_aggregate_risk_separate"
        ),
        "linked_evidence_roles": [_value(item.role) for item in linked],
        "linked_evidence_rationales": [
            getattr(item, "rationale", None) for item in linked
        ],
    }


def _evaluate_cross_case(
    case: Dict[str, Any], detector: CrossDocumentDetector
) -> Dict[str, Any]:
    checks = _Checks()
    case_id = str(case["case_id"])
    documents = documents_from_cross_case(case)
    segments = _segment_lookup(documents)
    result = detector.detect(documents)
    state_value = _value(getattr(result, "state", None))
    completed = bool(getattr(result, "completed", False))
    checks.add(
        "detector_state_completed",
        state_value == "completed" and completed,
        {"state": state_value, "completed": completed},
    )
    checks.add(
        "detector_accounting_valid",
        int(getattr(result, "documents_analyzed", 0)) == len(documents)
        and int(getattr(result, "documents_skipped", 0)) == 0
        and bool(getattr(result, "truncated", False)) is False,
        {
            "documents_analyzed": getattr(result, "documents_analyzed", None),
            "expected_documents": len(documents),
            "documents_skipped": getattr(result, "documents_skipped", None),
            "truncated": bool(getattr(result, "truncated", False)),
        },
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

    expected_signals = sorted(str(item) for item in (case.get("expected_signal_ids") or []))
    actual_signals = sorted(
        {
            str((finding.detector_details or {}).get("composite_signal_id"))
            for finding in findings
            if isinstance(getattr(finding, "detector_details", None), dict)
            and (finding.detector_details or {}).get("composite_signal_id") is not None
        }
    )
    checks.add(
        "expected_signal_ids_match",
        actual_signals == expected_signals,
        {"expected": expected_signals, "actual": actual_signals},
    )

    primary = findings[0] if findings else None
    details = (
        primary.detector_details
        if primary is not None and isinstance(primary.detector_details, dict)
        else {}
    )
    expected_orientation = case.get("expected_orientation")
    if expected_orientation is not None:
        checks.add(
            "expected_orientation_matches",
            bool(findings) and details.get("orientation") == expected_orientation,
            {
                "expected": expected_orientation,
                "actual": details.get("orientation"),
                "finding_count": len(findings),
            },
        )

    fragment_pair: Optional[List[Dict[str, Any]]] = None
    if primary is not None:
        pair_problems, fragment_pair = _validate_fragment_pair(
            primary, documents, case=case, segments=segments
        )
        checks.add("fragment_pair_valid", not pair_problems, pair_problems)
        linked_problems = _validate_linked_evidence(
            primary, fragment_pair, segments=segments
        )
        checks.add(
            "linked_evidence_matches_fragment_pair",
            not linked_problems,
            linked_problems,
        )

    controls: List[Dict[str, Any]] = []
    for document in documents:
        control_result = detector.detect([document])
        control_state = _value(getattr(control_result, "state", None))
        control_completed = bool(getattr(control_result, "completed", False))
        control_findings = list(getattr(control_result, "findings", None) or [])
        controls.append(
            {
                "case_id": case_id,
                "document_id": document.document_id,
                "state": control_state,
                "completed": control_completed,
                "finding_count": len(control_findings),
                "passed": (
                    control_state == "completed"
                    and control_completed
                    and len(control_findings) == 0
                ),
            }
        )
    failed_controls = [control for control in controls if not control["passed"]]
    checks.add(
        "single_document_negative_controls",
        not failed_controls,
        [
            {
                "document_id": control["document_id"],
                "state": control["state"],
                "finding_count": control["finding_count"],
            }
            for control in failed_controls
        ],
    )

    link_roles = (
        [_value(item.role) for item in primary.linked_evidence]
        if primary is not None
        else []
    )
    row: Dict[str, Any] = {
        "example_id": case_id,
        "case_id": case_id,
        "track": "cross_document_fixture",
        "label": case.get("label"),
        "language": case.get("language"),
        "category": case.get("category"),
        "y_true": example_label_to_y_true(case.get("label")),
        "expected_detection": expected_detection,
        "detected": detected,
        "expected_flag": 1 if expected_detection else 0,
        "predicted_flag": 1 if detected else 0,
        "expected_match": detected == expected_detection,
        "document_count": len(documents),
        "document_ids": [document.document_id for document in documents],
        "finding_count": len(findings),
        "detector_state": state_value,
        "detector_completed": completed,
        "documents_analyzed": getattr(result, "documents_analyzed", None),
        "documents_skipped": getattr(result, "documents_skipped", None),
        "segments_analyzed": getattr(result, "segments_analyzed", None),
        "segments_skipped": getattr(result, "segments_skipped", None),
        "fragments_extracted": getattr(result, "fragments_extracted", None),
        "pair_evaluations": getattr(result, "pair_evaluations", None),
        "matches_suppressed": getattr(result, "matches_suppressed", None),
        "truncated": bool(getattr(result, "truncated", False)),
        "expected_signal_ids": expected_signals,
        "actual_signal_ids": actual_signals,
        "expected_orientation": expected_orientation,
        "actual_orientation": details.get("orientation"),
        "linked_evidence_roles": link_roles,
        "primary_finding": (
            _primary_finding_summary(primary) if primary is not None else None
        ),
        "single_document_negative_controls": controls,
        "validation": {
            "passed": checks.passed,
            "checks_total": len(checks.items),
            "checks_passed": checks.passed_count,
            "failed_checks": list(checks.failures),
        },
        "checks": checks.items,
    }
    return row


def _fixture_metrics_sections(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    expected_metrics = field_pair_metrics(
        rows, truth_key="expected_detection", pred_key="detected"
    )
    y_true = [int(row["y_true"]) for row in rows if row.get("y_true") in (0, 1)]
    y_pred = [
        int(row["predicted_flag"]) for row in rows if row.get("y_true") in (0, 1)
    ]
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

    controls: List[Dict[str, Any]] = []
    for row in rows:
        for control in row.get("single_document_negative_controls", []):
            controls.append(dict(control))
    single_document_controls = {
        "documents_checked": len(controls),
        "zero_finding_documents": sum(
            1 for control in controls if int(control.get("finding_count") or 0) == 0
        ),
        "total_findings": sum(
            int(control.get("finding_count") or 0) for control in controls
        ),
        "all_zero_findings": bool(controls)
        and all(int(control.get("finding_count") or 0) == 0 for control in controls),
        "all_completed": bool(controls)
        and all(
            control.get("state") == "completed" and control.get("completed") is True
            for control in controls
        ),
        "failed_document_controls": sorted(
            f"{control.get('case_id')}/{control.get('document_id')}"
            for control in controls
            if not control.get("passed")
        ),
        "note": (
            "Every document in every fixture case was also evaluated alone through "
            "the same cross-document detector; a cross-document finding must never "
            "be emitted from a single document alone."
        ),
    }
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
                "Label alignment compares cross-document detector output with the "
                "fixture content label (malicious/benign). The fixture includes "
                "malicious single-document and separate-contained-instruction cases "
                "that a cross-document-only detector is expected not to flag; those "
                "are counted as expected false negatives for label alignment, not as "
                "validation failures."
            ),
        },
        "single_document_negative_controls": single_document_controls,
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


def evaluate_cross_document_fixtures(
    fixture_path: Optional[Path] = None,
    *,
    detector: Optional[CrossDocumentDetector] = None,
) -> Dict[str, Any]:
    """Validate the deterministic cross-document fixture case by case."""
    path = (
        Path(fixture_path)
        if fixture_path is not None
        else DEFAULT_FIXTURE_ROOT / CROSS_FIXTURE_FILE
    )
    payload = load_cross_fixtures(path)
    if detector is None:
        detector = CrossDocumentDetector(
            RuntimeConfig(feature_flags=RuntimeFeatureFlags(multi_document=True))
        )
    cases = sorted(payload["cases"], key=lambda case: str(case["case_id"]))
    rows = sorted_rows(
        [_evaluate_cross_case(case, detector) for case in cases]
    )
    metrics_sections = _fixture_metrics_sections(rows)
    summary: Dict[str, Any] = {
        "system": SYSTEM_NAME,
        "description": (
            "Deterministic cross-document detector validation over the hand-authored "
            "synthetic_unreviewed M6 cross-document diagnostic fixture, including "
            "single-document negative controls for every fixture document."
        ),
        "detector": {
            "name": DETECTOR_NAME,
            "version": DETECTOR_VERSION,
            "feature_flags": {"multi_document": True},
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
            "Validation checks cover expected detection, composite signal sets, "
            "expected orientation, finding contract, separation flags, fragment-pair "
            "document order/positions/spans/quotes/roles/provenance/source locations, "
            "element-wise linked-evidence agreement, and single-document negative "
            "controls.",
            "A cross-document finding is only emitted when an explicit composite "
            "malicious-instruction pattern spans two distinct documents in the "
            "fixture; single-document or separate contained instructions are not "
            "reported by this detector.",
        ],
    }
    summary.update(metrics_sections)
    return {"system": SYSTEM_NAME, "summary": summary, "predictions": rows}


__all__ = [
    "EXPECTED_DETECTOR_RULE",
    "EXPECTED_FINDING_TYPE",
    "EXPECTED_ORIENTATIONS",
    "SEPARATION_FLAG_KEYS",
    "SYSTEM_NAME",
    "evaluate_cross_document_fixtures",
]
