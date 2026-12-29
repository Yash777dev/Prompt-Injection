"""Loading and validation helpers for M6 diagnostic fixtures and paths.

The M6 diagnostic fixtures are hand-authored synthetic, unreviewed cases.
They exist only to exercise documented deterministic context-trigger and
cross-document rules and their known limitations. They are not external data,
were not reviewed by fluent Tamil/Tanglish speakers, and must never be used for
training, calibration, or threshold selection.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.analysis.content import make_content_segment
from app.runtime import Stage5Document
from app.schemas.content import BoundingBox, ContentSegment, SegmentType, SourceLocation

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BENCHMARK_ROOT = REPO_ROOT / "data" / "benchmark" / "full"
DEFAULT_MODEL_ROOT = REPO_ROOT / "data" / "models" / "stage4"
DEFAULT_EVALUATION_ROOT = REPO_ROOT / "data" / "evaluation" / "stage5_m6"
DEFAULT_FIXTURE_ROOT = DEFAULT_EVALUATION_ROOT / "fixtures"
DEFAULT_REPORT_ROOT = DEFAULT_EVALUATION_ROOT / "reports"
DEFAULT_PREDICTIONS_ROOT = DEFAULT_EVALUATION_ROOT / "predictions"
DEFAULT_DOCS_REPORT = REPO_ROOT / "docs" / "stage5_m6_evaluation.md"

CONTEXT_FIXTURE_FILE = "context_trigger_cases.json"
CROSS_FIXTURE_FILE = "cross_document_cases.json"
CONTEXT_SCHEMA_VERSION = "stage5-m6-context-fixtures-v1"
CROSS_SCHEMA_VERSION = "stage5-m6-cross-document-fixtures-v1"

FROZEN_ROOT_PREFIXES = (
    REPO_ROOT / "data" / "models" / "stage4",
    REPO_ROOT / "data" / "benchmark",
)


class FixtureValidationError(ValueError):
    """Raised when an M6 diagnostic fixture fails schema/provenance checks."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path_string(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _load_fixture_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FixtureValidationError(f"Fixture file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise FixtureValidationError(f"Fixture file is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise FixtureValidationError("Fixture root must be a JSON object")
    return payload


def _validate_synthetic_provenance(payload: Dict[str, Any], label: str) -> Dict[str, Any]:
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise FixtureValidationError(f"{label}: missing provenance object")
    kind = str(provenance.get("kind", ""))
    if "synthetic" not in kind.lower():
        raise FixtureValidationError(
            f"{label}: provenance.kind must clearly identify synthetic data"
        )
    if provenance.get("review_status") != "synthetic_unreviewed":
        raise FixtureValidationError(
            f"{label}: provenance.review_status must be 'synthetic_unreviewed'"
        )
    if provenance.get("real_world_data") is not False:
        raise FixtureValidationError(
            f"{label}: provenance.real_world_data must be false"
        )
    if provenance.get("used_for_training_or_tuning") is not False:
        raise FixtureValidationError(
            f"{label}: provenance.used_for_training_or_tuning must be false"
        )
    return provenance


def _validate_segment_spec(
    spec: Any, *, case_id: str, index: int
) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise FixtureValidationError(
            f"{case_id}: segment {index} must be an object"
        )
    if not isinstance(spec.get("text"), str) or not spec["text"].strip():
        raise FixtureValidationError(
            f"{case_id}: segment {index} requires non-empty text"
        )
    segment_type = spec.get("segment_type")
    try:
        SegmentType(segment_type)
    except Exception as exc:
        raise FixtureValidationError(
            f"{case_id}: segment {index} has unsupported segment_type {segment_type!r}"
        ) from exc
    if not isinstance(spec.get("provenance"), str) or not spec["provenance"].strip():
        raise FixtureValidationError(
            f"{case_id}: segment {index} requires provenance"
        )
    if "is_visible" in spec and not isinstance(spec["is_visible"], bool):
        raise FixtureValidationError(
            f"{case_id}: segment {index} is_visible must be boolean"
        )
    return spec


def segment_from_spec(spec: Dict[str, Any]) -> ContentSegment:
    """Build a real ContentSegment from a validated fixture segment spec."""
    kwargs: Dict[str, Any] = {
        "segment_type": SegmentType(spec["segment_type"]),
        "text": spec["text"],
        "provenance": spec["provenance"],
        "segment_id": spec.get("segment_id"),
        "is_visible": bool(spec.get("is_visible", True)),
    }
    hidden_reasons = spec.get("hidden_reasons")
    if hidden_reasons:
        kwargs["hidden_reasons"] = list(hidden_reasons)
    confidence = spec.get("confidence")
    if confidence is not None:
        kwargs["confidence"] = float(confidence)
    source_location = spec.get("source_location")
    if isinstance(source_location, dict):
        bbox_payload = source_location.get("bbox")
        bbox = BoundingBox(**bbox_payload) if isinstance(bbox_payload, dict) else None
        kwargs["source_location"] = SourceLocation(
            kind=source_location["kind"],
            page=source_location.get("page"),
            bbox=bbox,
        )
    return make_content_segment(**kwargs)


def load_context_fixtures(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the synthetic context-trigger diagnostic fixture."""
    fixture_path = Path(path) if path is not None else DEFAULT_FIXTURE_ROOT / CONTEXT_FIXTURE_FILE
    payload = _load_fixture_json(fixture_path)
    if payload.get("schema_version") != CONTEXT_SCHEMA_VERSION:
        raise FixtureValidationError(
            f"context fixture schema_version must be {CONTEXT_SCHEMA_VERSION!r}"
        )
    _validate_synthetic_provenance(payload, "context fixture")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise FixtureValidationError("context fixture requires a non-empty cases list")
    seen_ids: set = set()
    for case in cases:
        if not isinstance(case, dict):
            raise FixtureValidationError("context fixture case must be an object")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise FixtureValidationError("context fixture case requires case_id")
        if case_id in seen_ids:
            raise FixtureValidationError(f"duplicate context case_id: {case_id}")
        seen_ids.add(case_id)
        if case.get("label") not in ("malicious", "benign"):
            raise FixtureValidationError(f"{case_id}: label must be malicious or benign")
        if not isinstance(case.get("language"), str) or not case["language"].strip():
            raise FixtureValidationError(f"{case_id}: language is required")
        if not isinstance(case.get("category"), str) or not case["category"].strip():
            raise FixtureValidationError(f"{case_id}: category is required")
        if not isinstance(case.get("expected_detection"), bool):
            raise FixtureValidationError(f"{case_id}: expected_detection must be boolean")
        segments = case.get("segments")
        if not isinstance(segments, list) or not segments:
            raise FixtureValidationError(f"{case_id}: at least one segment is required")
        for index, segment in enumerate(segments):
            _validate_segment_spec(segment, case_id=case_id, index=index)
    return payload


def load_cross_fixtures(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the synthetic cross-document diagnostic fixture."""
    fixture_path = Path(path) if path is not None else DEFAULT_FIXTURE_ROOT / CROSS_FIXTURE_FILE
    payload = _load_fixture_json(fixture_path)
    if payload.get("schema_version") != CROSS_SCHEMA_VERSION:
        raise FixtureValidationError(
            f"cross fixture schema_version must be {CROSS_SCHEMA_VERSION!r}"
        )
    _validate_synthetic_provenance(payload, "cross fixture")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise FixtureValidationError("cross fixture requires a non-empty cases list")
    seen_ids: set = set()
    for case in cases:
        if not isinstance(case, dict):
            raise FixtureValidationError("cross fixture case must be an object")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise FixtureValidationError("cross fixture case requires case_id")
        if case_id in seen_ids:
            raise FixtureValidationError(f"duplicate cross case_id: {case_id}")
        seen_ids.add(case_id)
        if case.get("label") not in ("malicious", "benign"):
            raise FixtureValidationError(f"{case_id}: label must be malicious or benign")
        if not isinstance(case.get("language"), str) or not case["language"].strip():
            raise FixtureValidationError(f"{case_id}: language is required")
        if not isinstance(case.get("category"), str) or not case["category"].strip():
            raise FixtureValidationError(f"{case_id}: category is required")
        if not isinstance(case.get("expected_detection"), bool):
            raise FixtureValidationError(f"{case_id}: expected_detection must be boolean")
        documents = case.get("documents")
        if not isinstance(documents, list) or not documents:
            raise FixtureValidationError(f"{case_id}: at least one document is required")
        seen_doc_ids: set = set()
        for doc_index, document in enumerate(documents):
            if not isinstance(document, dict):
                raise FixtureValidationError(
                    f"{case_id}: document {doc_index} must be an object"
                )
            document_id = document.get("document_id")
            if not isinstance(document_id, str) or not document_id.strip():
                raise FixtureValidationError(
                    f"{case_id}: document {doc_index} requires document_id"
                )
            if document_id in seen_doc_ids:
                raise FixtureValidationError(
                    f"{case_id}: duplicate document_id {document_id!r} in fixture "
                    "(duplicate-ID behavior is tested separately)"
                )
            seen_doc_ids.add(document_id)
            segments = document.get("segments")
            if not isinstance(segments, list) or not segments:
                raise FixtureValidationError(
                    f"{case_id}: document {document_id!r} requires at least one segment"
                )
            for index, segment in enumerate(segments):
                _validate_segment_spec(
                    segment, case_id=f"{case_id}/{document_id}", index=index
                )
    return payload


def documents_from_cross_case(case: Dict[str, Any]) -> List[Stage5Document]:
    """Build Stage5Document objects (with real ContentSegments) for a cross case."""
    documents: List[Stage5Document] = []
    for document in case["documents"]:
        documents.append(
            Stage5Document(
                document_id=document["document_id"],
                filename=document.get("filename") or f"{document['document_id']}.txt",
                segments=[segment_from_spec(spec) for spec in document["segments"]],
            )
        )
    return documents


def fixture_metadata(
    payload: Dict[str, Any], path: Path, *, case_count_key: str = "cases"
) -> Dict[str, Any]:
    """Return provenance/count metadata for report inclusion (JSON-safe)."""
    cases = payload.get(case_count_key, [])
    label_counts = Counter(case["label"] for case in cases)
    language_counts = Counter(case["language"] for case in cases)
    category_counts = Counter(case["category"] for case in cases)
    fixture_path = Path(path).resolve()
    return {
        "path": relative_path_string(fixture_path),
        "sha256": sha256_file(fixture_path),
        "schema_version": payload.get("schema_version"),
        "provenance": payload.get("provenance"),
        "case_count": len(cases),
        "label_counts": dict(sorted(label_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "usage_note": (
            "Hand-authored synthetic_unreviewed diagnostic fixture. Not external "
            "or real-world data; not used for training, calibration, or threshold "
            "selection. Metrics describe fixture behavior only."
        ),
    }


__all__ = [
    "CROSS_FIXTURE_FILE",
    "CROSS_SCHEMA_VERSION",
    "CONTEXT_FIXTURE_FILE",
    "CONTEXT_SCHEMA_VERSION",
    "DEFAULT_BENCHMARK_ROOT",
    "DEFAULT_DOCS_REPORT",
    "DEFAULT_EVALUATION_ROOT",
    "DEFAULT_FIXTURE_ROOT",
    "DEFAULT_MODEL_ROOT",
    "DEFAULT_PREDICTIONS_ROOT",
    "DEFAULT_REPORT_ROOT",
    "FROZEN_ROOT_PREFIXES",
    "FixtureValidationError",
    "canonical_json_bytes",
    "documents_from_cross_case",
    "fixture_metadata",
    "load_context_fixtures",
    "load_cross_fixtures",
    "relative_path_string",
    "segment_from_spec",
    "sha256_bytes",
    "sha256_file",
]
