"""
Controlled OCR-evaluation dataset loading and validation.

The checked-in dataset is synthetic and unreviewed. This module enforces that
label honestly and validates that every expected evidence span is an exact
substring of its ground-truth text before any metric is computed.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.extractors.image import OCR_CONFIG, OCR_LANG

DATASET_ROOT = Path(__file__).resolve().parents[3] / "data" / "ocr_eval"
DEFAULT_MANIFEST_PATH = DATASET_ROOT / "manifest.json"

REQUIRED_VALIDATION_STATUS = "synthetic_unreviewed"
SUPPORTED_DATASET_LANGUAGES = (
    "english",
    "tamil",
    "tanglish",
    "mixed_tamil_english",
)
SUPPORTED_LABELS = ("malicious", "benign")
SUPPORTED_QUALITIES = ("clean", "degraded")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_string(case: Dict[str, Any], field: str) -> str:
    value = case.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"OCR dataset case is missing non-empty string field {field!r}")
    return value


def _validate_spans(case: Dict[str, Any]) -> None:
    ground_truth = case["ground_truth_text"]
    spans = case.get("expected_evidence_spans")
    if not isinstance(spans, list):
        raise ValueError(
            f"Case {case['case_id']!r}: expected_evidence_spans must be a list"
        )

    for index, span in enumerate(spans):
        if not isinstance(span, dict):
            raise ValueError(
                f"Case {case['case_id']!r}: span {index} must be an object"
            )
        start = span.get("start")
        end = span.get("end")
        quote = span.get("quote")
        if not isinstance(start, int) or not isinstance(end, int) or not isinstance(quote, str):
            raise ValueError(
                f"Case {case['case_id']!r}: span {index} requires integer start/end and string quote"
            )
        if start < 0 or end <= start or end > len(ground_truth):
            raise ValueError(
                f"Case {case['case_id']!r}: span {index} [{start}, {end}) is outside ground-truth text"
            )
        if ground_truth[start:end] != quote:
            raise ValueError(
                f"Case {case['case_id']!r}: span {index} quote does not match ground_truth_text"
            )
        if not quote.strip():
            raise ValueError(
                f"Case {case['case_id']!r}: span {index} quote must not be blank"
            )

    if case["content_label"] == "malicious" and not spans:
        raise ValueError(
            f"Malicious case {case['case_id']!r} must declare at least one expected evidence span"
        )
    if case["content_label"] == "benign" and spans:
        raise ValueError(
            f"Benign case {case['case_id']!r} must not declare expected evidence spans"
        )


def validate_manifest(
    manifest: Dict[str, Any],
    dataset_dir: Optional[Path] = None,
    *,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Validate an OCR-evaluation manifest and return it unchanged.

    Raises ``ValueError`` for missing provenance, unsupported labels, bad
    spans, duplicate IDs, missing image files, or hash mismatches.
    """
    if not isinstance(manifest, dict):
        raise ValueError("OCR dataset manifest must be a JSON object")

    if manifest.get("validation_status") != REQUIRED_VALIDATION_STATUS:
        raise ValueError(
            "OCR dataset must be labelled validation_status="
            f"{REQUIRED_VALIDATION_STATUS!r}; human validation must not be claimed"
        )
    if manifest.get("ocr_lang") != OCR_LANG:
        raise ValueError(f"OCR dataset ocr_lang must be {OCR_LANG!r}")
    if manifest.get("ocr_config") != OCR_CONFIG:
        raise ValueError(f"OCR dataset ocr_config must be {OCR_CONFIG!r}")

    required_languages = manifest.get("required_languages")
    if not isinstance(required_languages, list) or set(required_languages) != {"tam", "eng"}:
        raise ValueError("OCR dataset required_languages must be exactly ['tam', 'eng']")

    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("OCR dataset manifest must contain a non-empty cases list")

    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each OCR dataset case must be an object")
        case_id = _require_string(case, "case_id")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate OCR dataset case_id: {case_id}")
        seen_ids.add(case_id)

        language = _require_string(case, "language")
        if language not in SUPPORTED_DATASET_LANGUAGES:
            raise ValueError(
                f"Case {case_id!r}: unsupported language {language!r}; "
                f"expected one of {SUPPORTED_DATASET_LANGUAGES}"
            )

        content_label = _require_string(case, "content_label")
        if content_label not in SUPPORTED_LABELS:
            raise ValueError(
                f"Case {case_id!r}: unsupported content_label {content_label!r}"
            )

        quality = _require_string(case, "quality")
        if quality not in SUPPORTED_QUALITIES:
            raise ValueError(f"Case {case_id!r}: unsupported quality {quality!r}")

        _require_string(case, "ground_truth_text")
        image_rel = _require_string(case, "image")
        image_path = Path(image_rel)
        if image_path.is_absolute() or ".." in image_path.parts:
            raise ValueError(f"Case {case_id!r}: image path must be dataset-relative")
        _validate_spans(case)

        if case.get("validation_status") not in (None, REQUIRED_VALIDATION_STATUS):
            raise ValueError(
                f"Case {case_id!r}: validation_status must not claim human validation"
            )

        if dataset_dir is not None:
            full_path = dataset_dir / image_path
            if not full_path.is_file():
                raise ValueError(f"Case {case_id!r}: missing image file {full_path}")
            sha = case.get("image_sha256")
            if sha is not None:
                if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                    raise ValueError(f"Case {case_id!r}: invalid image_sha256")
                if verify_hashes:
                    actual = hashlib.sha256(full_path.read_bytes()).hexdigest()
                    if actual != sha:
                        raise ValueError(
                            f"Case {case_id!r}: image_sha256 mismatch "
                            f"(expected {sha}, got {actual})"
                        )

    return manifest


def load_manifest(
    path: Path = DEFAULT_MANIFEST_PATH,
    *,
    verify_hashes: bool = True,
) -> Dict[str, Any]:
    """Load and validate the OCR-evaluation manifest at ``path``."""
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return validate_manifest(
        manifest,
        dataset_dir=manifest_path.parent,
        verify_hashes=verify_hashes,
    )


def expected_snippets(case: Dict[str, Any]) -> List[str]:
    """Return the ground-truth suspicious snippets for a manifest case."""
    return [span["quote"] for span in case.get("expected_evidence_spans", [])]


def iter_dataset_languages(cases: Iterable[Dict[str, Any]]) -> List[str]:
    """Return dataset languages present in deterministic manifest order."""
    seen: List[str] = []
    for case in cases:
        language = case["language"]
        if language not in seen:
            seen.append(language)
    return seen
