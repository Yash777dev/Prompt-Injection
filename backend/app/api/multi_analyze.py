"""Multi-document Stage 5 analysis endpoint.

Accepts multiple uploaded documents paired with explicit, unique client
``document_ids`` using the same multipart upload convention as
``POST /api/analyze``. Reuses the existing extraction/normalization pipeline
and runs the standalone Stage 5 detectors with deterministic ordering,
bounded request limits, partial-failure reporting, and API-safe errors.
"""
from __future__ import annotations

import hashlib
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.analysis.content import (
    UNVERIFIED_EXTRACTION_STATUSES,
    flag_no_extractable_text,
)
from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import (
    SecurityValidationError,
    safe_temporary_file,
    validate_upload,
)
from app.extractors import extract
from app.runtime import Stage5Document
from app.schemas.models import (
    ExtractionResult,
    ExtractionStatus,
    Finding,
    OcrStatus,
)
from app.schemas.stage5_api import (
    STAGE5_API_SCHEMA_VERSION,
    Stage5DocumentRecord,
    Stage5LinkedEvidenceRecord,
    Stage5MultiDocumentResponse,
)
from app.services.stage5_analysis import (
    analyze_multi_document_stage5,
    get_runtime_config,
)

router = APIRouter(tags=["Analysis"])

_MAX_DOCUMENT_ID_CHARS = 128
_PATH_LIKE_PATTERN = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|(?:^|\s)/(?:[^\s]+/)+|Users[\\/]|AppData|"
    r"Temp[\\/]|site-packages|Traceback|Exception:|Error:|failed:)",
    re.IGNORECASE,
)
_SAFE_WARNING_REPLACEMENT = (
    "A document extractor reported an issue; technical details are withheld."
)


def _sanitize_warning(warning: Any) -> str:
    text = str(warning).strip()
    if not text:
        return ""
    if _PATH_LIKE_PATTERN.search(text):
        return _SAFE_WARNING_REPLACEMENT
    return text[:500]


def _sanitize_warnings(warnings: Sequence[Any]) -> List[str]:
    sanitized: List[str] = []
    for warning in warnings:
        cleaned = _sanitize_warning(warning)
        if cleaned and cleaned not in sanitized:
            sanitized.append(cleaned)
    return sanitized


def _extraction_failure_details(extraction: ExtractionResult) -> Tuple[str, str]:
    """Return a safe (error_code, error) pair for an unverified extraction."""
    if extraction.extraction_status == ExtractionStatus.ENCRYPTED:
        return (
            "pdf_encrypted",
            "Document is encrypted or password-protected and could not be extracted.",
        )
    if extraction.extraction_status == ExtractionStatus.UNAVAILABLE:
        return (
            "extractor_unavailable",
            "A required document extractor is not available.",
        )
    if extraction.ocr_status == OcrStatus.LANGUAGE_UNAVAILABLE:
        return (
            "ocr_language_unavailable",
            "Required OCR language data is unavailable; document text could not be extracted.",
        )
    if extraction.ocr_status == OcrStatus.FAILED and extraction.method in (
        "image_pil_only",
        "pdf_pymupdf",
    ):
        return (
            "ocr_failed",
            "OCR failed; document text could not be extracted.",
        )
    return ("extraction_failed", "Document extraction failed safely.")


def _finding_document_ids(finding: Finding) -> List[str]:
    ids: List[str] = []
    for item in finding.linked_evidence:
        document_id = item.provenance.document_id
        if document_id not in ids:
            ids.append(document_id)
    details = finding.detector_details if isinstance(finding.detector_details, dict) else {}
    if not ids:
        raw_docs = details.get("document_ids")
        if isinstance(raw_docs, list):
            for raw in raw_docs:
                if isinstance(raw, str) and raw and raw not in ids:
                    ids.append(raw)
        if not ids:
            raw_single = details.get("document_id")
            if isinstance(raw_single, str) and raw_single:
                ids.append(raw_single)
    return ids


async def _read_documents(
    files: Sequence[UploadFile],
    document_ids: Sequence[str],
    *,
    per_document_limit: int,
    total_limit: int,
) -> List[Tuple[str, str, str, bytes]]:
    entries: List[Tuple[str, str, str, bytes]] = []
    total_bytes = 0
    for upload, document_id in zip(files, document_ids):
        if not upload.filename:
            raise HTTPException(status_code=400, detail="Filename is required for every document.")
        content = await upload.read(per_document_limit + 1)
        try:
            await upload.close()
        except Exception:  # noqa: BLE001 - closing an upload is best effort
            pass
        if len(content) > per_document_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    "A document exceeds the maximum allowed size of "
                    f"{per_document_limit} bytes."
                ),
            )
        total_bytes += len(content)
        if total_bytes > total_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    "Total document size exceeds the maximum allowed limit of "
                    f"{total_limit} bytes."
                ),
            )
        try:
            safe_name, ext = validate_upload(
                upload.filename, content, per_document_limit
            )
        except SecurityValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc))
        entries.append((document_id, safe_name, ext, content))
    return entries


@router.post("/analyze/multi-document")
async def analyze_multi_document(
    files: Optional[List[UploadFile]] = File(default=None),
    document_ids: Optional[List[str]] = Form(default=None),
):
    """Analyze multiple uploaded documents with explicit, unique document IDs."""
    try:
        config = get_runtime_config()
    except Exception:
        raise HTTPException(
            status_code=500, detail="Stage 5 configuration could not be loaded."
        )

    if not config.feature_flags.multi_document:
        raise HTTPException(
            status_code=403,
            detail="Multi-document analysis is disabled by configuration.",
        )

    uploads = list(files or [])
    raw_ids = list(document_ids or [])
    limits = config.limits

    if not uploads:
        raise HTTPException(
            status_code=400, detail="At least one document file is required."
        )
    if not raw_ids:
        raise HTTPException(
            status_code=400,
            detail="An explicit document_id is required for every document.",
        )
    if len(raw_ids) != len(uploads):
        raise HTTPException(
            status_code=400,
            detail="The number of document_ids must match the number of files.",
        )
    if len(uploads) > limits.max_documents_per_request:
        raise HTTPException(
            status_code=413,
            detail=(
                "Too many documents. Maximum documents per request is "
                f"{limits.max_documents_per_request}."
            ),
        )

    normalized_ids: List[str] = []
    seen_ids: set = set()
    for raw_id in raw_ids:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise HTTPException(
                status_code=400, detail="document_id must be a non-empty string."
            )
        document_id = raw_id.strip()
        if len(document_id) > _MAX_DOCUMENT_ID_CHARS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "document_id exceeds the maximum length of "
                    f"{_MAX_DOCUMENT_ID_CHARS} characters."
                ),
            )
        if any(ord(char) < 32 or ord(char) == 127 for char in document_id):
            raise HTTPException(
                status_code=400,
                detail="document_id contains invalid control characters.",
            )
        if document_id in seen_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Duplicate document_id '{document_id}' is not allowed.",
            )
        seen_ids.add(document_id)
        normalized_ids.append(document_id)

    per_document_limit = min(
        int(MAX_FILE_SIZE_BYTES), int(limits.max_document_bytes)
    )
    total_limit = int(limits.max_total_document_bytes)
    entries = await _read_documents(
        uploads,
        normalized_ids,
        per_document_limit=per_document_limit,
        total_limit=total_limit,
    )

    start = time.perf_counter()
    document_records: List[Dict[str, Any]] = []
    eligible_documents: List[Stage5Document] = []
    skipped_document_entries: List[Dict[str, Any]] = []

    for document_id, safe_name, ext, content in entries:
        file_hash = hashlib.sha256(content).hexdigest()
        record: Dict[str, Any] = {
            "document_id": document_id,
            "filename": safe_name,
            "file_type": ext,
            "file_size": len(content),
            "file_hash": file_hash,
            "status": "analyzed",
            "error_code": None,
            "error": None,
            "detected_mime": None,
            "warnings": [],
            "extraction": None,
            "segments_count": 0,
            "findings_count": 0,
            "findings_by_detector": {},
        }
        try:
            with safe_temporary_file(content, suffix=ext) as temp_path:
                extraction, detected_mime = extract(content, safe_name)
        except Exception:  # noqa: BLE001 - never expose raw exception/path text
            record["status"] = "extraction_failed"
            record["error_code"] = "extraction_failed"
            record["error"] = "Document extraction failed safely."
            skipped_document_entries.append(
                {
                    "document_id": document_id,
                    "filename": safe_name,
                    "reason": "extraction_failed",
                }
            )
            document_records.append(record)
            continue

        flag_no_extractable_text(extraction)
        warnings = _sanitize_warnings(extraction.warnings)
        record["detected_mime"] = detected_mime
        record["warnings"] = warnings

        if extraction.method == "unsupported":
            record["status"] = "unsupported"
            record["error_code"] = "unsupported_file_type"
            record["error"] = "Unsupported document type."
            skipped_document_entries.append(
                {
                    "document_id": document_id,
                    "filename": safe_name,
                    "reason": "unsupported_file_type",
                }
            )
            document_records.append(record)
            continue

        extraction_dump = extraction.model_dump(mode="json")
        extraction_dump["warnings"] = warnings
        record["extraction"] = extraction_dump
        record["segments_count"] = len(extraction.segments)

        if extraction.extraction_status in UNVERIFIED_EXTRACTION_STATUSES:
            error_code, error_message = _extraction_failure_details(extraction)
            record["status"] = "extraction_failed"
            record["error_code"] = error_code
            record["error"] = error_message
            skipped_document_entries.append(
                {
                    "document_id": document_id,
                    "filename": safe_name,
                    "reason": error_code,
                }
            )
            document_records.append(record)
            continue

        eligible_documents.append(
            Stage5Document(
                document_id=document_id,
                filename=safe_name,
                segments=list(extraction.segments),
            )
        )
        document_records.append(record)

    extra_limitations: List[str] = []
    if skipped_document_entries:
        extra_limitations.append(
            "One or more documents could not be extracted or were unsupported; "
            "Stage 5 findings cover eligible documents only."
        )

    try:
        outcome = analyze_multi_document_stage5(
            eligible_documents,
            config=config,
            documents_requested=len(entries),
            skipped_documents=skipped_document_entries,
            extra_limitations=extra_limitations,
        )
    except Exception:  # noqa: BLE001 - never leak internal exception details
        raise HTTPException(status_code=500, detail="Stage 5 analysis failed safely.")

    findings_by_document: Dict[str, List[Finding]] = {
        doc.document_id: [] for doc in eligible_documents
    }
    for finding in outcome.findings:
        for document_id in _finding_document_ids(finding):
            if document_id in findings_by_document:
                findings_by_document[document_id].append(finding)

    for record in document_records:
        doc_findings = findings_by_document.get(record["document_id"], [])
        record["findings_count"] = len(doc_findings)
        by_detector: Dict[str, int] = {}
        for finding in doc_findings:
            by_detector[finding.detector] = by_detector.get(finding.detector, 0) + 1
        record["findings_by_detector"] = {
            key: by_detector[key] for key in sorted(by_detector)
        }

    linked_evidence_records: List[Stage5LinkedEvidenceRecord] = []
    for finding in outcome.findings:
        for item in finding.linked_evidence:
            linked_evidence_records.append(
                Stage5LinkedEvidenceRecord(
                    finding_id=finding.finding_id,
                    finding_type=finding.finding_type,
                    detector=finding.detector,
                    provenance=item.provenance,
                    evidence_span=item.evidence_span,
                    role=item.role,
                    rationale=item.rationale,
                )
            )

    documents_analyzed = sum(
        1 for record in document_records if record["status"] == "analyzed"
    )
    documents_failed = len(document_records) - documents_analyzed

    response = Stage5MultiDocumentResponse(
        schema_version=STAGE5_API_SCHEMA_VERSION,
        analysis_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        status=outcome.status,
        documents_requested=len(entries),
        documents_analyzed=documents_analyzed,
        documents_failed=documents_failed,
        feature_flags=config.feature_flags.model_dump(),
        limits=config.limits.model_dump(mode="json"),
        documents=[Stage5DocumentRecord(**record) for record in document_records],
        findings=outcome.findings,
        finding_count=len(outcome.findings),
        linked_evidence=linked_evidence_records,
        analysis=outcome.metadata,
        notes=[
            "Cross-document and context-trigger findings are deterministic rule "
            "matches; semantic findings carry calibrated probabilities only in "
            "their detector_details and those probabilities are separate from "
            "heuristic aggregate risk.",
            "Evidence spans use Python Unicode code point offsets into each "
            "segment's original extracted text; linked evidence preserves "
            "document ID, filename, segment ID, segment type, and provenance.",
        ],
    )
    payload = response.model_dump(mode="json")
    payload["processing_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return JSONResponse(content=payload)
