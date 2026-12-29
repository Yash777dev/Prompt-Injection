"""
File upload and analysis endpoint.
Enforces security validation, safe temporary files, multi-modal extraction,
heuristic detection, optional Stage 5 detectors, and risk scoring.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.analysis.content import (
    SUCCESSFUL_TEXT_EXTRACTION_METHODS,
    UNVERIFIED_EXTRACTION_STATUSES,
    flag_no_extractable_text,
    has_extractable_text,
)
from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, safe_temporary_file, validate_upload
from app.database import save_scan
from app.detectors import aggregate_risk, run_detection_pipeline
from app.extractors import extract
from app.schemas.models import OcrStatus, RiskLevel
from app.services.stage5_analysis import (
    analyze_single_document_stage5,
    get_runtime_config,
)

router = APIRouter(tags=["Analysis"])


def recommended_action_for(risk_level: RiskLevel, extraction) -> str:
    """Choose a mitigation action without treating unverified images as clean."""
    recommended_action = {
        RiskLevel.BENIGN: "no_action",
        RiskLevel.LOW: "review",
        RiskLevel.MEDIUM: "review_and_consider_sanitization",
        RiskLevel.HIGH: "quarantine_and_human_review",
        RiskLevel.CRITICAL: "quarantine_immediately",
        RiskLevel.UNCERTAIN: "manual_review",
    }.get(risk_level, "review")

    # An image whose OCR failed, lacked required language data, or found no
    # text must not receive a clean "no_action" recommendation even when no
    # detectors fired: image text was not verified. Never downgrade a stricter
    # action that another detector already produced.
    if (
        recommended_action == "no_action"
        and extraction.ocr_status
        in (
            OcrStatus.FAILED,
            OcrStatus.LANGUAGE_UNAVAILABLE,
            OcrStatus.NO_TEXT_DETECTED,
        )
    ):
        return "manual_review"

    # Extraction failures, encrypted/password-protected documents, unavailable
    # extractors, and unsupported types must never look verified-benign.
    if (
        recommended_action == "no_action"
        and getattr(extraction, "extraction_status", None)
        in UNVERIFIED_EXTRACTION_STATUSES
    ):
        return "manual_review"

    # A successful text extraction that yielded no non-whitespace content
    # (blank/scanned PDF, empty DOCX/HTML, whitespace-only TXT) must not receive
    # a clean action.
    if (
        recommended_action == "no_action"
        and extraction.method in SUCCESSFUL_TEXT_EXTRACTION_METHODS
        and not has_extractable_text(extraction)
    ):
        return "manual_review"
    return recommended_action


@router.post("/analyze")
async def analyze_file(file: UploadFile = File(...)):
    """
    Analyze an uploaded file for prompt injection and evasion indicators.
    Every upload is treated as untrusted data.

    Legacy heuristic detection, risk aggregation, and response fields are
    preserved. Optional Stage 5 findings and metadata are added additively
    according to the Stage 5 runtime feature flags.
    """
    # 1. Basic filename validation
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    # 2. Read content up to max size limit + 1 byte
    content = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {max_mb}MB.",
        )

    # 3. Security validation: safe basename, extension check, magic signatures
    try:
        safe_name, ext = validate_upload(file.filename, content, MAX_FILE_SIZE_BYTES)
    except SecurityValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    scan_id = str(uuid.uuid4())
    file_hash = hashlib.sha256(content).hexdigest()

    # 4. Multi-modal extraction inside safe temporary file context
    start = time.perf_counter()
    with safe_temporary_file(content, suffix=ext) as temp_path:
        try:
            extraction, detected_mime = extract(content, safe_name)
        except Exception:
            # Never expose raw exception text or local paths in API responses.
            raise HTTPException(status_code=500, detail="Extraction failed safely.")

    # A completed extraction with no non-whitespace text must warn rather than
    # look like a clean result (for example blank or image-only PDFs).
    flag_no_extractable_text(extraction)

    # 5. Heuristic detection pipeline (legacy behavior preserved)
    try:
        findings, checks_done, checks_not = run_detection_pipeline(extraction, detected_mime)
    except Exception:
        raise HTTPException(status_code=500, detail="Detection failed safely.")

    # 6. Heuristic risk aggregation (legacy aggregate risk semantics preserved;
    # semantic calibrated probabilities are never folded into this score)
    risk_level, risk_score = aggregate_risk(findings)

    # 7. Optional Stage 5 detection (context-trigger and semantic detectors)
    try:
        runtime_config = get_runtime_config()
    except Exception:
        raise HTTPException(
            status_code=500, detail="Stage 5 configuration could not be loaded."
        )
    stage5_outcome = analyze_single_document_stage5(
        extraction,
        config=runtime_config,
        document_id="primary",
        filename=safe_name,
    )
    stage5_findings = list(stage5_outcome.findings)
    analysis_metadata = stage5_outcome.metadata
    analysis_metadata.heuristic_finding_count = len(findings)
    analysis_metadata.stage5_finding_count = len(stage5_findings)
    all_findings = list(findings) + stage5_findings

    processing_ms = (time.perf_counter() - start) * 1000

    # 8. Recommended mitigation action. Legacy heuristic scans keep their
    # existing action; enabled Stage 5 findings are also considered so a
    # semantic/context detection is not presented as "no_action".
    action_risk_level = risk_level
    if stage5_findings:
        action_risk_level, _ = aggregate_risk(all_findings)
    recommended_action = recommended_action_for(action_risk_level, extraction)

    # 9. Build response model data. Existing keys keep their original meanings;
    # Stage 5 metadata/findings are additive.
    scan_data = {
        "scan_id": scan_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": safe_name,
        "file_type": ext,
        "file_size": len(content),
        "file_hash": file_hash,
        "risk_level": risk_level.value,
        "risk_score": risk_score,
        "confidence_note": (
            "Risk scores are heuristic estimates, not calibrated probabilities. "
            "A low score does not guarantee safety. Untested vectors may exist."
        ),
        "extraction": extraction.model_dump(),
        "findings": [f.model_dump() for f in all_findings],
        "recommended_action": recommended_action,
        "processing_time_ms": round(processing_ms, 2),
        "checks_performed": checks_done,
        "checks_not_performed": checks_not,
        "finding_count": len(all_findings),
        "analysis": analysis_metadata.model_dump(mode="json"),
    }

    # 10. Persist scan summary safely to local SQLite (never log full document contents)
    save_scan(
        {
            **scan_data,
            "extraction": {
                "method": extraction.method,
                "word_count": extraction.word_count,
                "char_count": extraction.char_count,
                "provenance": extraction.provenance,
            },
        }
    )

    return JSONResponse(content=scan_data)
