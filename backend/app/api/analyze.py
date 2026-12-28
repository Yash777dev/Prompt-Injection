"""
File upload and analysis endpoint.
Enforces security validation, safe temporary files, multi-modal extraction,
heuristic detection, and risk scoring.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, safe_temporary_file, validate_upload
from app.database import save_scan
from app.detectors import aggregate_risk, run_detection_pipeline
from app.extractors import extract
from app.schemas.models import OcrStatus, RiskLevel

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
    return recommended_action


@router.post("/analyze")
async def analyze_file(file: UploadFile = File(...)):
    """
    Analyze an uploaded file for prompt injection and evasion indicators.
    Every upload is treated as untrusted data.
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
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Extraction failed: {e}")

    # 5. Heuristic detection pipeline
    try:
        findings, checks_done, checks_not = run_detection_pipeline(extraction, detected_mime)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    # 6. Risk aggregation
    risk_level, risk_score = aggregate_risk(findings)
    processing_ms = (time.perf_counter() - start) * 1000

    # 7. Recommended mitigation action
    recommended_action = recommended_action_for(risk_level, extraction)

    # 8. Build response model data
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
        "findings": [f.model_dump() for f in findings],
        "recommended_action": recommended_action,
        "processing_time_ms": round(processing_ms, 2),
        "checks_performed": checks_done,
        "checks_not_performed": checks_not,
        "finding_count": len(findings),
    }

    # 9. Persist scan summary safely to local SQLite (never log full document contents)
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
