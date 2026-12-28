"""
File upload and analysis endpoint.
Enforces security validation, safe temporary files, multi-modal extraction,
multilingual preprocessing & semantic detection, passive trigger matching, and risk scoring.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, safe_temporary_file, validate_upload
from app.database import save_scan
from app.database.db import save_trigger_analysis
from app.detectors import aggregate_risk
from app.detectors.pipeline import run_extended_detection_pipeline
from app.extractors import extract
from app.schemas.models import AnalysisStatus, AppContext, RiskLevel, TriggerActivationStatus

router = APIRouter(tags=["Analysis"])


@router.post("/analyze")
async def analyze_file(
    file: UploadFile = File(...),
    context_json: Optional[str] = Form(default=None),
):
    """
    Analyze an uploaded file for prompt injection, multilingual/OCR evasion,
    and context-triggered instructions. Every upload is treated as untrusted data.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    content = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {max_mb}MB.",
        )

    try:
        safe_name, ext = validate_upload(file.filename, content, MAX_FILE_SIZE_BYTES)
    except SecurityValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    app_context: Optional[AppContext] = None
    if context_json and context_json.strip():
        try:
            app_context = AppContext(**json.loads(context_json))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid context_json: {e}")

    scan_id = str(uuid.uuid4())
    file_hash = hashlib.sha256(content).hexdigest()

    start = time.perf_counter()
    with safe_temporary_file(content, suffix=ext) as _temp_path:
        try:
            extraction, detected_mime = extract(content, safe_name)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Extraction failed: {e}")

    try:
        findings, checks_done, checks_not, trigger_findings, prep = run_extended_detection_pipeline(
            extraction=extraction,
            file_type=detected_mime,
            doc_id=scan_id,
            filename=safe_name,
            context=app_context,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    risk_level, risk_score = aggregate_risk(findings)
    if extraction.analysis_status == AnalysisStatus.UNAVAILABLE and risk_level == RiskLevel.BENIGN:
        risk_level = RiskLevel.UNCERTAIN
    processing_ms = (time.perf_counter() - start) * 1000

    recommended_action = {
        RiskLevel.BENIGN: "no_action",
        RiskLevel.LOW: "review",
        RiskLevel.MEDIUM: "review_and_consider_sanitization",
        RiskLevel.HIGH: "quarantine_and_human_review",
        RiskLevel.CRITICAL: "quarantine_immediately",
        RiskLevel.UNCERTAIN: "manual_review",
    }.get(risk_level, "review")

    lang_profile = prep.language_profile if prep else {"primary_language": "unknown", "detected_languages": ["unknown"]}

    scan_data = {
        "scan_id": scan_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": safe_name,
        "file_type": ext,
        "file_size": len(content),
        "file_hash": file_hash,
        "risk_level": risk_level.value,
        "risk_score": risk_score,
        "analysis_status": extraction.analysis_status.value,
        "confidence_note": (
            "Risk scores are heuristic estimates, not calibrated probabilities. "
            "A low score does not guarantee safety. Untested or unavailable vectors may exist."
        ),
        "extraction": extraction.model_dump(),
        "findings": [f.model_dump() for f in findings],
        "detected_languages": lang_profile.get("detected_languages", ["unknown"]),
        "language_profile": lang_profile,
        "trigger_findings": [t.model_dump() for t in trigger_findings],
        "recommended_action": recommended_action,
        "processing_time_ms": round(processing_ms, 2),
        "checks_performed": checks_done,
        "checks_not_performed": checks_not,
        "finding_count": len(findings),
    }

    # Persist summary safely (do not store raw full document text in SQLite log)
    save_scan(
        {
            **scan_data,
            "extraction": {
                "method": extraction.method,
                "word_count": extraction.word_count,
                "char_count": extraction.char_count,
                "provenance": extraction.provenance,
                "analysis_status": extraction.analysis_status.value,
                "ocr_available": extraction.ocr_available,
                "ocr_used": extraction.ocr_used,
                "ocr_confidence": extraction.ocr_confidence,
                "detected_languages": extraction.detected_languages,
                "warnings": extraction.warnings,
            },
        }
    )

    # Also index trigger findings so unified Analyze Input uploads appear in Findings -> Context Triggers
    if trigger_findings:
        active_cnt = sum(1 for t in trigger_findings if t.activation_status == TriggerActivationStatus.ACTIVE)
        inactive_cnt = sum(1 for t in trigger_findings if t.activation_status == TriggerActivationStatus.INACTIVE)
        benign_cnt = sum(1 for t in trigger_findings if t.activation_status == TriggerActivationStatus.BENIGN_OR_QUOTED)
        save_trigger_analysis(
            {
                "analysis_id": scan_id,
                "timestamp": scan_data["timestamp"],
                "filename": safe_name,
                "analysis_status": extraction.analysis_status.value,
                "context_supplied": app_context is not None,
                "context": app_context.model_dump(mode="json") if app_context else None,
                "triggers": [t.model_dump(mode="json") for t in trigger_findings],
                "active_count": active_cnt,
                "inactive_count": inactive_cnt,
                "benign_or_quoted_count": benign_cnt,
                "risk_level": risk_level.value,
                "risk_score": risk_score,
                "recommended_action": recommended_action,
                "processing_time_ms": round(processing_ms, 2),
            }
        )

    return JSONResponse(content=scan_data)
