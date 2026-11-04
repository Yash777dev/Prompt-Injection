"""
Mitigation and sanitization proposal endpoint.
Proposes redactions for user review without altering or overwriting original content.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, validate_upload
from app.detectors import run_detection_pipeline
from app.extractors import extract
from app.services.sanitizer import build_sanitization_proposal

router = APIRouter(tags=["Mitigation"])


@router.post("/sanitize")
async def sanitize_file(file: UploadFile = File(...)):
    """
    Propose sanitization for an uploaded file.
    Does NOT apply changes — returns proposal only.
    Original file is preserved.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    content = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File exceeds maximum size limit of {max_mb}MB.")

    try:
        safe_name, _ = validate_upload(file.filename, content, MAX_FILE_SIZE_BYTES)
    except SecurityValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    scan_id = str(uuid.uuid4())
    extraction, detected_mime = extract(content, safe_name)
    findings, _, _ = run_detection_pipeline(extraction, detected_mime)

    proposal = build_sanitization_proposal(
        scan_id=scan_id,
        original_text=extraction.text,
        findings=findings,
    )

    return proposal.model_dump()
