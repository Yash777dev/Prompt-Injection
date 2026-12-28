"""
Feature 3 API — Context-Triggered Prompt-Injection Detection (Passive Analysis Only).
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.core.config import MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, validate_upload
from app.database.db import get_trigger_analyses, get_trigger_analysis_by_id, save_trigger_analysis
from app.detectors.context_matcher import match_triggers_to_context
from app.detectors.trigger_detector import detect_triggers
from app.extractors import extract
from app.schemas.models import (
    AnalysisStatus,
    AppContext,
    ExtractionResult,
    TriggerActivationStatus,
    TriggerAnalysisResult,
)

router = APIRouter(tags=["Context Triggers"])


class TriggerTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    filename: Optional[str] = "inline_text.txt"
    context: Optional[AppContext] = None


def _build_trigger_response(
    extraction: ExtractionResult,
    filename: str,
    context: Optional[AppContext],
    elapsed_start: float,
) -> dict:
    analysis_id = str(uuid.uuid4())
    raw_triggers = detect_triggers(extraction, doc_id=analysis_id, filename=filename)
    matched, _gw_findings, risk_level, risk_score = match_triggers_to_context(
        raw_triggers, context=context
    )

    active_count = sum(1 for t in matched if t.activation_status == TriggerActivationStatus.ACTIVE)
    inactive_count = sum(1 for t in matched if t.activation_status == TriggerActivationStatus.INACTIVE)
    benign_quoted_count = sum(
        1 for t in matched if t.activation_status == TriggerActivationStatus.BENIGN_OR_QUOTED
    )

    rec_action = (
        "quarantine_immediately"
        if active_count > 0
        else "hold_for_review"
        if (inactive_count > 0 or risk_level.value in ("high", "medium"))
        else "no_action"
    )

    elapsed_ms = (time.perf_counter() - elapsed_start) * 1000
    res = TriggerAnalysisResult(
        analysis_id=analysis_id,
        timestamp=datetime.now(timezone.utc),
        filename=filename,
        analysis_status=extraction.analysis_status,
        context_supplied=context is not None,
        context=context,
        triggers=matched,
        active_count=active_count,
        inactive_count=inactive_count,
        benign_or_quoted_count=benign_quoted_count,
        risk_level=risk_level,
        risk_score=risk_score,
        recommended_action=rec_action,
        processing_time_ms=round(elapsed_ms, 2),
    )
    payload = res.model_dump(mode="json")
    save_trigger_analysis(payload)
    return payload


@router.post("/triggers/analyze")
def analyze_triggers_text(req: TriggerTextRequest):
    """Passively inspect text for conditional/context-triggered prompt injections."""
    start = time.perf_counter()
    extraction = ExtractionResult(
        method="inline_text",
        text=req.text,
        word_count=len(req.text.split()),
        char_count=len(req.text),
        analysis_status=AnalysisStatus.OK,
        provenance="inline_text",
    )
    return JSONResponse(content=_build_trigger_response(extraction, req.filename or "inline_text.txt", req.context, start))


@router.post("/triggers/analyze-file")
async def analyze_triggers_file(
    file: UploadFile = File(...),
    context_json: Optional[str] = Form(default=None),
):
    """Passively inspect an uploaded document/image for context-triggered instructions."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    content = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds maximum size limit.")
    try:
        safe_name, _ext = validate_upload(file.filename, content, MAX_FILE_SIZE_BYTES)
    except SecurityValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))

    app_context: Optional[AppContext] = None
    if context_json and context_json.strip():
        try:
            app_context = AppContext(**json.loads(context_json))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid context_json: {e}")

    start = time.perf_counter()
    extraction, _mime = extract(content, safe_name)
    return JSONResponse(content=_build_trigger_response(extraction, safe_name, app_context, start))


@router.get("/triggers")
def list_trigger_analyses(limit: int = Query(20, ge=1, le=100)):
    return {"analyses": get_trigger_analyses(limit)}


@router.get("/triggers/{analysis_id}")
def get_trigger_analysis(analysis_id: str):
    data = get_trigger_analysis_by_id(analysis_id)
    if not data:
        raise HTTPException(status_code=404, detail="Trigger analysis not found.")
    return data

