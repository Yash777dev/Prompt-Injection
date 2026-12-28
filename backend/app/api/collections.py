"""
Feature 2 API — Cross-Document Fragmented Prompt-Injection Collection Analysis.
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from app.core.config import MAX_COLLECTION_FILES, MAX_FILE_SIZE_BYTES
from app.core.security import SecurityValidationError, validate_upload
from app.database.db import get_collection_by_id, get_collections, save_collection
from app.schemas.models import AppContext
from app.services.collection_analyzer import analyze_document_collection

router = APIRouter(tags=["Cross-Document Collections"])


@router.post("/collections/analyze")
async def analyze_collection(
    files: List[UploadFile] = File(...),
    context_json: Optional[str] = Form(default=None),
):
    """
    Analyze a collection of 2 to MAX_COLLECTION_FILES documents for both individual
    risks and coordinated cross-document fragmented prompt injections.
    """
    if len(files) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least 2 documents for cross-document analysis.",
        )
    if len(files) > MAX_COLLECTION_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_COLLECTION_FILES} files per collection.",
        )

    app_context: Optional[AppContext] = None
    if context_json and context_json.strip():
        try:
            app_context = AppContext(**json.loads(context_json))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid context_json: {e}")

    docs: List[Tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            raise HTTPException(status_code=400, detail="Every uploaded file must have a filename.")
        content = await f.read(MAX_FILE_SIZE_BYTES + 1)
        if len(content) > MAX_FILE_SIZE_BYTES:
            max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File '{f.filename}' exceeds maximum size of {max_mb}MB.",
            )
        try:
            safe_name, _ext = validate_upload(f.filename, content, MAX_FILE_SIZE_BYTES)
        except SecurityValidationError as e:
            raise HTTPException(status_code=e.status_code, detail=f"{f.filename}: {e}")
        docs.append((safe_name, content))

    result = analyze_document_collection(docs, context=app_context)
    payload = result.model_dump(mode="json")

    save_collection(payload)
    return JSONResponse(content=payload)


@router.get("/collections")
def list_collections(limit: int = Query(20, ge=1, le=100)):
    return {"collections": get_collections(limit)}


@router.get("/collections/{collection_id}")
def get_collection(collection_id: str):
    data = get_collection_by_id(collection_id)
    if not data:
        raise HTTPException(status_code=404, detail="Collection analysis not found.")
    return data

