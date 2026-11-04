"""
Health and dependency status endpoints.
"""
from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter

from app.core.config import ALLOWED_EXTENSIONS, APP_VERSION, MAX_FILE_SIZE_BYTES
from app.core.deps import get_dependency_report

router = APIRouter(tags=["Health & Status"])


@router.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": APP_VERSION,
        "disclaimer": "Research prototype only. Not a production security system.",
    }


@router.get("/status/dependencies")
def dependency_status():
    """Check availability of optional dependencies (OCR, PDF, DOCX parsers)."""
    return {
        "dependencies": get_dependency_report(),
        "supported_formats": sorted(list(ALLOWED_EXTENSIONS)),
        "max_file_size_bytes": MAX_FILE_SIZE_BYTES,
    }
