"""
Scan history and details endpoints.
"""
from __future__ import annotations

import uuid
from fastapi import APIRouter, HTTPException, Query
from app.database import get_scan_by_id, get_scans

router = APIRouter(tags=["Scans"])


@router.get("/scans")
def list_scans(limit: int = Query(50, ge=1, le=200)):
    """Retrieve recent scans ordered by timestamp."""
    return {"scans": get_scans(limit)}


@router.get("/scans/{scan_id}")
def get_scan(scan_id: str):
    """Retrieve full scan details and findings by scan UUID."""
    try:
        uuid.UUID(scan_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid scan ID format. UUID required.")

    result = get_scan_by_id(scan_id)
    if not result:
        raise HTTPException(status_code=404, detail="Scan not found.")
    return result
