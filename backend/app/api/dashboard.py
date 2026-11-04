"""
Dashboard metrics and stats endpoint.
"""
from __future__ import annotations

from fastapi import APIRouter
from app.database import get_dashboard_stats

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard")
def dashboard():
    """Retrieve summary stats for the security dashboard."""
    return get_dashboard_stats()
