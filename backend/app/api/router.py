"""
Aggregated API Router for the Multimodal Security Gateway.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.agent import router as agent_router
from app.api.analyze import router as analyze_router
from app.api.collections import router as collections_router
from app.api.corpus import router as corpus_router
from app.api.dashboard import router as dashboard_router
from app.api.eval import router as eval_router
from app.api.health import router as health_router
from app.api.mitigation import router as mitigation_router
from app.api.scans import router as scans_router
from app.api.triggers import router as triggers_router

api_router = APIRouter(prefix="/api")

api_router.include_router(health_router)
api_router.include_router(dashboard_router)
api_router.include_router(analyze_router)
api_router.include_router(collections_router)
api_router.include_router(triggers_router)
api_router.include_router(scans_router)
api_router.include_router(mitigation_router)
api_router.include_router(corpus_router)
api_router.include_router(agent_router)
api_router.include_router(eval_router)
