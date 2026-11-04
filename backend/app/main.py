"""
Multimodal Security Gateway — FastAPI Application Entry Point.
Research prototype for detecting and mitigating prompt injection attacks in LLM agents.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

# Ensure backend root is always in sys.path
_backend_dir = Path(__file__).resolve().parent.parent
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import api_router
from app.core.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    CORS_ORIGINS,
)
from app.core.security import SecurityValidationError
from app.database import init_db
from app.services.corpus import FIXTURE_DIR, generate_all_fixtures


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager: sets up database and pre-generates fixtures."""
    # 1. Initialize SQLite tables
    init_db()

    # 2. Pre-generate synthetic fixtures if directory empty or absent
    if not FIXTURE_DIR.exists() or not any(FIXTURE_DIR.iterdir()):
        try:
            generate_all_fixtures()
        except Exception:
            pass

    yield


# FastAPI Application instance
app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
)

# CORS Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# Security validation exception handler
@app.exception_handler(SecurityValidationError)
async def security_validation_handler(request: Request, exc: SecurityValidationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": str(exc), "error_type": "security_validation_failure"},
    )


# Mount all modular API routes
app.include_router(api_router)


if __name__ == "__main__":
    import uvicorn
    from app.core.config import HOST, PORT

    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True)
