"""
Synthetic corpus management and fixture inspection endpoints.
"""
from __future__ import annotations

import base64
from fastapi import APIRouter, HTTPException

from app.services.corpus import (
    FIXTURE_DIR,
    generate_all_fixtures,
    get_corpus_metadata,
)

router = APIRouter(tags=["Corpus"])


@router.get("/corpus")
def list_corpus():
    """List synthetic benchmark test cases and research disclaimer."""
    return {
        "corpus": get_corpus_metadata(),
        "disclaimer": (
            "SYNTHETIC DATASET: All names, emails, and canary values are fake. "
            "Designed for heuristic testing; not a published benchmark."
        ),
    }


@router.post("/corpus/generate")
def generate_corpus():
    """Regenerate all synthetic fixture files deterministically."""
    result = generate_all_fixtures()
    return {
        "status": "ok",
        "generated": len(result["generated"]),
        "skipped": len(result["skipped"]),
        "details": result,
    }


@router.get("/corpus/{case_id}/content")
def get_fixture_content(case_id: str):
    """Return fixture file content for inspection or download (with path-traversal prevention)."""
    if not case_id.startswith("C") or not case_id[1:].isdigit():
        raise HTTPException(status_code=400, detail="Invalid case ID format. Expected 'C###'.")

    fixture_files = list(FIXTURE_DIR.glob(f"{case_id}_*"))
    if not fixture_files:
        raise HTTPException(
            status_code=404,
            detail=f"Fixture {case_id} not found. Run /api/corpus/generate first.",
        )

    path = fixture_files[0]

    # Path traversal protection: ensure file is directly inside FIXTURE_DIR
    try:
        path.resolve().relative_to(FIXTURE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Path traversal attempt blocked.")

    try:
        content = path.read_bytes()
        try:
            text = content.decode("utf-8")
            return {
                "case_id": case_id,
                "filename": path.name,
                "content": text,
                "encoding": "utf-8",
            }
        except UnicodeDecodeError:
            return {
                "case_id": case_id,
                "filename": path.name,
                "content": base64.b64encode(content).decode(),
                "encoding": "base64",
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading fixture: {e}")
