"""Additive API schemas for Stage 5 Milestone 4 integration.

These models describe the multi-document analysis endpoint response and the
flattened linked-evidence view. They are additive to the frozen Stage 1 scan
contract and to the Milestone 1 Stage 5 schemas; legacy endpoints keep their
existing response shapes and field meanings.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.content import EvidenceSpan
from app.schemas.models import Finding, FindingType
from app.schemas.stage5 import (
    EvidenceProvenance,
    EvidenceRole,
    Stage5AnalysisMetadata,
)

STAGE5_API_SCHEMA_VERSION = "stage5-m4-v1"


class Stage5DocumentRecord(BaseModel):
    """Per-document extraction/provenance record for a multi-document request."""

    document_id: str = Field(min_length=1)
    filename: Optional[str] = None
    file_type: Optional[str] = None
    file_size: Optional[int] = Field(default=None, ge=0)
    file_hash: Optional[str] = None
    status: str = "analyzed"
    error_code: Optional[str] = None
    error: Optional[str] = None
    detected_mime: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    extraction: Optional[Dict[str, Any]] = None
    segments_count: int = Field(default=0, ge=0)
    findings_count: int = Field(default=0, ge=0)
    findings_by_detector: Dict[str, int] = Field(default_factory=dict)


class Stage5LinkedEvidenceRecord(BaseModel):
    """Flattened linked-evidence item carrying its owning finding identity."""

    finding_id: str
    finding_type: FindingType
    detector: str
    provenance: EvidenceProvenance
    evidence_span: EvidenceSpan
    role: EvidenceRole
    rationale: Optional[str] = None


class Stage5MultiDocumentResponse(BaseModel):
    """Response contract for ``POST /api/analyze/multi-document``."""

    schema_version: str = STAGE5_API_SCHEMA_VERSION
    analysis_id: str
    timestamp: datetime
    status: str
    documents_requested: int = Field(ge=1)
    documents_analyzed: int = Field(ge=0)
    documents_failed: int = Field(ge=0)
    feature_flags: Dict[str, bool] = Field(default_factory=dict)
    limits: Dict[str, Any] = Field(default_factory=dict)
    documents: List[Stage5DocumentRecord] = Field(default_factory=list)
    findings: List[Finding] = Field(default_factory=list)
    finding_count: int = Field(default=0, ge=0)
    linked_evidence: List[Stage5LinkedEvidenceRecord] = Field(default_factory=list)
    analysis: Stage5AnalysisMetadata
    notes: List[str] = Field(default_factory=list)


__all__ = [
    "STAGE5_API_SCHEMA_VERSION",
    "Stage5DocumentRecord",
    "Stage5LinkedEvidenceRecord",
    "Stage5MultiDocumentResponse",
]
