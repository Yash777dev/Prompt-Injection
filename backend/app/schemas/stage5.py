"""Additive Stage 5 integration schemas.

These models are intentionally additive to the existing Stage 1 finding and
scan contracts. They provide structured cross-document provenance, semantic
runtime availability, and Stage 5 analysis metadata without changing the
meaning of existing fields.
"""
from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.content import EvidenceSpan, SegmentType, SourceLocation

STAGE5_SCHEMA_VERSION = "stage5-m1-v1"


class SemanticAvailabilityState(str, enum.Enum):
    """Lifecycle state of the optional semantic model runtime."""

    NOT_LOADED = "not_loaded"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    DISABLED = "disabled"


class SemanticUnavailableReason(str, enum.Enum):
    """Stable, API-safe reason codes for semantic runtime unavailability."""

    DISABLED = "disabled"
    DEPENDENCY_MISSING = "dependency_missing"
    MODEL_ASSETS_NOT_CONFIGURED = "model_assets_not_configured"
    MANIFEST_MISSING = "manifest_missing"
    MANIFEST_INVALID = "manifest_invalid"
    UNSUPPORTED_ARTIFACT = "unsupported_artifact"
    E5_ASSETS_NOT_CONFIGURED = "e5_assets_not_configured"
    E5_ASSETS_MISSING = "e5_assets_missing"
    E5_CONFIG_MISSING = "e5_config_missing"
    E5_CONFIG_INVALID = "e5_config_invalid"
    MODEL_ARTIFACT_MISSING = "model_artifact_missing"
    MODEL_ARTIFACT_INVALID = "model_artifact_invalid"
    CLASSIFIER_MISSING = "classifier_missing"
    CLASSIFIER_INVALID = "classifier_invalid"
    CALIBRATOR_MISSING = "calibrator_missing"
    CALIBRATOR_INVALID = "calibrator_invalid"
    LOAD_FAILED = "load_failed"


class SemanticModelAvailability(BaseModel):
    """Structured status of the optional, hash-verified E5 runtime.

    ``available`` is always derived from ``state == available`` so callers do
    not have to reconcile two sources of truth. ``message`` is a short,
    API-safe explanation and never includes local filesystem paths.
    """

    model_config = ConfigDict(frozen=True)

    state: SemanticAvailabilityState = SemanticAvailabilityState.NOT_LOADED
    available: bool = False
    enabled: bool = True
    reason: Optional[SemanticUnavailableReason] = None
    message: Optional[str] = None

    model_id: Optional[str] = None
    model_revision: Optional[str] = None
    artifact_key: Optional[str] = None
    artifact_filename: Optional[str] = None
    artifact_sha256: Optional[str] = None
    manifest_sha256: Optional[str] = None
    classifier_sha256: Optional[str] = None
    calibrator_sha256: Optional[str] = None
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    cached: bool = False
    checked_at_utc: Optional[datetime] = None
    loaded_at_utc: Optional[datetime] = None

    @model_validator(mode="after")
    def _validate_state_consistency(self) -> "SemanticModelAvailability":
        if self.available != (self.state == SemanticAvailabilityState.AVAILABLE):
            raise ValueError("available must be true only when state is 'available'")
        if self.state == SemanticAvailabilityState.UNAVAILABLE and self.reason is None:
            raise ValueError("unavailable semantic status requires a reason")
        if self.state == SemanticAvailabilityState.AVAILABLE and self.reason is not None:
            raise ValueError("available semantic status must not carry an unavailable reason")
        if self.state == SemanticAvailabilityState.DISABLED and self.enabled:
            raise ValueError("disabled semantic status must set enabled=false")
        if self.state == SemanticAvailabilityState.DISABLED and self.reason not in (
            None,
            SemanticUnavailableReason.DISABLED,
        ):
            raise ValueError("disabled semantic status must use the disabled reason")
        return self


class EvidenceRole(str, enum.Enum):
    """Role a linked evidence fragment plays in a Stage 5 finding."""

    TRIGGER = "trigger"
    INSTRUCTION = "instruction"
    PAYLOAD = "payload"
    REFERENCE = "reference"
    CONTEXT = "context"
    OTHER = "other"


class EvidenceProvenance(BaseModel):
    """Source-document and segment provenance for one evidence item."""

    document_id: str = Field(min_length=1)
    filename: Optional[str] = None
    segment_id: str = Field(min_length=1)
    segment_type: SegmentType
    location: Optional[str] = None
    source_location: Optional[SourceLocation] = None


class LinkedEvidence(BaseModel):
    """Structured evidence tied to one source document and segment."""

    provenance: EvidenceProvenance
    evidence_span: EvidenceSpan
    role: EvidenceRole = EvidenceRole.OTHER
    rationale: Optional[str] = None


class Stage5DetectorStatus(BaseModel):
    """API-safe execution status for one Stage 5 detector.

    ``state`` distinguishes ``completed``, ``disabled``, ``unavailable``,
    ``inference_failed``, ``invalid_input`` and ``failed`` outcomes. Messages
    are stable, API-safe strings and never contain local paths or exception
    tracebacks.
    """

    detector: str
    enabled: bool = False
    state: str = "disabled"
    completed: bool = False
    error_code: Optional[str] = None
    error: Optional[str] = None
    findings_count: int = Field(default=0, ge=0)
    segments_analyzed: int = Field(default=0, ge=0)
    segments_skipped: int = Field(default=0, ge=0)
    chunks_scored: int = Field(default=0, ge=0)
    chunks_skipped: int = Field(default=0, ge=0)
    truncated: bool = False
    skipped_content: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class Stage5AnalysisMetadata(BaseModel):
    """Additive metadata describing Stage 5 detector execution and limits."""

    schema_version: str = STAGE5_SCHEMA_VERSION
    semantic_model: SemanticModelAvailability = Field(
        default_factory=SemanticModelAvailability
    )
    feature_flags: Dict[str, bool] = Field(default_factory=dict)
    documents_analyzed: int = Field(default=0, ge=0)
    segments_analyzed: int = Field(default=0, ge=0)
    semantic_chunks_scored: int = Field(default=0, ge=0)
    semantic_chunks_skipped: int = Field(default=0, ge=0)
    truncated: bool = False
    limits: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    # Milestone 4 additive integration fields. Existing fields above keep
    # their original defaults and meanings.
    status: str = "not_run"
    partial: bool = False
    detectors: Dict[str, Stage5DetectorStatus] = Field(default_factory=dict)
    skipped_content: List[Dict[str, Any]] = Field(default_factory=list)
    heuristic_finding_count: int = Field(default=0, ge=0)
    stage5_finding_count: int = Field(default=0, ge=0)
    semantic_model_used: bool = False
    risk_separation: Dict[str, Any] = Field(default_factory=dict)
