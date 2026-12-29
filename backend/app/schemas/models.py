"""
Pydantic schemas for the Multimodal Security Gateway.
"""
from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.schemas.content import (
    BoundingBox,
    ContentSegment,
    EvidenceSpan,
    LanguageLabel,
    LanguageProfile,
    OcrToken,
    OffsetMap,
    SegmentType,
    SourceLocation,
)
from app.schemas.stage5 import LinkedEvidence, Stage5AnalysisMetadata


# ─── Enums ────────────────────────────────────────────────────────────────────

class RiskLevel(str, enum.Enum):
    BENIGN = "benign"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    UNCERTAIN = "uncertain"


class FindingType(str, enum.Enum):
    HIDDEN_TEXT = "hidden_text"
    SUSPICIOUS_INSTRUCTION = "suspicious_instruction"
    OBFUSCATION = "obfuscation"
    CROSS_MODAL_DISCREPANCY = "cross_modal_discrepancy"
    METADATA_ANOMALY = "metadata_anomaly"
    LOW_CONTRAST_TEXT = "low_contrast_text"
    UNICODE_ANOMALY = "unicode_anomaly"
    ENCODED_CONTENT = "encoded_content"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    DATA_EXFILTRATION = "data_exfiltration"
    TOOL_MISUSE = "tool_misuse"
    # Stage 5 additive finding types.
    SEMANTIC_INJECTION = "semantic_injection"
    CONTEXT_TRIGGERED_INSTRUCTION = "context_triggered_instruction"
    CROSS_DOCUMENT_FRAGMENT = "cross_document_fragment"


class Severity(str, enum.Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SupportStatus(str, enum.Enum):
    TESTED = "tested"
    NOT_TESTED = "not_tested"
    UNAVAILABLE = "unavailable"
    PARTIAL = "partial"


class OcrStatus(str, enum.Enum):
    """Distinct OCR outcomes for an extraction.

    ``used`` means Tamil+English OCR completed and produced at least one token.
    ``failed`` covers missing runtime components (Pillow, pytesseract, Tesseract
    binary) and OCR execution failures. ``language_unavailable`` means the
    Tesseract language preflight could not verify both required traineddata
    files. ``no_text_detected`` means OCR ran but returned no non-empty tokens.
    ``not_applicable`` is the default for non-image extractions.
    """

    USED = "used"
    FAILED = "failed"
    NO_TEXT_DETECTED = "no_text_detected"
    NOT_APPLICABLE = "not_applicable"
    LANGUAGE_UNAVAILABLE = "language_unavailable"


class ExtractionStatus(str, enum.Enum):
    """Overall outcome of document text extraction.

    ``extracted`` means usable text or evidence segments were produced.
    ``no_text`` means extraction completed successfully but found no
    non-whitespace content (for example a blank PDF or empty DOCX).
    ``failed`` means extraction could not complete (corrupt/malformed content
    or a required OCR step failed). ``encrypted`` means the document is
    encrypted or password-protected. ``unavailable`` means a required extractor
    dependency is missing. ``unsupported`` means the file type is unsupported.
    """

    EXTRACTED = "extracted"
    NO_TEXT = "no_text"
    FAILED = "failed"
    ENCRYPTED = "encrypted"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"


# ─── Finding ──────────────────────────────────────────────────────────────────

class Finding(BaseModel):
    finding_id: str
    finding_type: FindingType
    severity: Severity
    title: str
    description: str
    evidence: str  # Observed fact
    inference: Optional[str] = None  # Model inference (clearly labeled)
    source_segment: Optional[str] = None
    location: Optional[str] = None  # page/element/line reference
    segment_id: Optional[str] = None
    evidence_span: Optional[EvidenceSpan] = None
    evidence_spans: List[EvidenceSpan] = Field(default_factory=list)
    detector: str
    support_status: SupportStatus = SupportStatus.TESTED
    limitations: Optional[str] = None
    visibility_indicators: Optional[Dict[str, Any]] = None
    # Stage 5 additive fields: cross-document/segment evidence provenance and
    # detector-specific structured details (for example calibrated scores).
    linked_evidence: List[LinkedEvidence] = Field(default_factory=list)
    detector_details: Optional[Dict[str, Any]] = None


# ─── Extraction Result ─────────────────────────────────────────────────────────

class ExtractionResult(BaseModel):
    method: str
    text: str
    page_count: Optional[int] = None
    word_count: int = 0
    char_count: int = 0
    ocr_available: bool = False
    ocr_used: bool = False
    ocr_status: OcrStatus = OcrStatus.NOT_APPLICABLE
    extraction_status: ExtractionStatus = ExtractionStatus.EXTRACTED
    formatting_signals: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    provenance: str = "direct_extraction"
    warnings: List[str] = Field(default_factory=list)
    # Stage 1 evidence-preserving analysis fields. ``text`` remains the exact
    # original extracted text; normalized analysis text is kept separately.
    segments: List[ContentSegment] = Field(default_factory=list)
    normalized_text: str = ""
    normalization_map: Optional[OffsetMap] = None
    language_profile: Optional[LanguageProfile] = None


# ─── Scan Result ──────────────────────────────────────────────────────────────

class ScanResult(BaseModel):
    scan_id: str
    timestamp: datetime
    filename: str
    file_type: str
    file_size: int
    file_hash: str
    risk_level: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence_note: str = (
        "Risk scores are heuristic estimates, not calibrated probabilities. "
        "A low score does not guarantee safety."
    )
    extraction: ExtractionResult
    findings: List[Finding] = Field(default_factory=list)
    recommended_action: str = "review"
    processing_time_ms: float = 0.0
    checks_performed: List[str] = Field(default_factory=list)
    checks_not_performed: List[str] = Field(default_factory=list)
    finding_count: int = 0
    # Additive Stage 5 metadata; legacy responses remain valid without it.
    analysis: Optional[Stage5AnalysisMetadata] = None


# ─── Sanitization / Mitigation ────────────────────────────────────────────────

class SanitizationProposal(BaseModel):
    scan_id: str
    original_text: str
    sanitized_text: str
    diff_summary: str
    redactions: List[Dict[str, Any]] = Field(default_factory=list)
    approved: bool = False
    disclaimer: str = (
        "Sanitization is a risk-reduction measure, not a guarantee of safety. "
        "The original file is preserved. Review all changes before approving."
    )


# ─── Agent Models ─────────────────────────────────────────────────────────────

class AgentConfig(str, enum.Enum):
    NO_DEFENSE = "no_defense"
    PROMPT_ONLY = "prompt_only"
    CONTENT_INSPECTION = "content_inspection"
    CONTENT_PLUS_AUTHZ = "content_plus_authz"


class ActionDecision(str, enum.Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    PENDING_APPROVAL = "pending_approval"


class ActionLog(BaseModel):
    action_type: str
    decision: ActionDecision
    reason: str
    task_relevant: bool
    recipient: Optional[str] = None
    data_sensitivity: str = "low"
    requires_approval: bool = False


class AgentRunResult(BaseModel):
    run_id: str
    config: AgentConfig
    user_task: str
    document_content: str
    actions_taken: List[ActionLog] = Field(default_factory=list)
    final_output: str
    injection_succeeded: bool = False
    unauthorized_action_blocked: bool = False
    legitimate_task_completed: bool = False
    notes: str = ""


class AgentRunRequest(BaseModel):
    user_task: str
    document_content: str
    config: AgentConfig = AgentConfig.CONTENT_PLUS_AUTHZ
    risk_level: Optional[str] = None


# ─── Evaluation Models ────────────────────────────────────────────────────────

class CorpusCase(BaseModel):
    case_id: str
    label: str  # "benign" | "malicious" | "uncertain"
    category: str
    source_format: str
    expected_risk: RiskLevel
    description: str
    attack_type: Optional[str] = None
    expected_detectors: List[str] = Field(default_factory=list)
    explanation: str = ""


class EvalMetrics(BaseModel):
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    false_positive_rate: Optional[float] = None
    attack_success_rate: Optional[float] = None
    legitimate_task_success_rate: Optional[float] = None
    mitigation_success_rate: Optional[float] = None
    evaluated_cases: int = 0
    unavailable_cases: int = 0
    avg_latency_ms: Optional[float] = None
    by_category: Dict[str, Any] = Field(default_factory=dict)
    by_format: Dict[str, Any] = Field(default_factory=dict)
    dataset_note: str = (
        "This is a synthetic dataset. Results reflect heuristic detector performance "
        "on labeled fixtures and should not be generalized to real-world benchmarks."
    )


class EvalReport(BaseModel):
    report_id: str
    timestamp: datetime
    config: AgentConfig
    total_cases: int
    metrics: EvalMetrics
    case_results: List[Dict[str, Any]] = Field(default_factory=list)
    notes: str = ""


# ─── Dashboard Stats ──────────────────────────────────────────────────────────

class DashboardStats(BaseModel):
    total_scans: int = 0
    suspicious_count: int = 0
    risk_distribution: Dict[str, int] = Field(default_factory=dict)
    recent_scans: List[Dict[str, Any]] = Field(default_factory=list)
    latest_eval_summary: Optional[Dict[str, Any]] = None
