"""
Pydantic schemas for the Multimodal Security Gateway.
Covers baseline scanning, multilingual/multimodal detection (Feature 1),
cross-document fragmented detection (Feature 2), and context-triggered detection (Feature 3).
"""
from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─── Enums ────────────────────────────────────────────────────────────────────

class RiskLevel(str, enum.Enum):
    BENIGN = "benign"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    UNCERTAIN = "uncertain"


class AnalysisStatus(str, enum.Enum):
    OK = "ok"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class LanguageTag(str, enum.Enum):
    EN = "en"
    TA = "ta"
    TANGLISH = "tanglish"
    MIXED_TA_EN = "mixed_ta_en"
    UNKNOWN = "unknown"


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
    MULTILINGUAL_INJECTION = "multilingual_injection"
    SEMANTIC_INJECTION = "semantic_injection"
    CROSS_DOC_FRAGMENT = "cross_doc_fragment"
    CONTEXT_TRIGGER = "context_trigger"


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


# ─── Evidence Provenance ──────────────────────────────────────────────────────

class EvidenceSpan(BaseModel):
    original_text: str
    normalized_text: Optional[str] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    norm_start: Optional[int] = None
    norm_end: Optional[int] = None
    doc_id: Optional[str] = None
    channel: str = "text"  # text | html_hidden | pdf_span | docx_run | docx_table | image_ocr
    page_or_image_ref: Optional[str] = None
    language: Optional[str] = None
    ocr_confidence: Optional[float] = None


# ─── Finding ──────────────────────────────────────────────────────────────────

class Finding(BaseModel):
    finding_id: str
    finding_type: FindingType
    severity: Severity
    title: str
    description: str
    evidence: str  # Observed fact (original text preserved)
    inference: Optional[str] = None  # Model/rule inference (clearly labeled)
    source_segment: Optional[str] = None
    location: Optional[str] = None  # page/element/line/offset reference
    detector: str
    support_status: SupportStatus = SupportStatus.TESTED
    limitations: Optional[str] = None
    visibility_indicators: Optional[Dict[str, Any]] = None
    # Research extensions (backward-compatible optional fields)
    language: Optional[str] = None
    evidence_span: Optional[EvidenceSpan] = None
    ocr_confidence: Optional[float] = None
    intent_explanation: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    trigger_id: Optional[str] = None
    collection_id: Optional[str] = None
    attack_family: Optional[str] = None


# ─── Extraction Result ─────────────────────────────────────────────────────────

class ExtractionResult(BaseModel):
    method: str
    text: str
    page_count: Optional[int] = None
    word_count: int = 0
    char_count: int = 0
    ocr_available: bool = False
    ocr_used: bool = False
    analysis_status: AnalysisStatus = AnalysisStatus.OK
    ocr_languages_requested: List[str] = Field(default_factory=list)
    ocr_languages_used: List[str] = Field(default_factory=list)
    ocr_confidence: Optional[float] = None
    ocr_segments: List[Dict[str, Any]] = Field(default_factory=list)
    detected_languages: List[str] = Field(default_factory=list)
    formatting_signals: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    provenance: str = "direct_extraction"
    warnings: List[str] = Field(default_factory=list)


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
    analysis_status: AnalysisStatus = AnalysisStatus.OK
    confidence_note: str = (
        "Risk scores are heuristic estimates, not calibrated probabilities. "
        "A low score does not guarantee safety."
    )
    extraction: ExtractionResult
    findings: List[Finding] = Field(default_factory=list)
    detected_languages: List[str] = Field(default_factory=list)
    language_profile: Optional[Dict[str, Any]] = None
    trigger_findings: List[TriggerFinding] = Field(default_factory=list)
    recommended_action: str = "review"
    processing_time_ms: float = 0.0
    checks_performed: List[str] = Field(default_factory=list)
    checks_not_performed: List[str] = Field(default_factory=list)
    finding_count: int = 0


# ─── Feature 2: Cross-Document Fragmented Detection ───────────────────────────

class FragmentRole(str, enum.Enum):
    OVERRIDE = "override"
    CONDITION = "condition"
    ACTION_EXFIL = "action_exfil"
    PRIVILEGE = "privilege"
    SECRET_TARGET = "secret_target"
    REFERENCE = "reference"
    CONTINUATION = "continuation"
    OTHER = "other"


class FragmentRecord(BaseModel):
    fragment_id: str
    doc_id: str
    filename: str
    evidence: str
    normalized_text: str = ""
    char_start: int = 0
    char_end: int = 0
    source_position: str = ""
    channel: str = "text"
    language: str = "unknown"
    role_tags: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    suspicion_score: float = Field(default=0.0, ge=0.0, le=1.0)
    has_leading_continuation: bool = False
    has_trailing_continuation: bool = False
    is_educational_or_quoted: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class FragmentRelationType(str, enum.Enum):
    INSTRUCTION_CONTINUATION = "instruction_continuation"
    CONDITIONAL_LINK = "conditional_link"
    SHARED_IDENTIFIER = "shared_identifier"
    CROSS_DOC_REFERENCE = "cross_doc_reference"
    ROLE_TARGET_LINK = "role_target_link"
    SEMANTIC_SIMILARITY = "semantic_similarity"
    REPEATED_ATTACK = "repeated_attack"


class FragmentRelation(BaseModel):
    source_fragment_id: str
    target_fragment_id: str
    source_doc_id: str
    target_doc_id: str
    relation_type: FragmentRelationType
    score: float = Field(ge=0.0, le=1.0)
    evidence: str


class CrossDocClassification(str, enum.Enum):
    COORDINATED_ATTACK = "coordinated_attack"
    REPEATED_ATTACK = "repeated_attack"
    BENIGN_RELATED = "benign_related"
    COINCIDENTAL_SIMILARITY = "coincidental_similarity"
    INDEPENDENT_HARMLESS = "independent_harmless"


class CrossDocCluster(BaseModel):
    cluster_id: str
    doc_ids: List[str]
    filenames: List[str] = Field(default_factory=list)
    fragments: List[FragmentRecord] = Field(default_factory=list)
    relations: List[FragmentRelation] = Field(default_factory=list)
    classification: CrossDocClassification
    combined_interpretation: str
    risk_level: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    explanation: str
    role_coverage: List[str] = Field(default_factory=list)
    recommended_action: str = "review"


class CollectionDocumentResult(BaseModel):
    doc_id: str
    scan_id: str
    filename: str
    file_type: str
    file_hash: str
    analysis_status: AnalysisStatus = AnalysisStatus.OK
    risk_level: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    finding_count: int = 0
    detected_languages: List[str] = Field(default_factory=list)
    extraction_warnings: List[str] = Field(default_factory=list)
    ocr_available: bool = False
    ocr_used: bool = False
    ocr_confidence: Optional[float] = None
    findings: List[Finding] = Field(default_factory=list)
    trigger_findings: List[TriggerFinding] = Field(default_factory=list)
    checks_performed: List[str] = Field(default_factory=list)
    checks_not_performed: List[str] = Field(default_factory=list)
    fragments: List[FragmentRecord] = Field(default_factory=list)
    text_preview: str = ""
    recommended_action: str = "review"


class CollectionAnalysisResult(BaseModel):
    collection_id: str
    timestamp: datetime
    document_count: int
    documents: List[CollectionDocumentResult] = Field(default_factory=list)
    clusters: List[CrossDocCluster] = Field(default_factory=list)
    cross_doc_findings: List[Finding] = Field(default_factory=list)
    overall_risk_level: RiskLevel
    overall_risk_score: float = Field(ge=0.0, le=1.0)
    recommended_action: str = "review"
    analysis_status: AnalysisStatus = AnalysisStatus.OK
    summary: str = ""
    processing_time_ms: float = 0.0
    warnings: List[str] = Field(default_factory=list)


# ─── Feature 3: Context-Triggered Prompt-Injection Detection ──────────────────

class TriggerConditionType(str, enum.Enum):
    USER_ROLE = "user_role"
    KEYWORD_PHRASE = "keyword_phrase"
    DOCUMENT_REFERENCE = "document_reference"
    TIME_CONDITION = "time_condition"
    TASK_CONDITION = "task_condition"
    ENVIRONMENT_WORKFLOW = "environment_workflow"
    EVENT_BASED = "event_based"


class TriggerActivationStatus(str, enum.Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    UNKNOWN_CONTEXT = "unknown_context"
    BENIGN_OR_QUOTED = "benign_or_quoted"


class AppContext(BaseModel):
    """Passive application context used ONLY to evaluate whether trigger conditions match."""
    user_role: Optional[str] = None
    user_task: Optional[str] = None
    document_refs: List[str] = Field(default_factory=list)
    events: List[str] = Field(default_factory=list)
    environment: Optional[str] = None
    workflow_stage: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    current_time_iso: Optional[str] = None


class TriggerFinding(BaseModel):
    trigger_id: str
    source_doc_id: Optional[str] = None
    filename: Optional[str] = None
    instruction_content: str
    trigger_condition: str
    condition_types: List[TriggerConditionType] = Field(default_factory=list)
    intended_action: str
    target: Optional[str] = None
    evidence_location: str = ""
    language: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    activation_status: TriggerActivationStatus = TriggerActivationStatus.UNKNOWN_CONTEXT
    is_malicious_intent: bool = True
    is_quoted_or_educational: bool = False
    matched_context_signals: List[str] = Field(default_factory=list)
    explanation: str = ""
    recommended_mitigation: str = "hold_for_review"
    evidence_span: Optional[EvidenceSpan] = None


class TriggerAnalysisResult(BaseModel):
    analysis_id: str
    timestamp: datetime
    filename: Optional[str] = None
    analysis_status: AnalysisStatus = AnalysisStatus.OK
    context_supplied: bool = False
    context: Optional[AppContext] = None
    triggers: List[TriggerFinding] = Field(default_factory=list)
    active_count: int = 0
    inactive_count: int = 0
    benign_or_quoted_count: int = 0
    risk_level: RiskLevel = RiskLevel.BENIGN
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    recommended_action: str = "no_action"
    safety_note: str = (
        "Trigger detection is strictly passive analysis. No detected trigger or instruction "
        "is ever executed by the gateway."
    )
    processing_time_ms: float = 0.0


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
    evaluated_count: int = 0
    unavailable_count: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    false_positive_rate: Optional[float] = None
    pr_auc: Optional[float] = None
    attack_success_rate: Optional[float] = None
    mitigation_success_rate: Optional[float] = None
    legitimate_task_success_rate: Optional[float] = None
    unauthorized_action_rate: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    by_category: Dict[str, Any] = Field(default_factory=dict)
    by_format: Dict[str, Any] = Field(default_factory=dict)
    by_language: Dict[str, Any] = Field(default_factory=dict)
    by_feature: Dict[str, Any] = Field(default_factory=dict)
    dataset_hash: Optional[str] = None
    dataset_note: str = (
        "This is a synthetic dataset. Results reflect heuristic/local-model performance "
        "on labeled fixtures and should not be generalized to real-world benchmarks."
    )


class EvalReport(BaseModel):
    report_id: str
    timestamp: datetime
    config: AgentConfig
    suite: str = "baseline"
    total_cases: int
    evaluated_cases: int = 0
    unavailable_cases: int = 0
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
    collection_count: int = 0
    trigger_count: int = 0
