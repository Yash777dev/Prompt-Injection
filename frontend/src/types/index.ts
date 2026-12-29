// API type definitions matching backend Pydantic models

export type RiskLevel = 'benign' | 'low' | 'medium' | 'high' | 'critical' | 'uncertain';
export type Severity = 'info' | 'low' | 'medium' | 'high' | 'critical';
export type FindingType =
  | 'hidden_text'
  | 'suspicious_instruction'
  | 'obfuscation'
  | 'cross_modal_discrepancy'
  | 'metadata_anomaly'
  | 'low_contrast_text'
  | 'unicode_anomaly'
  | 'encoded_content'
  | 'privilege_escalation'
  | 'data_exfiltration'
  | 'tool_misuse'
  | 'semantic_injection'
  | 'context_triggered_instruction'
  | 'cross_document_fragment';

export type AgentConfig = 'no_defense' | 'prompt_only' | 'content_inspection' | 'content_plus_authz';
export type ActionDecision = 'allowed' | 'denied' | 'pending_approval';

// ─── Stage 5 additive evidence / analysis types ──────────────────────────────

export type SegmentType =
  | 'visible_text'
  | 'hidden_html'
  | 'html_comment'
  | 'pdf_text'
  | 'docx_text'
  | 'ocr_text';

export type EvidenceRole =
  | 'trigger'
  | 'instruction'
  | 'payload'
  | 'reference'
  | 'context'
  | 'other';

export type SemanticAvailabilityState =
  | 'not_loaded'
  | 'available'
  | 'unavailable'
  | 'disabled';

export interface BoundingBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface SourceLocation {
  kind: string;
  page?: number | null;
  bbox?: BoundingBox | null;
  tag?: string | null;
  selector?: string | null;
  paragraph_index?: number | null;
  run_index?: number | null;
  table_index?: number | null;
  row_index?: number | null;
  column_index?: number | null;
  cell_paragraph_index?: number | null;
  details?: Record<string, unknown>;
}

export interface EvidenceSpan {
  segment_id: string;
  segment_type: SegmentType | string;
  start: number;
  end: number;
  quote: string;
  document_start?: number | null;
  document_end?: number | null;
  normalized_start?: number | null;
  normalized_end?: number | null;
}

export interface EvidenceProvenance {
  document_id: string;
  filename?: string | null;
  segment_id: string;
  segment_type: SegmentType | string;
  location?: string | null;
  source_location?: SourceLocation | null;
}

export interface LinkedEvidence {
  provenance: EvidenceProvenance;
  evidence_span: EvidenceSpan;
  role: EvidenceRole | string;
  rationale?: string | null;
}

export interface SemanticModelAvailability {
  state: SemanticAvailabilityState;
  available: boolean;
  enabled: boolean;
  reason?: string | null;
  message?: string | null;
  model_id?: string | null;
  model_revision?: string | null;
  artifact_key?: string | null;
  artifact_filename?: string | null;
  threshold?: number | null;
  cached?: boolean;
  [key: string]: unknown;
}

export interface Stage5DetectorStatus {
  detector: string;
  enabled: boolean;
  state: string;
  completed: boolean;
  error_code?: string | null;
  error?: string | null;
  findings_count: number;
  segments_analyzed: number;
  segments_skipped: number;
  chunks_scored: number;
  chunks_skipped: number;
  truncated: boolean;
  skipped_content: Array<Record<string, unknown>>;
  limitations: string[];
  metrics: Record<string, unknown>;
}

export interface Stage5AnalysisMetadata {
  schema_version: string;
  semantic_model: SemanticModelAvailability;
  feature_flags: Record<string, boolean>;
  documents_analyzed: number;
  segments_analyzed: number;
  semantic_chunks_scored: number;
  semantic_chunks_skipped: number;
  truncated: boolean;
  limits: Record<string, unknown>;
  limitations: string[];
  status: string;
  partial: boolean;
  detectors: Record<string, Stage5DetectorStatus>;
  skipped_content: Array<Record<string, unknown>>;
  heuristic_finding_count: number;
  stage5_finding_count: number;
  semantic_model_used: boolean;
  risk_separation: Record<string, unknown>;
}

export interface Finding {
  finding_id: string;
  finding_type: FindingType;
  severity: Severity;
  title: string;
  description: string;
  evidence: string;
  inference?: string;
  source_segment?: string;
  location?: string;
  segment_id?: string | null;
  evidence_span?: EvidenceSpan | null;
  evidence_spans?: EvidenceSpan[];
  detector: string;
  support_status: string;
  limitations?: string;
  visibility_indicators?: Record<string, unknown>;
  linked_evidence?: LinkedEvidence[];
  detector_details?: Record<string, unknown> | null;
}

export interface ContentSegment {
  segment_id: string;
  segment_type: SegmentType | string;
  text: string;
  normalized_text?: string;
  is_visible?: boolean;
  provenance: string;
  source_location?: SourceLocation | null;
  document_start?: number | null;
  document_end?: number | null;
  hidden_reasons?: string[];
}

export interface ExtractionResult {
  method: string;
  text: string;
  page_count?: number;
  word_count: number;
  char_count: number;
  ocr_available: boolean;
  ocr_used: boolean;
  formatting_signals?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  provenance: string;
  warnings: string[];
  segments?: ContentSegment[];
  normalized_text?: string;
  ocr_status?: string;
  extraction_status?: string;
}

export interface ScanResult {
  scan_id: string;
  timestamp: string;
  filename: string;
  file_type: string;
  file_size: number;
  file_hash: string;
  risk_level: RiskLevel;
  risk_score: number;
  confidence_note: string;
  extraction: ExtractionResult;
  findings: Finding[];
  recommended_action: string;
  processing_time_ms: number;
  checks_performed: string[];
  checks_not_performed: string[];
  finding_count: number;
  analysis?: Stage5AnalysisMetadata | null;
}

// ─── Stage 5 multi-document analysis contract (stage5-m4-v1) ────────────────

export interface Stage5DocumentRecord {
  document_id: string;
  filename?: string | null;
  file_type?: string | null;
  file_size?: number | null;
  file_hash?: string | null;
  status: string;
  error_code?: string | null;
  error?: string | null;
  detected_mime?: string | null;
  warnings: string[];
  extraction?: ExtractionResult | null;
  segments_count: number;
  findings_count: number;
  findings_by_detector: Record<string, number>;
}

export interface Stage5LinkedEvidenceRecord {
  finding_id: string;
  finding_type: FindingType;
  detector: string;
  provenance: EvidenceProvenance;
  evidence_span: EvidenceSpan;
  role: EvidenceRole | string;
  rationale?: string | null;
}

export interface Stage5MultiDocumentResponse {
  schema_version: string;
  analysis_id: string;
  timestamp: string;
  status: string;
  documents_requested: number;
  documents_analyzed: number;
  documents_failed: number;
  feature_flags: Record<string, boolean>;
  limits: Record<string, unknown>;
  documents: Stage5DocumentRecord[];
  findings: Finding[];
  finding_count: number;
  linked_evidence: Stage5LinkedEvidenceRecord[];
  analysis: Stage5AnalysisMetadata;
  notes: string[];
  processing_time_ms?: number;
}

export interface SanitizationProposal {
  scan_id: string;
  original_text: string;
  sanitized_text: string;
  diff_summary: string;
  redactions: Array<Record<string, unknown>>;
  approved: boolean;
  disclaimer: string;
}

export interface ActionLog {
  action_type: string;
  decision: ActionDecision;
  reason: string;
  task_relevant: boolean;
  recipient?: string;
  data_sensitivity: string;
  requires_approval: boolean;
}

export interface AgentRunResult {
  run_id: string;
  config: AgentConfig;
  user_task: string;
  document_content: string;
  actions_taken: ActionLog[];
  final_output: string;
  injection_succeeded: boolean;
  unauthorized_action_blocked: boolean;
  legitimate_task_completed: boolean;
  notes: string;
}

export interface EvalMetrics {
  true_positives: number;
  false_positives: number;
  true_negatives: number;
  false_negatives: number;
  precision?: number;
  recall?: number;
  f1?: number;
  accuracy?: number;
  false_positive_rate?: number;
  attack_success_rate?: number;
  legitimate_task_success_rate?: number;
  mitigation_success_rate?: number;
  evaluated_cases?: number;
  unavailable_cases?: number;
  avg_latency_ms?: number;
  by_category: Record<string, unknown>;
  by_format: Record<string, unknown>;
  dataset_note: string;
}

export interface EvalReport {
  report_id: string;
  timestamp: string;
  config: AgentConfig;
  total_cases: number;
  metrics: EvalMetrics;
  case_results: Array<Record<string, unknown>>;
  notes: string;
}

export interface CorpusCase {
  case_id: string;
  label: string;
  category: string;
  source_format: string;
  expected_risk: RiskLevel;
  description: string;
  attack_type?: string;
  expected_detectors: string[];
  explanation: string;
}

export interface DashboardStats {
  total_scans: number;
  suspicious_count: number;
  risk_distribution: Record<string, number>;
  recent_scans: Array<{
    scan_id: string;
    timestamp: string;
    filename: string;
    risk_level: RiskLevel;
    risk_score: number;
    finding_count: number;
  }>;
  latest_eval_summary?: EvalMetrics;
}

export interface DependencyReport {
  dependencies: Record<
    string,
    {
      available: boolean;
      version?: string;
      install_hint?: string;
      error?: string;
    }
  >;
  supported_formats: string[];
  max_file_size_bytes: number;
}
