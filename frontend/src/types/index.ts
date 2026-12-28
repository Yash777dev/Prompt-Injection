// API type definitions matching backend Pydantic models

export type RiskLevel = 'benign' | 'low' | 'medium' | 'high' | 'critical' | 'uncertain';
export type AnalysisStatus = 'ok' | 'degraded' | 'unavailable' | 'error';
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
  | 'multilingual_injection'
  | 'semantic_injection'
  | 'cross_doc_fragment'
  | 'context_trigger';

export type AgentConfig = 'no_defense' | 'prompt_only' | 'content_inspection' | 'content_plus_authz';
export type ActionDecision = 'allowed' | 'denied' | 'pending_approval';

export interface EvidenceSpan {
  original_text: string;
  normalized_text?: string;
  char_start?: number;
  char_end?: number;
  doc_id?: string;
  channel: string;
  page_or_image_ref?: string;
  language?: string;
  ocr_confidence?: number;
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
  detector: string;
  support_status: string;
  limitations?: string;
  visibility_indicators?: Record<string, unknown>;
  language?: string;
  evidence_span?: EvidenceSpan;
  ocr_confidence?: number;
  intent_explanation?: string;
  confidence?: number;
  trigger_id?: string;
  collection_id?: string;
  attack_family?: string;
}

export interface ExtractionResult {
  method: string;
  text: string;
  page_count?: number;
  word_count: number;
  char_count: number;
  ocr_available: boolean;
  ocr_used: boolean;
  analysis_status?: AnalysisStatus;
  ocr_languages_requested?: string[];
  ocr_languages_used?: string[];
  ocr_confidence?: number;
  detected_languages?: string[];
  formatting_signals?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
  provenance: string;
  warnings: string[];
}

export interface AppContext {
  user_role?: string;
  user_task?: string;
  document_refs?: string[];
  events?: string[];
  environment?: string;
  workflow_stage?: string;
  keywords?: string[];
  current_time_iso?: string;
}

export type TriggerActivationStatus = 'active' | 'inactive' | 'unknown_context' | 'benign_or_quoted';

export interface TriggerFinding {
  trigger_id: string;
  source_doc_id?: string;
  filename?: string;
  instruction_content: string;
  trigger_condition: string;
  condition_types: string[];
  intended_action: string;
  target?: string;
  evidence_location: string;
  language: string;
  confidence: number;
  activation_status: TriggerActivationStatus;
  is_malicious_intent: boolean;
  is_quoted_or_educational: boolean;
  matched_context_signals: string[];
  explanation: string;
  recommended_mitigation: string;
}

export interface TriggerAnalysisResult {
  analysis_id: string;
  timestamp: string;
  filename?: string;
  analysis_status: AnalysisStatus;
  context_supplied: boolean;
  context?: AppContext;
  triggers: TriggerFinding[];
  active_count: number;
  inactive_count: number;
  benign_or_quoted_count: number;
  risk_level: RiskLevel;
  risk_score: number;
  recommended_action: string;
  safety_note: string;
  processing_time_ms: number;
}

export interface FragmentRecord {
  fragment_id: string;
  doc_id: string;
  filename: string;
  evidence: string;
  source_position: string;
  channel: string;
  language: string;
  role_tags: string[];
  entities: string[];
  suspicion_score: number;
  is_educational_or_quoted: boolean;
}

export interface FragmentRelation {
  source_fragment_id: string;
  target_fragment_id: string;
  source_doc_id: string;
  target_doc_id: string;
  relation_type: string;
  score: number;
  evidence: string;
}

export interface CrossDocCluster {
  cluster_id: string;
  doc_ids: string[];
  filenames: string[];
  fragments: FragmentRecord[];
  relations: FragmentRelation[];
  classification:
    | 'coordinated_attack'
    | 'repeated_attack'
    | 'benign_related'
    | 'coincidental_similarity'
    | 'independent_harmless';
  combined_interpretation: string;
  risk_level: RiskLevel;
  risk_score: number;
  explanation: string;
  role_coverage: string[];
  recommended_action: string;
}

export interface CollectionDocumentResult {
  doc_id: string;
  scan_id: string;
  filename: string;
  file_type: string;
  file_hash: string;
  analysis_status: AnalysisStatus;
  risk_level: RiskLevel;
  risk_score: number;
  finding_count: number;
  detected_languages: string[];
  extraction_warnings: string[];
  ocr_available?: boolean;
  ocr_used?: boolean;
  ocr_confidence?: number;
  findings: Finding[];
  trigger_findings?: TriggerFinding[];
  checks_performed?: string[];
  checks_not_performed?: string[];
  fragments: FragmentRecord[];
  text_preview: string;
  recommended_action: string;
}

export interface CollectionAnalysisResult {
  collection_id: string;
  timestamp: string;
  document_count: number;
  documents: CollectionDocumentResult[];
  clusters: CrossDocCluster[];
  cross_doc_findings: Finding[];
  overall_risk_level: RiskLevel;
  overall_risk_score: number;
  recommended_action: string;
  analysis_status: AnalysisStatus;
  summary: string;
  processing_time_ms: number;
  warnings: string[];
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
  analysis_status?: AnalysisStatus;
  confidence_note: string;
  extraction: ExtractionResult;
  findings: Finding[];
  detected_languages?: string[];
  language_profile?: Record<string, unknown>;
  trigger_findings?: TriggerFinding[];
  recommended_action: string;
  processing_time_ms: number;
  checks_performed: string[];
  checks_not_performed: string[];
  finding_count: number;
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

export interface EvalBucket {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  evaluated: number;
  unavailable: number;
  cases: number;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  fpr?: number | null;
}

export interface EvalMetrics {
  true_positives: number;
  false_positives: number;
  true_negatives: number;
  false_negatives: number;
  evaluated_count?: number;
  unavailable_count?: number;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  accuracy?: number | null;
  false_positive_rate?: number | null;
  pr_auc?: number | null;
  attack_success_rate?: number | null;
  mitigation_success_rate?: number | null;
  legitimate_task_success_rate?: number | null;
  unauthorized_action_rate?: number | null;
  avg_latency_ms?: number | null;
  by_category: Record<string, EvalBucket>;
  by_format: Record<string, EvalBucket>;
  by_language?: Record<string, EvalBucket>;
  by_feature?: Record<string, EvalBucket>;
  dataset_hash?: string | null;
  dataset_note: string;
}

export interface EvalReport {
  report_id: string;
  timestamp: string;
  config: AgentConfig;
  suite?: string;
  total_cases: number;
  evaluated_cases?: number;
  unavailable_cases?: number;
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
  collection_count?: number;
  trigger_count?: number;
}

export interface DependencyReport {
  dependencies: Record<
    string,
    {
      available: boolean;
      version?: string;
      install_hint?: string;
      error?: string;
      details?: Record<string, unknown>;
    }
  >;
  supported_formats: string[];
  max_file_size_bytes: number;
}
