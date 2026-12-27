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
  | 'tool_misuse';

export type AgentConfig = 'no_defense' | 'prompt_only' | 'content_inspection' | 'content_plus_authz';
export type ActionDecision = 'allowed' | 'denied' | 'pending_approval';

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
