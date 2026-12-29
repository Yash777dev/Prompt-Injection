// Pure Stage 5 helpers shared by the API client and UI components.
//
// This module intentionally has no runtime imports so its logic can be reused
// by both Vite/React and the Node-based test suite without new dependencies.

import type {
  ExtractionResult,
  Finding,
  LinkedEvidence,
  SemanticModelAvailability,
  Stage5AnalysisMetadata,
  Stage5DetectorStatus,
} from '../types';

/**
 * Human-readable OCR state derived strictly from the extraction result.
 * Never claims OCR succeeded unless the backend reports ocr_used.
 */
export function describeOcrStatus(extraction: ExtractionResult): {
  label: string;
  tone: 'ok' | 'warn' | 'muted';
} {
  if (extraction.ocr_used) return { label: 'Active', tone: 'ok' };
  const status = extraction.ocr_status;
  if (status === 'not_applicable') return { label: 'Not applicable', tone: 'muted' };
  if (status === 'no_text_detected') return { label: 'Available (no text detected)', tone: 'warn' };
  if (status === 'language_unavailable') return { label: 'Unavailable (language data missing)', tone: 'warn' };
  if (status === 'failed') return { label: 'Unavailable (OCR failed)', tone: 'warn' };
  if (extraction.ocr_available) return { label: 'Available (not used)', tone: 'warn' };
  return { label: 'Unavailable', tone: 'warn' };
}

/**
 * Human-readable extraction outcome derived from the backend
 * `extraction_status` field. Missing values are reported as "Not reported"
 * instead of assuming successful extraction.
 */
export function describeExtractionStatus(extraction: ExtractionResult): {
  label: string;
  tone: 'ok' | 'warn' | 'bad' | 'muted';
} {
  const status = extraction.extraction_status;
  if (!status) return { label: 'Not reported', tone: 'muted' };
  if (status === 'extracted') return { label: 'Text extracted', tone: 'ok' };
  if (status === 'no_text') return { label: 'No extractable text', tone: 'warn' };
  if (status === 'failed') return { label: 'Extraction failed', tone: 'bad' };
  if (status === 'encrypted') {
    return { label: 'Encrypted / password-protected', tone: 'bad' };
  }
  if (status === 'unavailable') return { label: 'Extractor unavailable', tone: 'bad' };
  if (status === 'unsupported') return { label: 'Unsupported file type', tone: 'bad' };
  return { label: status.replace(/_/g, ' '), tone: 'warn' };
}

export const ACCEPTED_DOCUMENT_EXTENSIONS = [
  '.txt',
  '.html',
  '.htm',
  '.pdf',
  '.docx',
  '.png',
  '.jpg',
  '.jpeg',
  '.webp',
] as const;

export const ACCEPTED_DOCUMENT_EXTENSIONS_ATTR = ACCEPTED_DOCUMENT_EXTENSIONS.join(',');

// These mirror the backend Stage 5 runtime defaults. The backend remains
// authoritative: configured server limits are reported in error responses and
// in the multi-document response `limits` object.
export const DEFAULT_MAX_DOCUMENTS_PER_REQUEST = 20;
export const DEFAULT_MAX_DOCUMENT_BYTES = 10 * 1024 * 1024;
export const DEFAULT_MAX_TOTAL_DOCUMENT_BYTES = 50 * 1024 * 1024;
export const MAX_DOCUMENT_ID_CHARS = 128;

export interface MultiDocumentEntry {
  key: string;
  file: File;
  documentId: string;
}

export interface MultiDocumentLimits {
  maxDocuments: number;
  maxDocumentBytes: number;
  maxTotalBytes: number;
}

export interface MultiDocumentValidationResult {
  valid: boolean;
  errors: string[];
}

export const DEFAULT_MULTI_DOCUMENT_LIMITS: MultiDocumentLimits = {
  maxDocuments: DEFAULT_MAX_DOCUMENTS_PER_REQUEST,
  maxDocumentBytes: DEFAULT_MAX_DOCUMENT_BYTES,
  maxTotalBytes: DEFAULT_MAX_TOTAL_DOCUMENT_BYTES,
};

export function getFileExtension(filename: string): string {
  const lastDot = filename.lastIndexOf('.');
  if (lastDot < 0) return '';
  return filename.slice(lastDot).toLowerCase();
}

export function isSupportedDocumentFilename(filename: string): boolean {
  return (ACCEPTED_DOCUMENT_EXTENSIONS as readonly string[]).includes(
    getFileExtension(filename)
  );
}

/** True when the string contains ASCII control characters (U+0000–U+001F or U+007F). */
export function hasControlCharacters(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

/**
 * Create a safe, unique document ID from an uploaded filename.
 * Only characters allowed by the backend validation are emitted.
 */
export function generateDocumentId(filename: string, existingIds: Iterable<string>): string {
  const withoutExtension = filename.replace(/\.[^./\\]+$/, '');
  const cleaned = withoutExtension
    .trim()
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '')
    .toLowerCase()
    .slice(0, 64);
  const base = cleaned || 'document';
  const used = new Set<string>();
  for (const id of existingIds) used.add(id.trim());
  if (!used.has(base)) return base;
  let suffix = 2;
  while (used.has(`${base}-${suffix}`)) suffix += 1;
  return `${base}-${suffix}`;
}

/**
 * Client-side checks mirroring the backend contract for obvious problems.
 * Empty selections, unsupported extensions, blank/duplicate/oversized IDs,
 * and default request limits are reported before uploading.
 */
export function validateMultiDocuments(
  entries: readonly Pick<MultiDocumentEntry, 'file' | 'documentId'>[],
  limits: MultiDocumentLimits = DEFAULT_MULTI_DOCUMENT_LIMITS
): MultiDocumentValidationResult {
  const errors: string[] = [];
  if (!entries.length) {
    errors.push('Select at least one document to analyze.');
    return { valid: false, errors };
  }
  if (entries.length > limits.maxDocuments) {
    errors.push(
      `Too many documents. Maximum documents per request is ${limits.maxDocuments}.`
    );
  }

  const seenIds = new Set<string>();
  let totalBytes = 0;
  for (const entry of entries) {
    const file = entry.file;
    const filename = file?.name || 'document';
    if (!file) {
      errors.push('A selected document is missing file data.');
      continue;
    }
    if (!isSupportedDocumentFilename(filename)) {
      errors.push(
        `Unsupported file type for "${filename}". Supported: ${ACCEPTED_DOCUMENT_EXTENSIONS.join(', ')}`
      );
    }
    if (file.size > limits.maxDocumentBytes) {
      errors.push(
        `"${filename}" is too large. Maximum size per document is ${limits.maxDocumentBytes} bytes.`
      );
    }
    totalBytes += file.size;

    const rawId = typeof entry.documentId === 'string' ? entry.documentId : '';
    const id = rawId.trim();
    if (!id) {
      errors.push(`A document_id is required for "${filename}".`);
      continue;
    }
    if (id.length > MAX_DOCUMENT_ID_CHARS) {
      errors.push(
        `document_id for "${filename}" exceeds the maximum length of ${MAX_DOCUMENT_ID_CHARS} characters.`
      );
    }
    if (hasControlCharacters(id)) {
      errors.push(`document_id for "${filename}" contains invalid control characters.`);
    }
    if (seenIds.has(id)) {
      errors.push(`Duplicate document_id "${id}" is not allowed.`);
    }
    seenIds.add(id);
  }

  if (totalBytes > limits.maxTotalBytes) {
    errors.push(
      `Total document size exceeds the maximum allowed limit of ${limits.maxTotalBytes} bytes.`
    );
  }
  return { valid: errors.length === 0, errors };
}

/**
 * Build the exact multipart payload expected by POST /api/analyze/multi-document:
 * repeated `files` parts and repeated `document_ids` form fields.
 */
export function buildMultiDocumentFormData(
  files: readonly File[],
  documentIds: readonly string[]
): FormData {
  const form = new FormData();
  files.forEach((file, index) => {
    form.append('files', file);
    form.append('document_ids', documentIds[index] ?? '');
  });
  return form;
}

// ─── Findings / semantic probability helpers ─────────────────────────────────

export function isStage5Finding(finding: Finding): boolean {
  return (
    finding.finding_type === 'semantic_injection' ||
    finding.finding_type === 'context_triggered_instruction' ||
    finding.finding_type === 'cross_document_fragment'
  );
}

/**
 * Return the calibrated semantic probability only for semantic findings.
 * Non-semantic findings never receive an invented probability.
 */
export function getSemanticProbability(finding: Finding): number | null {
  if (finding.finding_type !== 'semantic_injection') return null;
  const details = finding.detector_details;
  if (!details || typeof details !== 'object') return null;
  const record = details as Record<string, unknown>;
  const raw =
    typeof record.calibrated_probability === 'number'
      ? record.calibrated_probability
      : record.probability;
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0 || raw > 1) {
    return null;
  }
  return raw;
}

export function getSemanticThreshold(finding: Finding): number | null {
  if (finding.finding_type !== 'semantic_injection') return null;
  const details = finding.detector_details;
  if (!details || typeof details !== 'object') return null;
  const raw = (details as Record<string, unknown>).threshold;
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0 || raw > 1) {
    return null;
  }
  return raw;
}

export function formatProbabilityPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'N/A';
  return `${(value * 100).toFixed(1)}%`;
}

const FINDING_TYPE_LABELS: Record<string, string> = {
  hidden_text: 'Hidden Text',
  suspicious_instruction: 'Suspicious Instruction',
  obfuscation: 'Obfuscation',
  cross_modal_discrepancy: 'Cross-Modal Discrepancy',
  metadata_anomaly: 'Metadata Anomaly',
  low_contrast_text: 'Low-Contrast Text',
  unicode_anomaly: 'Unicode Anomaly',
  encoded_content: 'Encoded Content',
  privilege_escalation: 'Privilege Escalation',
  data_exfiltration: 'Data Exfiltration',
  tool_misuse: 'Tool Misuse',
  semantic_injection: 'Semantic Injection',
  context_triggered_instruction: 'Context-Triggered Instruction',
  cross_document_fragment: 'Cross-Document Fragment',
};

export function getFindingTypeLabel(type: string): string {
  return FINDING_TYPE_LABELS[type] ?? type.replace(/_/g, ' ');
}

export function getDetectorLabel(detector: string): string {
  const labels: Record<string, string> = {
    stage5_cross_document: 'Cross-Document Detector',
    stage5_context_trigger: 'Context-Trigger Detector',
    semantic_detector: 'Semantic Detector',
  };
  return labels[detector] ?? detector;
}

export function getEvidenceRoleLabel(role: string): string {
  switch (role) {
    case 'trigger':
      return 'TRIGGER';
    case 'instruction':
      return 'INSTRUCTION';
    case 'payload':
      return 'PAYLOAD';
    case 'reference':
      return 'REFERENCE';
    case 'context':
      return 'CONTEXT';
    default:
      return 'OTHER';
  }
}

export function formatSpanOffsets(span: { start: number; end: number }): string {
  const start = Number.isFinite(span.start) ? span.start : 0;
  const end = Number.isFinite(span.end) ? span.end : start;
  return `chars ${start}–${end}`;
}

export function formatLinkedEvidenceLocation(evidence: LinkedEvidence): string {
  const provenance = evidence.provenance;
  const source = provenance.source_location;
  const base = provenance.location ?? '';
  const parts: string[] = [];
  if (base) parts.push(base);
  const add = (part: string) => {
    if (!part) return;
    if (parts.includes(part)) return;
    if (base && base.includes(part)) return;
    parts.push(part);
  };
  if (!base && source?.kind && source.kind !== 'html_element') add(source.kind);
  if (source?.page !== null && source?.page !== undefined) {
    add(`page ${source.page}`);
  }
  if (source?.tag) add(`<${source.tag}>`);
  if (source?.selector) add(source.selector);
  for (const key of ['paragraph_index', 'run_index', 'table_index', 'row_index', 'column_index'] as const) {
    const value = source?.[key];
    if (value !== null && value !== undefined) {
      add(`${key.replace('_index', '').replace('_', ' ')} ${value}`);
    }
  }
  return parts.join(' · ');
}

export interface DetectorFact {
  label: string;
  value: string;
}

function stringValue(value: unknown): string | null {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return null;
}

function stringList(value: unknown): string {
  if (!Array.isArray(value)) return '';
  return value
    .map(item => (typeof item === 'string' ? item : typeof item === 'number' ? String(item) : ''))
    .filter(Boolean)
    .join(', ');
}

/**
 * Curated detector facts for the expandable "Detector details" section.
 * Only known primitive fields are shown (no raw JSON dumps).
 */
export function getDetectorFacts(finding: Finding): DetectorFact[] {
  const details = finding.detector_details;
  if (!details || typeof details !== 'object') return [];
  const record = details as Record<string, unknown>;
  const facts: DetectorFact[] = [];
  const add = (label: string, value: unknown) => {
    const text = Array.isArray(value) ? stringList(value) : stringValue(value);
    if (text) facts.push({ label, value: text });
  };

  if (finding.finding_type === 'semantic_injection') {
    const probability = getSemanticProbability(finding);
    const threshold = getSemanticThreshold(finding);
    if (probability !== null) add('Calibrated probability', formatProbabilityPercent(probability));
    if (threshold !== null) add('Decision threshold', formatProbabilityPercent(threshold));
    add('Decision rule', record.decision_rule);
    add('Model ID', record.model_id);
    add('Model revision', record.model_revision);
    add('Artifact', record.artifact_key);
    add('Artifact file', record.artifact_filename);
    add('Max token length', record.max_length);
    add('Merged chunks', record.merged_chunk_count);
    add('Chunk probabilities', record.chunk_probabilities);
    add('Training data', record.training_data);
    add('Detector version', record.detector_version);
    return facts;
  }

  if (finding.finding_type === 'context_triggered_instruction') {
    add('Detector rule', record.detector_rule);
    add('Relationship', record.relationship);
    add('Trigger position', record.trigger_position);
    add('Trigger explanation', record.trigger_explanation);
    add('Trigger type', record.trigger_type);
    add('Trigger pattern ID', record.trigger_pattern_id);
    add('Instruction categories', record.instruction_categories);
    add('Instruction signal IDs', record.instruction_signal_ids);
    add('Trigger segment ID', record.trigger_segment_id);
    add('Instruction segment ID', record.instruction_segment_id);
    const relationship = record.context_relationship;
    if (relationship && typeof relationship === 'object') {
      const rel = relationship as Record<string, unknown>;
      add('Context distance (chars)', rel.context_distance_chars);
    }
    add('Trigger clause', record.trigger_text);
    add('Instruction text', record.instruction_text);
    add('Detector version', record.detector_version);
    return facts;
  }

  if (finding.finding_type === 'cross_document_fragment') {
    add('Detector rule', record.detector_rule);
    add('Composite signal ID', record.composite_signal_id);
    add('Composite category', record.composite_category);
    add('Composite description', record.composite_signal_description);
    add('Matched phrase (normalized composite)', record.matched_phrase);
    add('Orientation', record.orientation);
    add('Documents', record.document_ids);
    add('Detector version', record.detector_version);
    return facts;
  }

  add('Detector version', record.detector_version);
  return facts;
}

// ─── Analysis status helpers ─────────────────────────────────────────────────

export const DETECTOR_ORDER = ['cross_document', 'context_trigger', 'semantic'] as const;

const DETECTOR_LABELS: Record<string, string> = {
  cross_document: 'Cross-Document Fragments',
  context_trigger: 'Context-Triggered Instructions',
  semantic: 'Semantic Injection (Model)',
};

export interface DetectorSummary {
  key: string;
  label: string;
  status: Stage5DetectorStatus | null;
}

export function getDetectorSummaries(
  analysis?: Stage5AnalysisMetadata | null
): DetectorSummary[] {
  return DETECTOR_ORDER.map(key => ({
    key,
    label: DETECTOR_LABELS[key] ?? key,
    status: analysis?.detectors?.[key] ?? null,
  }));
}

export function getOverallStatusLabel(status?: string | null): string {
  switch (status) {
    case 'completed':
      return 'Completed';
    case 'completed_with_limits':
      return 'Completed with limits';
    case 'degraded':
      return 'Degraded';
    case 'disabled':
      return 'Disabled';
    case 'not_run':
      return 'Not run';
    default:
      return status ? status.replace(/_/g, ' ') : 'Not reported';
  }
}

export function getDetectorStateLabel(state?: string | null): string {
  switch (state) {
    case 'completed':
      return 'Completed';
    case 'disabled':
      return 'Disabled';
    case 'unavailable':
      return 'Model unavailable';
    case 'inference_failed':
      return 'Inference failed';
    case 'failed':
      return 'Failed';
    case 'invalid_input':
      return 'Invalid input';
    default:
      return 'Not reported';
  }
}

export function getDetectorStateExplanation(state?: string | null): string {
  switch (state) {
    case 'completed':
      return 'This detector completed evaluation for its category.';
    case 'disabled':
      return 'Disabled by configuration: this detector did not evaluate its detection category. Its silence is not evidence of safety.';
    case 'unavailable':
      return 'The semantic model was unavailable; semantic analysis was not completed.';
    case 'inference_failed':
      return 'Inference failed safely; this detection category was not fully evaluated.';
    case 'failed':
      return 'Detector execution failed safely; this detection category was not fully evaluated.';
    case 'invalid_input':
      return 'Detector input was invalid; this detection category was not evaluated.';
    default:
      return 'Detector status was not reported; its category may not have been evaluated.';
  }
}

export function getStatusTone(status?: string | null): 'ok' | 'warn' | 'bad' | 'off' {
  switch (status) {
    case 'completed':
    case 'available':
      return 'ok';
    case 'completed_with_limits':
      return 'warn';
    case 'degraded':
    case 'failed':
    case 'inference_failed':
    case 'unavailable':
    case 'invalid_input':
      return 'bad';
    default:
      return 'off';
  }
}

export function getSemanticModelTone(
  model?: SemanticModelAvailability | null
): 'ok' | 'warn' | 'bad' | 'off' {
  if (!model) return 'off';
  if (model.state === 'available') return 'ok';
  if (model.state === 'unavailable') return 'bad';
  return 'off';
}

export function getSemanticModelLabel(model?: SemanticModelAvailability | null): string {
  if (!model) return 'Not reported';
  switch (model.state) {
    case 'available':
      return 'Available';
    case 'unavailable':
      return 'Model unavailable';
    case 'disabled':
      return 'Disabled';
    case 'not_loaded':
      return 'Not loaded';
    default:
      return String(model.state).replace(/_/g, ' ');
  }
}

export function getSkippedContentReasonLabel(entry: Record<string, unknown>): string {
  const reason = typeof entry.reason === 'string' ? entry.reason : 'skipped';
  switch (reason) {
    case 'character_limit_reached':
      return 'Character limit reached';
    case 'chunk_limit_reached':
      return 'Chunk limit reached';
    case 'segment_limit_reached':
      return 'Segment limit reached';
    case 'request_segment_limit_reached':
      return 'Request segment limit reached';
    case 'detector_error':
      return 'Detector error';
    case 'extraction_failed':
      return 'Extraction failed';
    case 'unsupported_file_type':
      return 'Unsupported file type';
    case 'max_length_truncated':
      return 'Chunk truncated to model max length';
    default:
      return reason.replace(/_/g, ' ');
  }
}

export function getSkippedContentSummary(entry: Record<string, unknown>): string {
  const parts: string[] = [];
  const documentId = stringValue(entry.document_id);
  if (documentId) parts.push(`document ${documentId}`);
  else parts.push(`document ${stringValue(entry.filename) ?? 'request'}`);
  const detector = stringValue(entry.detector);
  if (detector) parts.push(`detector ${detector}`);
  const segmentId = stringValue(entry.segment_id);
  if (segmentId) parts.push(`segment ${segmentId}`);
  const segmentType = stringValue(entry.segment_type);
  if (segmentType) parts.push(segmentType);
  const characterCount = typeof entry.character_count === 'number' ? entry.character_count : null;
  if (characterCount !== null) parts.push(`${characterCount} char(s)`);
  const segmentCount = typeof entry.segment_count === 'number' ? entry.segment_count : null;
  if (segmentCount !== null) parts.push(`${segmentCount} segment(s)`);
  return parts.join(' · ');
}

/** Explain what missing/disabled detectors mean for an empty findings list. */
export function getInactiveDetectorWarnings(
  analysis?: Stage5AnalysisMetadata | null
): string[] {
  if (!analysis) return [];
  const warnings: string[] = [];
  for (const summary of getDetectorSummaries(analysis)) {
    const status = summary.status;
    const state = status?.state ?? 'not_ran';
    if (state === 'disabled') {
      warnings.push(`${summary.label} was disabled and did not evaluate its detection category.`);
    } else if (state === 'unavailable') {
      warnings.push(`${summary.label} was unavailable and its analysis was not completed.`);
    } else if (state === 'failed' || state === 'inference_failed' || state === 'invalid_input') {
      warnings.push(`${summary.label} did not complete and its detection category was not fully evaluated.`);
    } else if (state === 'not_ran') {
      warnings.push(`${summary.label} status was not reported and its detection category may not have been evaluated.`);
    }
  }
  return warnings;
}

// ─── API error helper ─────────────────────────────────────────────────────────

/** Convert Axios/FastAPI/network errors into a safe display string. */
export function getApiErrorMessage(error: unknown): string {
  if (typeof error === 'string' && error.trim()) return error.trim();
  if (error && typeof error === 'object') {
    const candidate = error as {
      response?: { data?: { detail?: unknown } };
      message?: unknown;
    };
    const detail = candidate.response?.data?.detail;
    if (typeof detail === 'string' && detail.trim()) return detail.trim();
    if (Array.isArray(detail)) {
      const messages = detail
        .map(item => {
          if (typeof item === 'string') return item;
          if (item && typeof item === 'object') {
            const record = item as { msg?: unknown; loc?: unknown };
            const msg = typeof record.msg === 'string' ? record.msg : '';
            const loc = Array.isArray(record.loc) ? record.loc.join('.') : '';
            if (!msg) return '';
            return loc ? `${loc}: ${msg}` : msg;
          }
          return '';
        })
        .filter(Boolean);
      if (messages.length) return messages.join('; ');
    }
    if (typeof candidate.message === 'string' && candidate.message.trim()) {
      return candidate.message.trim();
    }
  }
  return 'Analysis failed. Please try again.';
}
