import { useState } from 'react';
import type { Stage5DocumentRecord, Stage5MultiDocumentResponse } from '../types';
import { formatBytes } from '../utils/formatters';
import {
  describeExtractionStatus,
  describeOcrStatus,
  getOverallStatusLabel,
  getStatusTone,
} from '../utils/stage5';
import { FindingsList } from './FindingsList';
import { Stage5AnalysisPanel } from './Stage5AnalysisPanel';
import { Alert } from './UI';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  FileStack,
  FileText,
  Link2,
  Search,
  XCircle,
} from 'lucide-react';

function documentStatusMeta(status: string): {
  label: string;
  tone: 'ok' | 'warn' | 'bad' | 'off';
} {
  switch (status) {
    case 'analyzed':
      return { label: 'Analyzed', tone: 'ok' };
    case 'extraction_failed':
      return { label: 'Extraction failed', tone: 'bad' };
    case 'unsupported':
      return { label: 'Unsupported type', tone: 'warn' };
    default:
      return { label: status.replace(/_/g, ' '), tone: 'off' };
  }
}

function DocumentRecordCard({ record }: { record: Stage5DocumentRecord }) {
  const [expanded, setExpanded] = useState(false);
  const meta = documentStatusMeta(record.status);
  const extraction = record.extraction;
  const extractionStatus = extraction ? describeExtractionStatus(extraction) : null;
  const segments = extraction?.segments ?? [];

  return (
    <div className={`multi-doc-record tone-${meta.tone}`}>
      <div className="flex-between gap-3" style={{ flexWrap: 'wrap', alignItems: 'flex-start' }}>
        <div style={{ minWidth: 0 }}>
          <div className="multi-doc-record-title">
            <FileText size={15} />
            <span>{record.filename || record.document_id}</span>
            <span className="multi-doc-record-id">ID: {record.document_id}</span>
          </div>
          <div className="multi-doc-record-meta">
            {record.file_type && <span>{record.file_type}</span>}
            {typeof record.file_size === 'number' && <span>{formatBytes(record.file_size)}</span>}
            {record.detected_mime && <span>{record.detected_mime}</span>}
            <span>{record.segments_count} segment(s)</span>
            <span>{record.findings_count} finding(s)</span>
            {extraction && extractionStatus && (
              <span>Extraction: {extractionStatus.label}</span>
            )}
            {extraction && (
              <span>OCR: {describeOcrStatus(extraction).label}</span>
            )}
          </div>
        </div>
        <span className={`stage5-status-badge tone-${meta.tone}`}>
          {record.status === 'analyzed' ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
          {meta.label}
        </span>
      </div>

      {record.error && (
        <div className="multi-doc-error">
          <XCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            {record.error}
            {record.error_code ? ` (${record.error_code.replace(/_/g, ' ')})` : ''}
          </span>
        </div>
      )}

      {record.warnings.length > 0 && (
        <div className="multi-doc-warnings">
          {record.warnings.map((warning, index) => (
            <div key={index} className="flex gap-2" style={{ alignItems: 'flex-start' }}>
              <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 3 }} />
              <span>{warning}</span>
            </div>
          ))}
        </div>
      )}

      {Object.keys(record.findings_by_detector ?? {}).length > 0 && (
        <div className="multi-doc-detectors">
          {Object.entries(record.findings_by_detector).map(([detector, count]) => (
            <span key={detector} className="tag">
              {detector}: {count}
            </span>
          ))}
        </div>
      )}

      {extraction && (
        <div className="multi-doc-expander">
          <button
            type="button"
            className="stage5-disclosure-header"
            onClick={() => setExpanded(value => !value)}
            aria-expanded={expanded}
          >
            <span className="flex gap-2" style={{ alignItems: 'center' }}>
              <Search size={14} />
              Extraction & segments ({segments.length})
            </span>
            {expanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          </button>
          {expanded && (
            <div className="multi-doc-expander-body">
              <div className="multi-doc-extraction-grid">
                <span>Method: <strong>{extraction.method}</strong></span>
                <span>Provenance: <strong>{extraction.provenance}</strong></span>
                <span>Words: <strong>{extraction.word_count}</strong></span>
                <span>Chars: <strong>{extraction.char_count}</strong></span>
                <span>
                  Extraction status: <strong>{(extraction.extraction_status ?? 'not_reported').replace(/_/g, ' ')}</strong>
                </span>
                <span>
                  OCR: <strong>{(extraction.ocr_status ?? 'not_applicable').replace(/_/g, ' ')}</strong>
                </span>
                {record.file_hash && (
                  <span>SHA-256: <code>{record.file_hash.slice(0, 16)}…</code></span>
                )}
              </div>
              {segments.length > 0 && (
                <div className="multi-doc-segment-list">
                  {segments.map(segment => (
                    <div key={segment.segment_id} className="multi-doc-segment-row">
                      <div className="multi-doc-segment-meta">
                        <code>{segment.segment_id}</code>
                        <span className="tag">{String(segment.segment_type).replace(/_/g, ' ')}</span>
                        <span>provenance: {segment.provenance}</span>
                        {segment.is_visible === false && <span className="tag red">hidden</span>}
                        {segment.source_location?.tag && <span>&lt;{segment.source_location.tag}&gt;</span>}
                      </div>
                      <div className="multi-doc-segment-text">{segment.text.slice(0, 400)}{segment.text.length > 400 ? '…' : ''}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function MultiDocumentResultView({ result }: { result: Stage5MultiDocumentResponse }) {
  const overallTone = getStatusTone(result.status);
  const failedDocuments = result.documents.filter(record => record.status !== 'analyzed').length;

  return (
    <div className="animate-fade-in">
      {result.status === 'degraded' && (
        <Alert type="warning">
          <strong>Degraded / partial analysis:</strong> one or more detectors were unavailable or failed, or one or more documents
          could not be extracted. Findings cover only evaluated documents and detectors; missing results are not evidence of safety.
        </Alert>
      )}
      {result.status === 'completed_with_limits' && (
        <Alert type="warning">
          <strong>Completed with limits:</strong> some content was skipped or truncated because of processing limits. Review the
          skipped content details below before relying on these results.
        </Alert>
      )}

      <div className="card mb-4">
        <div className="flex-between mb-3" style={{ flexWrap: 'wrap', gap: 12 }}>
          <div className="card-title" style={{ marginBottom: 0 }}>
            <FileStack size={18} />
            <span>Multi-Document Analysis Result</span>
          </div>
          <span className={`stage5-status-badge tone-${overallTone}`}>
            {getOverallStatusLabel(result.status)}
          </span>
        </div>
        <div className="multi-doc-result-meta">
          <span>Analysis ID: <code>{result.analysis_id}</code></span>
          <span>
            <Clock size={13} /> {new Date(result.timestamp).toLocaleString()}
          </span>
          {typeof result.processing_time_ms === 'number' && (
            <span>Processing: <strong>{result.processing_time_ms.toFixed(0)} ms</strong></span>
          )}
          <span>Schema: <code>{result.schema_version}</code></span>
        </div>

        <div className="stage5-summary-grid">
          <div className="stage5-summary-item">
            <span className="stage5-summary-label">DOCUMENTS ANALYZED</span>
            <span className="stage5-summary-value">
              {result.documents_analyzed} / {result.documents_requested}
            </span>
          </div>
          <div className="stage5-summary-item">
            <span className="stage5-summary-label">DOCUMENTS FAILED</span>
            <span className="stage5-summary-value">{result.documents_failed}</span>
          </div>
          <div className="stage5-summary-item">
            <span className="stage5-summary-label">TOTAL FINDINGS</span>
            <span className="stage5-summary-value">{result.finding_count}</span>
          </div>
          <div className="stage5-summary-item">
            <span className="stage5-summary-label">LINKED EVIDENCE ITEMS</span>
            <span className="stage5-summary-value">{result.linked_evidence.length}</span>
          </div>
        </div>

        {failedDocuments > 0 && (
          <div className="multi-doc-partial-note">
            <AlertTriangle size={15} />
            <span>
              {failedDocuments} of {result.documents_requested} document(s) failed extraction or were unsupported. See the
              document list below for safe per-document status and error details.
            </span>
          </div>
        )}
      </div>

      <Stage5AnalysisPanel analysis={result.analysis} notes={result.notes} />

      <div className="card mb-4">
        <div className="card-title">
          <FileText size={18} />
          <span>Documents ({result.documents.length})</span>
        </div>
        <div className="card-subtitle">
          Document IDs and filenames match the provenance attached to every finding and linked evidence item.
        </div>
        <div className="multi-doc-record-list">
          {result.documents.map(record => (
            <DocumentRecordCard key={record.document_id} record={record} />
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <Link2 size={18} />
          <span>Findings ({result.findings.length})</span>
        </div>
        <FindingsList findings={result.findings} analysis={result.analysis} />
      </div>
    </div>
  );
}
