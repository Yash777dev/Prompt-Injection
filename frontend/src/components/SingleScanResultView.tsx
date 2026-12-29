import type { ScanResult } from '../types';
import { describeExtractionStatus, describeOcrStatus } from '../utils/stage5';
import { FindingsList } from './FindingsList';
import { Stage5AnalysisPanel } from './Stage5AnalysisPanel';
import { Alert, RiskBadge, RiskScoreBar } from './UI';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  FileText,
  Info,
  Minus,
  Search,
} from 'lucide-react';

export function ExtractionPanel({ result }: { result: ScanResult }) {
  const { extraction } = result;
  const ocr = describeOcrStatus(extraction);
  const extractionStatus = describeExtractionStatus(extraction);
  return (
    <div className="card mb-4">
      <div className="card-title">
        <FileText size={18} />
        <span>Extraction Results</span>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 14, marginBottom: 18, marginTop: 12 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>METHOD</div>
          <code>{extraction.method}</code>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>WORDS</div>
          <span style={{ fontFamily: 'Space Grotesk', fontSize: 15, fontWeight: 700 }}>{extraction.word_count}</span>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>CHARS</div>
          <span style={{ fontFamily: 'Space Grotesk', fontSize: 15, fontWeight: 700 }}>{extraction.char_count}</span>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>OCR STATUS</div>
          <span style={{ fontWeight: 700, fontSize: 13 }}>
            {ocr.tone === 'ok'
              ? <span style={{ color: '#047857', display: 'inline-flex', alignItems: 'center', gap: 4 }}><CheckCircle2 size={13} /> {ocr.label}</span>
              : <span style={{ color: ocr.tone === 'warn' ? '#B45309' : 'var(--text-muted)' }}>{ocr.label}</span>}
          </span>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>EXTRACTION STATUS</div>
          <span style={{ fontWeight: 700, fontSize: 13 }}>
            {extractionStatus.tone === 'ok'
              ? <span style={{ color: '#047857', display: 'inline-flex', alignItems: 'center', gap: 4 }}><CheckCircle2 size={13} /> {extractionStatus.label}</span>
              : <span style={{
                  color: extractionStatus.tone === 'bad'
                    ? '#991B1B'
                    : extractionStatus.tone === 'warn'
                      ? '#B45309'
                      : 'var(--text-muted)',
                }}>{extractionStatus.label}</span>}
          </span>
        </div>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>PROVENANCE</div>
          <code style={{ fontSize: 11 }}>{extraction.provenance}</code>
        </div>
      </div>

      {extraction.warnings.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ fontSize: 13, color: '#B45309', fontWeight: 700, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
            <AlertTriangle size={15} />
            <span>Extraction Warnings</span>
          </div>
          {extraction.warnings.map((w, i) => (
            <div key={i} style={{ fontSize: 13, color: 'var(--text-secondary)', padding: '6px 0', borderBottom: '1px solid #E5E7EB' }}>
              {w}
            </div>
          ))}
        </div>
      )}

      {extraction.text && (
        <div>
          <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>EXTRACTED TEXT PREVIEW</div>
          <pre style={{ maxHeight: 180, overflow: 'auto', fontSize: 12 }}>
            {extraction.text.slice(0, 1000)}{extraction.text.length > 1000 ? '\n...(truncated preview)' : ''}
          </pre>
        </div>
      )}
    </div>
  );
}

export function ScanResultPanel({ result }: { result: ScanResult }) {
  const ACTIONS: Record<string, { label: string; color: string; bg: string }> = {
    no_action: { label: 'No Action Required', color: '#065F46', bg: '#D1FAE5' },
    review: { label: 'Review Recommended', color: '#365314', bg: '#ECFCCB' },
    review_and_consider_sanitization: { label: 'Review & Consider Sanitization', color: '#92400E', bg: '#FEF3C7' },
    quarantine_and_human_review: { label: 'Quarantine + Human Review', color: '#991B1B', bg: '#FEE2E2' },
    quarantine_immediately: { label: 'Quarantine Immediately', color: '#7F1D1D', bg: '#FEE2E2' },
    manual_review: { label: 'Manual Review', color: '#374151', bg: '#F3F4F6' },
  };
  const action = ACTIONS[result.recommended_action] || { label: result.recommended_action, color: '#191A23', bg: '#F3F3F3' };

  return (
    <div className="card mb-4 animate-fade-in">
      <div className="flex-between mb-4">
        <div>
          <div className="card-title">
            <Search size={18} />
            <span>Scan Result: {result.filename}</span>
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            {result.file_type} · {(result.file_size / 1024).toFixed(1)} KB ·
            <span style={{ fontFamily: 'Space Grotesk', fontWeight: 700, marginLeft: 6 }}>
              {result.processing_time_ms.toFixed(0)}ms
            </span>
          </div>
        </div>
        <RiskBadge level={result.risk_level} />
      </div>

      <div style={{ marginBottom: 18 }}>
        <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
          RISK SCORE <span style={{ fontWeight: 600, textTransform: 'none', letterSpacing: 0 }}>· heuristic aggregate risk (legacy detectors only)</span>
        </div>
        <RiskScoreBar score={result.risk_score} level={result.risk_level} />
      </div>

      <div style={{
        padding: '12px 16px',
        background: action.bg,
        border: '1px solid #191A23',
        borderRadius: 12,
        boxShadow: '0 3px 0 #191A23',
        marginBottom: 18,
      }}>
        <div style={{ fontSize: 11, fontWeight: 700, color: action.color, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          RECOMMENDED ACTION
        </div>
        <div style={{ fontWeight: 800, color: action.color, fontSize: 15, marginTop: 2 }}>
          {action.label}
        </div>
      </div>

      <div style={{
        padding: '12px 16px',
        background: '#F0F9FF',
        border: '1px solid #191A23',
        borderRadius: 12,
        fontSize: 13,
        color: '#075985',
        marginBottom: 18,
        display: 'flex',
        alignItems: 'center',
        gap: 8,
      }}>
        <Info size={16} style={{ flexShrink: 0 }} />
        <span>{result.confidence_note}</span>
      </div>

      <div style={{ marginBottom: 16 }}>
        <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 8 }}>CHECKS PERFORMED</div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {result.checks_performed.map(c => (
            <span key={c} className="tag green">
              <Check size={12} strokeWidth={3} />
              <span>{c}</span>
            </span>
          ))}
        </div>
      </div>

      {result.checks_not_performed.length > 0 && (
        <div>
          <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 8 }}>NOT TESTED (CAPABILITY GAP)</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {result.checks_not_performed.map(c => (
              <span key={c} className="tag">
                <Minus size={12} />
                <span>{c}</span>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function SingleScanResultView({ result }: { result: ScanResult }) {
  return (
    <>
      <ScanResultPanel result={result} />
      <ExtractionPanel result={result} />
      {result.analysis ? (
        <Stage5AnalysisPanel analysis={result.analysis} />
      ) : (
        <Alert type="info">
          Stage 5 detector status was not reported for this scan. Missing semantic, context-trigger, or cross-document
          results are not evidence of safety; the findings below cover legacy heuristic checks only.
        </Alert>
      )}
      <div className="card">
        <div className="card-title">
          <Search size={18} />
          <span>Findings ({result.findings.length})</span>
        </div>
        <FindingsList findings={result.findings} analysis={result.analysis} />
      </div>
    </>
  );
}
