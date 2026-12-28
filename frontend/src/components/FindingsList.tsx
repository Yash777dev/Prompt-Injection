import React, { useState } from 'react';
import type { Finding } from '../types';
import { SeverityBadge } from './UI';
import {
  ChevronDown,
  ChevronUp,
  Eye,
  AlertTriangle,
  Shuffle,
  Search,
  FileSpreadsheet,
  Palette,
  Binary,
  Lock,
  ShieldAlert,
  UploadCloud,
  Wrench,
  MapPin,
  Microscope,
  Activity,
  CheckCircle2,
  Languages,
  Brain,
  Files,
  Zap,
} from 'lucide-react';

function getFindingIcon(type: string): React.ReactNode {
  switch (type) {
    case 'hidden_text':
      return <Eye size={16} />;
    case 'suspicious_instruction':
      return <AlertTriangle size={16} />;
    case 'obfuscation':
      return <Shuffle size={16} />;
    case 'cross_modal_discrepancy':
      return <Search size={16} />;
    case 'metadata_anomaly':
      return <FileSpreadsheet size={16} />;
    case 'low_contrast_text':
      return <Palette size={16} />;
    case 'unicode_anomaly':
      return <Binary size={16} />;
    case 'encoded_content':
      return <Lock size={16} />;
    case 'privilege_escalation':
      return <ShieldAlert size={16} />;
    case 'data_exfiltration':
      return <UploadCloud size={16} />;
    case 'tool_misuse':
      return <Wrench size={16} />;
    case 'multilingual_injection':
      return <Languages size={16} />;
    case 'semantic_injection':
      return <Brain size={16} />;
    case 'cross_doc_fragment':
      return <Files size={16} />;
    case 'context_trigger':
      return <Zap size={16} />;
    default:
      return <Search size={16} />;
  }
}

function FindingCard({ finding }: { finding: Finding }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className={`finding-card ${finding.severity}`}>
      <div className="finding-header">
        <div className="flex gap-2" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', color: '#191A23' }}>
            {getFindingIcon(finding.finding_type)}
          </span>
          <span className="finding-title">{finding.title}</span>
          {finding.language && finding.language !== 'unknown' && (
            <span className="tag" style={{ fontSize: 10.5, padding: '2px 7px' }}>
              {finding.language}
            </span>
          )}
          {finding.ocr_confidence != null && (
            <span className="tag" style={{ fontSize: 10.5, padding: '2px 7px', background: '#E0F2FE' }}>
              OCR {finding.ocr_confidence}%
            </span>
          )}
          {finding.confidence != null && (
            <span className="tag" style={{ fontSize: 10.5, padding: '2px 7px' }}>
              conf {Math.round(finding.confidence * 100)}%
            </span>
          )}
        </div>
        <div className="flex gap-2" style={{ flexShrink: 0 }}>
          <SeverityBadge severity={finding.severity} />
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => setExpanded(e => !e)}
            style={{ padding: '4px 8px' }}
          >
            {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>
      </div>

      <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 10 }}>
        {finding.description}
      </p>

      <div className="finding-evidence">
        <span style={{ fontWeight: 700, color: 'var(--text-primary)', marginRight: 6 }}>Evidence:</span>
        {finding.evidence}
      </div>

      {expanded && (
        <div className="animate-fade-in" style={{ marginTop: 12 }}>
          {finding.intent_explanation && (
            <div style={{ marginBottom: 10, fontSize: 12.5, color: 'var(--text-primary)' }}>
              <strong>Intent Explanation:</strong> {finding.intent_explanation}
            </div>
          )}

          {finding.inference && (
            <div className="finding-inference">
              <span style={{ color: 'var(--text-primary)', fontStyle: 'normal', fontWeight: 700 }}>
                Inference (assessment):
              </span>{' '}
              {finding.inference}
            </div>
          )}

          {finding.evidence_span && (
            <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 10 }}>
              Channel: <code>{finding.evidence_span.channel}</code>
              {finding.evidence_span.char_start != null && finding.evidence_span.char_end != null && (
                <> · Offsets: <code>{finding.evidence_span.char_start}–{finding.evidence_span.char_end}</code></>
              )}
              {finding.evidence_span.language && (
                <> · Lang: <code>{finding.evidence_span.language}</code></>
              )}
            </div>
          )}

          {finding.source_segment && (
            <div style={{ marginBottom: 10 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 4 }}>
                Source Segment:
              </div>
              <pre style={{ fontSize: 12, maxHeight: 130, overflow: 'auto' }}>
                {finding.source_segment}
              </pre>
            </div>
          )}

          {finding.limitations && (
            <div
              style={{
                padding: '10px 14px',
                background: '#FEF3C7',
                border: '1px solid #191A23',
                borderRadius: 8,
                fontSize: 12,
                color: '#92400E',
                marginBottom: 10,
                boxShadow: '0 2px 0 #191A23',
              }}
            >
              <strong>Limitation:</strong> {finding.limitations}
            </div>
          )}

          <div className="finding-meta">
            {finding.location && (
              <span>
                <MapPin size={13} /> {finding.location}
              </span>
            )}
            <span>
              <Microscope size={13} /> {finding.detector}
            </span>
            <span>
              <Activity size={13} /> Status: {finding.support_status}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

export function FindingsList({ findings }: { findings: Finding[] }) {
  if (!findings.length) {
    return (
      <div
        style={{
          textAlign: 'center',
          padding: '40px 24px',
          color: 'var(--text-muted)',
          fontSize: 14,
          background: 'var(--bg-secondary)',
          border: '1px solid var(--border)',
          borderRadius: 20,
          boxShadow: '0 3px 0 var(--border)',
        }}
      >
        <div style={{ display: 'inline-flex', marginBottom: 12 }}>
          <CheckCircle2 size={40} color="#10B981" strokeWidth={2.5} />
        </div>
        <p style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: 16 }}>No suspicious findings detected.</p>
        <p style={{ fontSize: 13, marginTop: 6, maxWidth: 420, margin: '6px auto 0' }}>
          Note: A clean scan does not guarantee safety. Check the capability gaps list for unavailable OCR or untested vectors.
        </p>
      </div>
    );
  }

  const sorted = [...findings].sort((a, b) => {
    const order = { critical: 0, high: 1, medium: 2, low: 3, info: 4 };
    return (order[a.severity] ?? 5) - (order[b.severity] ?? 5);
  });

  return (
    <div>
      {sorted.map(f => (
        <FindingCard key={f.finding_id} finding={f} />
      ))}
    </div>
  );
}
