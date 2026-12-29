import React, { useState } from 'react';
import type { Finding, Stage5AnalysisMetadata } from '../types';
import { SeverityBadge } from './UI';
import {
  FindingRelationshipSummary,
  LinkedEvidenceList,
  SemanticProbabilityPanel,
} from './LinkedEvidenceView';
import {
  formatSpanOffsets,
  getDetectorFacts,
  getDetectorLabel,
  getFindingTypeLabel,
  getInactiveDetectorWarnings,
  isStage5Finding,
} from '../utils/stage5';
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
  Brain,
  GitBranch,
  Link2,
  Info,
  FileText,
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
    case 'semantic_injection':
      return <Brain size={16} />;
    case 'context_triggered_instruction':
      return <GitBranch size={16} />;
    case 'cross_document_fragment':
      return <Link2 size={16} />;
    default:
      return <Search size={16} />;
  }
}

function FindingCard({ finding }: { finding: Finding }) {
  const [expanded, setExpanded] = useState(false);
  const stage5 = isStage5Finding(finding);
  const detectorFacts = getDetectorFacts(finding);
  const linkedEvidence = finding.linked_evidence ?? [];
  const typeLabel = getFindingTypeLabel(finding.finding_type);

  return (
    <div className={`finding-card ${finding.severity} ${stage5 ? 'stage5-finding' : ''}`}>
      <div className="finding-header">
        <div className="flex gap-2" style={{ flexWrap: 'wrap', alignItems: 'center' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', color: '#191A23' }}>
            {getFindingIcon(finding.finding_type)}
          </span>
          <span className="finding-title">{finding.title}</span>
        </div>
        <div className="flex gap-2" style={{ flexShrink: 0, alignItems: 'center' }}>
          <SeverityBadge severity={finding.severity} />
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setExpanded(e => !e)}
            style={{ padding: '4px 8px' }}
            aria-label={expanded ? 'Collapse finding details' : 'Expand finding details'}
          >
            {expanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
        </div>
      </div>

      <div className="finding-badges">
        <span className={`finding-type-chip ${stage5 ? 'stage5' : ''}`}>{typeLabel}</span>
        {stage5 && <span className="finding-type-chip detector">{getDetectorLabel(finding.detector)}</span>}
      </div>

      <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 10 }}>
        {finding.description}
      </p>

      {finding.finding_type === 'semantic_injection' && <SemanticProbabilityPanel finding={finding} />}

      {finding.finding_type === 'context_triggered_instruction' && (
        <FindingRelationshipSummary finding={finding} />
      )}

      {finding.finding_type === 'cross_document_fragment' && (
        <FindingRelationshipSummary finding={finding} />
      )}

      <div className="finding-evidence">
        <span style={{ fontWeight: 700, color: 'var(--text-primary)', marginRight: 6 }}>Evidence:</span>
        {finding.evidence}
      </div>

      {linkedEvidence.length > 0 && <LinkedEvidenceList finding={finding} />}

      {expanded && (
        <div className="animate-fade-in" style={{ marginTop: 12 }}>
          {finding.inference && (
            <div className="finding-inference">
              <span style={{ color: 'var(--text-primary)', fontStyle: 'normal', fontWeight: 700 }}>
                Inference (assessment):
              </span>{' '}
              {finding.inference}
            </div>
          )}

          {detectorFacts.length > 0 && (
            <div className="detector-facts">
              <div className="detector-facts-title">Detector details</div>
              <dl className="detector-facts-grid">
                {detectorFacts.map(fact => (
                  <React.Fragment key={fact.label}>
                    <dt>{fact.label}</dt>
                    <dd>{fact.value}</dd>
                  </React.Fragment>
                ))}
              </dl>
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
            {finding.finding_id && (
              <span>
                <Info size={13} /> ID: {finding.finding_id}
              </span>
            )}
            {finding.location && (
              <span>
                <MapPin size={13} /> {finding.location}
              </span>
            )}
            {finding.segment_id && (
              <span>
                <FileText size={13} /> Segment: {finding.segment_id}
              </span>
            )}
            {finding.evidence_span && (
              <span>
                <MapPin size={13} /> {formatSpanOffsets(finding.evidence_span)}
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

export function FindingsList({
  findings,
  analysis,
}: {
  findings: Finding[];
  analysis?: Stage5AnalysisMetadata | null;
}) {
  if (!findings.length) {
    const inactiveWarnings = getInactiveDetectorWarnings(analysis);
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
        <p style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: 16 }}>No suspicious findings returned.</p>
        <p style={{ fontSize: 13, marginTop: 6, maxWidth: 460, margin: '6px auto 0' }}>
          Note: A clean scan does not guarantee safety. No checks are performed for invisible adversarial pixel perturbations.
        </p>
        {inactiveWarnings.length > 0 && (
          <div className="empty-inactive-warnings">
            {inactiveWarnings.map((warning, index) => (
              <div key={index} className="flex gap-2" style={{ alignItems: 'flex-start', textAlign: 'left' }}>
                <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 3 }} />
                <span>{warning} Missing results from those categories are not evidence of safety.</span>
              </div>
            ))}
          </div>
        )}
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
