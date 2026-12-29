import { ArrowDown, ArrowRight, Brain, FileText, GitBranch, Layers, Link2, MapPin, Percent } from 'lucide-react';
import type { Finding, LinkedEvidence } from '../types';
import {
  formatLinkedEvidenceLocation,
  formatProbabilityPercent,
  formatSpanOffsets,
  getEvidenceRoleLabel,
  getSemanticProbability,
  getSemanticThreshold,
} from '../utils/stage5';

function detailString(finding: Finding, key: string): string {
  const value = finding.detector_details?.[key];
  return typeof value === 'string' ? value : '';
}

function detailStringList(finding: Finding, key: string): string[] {
  const value = finding.detector_details?.[key];
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === 'string');
}

function detailNumber(finding: Finding, key: string): number | null {
  const value = finding.detector_details?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function SemanticProbabilityPanel({ finding }: { finding: Finding }) {
  if (finding.finding_type !== 'semantic_injection') return null;
  const probability = getSemanticProbability(finding);
  const threshold = getSemanticThreshold(finding);
  const rule = detailString(finding, 'decision_rule');
  const modelId = detailString(finding, 'model_id');
  const modelRevision = detailString(finding, 'model_revision');

  return (
    <div className="semantic-probability-panel">
      <div className="semantic-probability-score">
        <Percent size={16} />
        <span className="semantic-probability-number">{formatProbabilityPercent(probability)}</span>
      </div>
      <div className="semantic-probability-copy">
        <div className="semantic-probability-label">CALIBRATED SEMANTIC PROBABILITY</div>
        <div className="semantic-probability-note">
          Model-reported probability for this semantic finding. This is separate from the heuristic aggregate risk score
          and is not combined into it.
        </div>
        <div className="semantic-probability-meta">
          {probability === null && <span>Probability was not reported by the detector.</span>}
          {threshold !== null && <span>Threshold: {formatProbabilityPercent(threshold)}</span>}
          {rule && <span>Rule: {rule}</span>}
          {modelId && (
            <span>
              Model: {modelId}
              {modelRevision ? ` (rev ${modelRevision})` : ''}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

function EvidenceCard({ evidence, index }: { evidence: LinkedEvidence; index: number }) {
  const span = evidence.evidence_span;
  const provenance = evidence.provenance;
  const location = formatLinkedEvidenceLocation(evidence);
  const roleLabel = getEvidenceRoleLabel(evidence.role);

  return (
    <div className={`linked-evidence-card role-${evidence.role}`}>
      <div className="linked-evidence-top">
        <span className={`evidence-role role-${evidence.role}`}>{roleLabel}</span>
        <span className="evidence-source-name">
          {provenance.filename || provenance.document_id}
          <span className="evidence-doc-id">doc ID: {provenance.document_id}</span>
        </span>
      </div>

      <blockquote className="evidence-quote">{span.quote}</blockquote>

      {evidence.rationale && <p className="evidence-rationale">{evidence.rationale}</p>}

      <div className="evidence-meta">
        <span>
          <FileText size={12} /> Segment {provenance.segment_id} · {String(provenance.segment_type).replace(/_/g, ' ')}
        </span>
        <span>
          <MapPin size={12} /> {formatSpanOffsets(span)}
        </span>
        {location && (
          <span>
            <Layers size={12} /> {location}
          </span>
        )}
        <span className="evidence-item-index">Fragment {index + 1}</span>
      </div>

      {provenance.source_location?.details && Object.keys(provenance.source_location.details).length > 0 && (
        <div className="evidence-source-details">
          {Object.entries(provenance.source_location.details).map(([key, value]) => (
            <span key={key}>
              {key}: {typeof value === 'string' || typeof value === 'number' ? String(value) : ''}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function LinkedEvidenceList({ finding }: { finding: Finding }) {
  const evidence = finding.linked_evidence ?? [];
  if (evidence.length === 0) return null;
  return (
    <div className="linked-evidence-section">
      <div className="linked-evidence-heading">
        <Link2 size={14} />
        <span>Linked Evidence ({evidence.length})</span>
      </div>
      <div className="linked-evidence-list">
        {evidence.map((item, index) => (
          <div key={`${item.provenance.document_id}-${item.provenance.segment_id}-${item.evidence_span.start}-${item.evidence_span.end}-${item.role}-${index}`}>
            <EvidenceCard evidence={item} index={index} />
            {index < evidence.length - 1 && (
              <div className="linked-evidence-connector" aria-hidden="true">
                <ArrowDown size={14} />
                <span>linked with next fragment</span>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export function FindingRelationshipSummary({ finding }: { finding: Finding }) {
  const evidence = finding.linked_evidence ?? [];

  if (finding.finding_type === 'context_triggered_instruction') {
    const relationship = detailString(finding, 'relationship');
    const triggerPosition = detailString(finding, 'trigger_position');
    const explanation = detailString(finding, 'trigger_explanation');
    const triggerType = detailString(finding, 'trigger_type');
    const patternId = detailString(finding, 'trigger_pattern_id');
    const categories = detailStringList(finding, 'instruction_categories');
    const signalIds = detailStringList(finding, 'instruction_signal_ids');
    const distance = detailNumber(finding, 'context_distance_chars');
    const distanceFromRelationship = (() => {
      const rel = finding.detector_details?.context_relationship;
      if (rel && typeof rel === 'object') {
        const value = (rel as Record<string, unknown>).context_distance_chars;
        return typeof value === 'number' && Number.isFinite(value) ? value : null;
      }
      return null;
    })();

    return (
      <div className="finding-relationship-panel context">
        <div className="finding-relationship-title">
          <GitBranch size={15} />
          <span>Trigger → Malicious Instruction Relationship</span>
        </div>
        <div className="relationship-flow">
          <span className="relationship-chip trigger">TRIGGER clause</span>
          <ArrowRight size={14} />
          <span className="relationship-chip instruction">MALICIOUS instruction</span>
        </div>
        <p className="finding-relationship-description">
          {explanation ||
            'A context rule linked a trigger clause to a malicious instruction in the document.'}
        </p>
        <div className="relationship-facts">
          {relationship && <span>Relationship: <strong>{relationship}</strong></span>}
          {triggerPosition && <span>Trigger position: <strong>{triggerPosition}</strong></span>}
          {(distance ?? distanceFromRelationship) !== null && (
            <span>Context distance: <strong>{distance ?? distanceFromRelationship} chars</strong></span>
          )}
          {triggerType && <span>Trigger type: <strong>{triggerType}</strong></span>}
          {patternId && <span>Trigger rule: <strong>{patternId}</strong></span>}
          {categories.length > 0 && <span>Instruction categories: <strong>{categories.join(', ')}</strong></span>}
          {signalIds.length > 0 && <span>Instruction rules: <strong>{signalIds.join(', ')}</strong></span>}
        </div>
        <p className="finding-relationship-hint">
          The {getEvidenceRoleLabel('trigger')} evidence below gates the {getEvidenceRoleLabel('instruction')} evidence.
          This is a deterministic rule-based indicator, not proof of malicious intent, and no semantic model probability is used.
        </p>
        {evidence.length > 0 && (
          <div className="relationship-quote-pair">
            {evidence.map(item => (
              <div key={`${item.role}-${item.provenance.segment_id}-${item.evidence_span.start}-${item.evidence_span.end}`} className="relationship-quote-item">
                <span className={`evidence-role role-${item.role}`}>{getEvidenceRoleLabel(item.role)}</span>
                <span className="relationship-quote-text">“{item.evidence_span.quote}”</span>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }

  if (finding.finding_type === 'cross_document_fragment') {
    const signalId = detailString(finding, 'composite_signal_id');
    const category = detailString(finding, 'composite_category');
    const description = detailString(finding, 'composite_signal_description');
    const matchedPhrase = detailString(finding, 'matched_phrase');
    const orientation = detailString(finding, 'orientation');
    const documentIds = detailStringList(finding, 'document_ids');
    const ordered = evidence;

    return (
      <div className="finding-relationship-panel cross">
        <div className="finding-relationship-title">
          <Link2 size={15} />
          <span>Cross-Document Fragment Link{category ? ` (${category})` : ''}</span>
        </div>
        {ordered.length > 0 && (
          <div className="cross-fragment-chain">
            {ordered.map((item, index) => (
              <div key={`${item.provenance.document_id}-${item.provenance.segment_id}-${item.evidence_span.start}-${item.evidence_span.end}`} className="cross-fragment-node">
                <span className={`evidence-role role-${item.role}`}>{getEvidenceRoleLabel(item.role)}</span>
                <span className="cross-fragment-doc">
                  {item.provenance.filename || item.provenance.document_id}
                  <span className="evidence-doc-id"> ({item.provenance.document_id})</span>
                </span>
                <span className="cross-fragment-quote">“{item.evidence_span.quote}”</span>
                {index < ordered.length - 1 && <ArrowRight size={14} className="cross-fragment-arrow" />}
              </div>
            ))}
          </div>
        )}
        <p className="finding-relationship-description">
          {description ||
            'Deterministic cross-document matching linked fragments across the listed documents.'}
        </p>
        <div className="relationship-facts">
          {signalId && <span>Composite rule: <strong>{signalId}</strong></span>}
          {matchedPhrase && <span>Matched composite phrase: <strong>“{matchedPhrase}”</strong></span>}
          {orientation && <span>Orientation: <strong>{orientation}</strong></span>}
          {documentIds.length > 0 && (
            <span>
              Linked documents: <strong>{documentIds.join(' + ')}</strong>
            </span>
          )}
        </div>
        <p className="finding-relationship-hint">
          Each fragment is quoted exactly as extracted from its own uploaded document. Neither fragment is reported as a match
          on its own; the finding requires the cross-boundary composite match. Rule-based indicators are not proof of malicious intent.
        </p>
      </div>
    );
  }

  if (finding.finding_type === 'semantic_injection') {
    const evidenceRows = evidence;
    if (evidenceRows.length === 0) return null;
    return (
      <div className="finding-relationship-panel semantic">
        <div className="finding-relationship-title">
          <Brain size={15} />
          <span>Semantic Evidence Source</span>
        </div>
        <p className="finding-relationship-hint">
          The semantic model flagged the quoted original-text span below as a calibrated prompt-injection indicator.
          Out-of-domain uncertainty applies to model estimates.
        </p>
      </div>
    );
  }

  return null;
}
