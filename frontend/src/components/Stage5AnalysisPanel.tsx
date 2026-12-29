import { AlertTriangle, Ban, CheckCircle2, ChevronDown, ChevronUp, Cpu, FileWarning, Info, Layers } from 'lucide-react';
import { useState } from 'react';
import type { Stage5AnalysisMetadata } from '../types';
import {
  formatProbabilityPercent,
  getDetectorStateExplanation,
  getDetectorStateLabel,
  getDetectorSummaries,
  getOverallStatusLabel,
  getSemanticModelLabel,
  getSemanticModelTone,
  getSkippedContentReasonLabel,
  getSkippedContentSummary,
  getStatusTone,
} from '../utils/stage5';

interface Stage5AnalysisPanelProps {
  analysis?: Stage5AnalysisMetadata | null;
  notes?: string[];
  title?: string;
}

function statusAlertCopy(analysis: Stage5AnalysisMetadata): {
  type: 'success' | 'warning' | 'danger' | 'info';
  text: string;
} {
  const status = analysis.status || 'not_run';
  const inactive = getDetectorSummaries(analysis).filter(summary => {
    const state = summary.status?.state ?? 'not_ran';
    return state !== 'completed';
  });
  const hasDisabled = inactive.some(item => (item.status?.state ?? 'not_ran') === 'disabled');
  const semanticStatus = analysis.detectors?.semantic;
  const semanticUnavailable =
    semanticStatus?.state === 'unavailable' ||
    analysis.semantic_model?.state === 'unavailable';

  if (status === 'disabled') {
    return {
      type: 'info',
      text:
        'Stage 5 detectors were disabled by configuration. Context-trigger, semantic, and cross-document detection did not run, so their categories were not evaluated.',
    };
  }
  if (status === 'degraded' || status === 'failed') {
    const pieces = [
      'Stage 5 analysis finished in a degraded state; one or more detectors or documents could not be fully evaluated.',
    ];
    if (semanticUnavailable) {
      pieces.push('The semantic model was unavailable, so semantic injection analysis was not completed.');
    }
    if (hasDisabled) {
      pieces.push('Some detectors were disabled and did not evaluate their detection category.');
    }
    return { type: 'danger', text: pieces.join(' ') };
  }
  if (status === 'completed_with_limits' || analysis.truncated) {
    return {
      type: 'warning',
      text:
        'Stage 5 analysis completed with processing limits. Some content was skipped or truncated, so findings cover only the evaluated content.',
    };
  }
  if (status === 'completed') {
    const pieces = ['Stage 5 detectors completed.'];
    if (hasDisabled) {
      pieces.push('Some detectors were disabled and did not evaluate their detection category; their silence is not evidence of safety.');
    }
    if (semanticUnavailable) {
      pieces.push('The semantic model was unavailable, so semantic injection analysis was not completed.');
    }
    if (inactive.some(item => (item.status?.state ?? 'not_ran') === 'not_ran')) {
      pieces.push('Some detector status was not reported; those categories may not have been evaluated.');
    }
    return {
      type: inactive.length > 0 ? 'warning' : 'success',
      text: pieces.join(' '),
    };
  }
  return {
    type: 'info',
    text: 'Stage 5 detector metadata is limited or not reported. Missing detector results are not evidence of safety.',
  };
}

export function Stage5AnalysisPanel({ analysis, notes, title = 'Stage 5 Detector Analysis' }: Stage5AnalysisPanelProps) {
  // Limitations and skipped-content details start expanded so degraded/limited
  // states are immediately visible; users can collapse them.
  const [showLimitations, setShowLimitations] = useState(true);
  const [showSkipped, setShowSkipped] = useState(true);

  if (!analysis) return null;

  const alert = statusAlertCopy(analysis);
  const overallTone = getStatusTone(analysis.status);
  const summaries = getDetectorSummaries(analysis);
  const semanticModel = analysis.semantic_model;
  const semanticTone = getSemanticModelTone(semanticModel);
  const limitations = analysis.limitations ?? [];
  const skippedContent = analysis.skipped_content ?? [];
  const notesList = notes ?? [];

  return (
    <div className="card mb-4 stage5-panel">
      <div className="flex-between mb-3" style={{ flexWrap: 'wrap', gap: 12 }}>
        <div className="card-title" style={{ marginBottom: 0 }}>
          <Cpu size={18} />
          <span>{title}</span>
        </div>
        <span className={`stage5-status-badge tone-${overallTone}`}>
          {analysis.status === 'completed' ? <CheckCircle2 size={13} /> : null}
          {analysis.status === 'disabled' ? <Ban size={13} /> : null}
          {analysis.status === 'degraded' || analysis.status === 'completed_with_limits' ? (
            <AlertTriangle size={13} />
          ) : null}
          {getOverallStatusLabel(analysis.status)}
        </span>
      </div>

      <div className={`stage5-status-banner tone-${alert.type}`}>
        {alert.type === 'warning' || alert.type === 'danger' ? (
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        ) : alert.type === 'success' ? (
          <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        ) : (
          <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        )}
        <span>{alert.text}</span>
      </div>

      <div className="stage5-summary-grid">
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">STATUS</span>
          <span className="stage5-summary-value">{getOverallStatusLabel(analysis.status)}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">DOCUMENTS</span>
          <span className="stage5-summary-value">{analysis.documents_analyzed ?? 0}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">SEGMENTS ANALYZED</span>
          <span className="stage5-summary-value">{analysis.segments_analyzed ?? 0}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">HEURISTIC FINDINGS</span>
          <span className="stage5-summary-value">{analysis.heuristic_finding_count ?? 0}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">STAGE 5 FINDINGS</span>
          <span className="stage5-summary-value">{analysis.stage5_finding_count ?? 0}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">SEMANTIC CHUNKS SCORED</span>
          <span className="stage5-summary-value">{analysis.semantic_chunks_scored ?? 0}</span>
        </div>
        <div className="stage5-summary-item">
          <span className="stage5-summary-label">SEMANTIC MODEL USED</span>
          <span className="stage5-summary-value">{analysis.semantic_model_used ? 'Yes' : 'No'}</span>
        </div>
      </div>

      <div className="detector-grid">
        {summaries.map(summary => {
          const status = summary.status;
          const state = status?.state ?? 'not_ran';
          const tone = getStatusTone(state === 'not_ran' ? 'not_run' : state);
          return (
            <div key={summary.key} className={`detector-card tone-${tone}`}>
              <div className="flex-between gap-2" style={{ alignItems: 'flex-start' }}>
                <span className="detector-name">{summary.label}</span>
                <span className={`stage5-status-badge tone-${tone}`}>
                  {getDetectorStateLabel(state === 'not_ran' ? 'not_run' : state)}
                </span>
              </div>
              <p className="detector-explanation">{getDetectorStateExplanation(state)}</p>
              {status && (
                <div className="detector-metrics">
                  <span>Findings: {status.findings_count ?? 0}</span>
                  <span>Segments: {status.segments_analyzed ?? 0}</span>
                  {status.segments_skipped > 0 && <span>Skipped segments: {status.segments_skipped}</span>}
                  {summary.key === 'semantic' && (
                    <span>Chunks scored: {status.chunks_scored ?? 0}</span>
                  )}
                  {summary.key === 'semantic' && status.chunks_skipped > 0 && (
                    <span>Chunks skipped: {status.chunks_skipped}</span>
                  )}
                  {status.truncated && <span className="detector-flag">Truncated / limited</span>}
                </div>
              )}
              {status?.error && (
                <div className="detector-error">
                  <AlertTriangle size={13} /> {status.error}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className={`semantic-model-strip tone-${semanticTone}`}>
        <div className="flex gap-2" style={{ alignItems: 'center', flexWrap: 'wrap' }}>
          <Cpu size={15} />
          <strong>Semantic model:</strong>
          <span className={`stage5-status-badge tone-${semanticTone}`}>
            {getSemanticModelLabel(semanticModel)}
          </span>
          {semanticModel?.model_id && (
            <span className="semantic-model-meta">
              {semanticModel.model_id}
              {semanticModel.model_revision ? ` · rev ${semanticModel.model_revision}` : ''}
            </span>
          )}
          {semanticTone === 'ok' && typeof semanticModel?.threshold === 'number' && (
            <span className="semantic-model-meta">
              threshold {formatProbabilityPercent(semanticModel.threshold)}
            </span>
          )}
        </div>
        {semanticModel?.state === 'disabled' && (
          <p className="semantic-model-message">
            Semantic detection is disabled. Semantic injection analysis did not run, and its silence is not evidence of safety.
          </p>
        )}
        {semanticModel?.state === 'unavailable' && (
          <p className="semantic-model-message">
            {semanticModel.message ||
              'The semantic model is unavailable. Semantic injection analysis was not completed.'}
            {semanticModel.reason ? ` (${semanticModel.reason.replace(/_/g, ' ')})` : ''}
          </p>
        )}
        {semanticModel?.state === 'available' && semanticModel.message && (
          <p className="semantic-model-message">{semanticModel.message}</p>
        )}
      </div>

      <div className="stage5-disclaimer">
        <Layers size={15} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Risk score separation:</strong> the heuristic aggregate risk score is computed from legacy heuristic findings only.
          Semantic calibrated probability is shown only on semantic findings and is never folded into the heuristic risk score.
          Rule-based detections (context-trigger and cross-document) are indicators, not proof of malicious intent.
          A completed or clean analysis does not guarantee that a document is safe.
        </div>
      </div>

      {limitations.length > 0 && (
        <div className="stage5-disclosure">
          <button
            type="button"
            className="stage5-disclosure-header"
            onClick={() => setShowLimitations(value => !value)}
            aria-expanded={showLimitations}
          >
            <span className="flex gap-2" style={{ alignItems: 'center' }}>
              <FileWarning size={15} />
              Limitations ({limitations.length})
            </span>
            {showLimitations ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showLimitations && (
            <ul className="stage5-disclosure-body">
              {limitations.map((limitation, index) => (
                <li key={index}>{limitation}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {skippedContent.length > 0 && (
        <div className="stage5-disclosure">
          <button
            type="button"
            className="stage5-disclosure-header"
            onClick={() => setShowSkipped(value => !value)}
            aria-expanded={showSkipped}
          >
            <span className="flex gap-2" style={{ alignItems: 'center' }}>
              <AlertTriangle size={15} />
              Skipped / truncated content ({skippedContent.length})
            </span>
            {showSkipped ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>
          {showSkipped && (
            <div className="stage5-disclosure-body">
              {skippedContent.map((entry, index) => {
                const summary = getSkippedContentSummary(entry);
                return (
                  <div key={index} className="skipped-content-row">
                    <strong>{getSkippedContentReasonLabel(entry)}</strong>
                    {summary && <span>{summary}</span>}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {notesList.length > 0 && (
        <div className="stage5-notes">
          {notesList.map((note, index) => (
            <div key={index} className="flex gap-2" style={{ alignItems: 'flex-start' }}>
              <Info size={14} style={{ flexShrink: 0, marginTop: 3 }} />
              <span>{note}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
