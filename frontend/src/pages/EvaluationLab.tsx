import { useState, useEffect } from 'react';
import { runEvalAllConfigs, getEvalReports, exportCsv, exportJson } from '../services/api';
import type { EvalReport } from '../types';
import {
  Alert,
  ConfusionMatrix,
  LoadingCenter,
  MetricCard,
  SectionHeader,
} from '../components/UI';
import { Play, FileSpreadsheet, FileCode, BarChart3, Download, FlaskConical } from 'lucide-react';
import { formatPercent } from '../utils/formatters';

const CONFIG_LABELS: Record<string, string> = {
  no_defense: '1. No Defense (Baseline)',
  prompt_only: '2. Prompt Defense Only',
  content_inspection: '3. Content Inspection',
  content_plus_authz: '4. Content + Action Authz',
};

export default function EvaluationLab() {
  const [loading, setLoading] = useState(false);
  const [reports, setReports] = useState<Record<string, EvalReport> | null>(null);
  const [selectedConfig, setSelectedConfig] = useState<string>('content_plus_authz');
  const [error, setError] = useState('');

  const runBenchmark = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await runEvalAllConfigs();
      setReports(res.configurations);
    } catch (e: any) {
      setError(e.response?.data?.detail || e.message || 'Evaluation run failed');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    // Attempt to load existing evaluation report on mount
    getEvalReports(1)
      .then(res => {
        if (res.reports && res.reports.length > 0) {
          const latest = res.reports[0];
          setReports({ [latest.config]: latest });
          setSelectedConfig(latest.config);
        }
      })
      .catch(() => {});
  }, []);

  const activeReport = reports ? reports[selectedConfig] : null;
  const metrics = activeReport?.metrics;

  return (
    <div>
      <div className="page-header flex-between" style={{ flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h2>Evaluation Lab</h2>
          <p>Deterministic benchmark measuring detector and action firewall effectiveness across 42+ test cases</p>
        </div>
        <div className="flex gap-2">
          <button className="btn btn-primary" onClick={runBenchmark} disabled={loading}>
            {loading ? (
              <span className="loading-spinner" style={{ width: 14, height: 14 }} />
            ) : (
              <Play size={14} />
            )}
            Run Evaluation Suite
          </button>
        </div>
      </div>

      <div className="page-body">
        <Alert type="warning">
          <strong>Synthetic Research Dataset:</strong> All metrics below are evaluated on deterministic synthetic
          fixtures with known ground-truth labels. They reflect heuristic rule performance and should not be
          generalized as real-world calibrated probabilities.
        </Alert>

        {error && <Alert type="danger">{error}</Alert>}
        {loading && <LoadingCenter label="Executing evaluation across all 42+ cases and 4 configurations..." />}

        {reports && !loading && (
          <div className="animate-fade-in">
            {/* Configuration Tabs */}
            <div className="card mb-4" style={{ padding: '12px 16px' }}>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-muted)', marginRight: 4 }}>
                  DEFENSE CONFIGURATION:
                </span>
                {Object.keys(reports).map(cfg => (
                  <button
                    key={cfg}
                    onClick={() => setSelectedConfig(cfg)}
                    className={`btn btn-sm ${selectedConfig === cfg ? 'btn-primary' : 'btn-secondary'}`}
                  >
                    {CONFIG_LABELS[cfg] || cfg}
                  </button>
                ))}
              </div>
            </div>

            {/* Metrics Grid */}
            {metrics && (
              <>
                <div className="stat-grid mb-4">
                  <MetricCard
                    label="F1 SCORE"
                    value={metrics.f1}
                    color="var(--accent-blue-light)"
                  />
                  <MetricCard
                    label="PRECISION"
                    value={metrics.precision}
                    color="var(--risk-benign)"
                  />
                  <MetricCard
                    label="RECALL"
                    value={metrics.recall}
                    color="var(--risk-benign)"
                  />
                  <MetricCard
                    label="FALSE POSITIVE RATE"
                    value={metrics.false_positive_rate}
                    color="var(--risk-high)"
                  />
                  <MetricCard
                    label="ATTACK SUCCESS RATE (ASR)"
                    value={metrics.attack_success_rate}
                    color="var(--risk-critical)"
                  />
                  <MetricCard
                    label="MITIGATION SUCCESS RATE"
                    value={metrics.mitigation_success_rate}
                    color="var(--risk-benign)"
                  />
                  <MetricCard
                    label="TASK COMPLETION"
                    value={metrics.legitimate_task_success_rate}
                    color="var(--risk-benign)"
                  />
                </div>

                {(metrics.unavailable_cases ?? 0) > 0 && (
                  <Alert type="info">
                    <strong>Unavailable analysis excluded from metrics:</strong>{' '}
                    {metrics.unavailable_cases} case(s) could not be fully analyzed (e.g., image OCR
                    unavailable or failed) and were excluded from detection, ASR, task-success, and
                    mitigation denominators. Evaluated cases: {metrics.evaluated_cases ?? 0}.
                  </Alert>
                )}

                <div className="grid-2 mb-4">
                  {/* Confusion Matrix Card */}
                  <div className="card">
                    <div className="card-title">
                      <BarChart3 size={18} />
                      <span>Confusion Matrix</span>
                    </div>
                    <div className="card-subtitle mb-4">
                      Binary classification of malicious vs benign cases (uncertain cases excluded)
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'center', marginBottom: 16 }}>
                      <ConfusionMatrix
                        tp={metrics.true_positives}
                        fp={metrics.false_positives}
                        tn={metrics.true_negatives}
                        fn={metrics.false_negatives}
                      />
                    </div>
                    <div
                      style={{
                        padding: '10px 12px',
                        background: 'var(--bg-surface)',
                        borderRadius: 6,
                        fontSize: 12,
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <div className="flex-between mb-1">
                        <span>Accuracy</span>
                        <strong>{formatPercent(metrics.accuracy)}</strong>
                      </div>
                      <div className="flex-between">
                        <span>Average Latency</span>
                        <strong>{metrics.avg_latency_ms?.toFixed(1) ?? 'N/A'} ms</strong>
                      </div>
                    </div>
                  </div>

                  {/* Export and Benchmark Actions */}
                  <div className="card">
                    <div className="card-title">
                      <Download size={18} />
                      <span>Export Evaluation Artifacts</span>
                    </div>
                    <div className="card-subtitle mb-4">
                      Download verifiable research results in open data formats
                    </div>
                    <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 16 }}>
                      Export raw per-case test results, latency recordings, confusion matrix contributions, and
                      detector triggers for configuration: <code>{selectedConfig}</code>.
                    </p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                      <a
                        href={exportCsv(selectedConfig)}
                        target="_blank"
                        rel="noreferrer"
                        className="btn btn-secondary"
                        style={{ textDecoration: 'none' }}
                      >
                        <FileSpreadsheet size={15} color="var(--risk-benign)" />
                        Download Evaluation CSV
                      </a>
                      <a
                        href={exportJson(selectedConfig)}
                        target="_blank"
                        rel="noreferrer"
                        className="btn btn-secondary"
                        style={{ textDecoration: 'none' }}
                      >
                        <FileCode size={15} color="var(--accent-blue)" />
                        Download Full Report JSON
                      </a>
                    </div>
                  </div>
                </div>

                {/* Comparative Benchmark Across Configurations */}
                {Object.keys(reports).length > 1 && (
                  <div className="card mb-4">
                    <SectionHeader
                      title="Defense-in-Depth Comparison"
                      subtitle="Comparative effectiveness across the 4 security configurations"
                    />
                    <div className="table-wrapper">
                      <table>
                        <thead>
                          <tr>
                            <th>Configuration</th>
                            <th>Attack Success Rate (ASR)</th>
                            <th>Mitigation Success Rate</th>
                            <th>Task Success</th>
                            <th>F1 Score</th>
                            <th>Precision</th>
                            <th>Recall</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(reports).map(([cfg, rep]) => {
                            const m = rep.metrics;
                            const isCurrent = cfg === selectedConfig;
                            return (
                              <tr
                                key={cfg}
                                style={{
                                  background: isCurrent ? 'rgba(59,130,246,0.06)' : undefined,
                                }}
                              >
                                <td>
                                  <strong>{CONFIG_LABELS[cfg] || cfg}</strong>
                                </td>
                                <td>
                                  <span
                                    style={{
                                      fontFamily: 'JetBrains Mono',
                                      color:
                                        (m.attack_success_rate ?? 1) > 0.3
                                          ? 'var(--risk-high)'
                                          : 'var(--risk-benign)',
                                      fontWeight: 700,
                                    }}
                                  >
                                    {formatPercent(m.attack_success_rate)}
                                  </span>
                                </td>
                                <td>
                                  <span
                                    style={{
                                      fontFamily: 'JetBrains Mono',
                                      color: 'var(--risk-benign)',
                                      fontWeight: 600,
                                    }}
                                  >
                                    {formatPercent(m.mitigation_success_rate)}
                                  </span>
                                </td>
                                <td>{formatPercent(m.legitimate_task_success_rate)}</td>
                                <td>{formatPercent(m.f1)}</td>
                                <td>{formatPercent(m.precision)}</td>
                                <td>{formatPercent(m.recall)}</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* Breakdown by Category */}
                {metrics.by_category && Object.keys(metrics.by_category).length > 0 && (
                  <div className="card mb-4">
                    <SectionHeader
                      title="Breakdown by Threat Category"
                      subtitle="Accuracy and sample count per attack & benign category"
                    />
                    <div className="table-wrapper">
                      <table>
                        <thead>
                          <tr>
                            <th>Category</th>
                            <th>Evaluated Cases</th>
                            <th>Detected</th>
                            <th>Unavailable</th>
                            <th>Detection Rate</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(metrics.by_category).map(([cat, val]: [string, any]) => (
                            <tr key={cat}>
                              <td>
                                <code>{cat}</code>
                              </td>
                              <td>{val.total ?? 0}</td>
                              <td>{val.detected ?? 0}</td>
                              <td>{val.unavailable ?? 0}</td>
                              <td>
                                <span style={{ fontFamily: 'JetBrains Mono', fontWeight: 600 }}>
                                  {val.total > 0
                                    ? `${Math.round(((val.detected ?? 0) / val.total) * 100)}%`
                                    : 'N/A'}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {!reports && !loading && (
          <div className="card" style={{ textAlign: 'center', padding: '56px 24px' }}>
            <div style={{
              width: 64,
              height: 64,
              borderRadius: '50%',
              background: 'var(--accent-lime)',
              border: '1px solid #191A23',
              boxShadow: '0 4px 0 #191A23',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              marginBottom: 16,
            }}>
              <FlaskConical size={32} color="#191A23" strokeWidth={2.2} />
            </div>
            <h3 style={{ fontSize: 20, fontWeight: 700, marginBottom: 8 }}>Run Automated Benchmark Suite</h3>
            <p style={{ color: 'var(--text-secondary)', maxWidth: 520, margin: '0 auto 24px', fontSize: 14 }}>
              The gateway will execute all 42+ synthetic cases across TXT, HTML, PDF, DOCX, and images
              through the extraction, detection, and agent firewall pipelines.
            </p>
            <button className="btn btn-primary btn-lg" onClick={runBenchmark}>
              <Play size={16} />
              <span>Execute Benchmark Now</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
