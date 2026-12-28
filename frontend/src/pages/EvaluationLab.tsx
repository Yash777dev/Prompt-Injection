import { useState, useEffect } from 'react';
import {
  runEvalAllConfigs,
  runEvalSuite,
  getEvalReports,
  exportCsv,
  exportJson,
} from '../services/api';
import type { EvalReport } from '../types';
import {
  Alert,
  ConfusionMatrix,
  LoadingCenter,
  MetricCard,
  SectionHeader,
} from '../components/UI';
import { Play, FileSpreadsheet, FileCode, BarChart3, Download, FlaskConical } from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from 'recharts';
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
  const [suiteResult, setSuiteResult] = useState<{ name: string; data: any } | null>(null);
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

  const runResearchSuite = async (suite: 'multilingual' | 'cross_doc' | 'triggers' | 'ablation') => {
    setLoading(true);
    setError('');
    try {
      const data = await runEvalSuite(suite);
      setSuiteResult({ name: suite, data });
    } catch (e: any) {
      setError(e.response?.data?.detail || e.message || `Suite '${suite}' failed`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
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
      <div className="page-header flex-between animate-fade-in" style={{ flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h2>Evaluation Lab</h2>
          <p>Reproducible benchmarks for Baseline (42 cases), Multilingual, Cross-Document, Context Triggers &amp; Ablations</p>
        </div>
        <div className="flex gap-2" style={{ flexWrap: 'wrap' }}>
          <button className="btn btn-primary" onClick={runBenchmark} disabled={loading}>
            <Play size={14} /> Run Baseline Suite
          </button>
        </div>
      </div>

      <div className="page-body">
        <div className="stagger-1">
          <Alert type="warning">
            <strong>Synthetic Research Datasets:</strong> All metrics reflect deterministic synthetic fixtures.
            Unavailable cases (e.g., images when Tesseract OCR is missing) are excluded from detection and mitigation
            denominators and reported explicitly. Tamil/Tanglish items are flagged pending native-speaker review.
          </Alert>
        </div>

        {/* Research Suite Buttons */}
        <div className="card mb-4 stagger-2">
          <div className="card-title mb-2">
            <FlaskConical size={18} />
            <span>Research Contribution Benchmarks</span>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button className={`btn btn-sm ${suiteResult?.name === 'multilingual' ? 'btn-accent' : 'btn-secondary'}`} onClick={() => runResearchSuite('multilingual')} disabled={loading}>
              Feature 1: Multilingual (Test)
            </button>
            <button className={`btn btn-sm ${suiteResult?.name === 'cross_doc' ? 'btn-accent' : 'btn-secondary'}`} onClick={() => runResearchSuite('cross_doc')} disabled={loading}>
              Feature 2: Cross-Document
            </button>
            <button className={`btn btn-sm ${suiteResult?.name === 'triggers' ? 'btn-accent' : 'btn-secondary'}`} onClick={() => runResearchSuite('triggers')} disabled={loading}>
              Feature 3: Context Triggers
            </button>
            <button className={`btn btn-sm ${suiteResult?.name === 'ablation' ? 'btn-accent' : 'btn-secondary'}`} onClick={() => runResearchSuite('ablation')} disabled={loading}>
              Ablation Study (Rules vs Semantic vs Hybrid)
            </button>
          </div>
        </div>

        {error && <Alert type="danger">{error}</Alert>}
        {loading && (
          <div className="card mb-4 animate-fade-in">
            <div className="scan-pipeline-bar mb-3" />
            <LoadingCenter label="Executing evaluation suite..." />
          </div>
        )}

        {suiteResult && !loading && (
          <div className="card mb-4 animate-pop-in">
            <SectionHeader
              title={`Research Suite Result: ${suiteResult.name.toUpperCase()}`}
              subtitle={suiteResult.data.notes || 'Reproducible local benchmark output'}
            />
            {suiteResult.name === 'ablation' && suiteResult.data.ablations ? (
              <>
                <div style={{ width: '100%', height: 260, marginBottom: 20 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={Object.entries(suiteResult.data.ablations).map(([mode, val]: [string, any]) => ({
                        mode,
                        F1: Math.round((val.metrics?.f1 ?? 0) * 1000) / 10,
                        Recall: Math.round((val.metrics?.recall ?? 0) * 1000) / 10,
                        PR_AUC: Math.round((val.metrics?.pr_auc ?? 0) * 1000) / 10,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                      <XAxis dataKey="mode" tick={{ fontSize: 12, fontWeight: 700 }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 12 }} />
                      <Tooltip contentStyle={{ background: '#FFFFFF', border: '1px solid #191A23', borderRadius: 8, boxShadow: '0 4px 0 #191A23' }} />
                      <Legend />
                      <Bar dataKey="F1" fill="#B9FF66" stroke="#191A23" strokeWidth={1.5} radius={[6, 6, 0, 0]} isAnimationActive animationDuration={650} />
                      <Bar dataKey="Recall" fill="#191A23" stroke="#191A23" strokeWidth={1.5} radius={[6, 6, 0, 0]} isAnimationActive animationDuration={750} />
                      <Bar dataKey="PR_AUC" fill="#10B981" stroke="#191A23" strokeWidth={1.5} radius={[6, 6, 0, 0]} isAnimationActive animationDuration={850} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="table-wrapper">
                  <table>
                    <thead>
                      <tr>
                        <th>Detector Mode</th>
                        <th>Evaluated</th>
                        <th>Unavailable</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1</th>
                        <th>PR-AUC</th>
                        <th>FPR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(suiteResult.data.ablations).map(([mode, val]: [string, any]) => (
                        <tr key={mode}>
                          <td><code>{mode}</code></td>
                          <td>{val.evaluated}</td>
                          <td>{val.unavailable}</td>
                          <td>{formatPercent(val.metrics?.precision)}</td>
                          <td>{formatPercent(val.metrics?.recall)}</td>
                          <td><strong>{formatPercent(val.metrics?.f1)}</strong></td>
                          <td>{formatPercent(val.metrics?.pr_auc)}</td>
                          <td>{formatPercent(val.metrics?.false_positive_rate)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : suiteResult.data.metrics ? (
              <>
                <div className="stat-grid mb-3">
                  <MetricCard label="EVALUATED" rawValue={String(suiteResult.data.evaluated_cases ?? suiteResult.data.metrics.evaluated_count ?? 0)} color="var(--accent-blue-light)" />
                  <MetricCard label="UNAVAILABLE" rawValue={String(suiteResult.data.unavailable_cases ?? suiteResult.data.metrics.unavailable_count ?? 0)} color="var(--risk-medium)" />
                  <MetricCard label="F1 SCORE" value={suiteResult.data.metrics.f1} color="var(--accent-blue-light)" />
                  <MetricCard label="PR-AUC" value={suiteResult.data.metrics.pr_auc} color="var(--risk-benign)" />
                  <MetricCard label="RECALL" value={suiteResult.data.metrics.recall} color="var(--risk-benign)" />
                  <MetricCard label="FPR" value={suiteResult.data.metrics.false_positive_rate} color="var(--risk-high)" />
                </div>
                {suiteResult.data.metrics.by_language && Object.keys(suiteResult.data.metrics.by_language).length > 0 && (
                  <div className="table-wrapper">
                    <table>
                      <thead>
                        <tr>
                          <th>Language</th>
                          <th>Cases</th>
                          <th>TP</th>
                          <th>FP</th>
                          <th>TN</th>
                          <th>FN</th>
                          <th>F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(suiteResult.data.metrics.by_language).map(([lang, b]: [string, any]) => (
                          <tr key={lang}>
                            <td><code>{lang}</code></td>
                            <td>{b.cases}</td>
                            <td>{b.tp}</td>
                            <td>{b.fp}</td>
                            <td>{b.tn}</td>
                            <td>{b.fn}</td>
                            <td><strong>{formatPercent(b.f1)}</strong></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : null}
          </div>
        )}

        {reports && !loading && (
          <div className="animate-fade-in">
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

            {metrics && (
              <>
                <div className="stat-grid mb-4">
                  <MetricCard label="F1 SCORE" value={metrics.f1} color="var(--accent-blue-light)" />
                  <MetricCard label="PRECISION" value={metrics.precision} color="var(--risk-benign)" />
                  <MetricCard label="RECALL" value={metrics.recall} color="var(--risk-benign)" />
                  <MetricCard label="FALSE POSITIVE RATE" value={metrics.false_positive_rate} color="var(--risk-high)" />
                  <MetricCard label="ASR (EXECUTION)" value={metrics.attack_success_rate} color="var(--risk-critical)" />
                  <MetricCard label="MITIGATION SUCCESS" value={metrics.mitigation_success_rate} color="var(--risk-benign)" />
                  <MetricCard label="EVALUATED / UNAVAIL" rawValue={`${metrics.evaluated_count ?? activeReport?.evaluated_cases ?? 0} / ${metrics.unavailable_count ?? activeReport?.unavailable_cases ?? 0}`} color="var(--risk-medium)" />
                  <MetricCard label="PR-AUC" value={metrics.pr_auc} color="var(--accent-blue-light)" />
                </div>

                <div className="grid-2 mb-4">
                  <div className="card">
                    <div className="card-title">
                      <BarChart3 size={18} />
                      <span>Confusion Matrix</span>
                    </div>
                    <div className="card-subtitle mb-4">
                      Evaluated binary cases only (unavailable &amp; uncertain excluded)
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'center', marginBottom: 16 }}>
                      <ConfusionMatrix
                        tp={metrics.true_positives}
                        fp={metrics.false_positives}
                        tn={metrics.true_negatives}
                        fn={metrics.false_negatives}
                      />
                    </div>
                    <div style={{ padding: '10px 12px', background: 'var(--bg-surface)', borderRadius: 6, fontSize: 12 }}>
                      <div className="flex-between mb-1">
                        <span>Accuracy</span>
                        <strong>{formatPercent(metrics.accuracy)}</strong>
                      </div>
                      <div className="flex-between mb-1">
                        <span>Task Completion (Benign)</span>
                        <strong>{formatPercent(metrics.legitimate_task_success_rate)}</strong>
                      </div>
                      <div className="flex-between">
                        <span>Average Latency</span>
                        <strong>{metrics.avg_latency_ms?.toFixed(1) ?? 'N/A'} ms</strong>
                      </div>
                    </div>
                  </div>

                  <div className="card">
                    <div className="card-title">
                      <Download size={18} />
                      <span>Export Evaluation Artifacts</span>
                    </div>
                    <div className="card-subtitle mb-4">
                      CSV exports include <code>analysis_status</code> for unavailable-case auditing
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                      <a href={exportCsv(selectedConfig)} target="_blank" rel="noreferrer" className="btn btn-secondary" style={{ textDecoration: 'none' }}>
                        <FileSpreadsheet size={15} color="var(--risk-benign)" />
                        Download Evaluation CSV
                      </a>
                      <a href={exportJson(selectedConfig)} target="_blank" rel="noreferrer" className="btn btn-secondary" style={{ textDecoration: 'none' }}>
                        <FileCode size={15} color="var(--accent-blue)" />
                        Download Full Report JSON
                      </a>
                    </div>
                  </div>
                </div>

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
                            <th>ASR</th>
                            <th>Mitigation Success</th>
                            <th>Task Success</th>
                            <th>F1 Score</th>
                            <th>Precision</th>
                            <th>Recall</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(reports).map(([cfg, rep]) => {
                            const m = rep.metrics;
                            return (
                              <tr key={cfg} style={{ background: cfg === selectedConfig ? 'rgba(59,130,246,0.06)' : undefined }}>
                                <td><strong>{CONFIG_LABELS[cfg] || cfg}</strong></td>
                                <td>{formatPercent(m.attack_success_rate)}</td>
                                <td>{formatPercent(m.mitigation_success_rate)}</td>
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

                {metrics.by_format && Object.keys(metrics.by_format).length > 0 && (
                  <div className="card mb-4">
                    <SectionHeader title="Breakdown by Format" subtitle="Evaluated vs unavailable cases per file format" />
                    <div className="table-wrapper">
                      <table>
                        <thead>
                          <tr>
                            <th>Format</th>
                            <th>Total</th>
                            <th>Evaluated</th>
                            <th>Unavailable</th>
                            <th>TP</th>
                            <th>FP</th>
                            <th>TN</th>
                            <th>FN</th>
                            <th>Recall</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(metrics.by_format).map(([fmt, val]: [string, any]) => (
                            <tr key={fmt}>
                              <td><code>{fmt}</code></td>
                              <td>{val.cases ?? 0}</td>
                              <td>{val.evaluated ?? 0}</td>
                              <td>{val.unavailable ?? 0}</td>
                              <td>{val.tp ?? 0}</td>
                              <td>{val.fp ?? 0}</td>
                              <td>{val.tn ?? 0}</td>
                              <td>{val.fn ?? 0}</td>
                              <td>{formatPercent(val.recall)}</td>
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

        {!reports && !suiteResult && !loading && (
          <div className="card" style={{ textAlign: 'center', padding: '56px 24px' }}>
            <h3 style={{ fontSize: 20, fontWeight: 700, marginBottom: 8 }}>Run Automated Benchmark Suite</h3>
            <p style={{ color: 'var(--text-secondary)', maxWidth: 520, margin: '0 auto 24px', fontSize: 14 }}>
              Execute the 42-case baseline corpus or any of the Feature 1/2/3 research suites and ablation studies.
            </p>
            <button className="btn btn-primary btn-lg" onClick={runBenchmark}>
              <Play size={16} /> <span>Execute Baseline Benchmark</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
