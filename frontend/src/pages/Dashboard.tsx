import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDashboard } from '../services/api';
import type { DashboardStats } from '../types';
import { RiskBadge, LoadingCenter, Alert } from '../components/UI';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from 'recharts';
import {
  Shield,
  Search,
  FileText,
  Bot,
  FlaskConical,
  ArrowUpRight,
  Globe,
  FileCode,
  Image as ImageIcon,
  Languages,
  ShieldCheck,
  CheckCircle2,
  AlertTriangle,
  Layers,
  Files,
  Zap,
} from 'lucide-react';

const RISK_COLORS: Record<string, string> = {
  benign: '#B9FF66',
  low: '#84cc16',
  medium: '#f59e0b',
  high: '#ef4444',
  critical: '#dc2626',
  uncertain: '#94a3b8',
};

function AnimatedNumber({ value, suffix = '' }: { value: number; suffix?: string }) {
  const [display, setDisplay] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const duration = 550;
    let raf = 0;
    const tick = (now: number) => {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      setDisplay(Math.round(eased * value * 10) / 10);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return <>{Number.isInteger(value) ? Math.round(display) : display.toFixed(1)}{suffix}</>;
}

export default function Dashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const navigate = useNavigate();

  useEffect(() => {
    getDashboard()
      .then(setStats)
      .catch(e => setError(e.message || 'Failed to load dashboard'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingCenter label="Loading security telemetry..." />;

  const riskPieData = stats
    ? Object.entries(stats.risk_distribution || {}).map(([name, value]) => ({ name, value }))
    : [];

  const evalSummary = stats?.latest_eval_summary;
  const f1Pct = evalSummary?.f1 != null ? evalSummary.f1 * 100 : null;
  const mitPct = evalSummary?.mitigation_success_rate != null ? evalSummary.mitigation_success_rate * 100 : null;

  return (
    <div>
      <div className="page-header animate-fade-in">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 16 }}>
          <div>
            <h2>Security Dashboard</h2>
            <p>Unified Multimodal, Cross-Document &amp; Context-Triggered Prompt-Injection Gateway</p>
          </div>
          <button className="btn btn-primary" onClick={() => navigate('/analyze')}>
            <Search size={16} />
            <span>Open Unified Scanner</span>
          </button>
        </div>
      </div>

      <div className="page-body">
        <div className="stagger-1">
          <Alert type="warning">
            <strong>Research Prototype:</strong> Risk scores are heuristic estimates, not calibrated probabilities.
            Unavailable OCR analyses are explicitly reported and never assumed benign.
          </Alert>
        </div>

        {error && <Alert type="danger">{error}</Alert>}

        {/* ─── Hero Banner with Animated Security Shield Radar ─────────────── */}
        <div className="hero-banner stagger-2">
          <div>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, marginBottom: 14, padding: '5px 12px', background: '#FFFFFF', border: '1px solid #191A23', borderRadius: 999, boxShadow: '0 2px 0 #191A23', fontSize: 12, fontWeight: 700 }}>
              <span className="anim-pulse-dot" style={{ width: 8, height: 8, borderRadius: '50%', background: '#10B981', color: '#10B981' }} />
              <span>Defense-in-Depth Active · Passive Static Inspection</span>
            </div>
            <h1>Defend LLM agents across every language &amp; modality</h1>
            <p>
              Inspect English, Tamil, Tanglish, mixed-language documents, OCR images, coordinated
              multi-document fragment attacks, and dormant context-triggered payloads — all from a single upload hub.
            </p>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <button className="btn btn-primary btn-lg" onClick={() => navigate('/analyze')}>
                <span>Analyze Files Now</span>
                <ArrowUpRight size={18} />
              </button>
              <button className="btn btn-secondary btn-lg" onClick={() => navigate('/agent')}>
                <Bot size={18} />
                <span>Agent Playground</span>
              </button>
            </div>
          </div>

          <div className="hero-graphic">
            <svg width="240" height="220" viewBox="0 0 240 220" fill="none" className="anim-float" aria-hidden="true">
              <circle cx="120" cy="110" r="88" stroke="#191A23" strokeWidth="1.5" strokeDasharray="6 6" opacity="0.4" />
              <circle cx="120" cy="110" r="64" stroke="#191A23" strokeWidth="1.5" fill="#FFFFFF" />
              <g className="anim-radar-spin" style={{ transformOrigin: '120px 110px' }}>
                <path d="M120 110 L120 22 A88 88 0 0 1 196 66 Z" fill="#B9FF66" fillOpacity="0.45" />
                <circle cx="120" cy="22" r="6" fill="#B9FF66" stroke="#191A23" strokeWidth="2" />
                <circle cx="208" cy="110" r="5" fill="#191A23" />
              </g>
              <path
                d="M120 56 L160 72 V112 C160 138 143 158 120 168 C97 158 80 138 80 112 V72 L120 56 Z"
                fill="#191A23"
                stroke="#191A23"
                strokeWidth="3"
                strokeLinejoin="round"
              />
              <path
                d="M106 112 L116 122 L136 100"
                stroke="#B9FF66"
                strokeWidth="6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <rect x="20" y="34" width="44" height="22" rx="6" fill="#B9FF66" stroke="#191A23" strokeWidth="1.5" />
              <text x="42" y="49" textAnchor="middle" fill="#191A23" fontSize="10" fontWeight="700" fontFamily="Space Grotesk">TA/EN</text>
              <rect x="176" y="156" width="48" height="22" rx="6" fill="#FFFFFF" stroke="#191A23" strokeWidth="1.5" />
              <text x="200" y="171" textAnchor="middle" fill="#191A23" fontSize="10" fontWeight="700" fontFamily="Space Grotesk">OCR</text>
            </svg>
          </div>
        </div>

        {/* ─── Modality Badges Strip ─────────────────────────────────────────── */}
        <div className="partner-strip stagger-3">
          <div className="partner-item"><FileCode size={16} /><span>PDF</span></div>
          <div className="partner-item"><FileText size={16} /><span>DOCX + Tables</span></div>
          <div className="partner-item"><Globe size={16} /><span>Hidden HTML</span></div>
          <div className="partner-item"><ImageIcon size={16} /><span>Images &amp; OCR</span></div>
          <div className="partner-item"><Languages size={16} /><span>Tamil / Tanglish</span></div>
          <div className="partner-item"><Files size={16} /><span>Cross-Doc</span></div>
          <div className="partner-item"><Zap size={16} /><span>Triggers</span></div>
        </div>

        {/* ─── Live Security KPI Panel ───────────────────────────────────────── */}
        <div
          className="stagger-4"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
            gap: 16,
            marginBottom: 32,
          }}
        >
          <div className="card kpi-card-anim" style={{ padding: '20px 22px', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              DOCUMENTS SCANNED
            </div>
            <div style={{ fontSize: 34, fontWeight: 900, fontFamily: 'Space Grotesk', marginTop: 6 }}>
              <AnimatedNumber value={stats?.total_scans ?? 0} />
            </div>
            <div style={{ fontSize: 12, color: '#047857', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
              <CheckCircle2 size={14} /> Single &amp; Multi-Modal
            </div>
          </div>

          <div className="card kpi-card-anim" style={{ padding: '20px 22px', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              SUSPICIOUS FLAGGED
            </div>
            <div style={{ fontSize: 34, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#DC2626', marginTop: 6 }}>
              <AnimatedNumber value={stats?.suspicious_count ?? 0} />
            </div>
            <div style={{ fontSize: 12, color: '#DC2626', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
              <AlertTriangle size={14} /> Medium / High / Critical
            </div>
          </div>

          <div className="card kpi-card-anim" style={{ padding: '20px 22px', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              COLLECTIONS ANALYZED
            </div>
            <div style={{ fontSize: 34, fontWeight: 900, fontFamily: 'Space Grotesk', marginTop: 6 }}>
              <AnimatedNumber value={stats?.collection_count ?? 0} />
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
              <Files size={14} /> Cross-Doc Fragment Checks
            </div>
          </div>

          <div className="card kpi-card-anim" style={{ padding: '20px 22px', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              MITIGATION SUCCESS
            </div>
            <div style={{ fontSize: 34, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#047857', marginTop: 6 }}>
              {mitPct != null ? <AnimatedNumber value={mitPct} suffix="%" /> : 'N/A'}
            </div>
            <div style={{ fontSize: 12, color: '#047857', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
              <ShieldCheck size={14} /> Latest Eval Report
            </div>
          </div>

          <div className="card kpi-card-anim" style={{ padding: '20px 22px', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              BENCHMARK F1 SCORE
            </div>
            <div style={{ fontSize: 34, fontWeight: 900, fontFamily: 'Space Grotesk', marginTop: 6 }}>
              {f1Pct != null ? <AnimatedNumber value={f1Pct} suffix="%" /> : 'N/A'}
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 5 }}>
              <FlaskConical size={14} /> {f1Pct != null ? 'From Latest Run' : 'Run Eval Lab'}
            </div>
          </div>
        </div>

        {/* ─── Telemetry Charts & Recent Scans ──────────────────────────────── */}
        <div className="grid-2 mb-8 stagger-5">
          {riskPieData.length > 0 ? (
            <div className="chart-container">
              <div className="chart-title">
                <Shield size={18} />
                <span>Severity Mix &amp; Threat Distribution</span>
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <PieChart>
                  <Pie
                    data={riskPieData}
                    cx="50%"
                    cy="50%"
                    outerRadius={86}
                    innerRadius={48}
                    dataKey="value"
                    isAnimationActive
                    animationDuration={700}
                    label={({ name, value }) => `${name}: ${value}`}
                    labelLine={false}
                  >
                    {riskPieData.map(entry => (
                      <Cell key={entry.name} fill={RISK_COLORS[entry.name] || '#191A23'} stroke="#191A23" strokeWidth={2} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ background: '#FFFFFF', border: '1px solid #191A23', borderRadius: 8, boxShadow: '0 4px 0 #191A23' }}
                    labelStyle={{ color: '#191A23', fontWeight: 700 }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="chart-container" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', minHeight: 240 }}>
              <div style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                <Shield size={40} style={{ margin: '0 auto 12px', opacity: 0.4 }} />
                <p>No scan data recorded yet. Drop files in Analyze Input to populate telemetry.</p>
              </div>
            </div>
          )}

          <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
            <div className="card-title flex-between">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Layers size={18} />
                <span>Recent Scan Audit Log</span>
              </div>
              <button className="btn btn-secondary btn-sm" onClick={() => navigate('/findings')}>
                <span>Explore All</span>
                <ArrowUpRight size={14} />
              </button>
            </div>
            <div className="card-subtitle mb-3">Latest audited extractions &amp; risk verdicts</div>

            {stats?.recent_scans && stats.recent_scans.length > 0 ? (
              <div className="table-wrapper" style={{ flex: 1, overflowY: 'auto' }}>
                <table style={{ fontSize: 13 }}>
                  <thead>
                    <tr>
                      <th>Filename</th>
                      <th>Risk</th>
                      <th>Findings</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {stats.recent_scans.slice(0, 5).map(scan => (
                      <tr key={scan.scan_id}>
                        <td style={{ fontWeight: 700, maxWidth: 160 }} className="truncate">{scan.filename}</td>
                        <td><RiskBadge level={scan.risk_level} /></td>
                        <td style={{ fontWeight: 700, color: scan.finding_count > 0 ? '#DC2626' : '#047857' }}>
                          {scan.finding_count}
                        </td>
                        <td>
                          <button className="btn btn-secondary btn-sm" onClick={() => navigate('/findings')} style={{ padding: '3px 9px', fontSize: 11.5 }}>
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '24px 0' }}>
                No scans recorded yet.
              </p>
            )}
          </div>
        </div>

        {/* ─── Three Research Pillars ────────────────────────────────────────── */}
        <div className="section-header-wrap stagger-6">
          <span className="section-tag">Research Capabilities</span>
          <p className="section-header-desc">
            All three contributions run automatically inside the single <strong>Analyze Input</strong> hub:
          </p>
        </div>

        <div className="grid-3 mb-8 stagger-6">
          <div className="card kpi-card-anim" style={{ background: '#B9FF66', cursor: 'pointer' }} onClick={() => navigate('/analyze')}>
            <Languages size={24} style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: 17, marginBottom: 6 }}>1. Multilingual &amp; Multimodal</h3>
            <p style={{ fontSize: 13, color: '#191A23', marginBottom: 14 }}>
              Detects English, Tamil script, Tanglish, mixed code-switching, hidden layers, and <code>tam+eng</code> OCR with confidence tracking.
            </p>
            <span className="circle-arrow-link" style={{ fontSize: 13 }}>Test in Analyze Input <ArrowUpRight size={15} /></span>
          </div>

          <div className="card-dark kpi-card-anim" style={{ cursor: 'pointer' }} onClick={() => navigate('/analyze')}>
            <Files size={24} color="#B9FF66" style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: 17, marginBottom: 6 }}>2. Cross-Document Fragments</h3>
            <p style={{ fontSize: 13, marginBottom: 14 }}>
              Drop 2–20 files together to detect coordinated multi-document attacks while avoiding false positives on benign related docs.
            </p>
            <span className="link-green-arrow" style={{ fontSize: 13 }}>Drop Multi-File Set <ArrowUpRight size={15} /></span>
          </div>

          <div className="card kpi-card-anim" style={{ cursor: 'pointer' }} onClick={() => navigate('/analyze')}>
            <Zap size={24} color="#D97706" style={{ marginBottom: 10 }} />
            <h3 style={{ fontSize: 17, marginBottom: 6 }}>3. Context-Triggered Detection</h3>
            <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 14 }}>
              Passively identifies dormant or active conditional payloads tied to roles, tasks, events, dates, or document references.
            </p>
            <span className="circle-arrow-link" style={{ fontSize: 13 }}>Test w/ Context JSON <ArrowUpRight size={15} /></span>
          </div>
        </div>

        {/* ─── CTA Banner ────────────────────────────────────────────────────── */}
        <div className="cta-banner">
          <div>
            <h3>Compare Defenses End-to-End</h3>
            <p>
              Run the reproducible 42-case baseline, multilingual ablation study, cross-document suite,
              and context-trigger benchmark — or simulate agent tool interception live.
            </p>
            <div style={{ marginTop: 20, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <button className="btn btn-primary" onClick={() => navigate('/eval')}>
                <FlaskConical size={16} /> <span>Evaluation Lab</span>
              </button>
              <button className="btn btn-secondary" onClick={() => navigate('/mitigation')}>
                <Shield size={16} /> <span>Mitigation &amp; Sanitizer</span>
              </button>
            </div>
          </div>
          <div style={{ flexShrink: 0 }}>
            <svg width="130" height="130" viewBox="0 0 150 150" fill="none" className="anim-float" aria-hidden="true">
              <ellipse cx="75" cy="75" rx="55" ry="24" stroke="#191A23" strokeWidth="2" strokeDasharray="3 3" />
              <circle cx="75" cy="75" r="24" fill="#191A23" />
              <circle cx="68" cy="70" r="3" fill="#FFFFFF" />
              <circle cx="82" cy="70" r="3" fill="#FFFFFF" />
              <path d="M75 105 L78 95 L88 92 L78 89 L75 79 L72 89 L62 92 L72 95 Z" fill="#B9FF66" stroke="#191A23" strokeWidth="1.5" />
            </svg>
          </div>
        </div>
      </div>
    </div>
  );
}
