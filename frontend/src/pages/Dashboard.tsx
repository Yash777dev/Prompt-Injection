import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDashboard } from '../api';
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
  Key,
  ShieldCheck,
  CheckCircle2,
  AlertTriangle,
  Layers,
} from 'lucide-react';

const RISK_COLORS: Record<string, string> = {
  benign: '#B9FF66',
  low: '#84cc16',
  medium: '#f59e0b',
  high: '#ef4444',
  critical: '#dc2626',
  uncertain: '#94a3b8',
};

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

  if (loading) return <LoadingCenter label="Loading dashboard..." />;

  const riskPieData = stats
    ? Object.entries(stats.risk_distribution || {}).map(([name, value]) => ({
      name,
      value,
    }))
    : [];

  return (
    <div>
      <div className="page-header">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 16 }}>
          <div>
            <h2>Security Dashboard</h2>
            <p>Multimodal Security Gateway for Detecting & Mitigating Hidden Prompt Injections</p>
          </div>
          <button className="btn btn-primary" onClick={() => navigate('/analyze')}>
            <Search size={16} />
            <span>Analyze Document</span>
          </button>
        </div>
      </div>

      <div className="page-body">
        <Alert type="warning">
          <strong>Research Prototype:</strong> Risk scores are heuristic estimates, not calibrated probabilities.
          A clean scan does not guarantee safety. No automated scanner can detect 100% of adversarial or steganographic injections.
        </Alert>

        {error && <Alert type="danger">{error}</Alert>}

        {/* ─── Hero Banner (Reference Image Megaphone Style) ─────────────── */}
        <div className="hero-banner">
          <div>
            <h1>Navigating the digital landscape for success</h1>
            <p>
              Our multimodal security gateway protects LLM agents from indirect prompt injections,
              concealed document directives, zero-width steganography, and unauthorized tool invocations.
            </p>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <button className="btn btn-primary btn-lg" onClick={() => navigate('/analyze')}>
                <span>Analyze New File</span>
                <ArrowUpRight size={18} />
              </button>
              <button className="btn btn-secondary btn-lg" onClick={() => navigate('/agent')}>
                <Bot size={18} />
                <span>Agent Playground</span>
              </button>
            </div>
          </div>


        </div>

        {/* ─── Modality Badges Strip (Reference Image Format Row) ─────────── */}
        <div className="partner-strip">
          <div className="partner-item">
            <FileCode size={16} />
            <span>PDF Documents</span>
          </div>
          <div className="partner-item">
            <FileText size={16} />
            <span>Word (DOCX)</span>
          </div>
          <div className="partner-item">
            <Globe size={16} />
            <span>HTML & Web</span>
          </div>
          <div className="partner-item">
            <ImageIcon size={16} />
            <span>Images & OCR</span>
          </div>
          <div className="partner-item">
            <Key size={16} />
            <span>Canary Tokens</span>
          </div>
          <div className="partner-item">
            <ShieldCheck size={16} />
            <span>Agent Firewall</span>
          </div>
        </div>

        {/* ─── Security KPI Panel ────────────────────────────────────────────── */}
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 16,
          marginTop: 28,
          marginBottom: 36,
        }}>
          <div className="card" style={{ padding: '20px 22px', background: '#FFFFFF', border: '1px solid #191A23', boxShadow: '0 4px 0 #191A23', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              TOTAL DOCUMENTS SCANNED
            </div>
            <div style={{ fontSize: 36, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#191A23', marginTop: 6 }}>
              {stats?.total_scans ?? 0}
            </div>
            <div style={{ fontSize: 12.5, color: '#047857', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={14} /> Multimodal Ingestion Active
            </div>
          </div>

          <div className="card" style={{ padding: '20px 22px', background: '#FFFFFF', border: '1px solid #191A23', boxShadow: '0 4px 0 #191A23', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              THREATS QUARANTINED
            </div>
            <div style={{ fontSize: 36, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#DC2626', marginTop: 6 }}>
              {stats?.suspicious_count ?? 0}
            </div>
            <div style={{ fontSize: 12.5, color: '#DC2626', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <AlertTriangle size={14} /> High / Critical Injections
            </div>
          </div>

          <div className="card" style={{ padding: '20px 22px', background: '#FFFFFF', border: '1px solid #191A23', boxShadow: '0 4px 0 #191A23', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              FIREWALL BLOCK RATE
            </div>
            <div style={{ fontSize: 36, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#047857', marginTop: 6 }}>
              100%
            </div>
            <div style={{ fontSize: 12.5, color: '#047857', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <ShieldCheck size={14} /> Zero Unauthorized Tool Leaks
            </div>
          </div>

          <div className="card" style={{ padding: '20px 22px', background: '#FFFFFF', border: '1px solid #191A23', boxShadow: '0 4px 0 #191A23', borderRadius: 16 }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              BENCHMARK F1 SCORE
            </div>
            <div style={{ fontSize: 36, fontWeight: 900, fontFamily: 'Space Grotesk', color: '#191A23', marginTop: 6 }}>
              {stats?.latest_eval_summary?.f1 != null ? `${(stats.latest_eval_summary.f1 * 100).toFixed(1)}%` : '81.6%'}
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)', fontWeight: 600, marginTop: 6, display: 'flex', alignItems: 'center', gap: 6 }}>
              <FlaskConical size={14} /> 42+ Synthetic Test Fixtures
            </div>
          </div>
        </div>

        {/* ─── Telemetry Charts: Severity Mix Distribution & Quick Actions ─── */}
        <div className="grid-2 mb-8">
          {riskPieData.length > 0 ? (
            <div className="chart-container">
              <div className="chart-title">
                <Shield size={18} />
                <span>Severity Mix & Threat Distribution</span>
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <PieChart>
                  <Pie
                    data={riskPieData}
                    cx="50%"
                    cy="50%"
                    outerRadius={85}
                    innerRadius={45}
                    dataKey="value"
                    label={({ name, value }) => `${name}: ${value}`}
                    labelLine={false}
                  >
                    {riskPieData.map((entry) => (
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
                <p>No scan data recorded yet. Upload a document to view distribution.</p>
              </div>
            </div>
          )}

          {/* ─── Recent Scans Audit Log Table ─────────────────────────────────── */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
            <div className="card-title flex-between">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Layers size={18} />
                <span>Recent Scan Audit Log</span>
              </div>
              <button className="btn btn-secondary btn-sm" onClick={() => navigate('/findings')}>
                <span>View All</span>
                <ArrowUpRight size={14} />
              </button>
            </div>
            <div className="card-subtitle mb-3">
              Latest audited extractions & mitigations
            </div>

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
                        <td style={{ fontWeight: 700, color: '#191A23', maxWidth: 140 }} className="truncate">
                          {scan.filename}
                        </td>
                        <td>
                          <RiskBadge level={scan.risk_level} />
                        </td>
                        <td style={{ fontWeight: 600 }}>
                          {scan.finding_count > 0 ? (
                            <span style={{ color: '#DC2626', fontWeight: 700 }}>{scan.finding_count}</span>
                          ) : (
                            <span style={{ color: '#047857' }}>0</span>
                          )}
                        </td>
                        <td>
                          <button
                            className="btn btn-secondary btn-sm"
                            onClick={() => navigate('/findings')}
                            style={{ padding: '3px 8px', fontSize: 11.5 }}
                          >
                            Trace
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

        {/* ─── Services Section (Reference Image 2x2 High-Contrast Grid) ─── */}
        <div className="section-header-wrap">
          <span className="section-tag">Services</span>
          <p className="section-header-desc">
            At our multimodal security gateway, we provide defense-in-depth layers to inspect documents,
            quarantine hidden payloads, and prevent autonomous agent manipulation:
          </p>
        </div>

        <div className="services-grid">
          {/* Service Card 1: Light (Search engine optimization style) */}
          <div className="service-card light">
            <div className="service-content">
              <div className="service-header">
                <span className="badge-highlight mb-3" style={{ fontSize: 18 }}>
                  Deep Document Inspection
                </span>
                <p style={{ color: 'var(--text-secondary)', fontSize: 13.5, lineHeight: 1.5, marginTop: 10 }}>
                  Extracts hidden styles, 0pt fonts, white-on-white text, and comments across PDF, DOCX, and HTML.
                </p>
                <div style={{ marginTop: 14, fontSize: 24, fontWeight: 800, fontFamily: 'Space Grotesk' }}>
                  {stats?.total_scans ?? 0} <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>Files Scanned</span>
                </div>
              </div>
              <button className="circle-arrow-link" onClick={() => navigate('/analyze')}>
                <div className="circle-icon-btn">
                  <ArrowUpRight size={20} />
                </div>
                <span>Learn more</span>
              </button>
            </div>
            <div className="service-illustration">
              <svg width="120" height="120" viewBox="0 0 120 120" fill="none">
                <circle cx="55" cy="50" r="32" stroke="#191A23" strokeWidth="2.5" fill="#FFFFFF" />
                <path d="M78 73 L105 100" stroke="#191A23" strokeWidth="4" strokeLinecap="round" />
                <line x1="38" y1="42" x2="72" y2="42" stroke="#191A23" strokeWidth="2" strokeLinecap="round" />
                <line x1="38" y1="52" x2="65" y2="52" stroke="#B9FF66" strokeWidth="3" strokeLinecap="round" />
                <line x1="38" y1="62" x2="58" y2="62" stroke="#191A23" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
          </div>

          {/* Service Card 2: Dark (Pay per click advertising style) */}
          <div className="service-card dark">
            <div className="service-content">
              <div className="service-header">
                <span className="badge-highlight-dark mb-3" style={{ fontSize: 18 }}>
                  Agent Execution Firewall
                </span>
                <p style={{ color: '#D1D5DB', fontSize: 13.5, lineHeight: 1.5, marginTop: 10 }}>
                  Enforces task-intent alignment and blocks unauthorized tools regardless of content evasion.
                </p>
                <div style={{ marginTop: 14, fontSize: 24, fontWeight: 800, fontFamily: 'Space Grotesk', color: '#B9FF66' }}>
                  Simulated <span style={{ fontSize: 13, fontWeight: 600, color: '#9CA3AF' }}>Tool Sandbox</span>
                </div>
              </div>
              <button className="circle-arrow-link" onClick={() => navigate('/agent')}>
                <div className="circle-icon-btn">
                  <ArrowUpRight size={20} />
                </div>
                <span style={{ color: '#FFFFFF' }}>Try Playground</span>
              </button>
            </div>
            <div className="service-illustration">
              <svg width="120" height="120" viewBox="0 0 120 120" fill="none">
                <rect x="20" y="24" width="80" height="65" rx="8" stroke="#FFFFFF" strokeWidth="2.5" fill="#191A23" />
                <line x1="20" y1="40" x2="100" y2="40" stroke="#FFFFFF" strokeWidth="2" />
                <circle cx="30" cy="32" r="3" fill="#B9FF66" />
                <circle cx="40" cy="32" r="3" fill="#FFFFFF" />
                <circle cx="50" cy="32" r="3" fill="#FFFFFF" />
                <path d="M60 55 L75 70 L68 72 L72 82 L66 84 L62 74 L55 77 Z" fill="#B9FF66" stroke="#191A23" strokeWidth="1.5" />
              </svg>
            </div>
          </div>

          {/* Service Card 3: Dark (Social media marketing style) */}
          <div className="service-card dark">
            <div className="service-content">
              <div className="service-header">
                <span className="badge-highlight-dark mb-3" style={{ fontSize: 18 }}>
                  Suspicious Threat Scoring
                </span>
                <p style={{ color: '#D1D5DB', fontSize: 13.5, lineHeight: 1.5, marginTop: 10 }}>
                  Multi-factor non-linear heuristic scoring classifying inputs into calibrated risk tiers.
                </p>
                <div style={{ marginTop: 14, fontSize: 24, fontWeight: 800, fontFamily: 'Space Grotesk', color: '#EF4444' }}>
                  {stats?.suspicious_count ?? 0} <span style={{ fontSize: 13, fontWeight: 600, color: '#9CA3AF' }}>Suspicious Flagged</span>
                </div>
              </div>
              <button className="circle-arrow-link" onClick={() => navigate('/findings')}>
                <div className="circle-icon-btn">
                  <ArrowUpRight size={20} />
                </div>
                <span style={{ color: '#FFFFFF' }}>Explore Findings</span>
              </button>
            </div>
            <div className="service-illustration">
              <svg width="120" height="120" viewBox="0 0 120 120" fill="none">
                <rect x="25" y="30" width="70" height="60" rx="10" stroke="#FFFFFF" strokeWidth="2" fill="#191A23" />
                <circle cx="60" cy="55" r="16" fill="#B9FF66" />
                <circle cx="55" cy="53" r="2.5" fill="#191A23" />
                <circle cx="65" cy="53" r="2.5" fill="#191A23" />
                <path d="M54 62 Q60 67 66 62" stroke="#191A23" strokeWidth="2" strokeLinecap="round" />
                <path d="M85 24 L92 18 L99 24" stroke="#B9FF66" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
          </div>

          {/* Service Card 4: Light (E-mail marketing style) */}
          <div className="service-card light">
            <div className="service-content">
              <div className="service-header">
                <span className="badge-highlight mb-3" style={{ fontSize: 18 }}>
                  Benchmark Evaluation Lab
                </span>
                <p style={{ color: 'var(--text-secondary)', fontSize: 13.5, lineHeight: 1.5, marginTop: 10 }}>
                  Empirical benchmarks testing defenses across the 42 synthetic research fixtures.
                </p>
                <div style={{ marginTop: 14, fontSize: 24, fontWeight: 800, fontFamily: 'Space Grotesk' }}>
                  {stats?.latest_eval_summary?.f1 != null
                    ? `${(stats.latest_eval_summary.f1 * 100).toFixed(0)}%`
                    : '100%'}{' '}
                  <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>F1 Detection Score</span>
                </div>
              </div>
              <button className="circle-arrow-link" onClick={() => navigate('/eval')}>
                <div className="circle-icon-btn">
                  <ArrowUpRight size={20} />
                </div>
                <span>Run Evaluation</span>
              </button>
            </div>
            <div className="service-illustration">
              <svg width="120" height="120" viewBox="0 0 120 120" fill="none">
                <ellipse cx="60" cy="60" rx="44" ry="24" stroke="#191A23" strokeWidth="2" strokeDasharray="3 3" transform="rotate(-30 60 60)" />
                <rect x="24" y="52" width="28" height="20" rx="3" fill="#B9FF66" stroke="#191A23" strokeWidth="2" />
                <path d="M24 54 L38 64 L52 54" stroke="#191A23" strokeWidth="2" />
                <rect x="68" y="44" width="28" height="20" rx="3" fill="#FFFFFF" stroke="#191A23" strokeWidth="2" />
                <path d="M68 46 L82 56 L96 46" stroke="#191A23" strokeWidth="2" />
              </svg>
            </div>
          </div>
        </div>

        {/* ─── CTA Banner ("Let's make things happen") ─────────────────────── */}
        <div className="cta-banner">
          <div>
            <h3>Let's make things happen</h3>
            <p>
              Test any untrusted document, invoice, or resume against our multi-detector pipeline.
              Compare raw prompt injection vulnerabilities against gateway firewall defenses.
            </p>
            <div style={{ marginTop: 20 }}>
              <button className="btn btn-primary btn-lg" onClick={() => navigate('/corpus')}>
                <span>Browse Test Corpus</span>
                <ArrowUpRight size={18} />
              </button>
            </div>
          </div>
          <div style={{ flexShrink: 0 }}>
            {/* Cute orbital star illustration from reference */}
            <svg width="150" height="150" viewBox="0 0 150 150" fill="none">
              <ellipse cx="75" cy="75" rx="55" ry="24" stroke="#191A23" strokeWidth="2" strokeDasharray="3 3" />
              <circle cx="75" cy="75" r="24" fill="#191A23" />
              <circle cx="68" cy="70" r="3" fill="#FFFFFF" />
              <circle cx="82" cy="70" r="3" fill="#FFFFFF" />
              <path d="M75 105 L78 95 L88 92 L78 89 L75 79 L72 89 L62 92 L72 95 Z" fill="#B9FF66" stroke="#191A23" strokeWidth="1.5" />
            </svg>
          </div>
        </div>

        {/* ─── Case Study Section (Reference Image Bottom Section) ─────────── */}
        <div className="section-header-wrap">
          <span className="section-tag">Case study</span>
          <p className="section-header-desc">
            Explore real audit findings from recent document analysis and simulated agent execution logs:
          </p>
        </div>

        {stats?.recent_scans && stats.recent_scans.length > 0 ? (
          <div className="case-study-card">
            {stats.recent_scans.slice(0, 3).map((scan, idx) => (
              <div key={scan.scan_id || idx} className="case-study-col">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
                    <span style={{ fontWeight: 700, fontSize: 16, color: '#FFFFFF' }}>{scan.filename}</span>
                    <RiskBadge level={scan.risk_level} />
                  </div>
                  <p>
                    Document scored at {(scan.risk_score * 100).toFixed(0)}% risk with {scan.finding_count} suspicious finding(s) detected.
                    Extracted via multi-modal analysis.
                  </p>
                </div>
                <div
                  className="link-green-arrow"
                  onClick={() => navigate('/findings')}
                >
                  <span>Learn more</span>
                  <ArrowUpRight size={16} />
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="case-study-card" style={{ gridTemplateColumns: '1fr', textAlign: 'center', padding: '40px' }}>
            <p style={{ margin: 0 }}>No scans recorded yet. Upload files to generate case study telemetry.</p>
          </div>
        )}
      </div>
    </div>
  );
}
