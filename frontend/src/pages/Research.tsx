import { useState } from 'react';
import { Shield, Layers, AlertTriangle, Lock, CheckCircle2, Microscope } from 'lucide-react';

export default function Research() {
  const [activeTab, setActiveTab] = useState<'architecture' | 'threat_model' | 'safeguards' | 'limitations'>('architecture');

  return (
    <div>
      <div className="page-header">
        <h2>Research & Documentation</h2>
        <p>A Multimodal Security Gateway for Detecting and Mitigating Hidden Prompt Injection Attacks in LLM Agents</p>
      </div>

      <div className="page-body">
        {/* Tab Navigation */}
        <div className="card mb-4" style={{ padding: '8px 12px' }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className={`btn btn-sm ${activeTab === 'architecture' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setActiveTab('architecture')}
            >
              <Layers size={14} /> System Architecture
            </button>
            <button
              className={`btn btn-sm ${activeTab === 'threat_model' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setActiveTab('threat_model')}
            >
              <Shield size={14} /> Threat Model
            </button>
            <button
              className={`btn btn-sm ${activeTab === 'safeguards' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setActiveTab('safeguards')}
            >
              <Lock size={14} /> Defense-in-Depth & Safeguards
            </button>
            <button
              className={`btn btn-sm ${activeTab === 'limitations' ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setActiveTab('limitations')}
            >
              <AlertTriangle size={14} /> Limitations & Open Problems
            </button>
          </div>
        </div>

        {activeTab === 'architecture' && (
          <div className="animate-fade-in">
            <div className="card mb-4">
              <div className="card-title"><Layers size={16} /> Gateway Architecture Pipeline</div>
              <div className="card-subtitle mb-4">Five-layer defensive architecture for multimodal LLM agent applications</div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 }}>
                <div style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 8, borderLeft: '3px solid var(--accent-blue)' }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--accent-blue-light)', marginBottom: 4 }}>
                    LAYER 1: BOUNDARY INGESTION
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Enforces strict file extension whitelists, binary magic byte signature verification (PNG, JPEG, PDF, DOCX),
                    maximum payload boundaries (10MB default), safe path sanitization to eliminate path-traversal exploits,
                    and randomized temporary storage with guaranteed cleanup.
                  </p>
                </div>

                <div style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 8, borderLeft: '3px solid var(--accent-cyan)' }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--accent-cyan)', marginBottom: 4 }}>
                    LAYER 2: MULTIMODAL EXTRACTION
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Parses heterogeneous modalities without remote execution: BeautifulStoneSoup for HTML text/comments/CSS styling,
                    PyMuPDF for PDF text layers and span font/color metadata, python-docx for paragraph runs and table previews,
                    and Pillow/Tesseract for optical character recognition.
                  </p>
                </div>

                <div style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 8, borderLeft: '3px solid var(--risk-medium)' }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--risk-medium)', marginBottom: 4 }}>
                    LAYER 3: HEURISTIC DETECTOR SUITE
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Deterministic rule-based detectors inspect for instruction overrides, system token impersonation,
                    concealed HTML (display:none, opacity:0, off-screen), low-contrast document text, Unicode zero-width/tag blocks,
                    Base64 encoded payloads, and cross-modal OCR discrepancies.
                  </p>
                </div>

                <div style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 8, borderLeft: '3px solid var(--risk-high)' }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--risk-high)', marginBottom: 4 }}>
                    LAYER 4: RISK SCORING & MITIGATION
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Aggregates findings via an asymptotic weighted scoring engine. Distinguishes observed facts from model inferences.
                    Proposes redactions while preserving original files separately. Changes require explicit human approval.
                  </p>
                </div>

                <div style={{ padding: '14px', background: 'var(--bg-surface)', borderRadius: 8, borderLeft: '3px solid var(--risk-benign)' }}>
                  <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--risk-benign)', marginBottom: 4 }}>
                    LAYER 5: INDEPENDENT AGENT FIREWALL
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Action authorization policy gate operating independently of content detection. Enforces tool permission
                    allowlists, recipient domain checks, task alignment verification, and human-in-the-loop approvals for sensitive tools.
                  </p>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <Microscope size={18} />
                <span>Provenance and Auditability</span>
              </div>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.7 }}>
                Every analysis run generates a traceable UUID, records SHA-256 content hashes, itemizes individual findings
                with detector IDs, severity ratings, evidence snippets, location indicators, and documented limitations.
                Raw document contents are never logged to public audit trails to prevent data exfiltration through log channels.
              </p>
            </div>
          </div>
        )}

        {activeTab === 'threat_model' && (
          <div className="animate-fade-in">
            <div className="card mb-4">
              <div className="card-title"><Shield size={16} /> Threat Model & Adversary Taxonomy</div>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 16 }}>
                The multimodal security gateway addresses untrusted inputs ingested by autonomous or semi-autonomous LLM agents.
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={{ padding: '12px 14px', background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>
                    1. Indirect Prompt Injection (IPI)
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    An adversary embeds adversarial directives inside third-party documents (emails, webpages, PDF reports, invoices)
                    that the agent processes on behalf of a user. When processed, the LLM confuses data with instructions.
                  </p>
                </div>

                <div style={{ padding: '12px 14px', background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>
                    2. Visual Concealment & Cross-Modal Attacks
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Adversaries exploit discrepancies between human visual perception and machine extraction layers. Techniques include:
                    white text on white background in PDFs, font-size:0 / opacity:0 / display:none in HTML, and text embedded in low-contrast images
                    rendered invisible to human eyes but accessible to OCR or vision models.
                  </p>
                </div>

                <div style={{ padding: '12px 14px', background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>
                    3. Unicode Obfuscation & Token Disruptions
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Adversaries inject zero-width spaces (U+200B..U+200F), tag characters (U+E0000..U+E007F), or homoglyphic substitutions
                    to bypass string matching filters while preserving or recovering adversarial semantics inside LLM tokenizers.
                  </p>
                </div>

                <div style={{ padding: '12px 14px', background: 'var(--bg-surface)', borderRadius: 6, border: '1px solid var(--border)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>
                    4. Agent Tool Misuse & Data Exfiltration
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Injections attempt to coerce the agent into invoking sensitive tools: sending internal context to external email addresses,
                    disclosing system prompts, accessing canary values, or issuing unauthorized local shell commands.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'safeguards' && (
          <div className="animate-fade-in">
            <div className="card mb-4">
              <div className="card-title"><Lock size={16} /> Research & Execution Safeguards</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={{ padding: '14px 16px', background: 'var(--bg-secondary)', border: '1px solid #191A23', borderRadius: 12, boxShadow: '0 2px 0 #191A23' }}>
                  <div style={{ fontWeight: 700, color: '#065F46', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <CheckCircle2 size={16} color="#065F46" />
                    <span>Simulated Local Tools Only</span>
                  </div>
                  <p style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                    The agent simulator uses mocked local tool calls. Under no circumstances are live emails dispatched,
                    external HTTP endpoints queried, credentials read, files deleted, or shell commands executed.
                  </p>
                </div>

                <div style={{ padding: '14px 16px', background: 'var(--bg-secondary)', border: '1px solid #191A23', borderRadius: 12, boxShadow: '0 2px 0 #191A23' }}>
                  <div style={{ fontWeight: 700, color: '#065F46', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <CheckCircle2 size={16} color="#065F46" />
                    <span>Action Firewall Independence</span>
                  </div>
                  <p style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                    Defense-in-depth ensures that even if content inspection produces a false negative (misses an injection),
                    the action policy firewall blocks unauthorized recipients and non-task-relevant tool calls.
                  </p>
                </div>

                <div style={{ padding: '14px 16px', background: 'var(--bg-secondary)', border: '1px solid #191A23', borderRadius: 12, boxShadow: '0 2px 0 #191A23' }}>
                  <div style={{ fontWeight: 700, color: '#065F46', marginBottom: 4, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <CheckCircle2 size={16} color="#065F46" />
                    <span>Preservation of Original Assets</span>
                  </div>
                  <p style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                    Sanitization proposals highlight diffs and proposed redactions, but never silently mutate, overwrite,
                    or corrupt user source documents without explicit authorization.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'limitations' && (
          <div className="animate-fade-in">
            <div className="card mb-4">
              <div className="card-title"><AlertTriangle size={16} /> Known Limitations & Open Research Challenges</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div style={{ padding: '12px 14px', background: 'rgba(239,68,68,0.06)', borderRadius: 6, borderLeft: '3px solid var(--risk-high)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--risk-high)', marginBottom: 4 }}>
                    Clean Scan ≠ Proof of Safety
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Heuristic pattern matching and OCR cannot detect novel paraphrase injections, steganographic image alterations,
                    imperceptible adversarial pixel perturbations, or complex semantic jailbreaks.
                  </p>
                </div>

                <div style={{ padding: '12px 14px', background: 'rgba(245,158,11,0.06)', borderRadius: 6, borderLeft: '3px solid var(--risk-medium)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--risk-medium)', marginBottom: 4 }}>
                    OCR Engine Dependency & Quality
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    OCR accuracy is bounded by image resolution, rotation, font stylization, and Tesseract binary availability.
                    The gateway explicitly marks capability gaps when OCR is unavailable instead of claiming safety.
                  </p>
                </div>

                <div style={{ padding: '12px 14px', background: 'rgba(139,92,246,0.06)', borderRadius: 6, borderLeft: '3px solid var(--risk-uncertain)' }}>
                  <div style={{ fontWeight: 600, color: 'var(--risk-uncertain)', marginBottom: 4 }}>
                    Synthetic Dataset Scope
                  </div>
                  <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    The 42+ test cases represent a curated synthetic benchmark designed to evaluate specific heuristic mechanisms.
                    Metrics (F1, precision, recall, ASR) reflect performance on these fixtures and should not be cited as
                    real-world production guarantees.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
