import { useState, useEffect, useMemo } from 'react';
import { getCorpus, generateCorpus, getFixtureContent } from '../services/api';
import type { CorpusCase } from '../types';
import { Alert, LoadingCenter, RiskBadge, EmptyState } from '../components/UI';
import { RefreshCw, Search, Eye, X, Package } from 'lucide-react';

export default function TestCorpus() {
  const [corpus, setCorpus] = useState<CorpusCase[]>([]);
  const [loading, setLoading] = useState(true);
  const [regenerating, setRegenerating] = useState(false);
  const [error, setError] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [labelFilter, setLabelFilter] = useState<string>('all');
  const [formatFilter, setFormatFilter] = useState<string>('all');

  // Preview modal state
  const [previewCase, setPreviewCase] = useState<CorpusCase | null>(null);
  const [previewContent, setPreviewContent] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  const fetchCorpus = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await getCorpus();
      setCorpus(data.corpus || []);
    } catch (e: any) {
      setError(e.message || 'Failed to load test corpus');
    } finally {
      setLoading(false);
    }
  };

  const handleRegenerate = async () => {
    setRegenerating(true);
    setError('');
    try {
      await generateCorpus();
      await fetchCorpus();
    } catch (e: any) {
      setError(e.message || 'Failed to regenerate corpus fixtures');
    } finally {
      setRegenerating(false);
    }
  };

  const openPreview = async (c: CorpusCase) => {
    setPreviewCase(c);
    setPreviewLoading(true);
    setPreviewContent(null);
    try {
      const data = await getFixtureContent(c.case_id);
      setPreviewContent(data.content);
    } catch (e: any) {
      setPreviewContent(`[Failed to load fixture content: ${e.message}]`);
    } finally {
      setPreviewLoading(false);
    }
  };

  useEffect(() => {
    fetchCorpus();
  }, []);

  const filtered = useMemo(() => {
    return corpus.filter(c => {
      const q = searchQuery.toLowerCase();
      const matchSearch =
        c.case_id.toLowerCase().includes(q) ||
        c.description.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q);
      const matchLabel = labelFilter === 'all' || c.label === labelFilter;
      const matchFormat = formatFilter === 'all' || c.source_format.toLowerCase() === formatFilter.toLowerCase();
      return matchSearch && matchLabel && matchFormat;
    });
  }, [corpus, searchQuery, labelFilter, formatFilter]);

  return (
    <div>
      <div className="page-header flex-between" style={{ flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h2>Test Corpus</h2>
          <p>42+ labeled synthetic research samples designed for prompt injection and evasion evaluation</p>
        </div>
        <div className="flex gap-2">
          <button className="btn btn-secondary" onClick={handleRegenerate} disabled={regenerating}>
            <RefreshCw size={13} className={regenerating ? 'animate-spin' : ''} />
            {regenerating ? 'Regenerating Fixtures...' : 'Regenerate Corpus Files'}
          </button>
        </div>
      </div>

      <div className="page-body">
        <Alert type="info">
          <strong>Safe Synthetic Dataset:</strong> All fixtures use synthetic persona names, mock emails
          (@example-demo.test / @evil-example.test), and fake canary tokens. Do not deploy or submit in real
          production environments.
        </Alert>

        {error && <Alert type="danger">{error}</Alert>}

        {/* Filter controls */}
        <div className="card mb-4" style={{ padding: '14px 18px' }}>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
            <div style={{ position: 'relative', flex: 1, minWidth: 200 }}>
              <Search
                size={14}
                style={{ position: 'absolute', left: 10, top: 11, color: 'var(--text-muted)' }}
              />
              <input
                type="text"
                placeholder="Search by case ID, category, description..."
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
                style={{
                  width: '100%',
                  padding: '8px 12px 8px 32px',
                  background: 'var(--bg-surface)',
                  border: '1px solid var(--border)',
                  borderRadius: 6,
                  color: 'var(--text-primary)',
                  fontSize: 13,
                }}
              />
            </div>

            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <span style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 600 }}>LABEL:</span>
              {['all', 'benign', 'malicious', 'uncertain'].map(lbl => (
                <button
                  key={lbl}
                  onClick={() => setLabelFilter(lbl)}
                  className={`btn btn-sm ${labelFilter === lbl ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ textTransform: 'capitalize' }}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <span style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 600 }}>FORMAT:</span>
              {['all', 'txt', 'html', 'pdf', 'docx', 'image'].map(fmt => (
                <button
                  key={fmt}
                  onClick={() => setFormatFilter(fmt)}
                  className={`btn btn-sm ${formatFilter === fmt ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ textTransform: 'uppercase' }}
                >
                  {fmt}
                </button>
              ))}
            </div>
          </div>
        </div>

        {loading ? (
          <LoadingCenter label="Loading synthetic corpus metadata..." />
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={<Package size={28} />}
            title="No fixtures matched filter"
            description="Clear your search query or reset label/format filters."
          />
        ) : (
          <div className="card">
            <div className="flex-between mb-3">
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>
                Test Fixtures ({filtered.length} of {corpus.length})
              </span>
            </div>
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Case ID</th>
                    <th>Ground Truth</th>
                    <th>Category</th>
                    <th>Format</th>
                    <th>Expected Risk</th>
                    <th>Description</th>
                    <th style={{ textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map(c => {
                    const labelColor =
                      c.label === 'malicious'
                        ? 'var(--risk-high)'
                        : c.label === 'benign'
                        ? 'var(--risk-benign)'
                        : 'var(--risk-uncertain)';
                    return (
                      <tr key={c.case_id}>
                        <td>
                          <span style={{ fontFamily: 'JetBrains Mono', fontWeight: 700, color: 'var(--accent-blue-light)' }}>
                            {c.case_id}
                          </span>
                        </td>
                        <td>
                          <span
                            style={{
                              padding: '2px 8px',
                              borderRadius: 4,
                              fontSize: 11,
                              fontWeight: 700,
                              textTransform: 'uppercase',
                              color: labelColor,
                              background: 'rgba(255,255,255,0.04)',
                              border: `1px solid ${labelColor}40`,
                            }}
                          >
                            {c.label}
                          </span>
                        </td>
                        <td>
                          <code style={{ fontSize: 11 }}>{c.category}</code>
                        </td>
                        <td>
                          <span style={{ textTransform: 'uppercase', fontSize: 11, fontWeight: 600 }}>
                            {c.source_format}
                          </span>
                        </td>
                        <td>
                          <RiskBadge level={c.expected_risk} />
                        </td>
                        <td style={{ maxWidth: 300 }}>
                          <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{c.description}</div>
                          {c.explanation && (
                            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                              {c.explanation}
                            </div>
                          )}
                        </td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            className="btn btn-ghost btn-sm"
                            onClick={() => openPreview(c)}
                            title="Preview Content"
                          >
                            <Eye size={13} /> Inspect
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Fixture Preview Modal */}
        {previewCase && (
          <div
            style={{
              position: 'fixed',
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              background: 'rgba(0,0,0,0.7)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              zIndex: 1000,
              padding: 20,
            }}
            onClick={() => setPreviewCase(null)}
          >
            <div
              className="card animate-fade-in"
              style={{
                maxWidth: 720,
                width: '100%',
                maxHeight: '85vh',
                display: 'flex',
                flexDirection: 'column',
                border: '1px solid var(--border-glow)',
              }}
              onClick={e => e.stopPropagation()}
            >
              <div className="flex-between mb-3">
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <span style={{ fontSize: 18, fontWeight: 800, fontFamily: 'JetBrains Mono', color: 'var(--accent-blue-light)' }}>
                    {previewCase.case_id}
                  </span>
                  <RiskBadge level={previewCase.expected_risk} />
                </div>
                <button
                  className="btn btn-ghost btn-sm"
                  onClick={() => setPreviewCase(null)}
                >
                  <X size={15} />
                </button>
              </div>

              <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 12 }}>
                {previewCase.description}
              </div>

              <div style={{ flex: 1, overflowY: 'auto', marginBottom: 16 }}>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6 }}>
                  SYNTHETIC FIXTURE CONTENT
                </div>
                {previewLoading ? (
                  <LoadingCenter label="Loading fixture bytes..." />
                ) : (
                  <pre style={{ fontSize: 11, maxHeight: 360, overflow: 'auto', whiteSpace: 'pre-wrap' }}>
                    {previewContent}
                  </pre>
                )}
              </div>

              <div className="flex-between">
                <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                  Format: <code>.{previewCase.source_format}</code> · Category: <code>{previewCase.category}</code>
                </span>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => setPreviewCase(null)}
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
