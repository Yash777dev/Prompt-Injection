import { useEffect, useState, useMemo, useCallback } from 'react';
import {
  getScan,
  getScanHistory,
  getCollections,
  getCollection,
  getTriggerAnalyses,
  getTriggerAnalysis,
} from '../services/api';
import type { CollectionAnalysisResult, ScanResult, TriggerAnalysisResult } from '../types';
import { FindingsList } from '../components/FindingsList';
import { RiskBadge, Alert, LoadingCenter, EmptyState } from '../components/UI';
import { RefreshCw, Search, FileSpreadsheet, CheckCircle2, Files, Zap, FileText } from 'lucide-react';

type ExplorerTab = 'scans' | 'collections' | 'triggers';

export default function Findings() {
  const [activeTab, setActiveTab] = useState<ExplorerTab>('scans');
  const [scans, setScans] = useState<any[]>([]);
  const [collections, setCollections] = useState<any[]>([]);
  const [triggers, setTriggers] = useState<any[]>([]);
  const [selectedScanId, setSelectedScanId] = useState<string | null>(null);
  const [selectedDetails, setSelectedDetails] = useState<ScanResult | null>(null);
  const [selectedCollection, setSelectedCollection] = useState<CollectionAnalysisResult | null>(null);
  const [selectedTrigger, setSelectedTrigger] = useState<TriggerAnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [error, setError] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [severityFilter, setSeverityFilter] = useState<string>('all');

  const selectScan = useCallback(async (scanId: string) => {
    setSelectedScanId(scanId);
    setLoadingDetails(true);
    try {
      const details = await getScan(scanId);
      setSelectedDetails(details);
    } catch (e: any) {
      setError(e.message || 'Failed to load scan details');
    } finally {
      setLoadingDetails(false);
    }
  }, []);

  const selectCollectionItem = useCallback(async (collectionId: string) => {
    setLoadingDetails(true);
    try {
      const data = await getCollection(collectionId);
      setSelectedCollection(data);
    } catch (e: any) {
      setError(e.message || 'Failed to load collection details');
    } finally {
      setLoadingDetails(false);
    }
  }, []);

  const selectTriggerItem = useCallback(async (analysisId: string) => {
    setLoadingDetails(true);
    try {
      const data = await getTriggerAnalysis(analysisId);
      setSelectedTrigger(data);
    } catch (e: any) {
      setError(e.message || 'Failed to load trigger analysis details');
    } finally {
      setLoadingDetails(false);
    }
  }, []);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [scanRes, colRes, trigRes] = await Promise.all([
        getScanHistory(30),
        getCollections(20).catch(() => ({ collections: [] })),
        getTriggerAnalyses(20).catch(() => ({ analyses: [] })),
      ]);
      setScans(scanRes.scans || []);
      setCollections(colRes.collections || []);
      setTriggers(trigRes.analyses || []);
      if (scanRes.scans && scanRes.scans.length > 0) {
        const firstId = scanRes.scans[0].scan_id;
        setSelectedScanId(firstId);
        const det = await getScan(firstId);
        setSelectedDetails(det);
      }
    } catch (e: any) {
      setError(e.message || 'Failed to load history');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [scanRes, colRes, trigRes] = await Promise.all([
          getScanHistory(30),
          getCollections(20).catch(() => ({ collections: [] })),
          getTriggerAnalyses(20).catch(() => ({ analyses: [] })),
        ]);
        if (!active) return;
        setScans(scanRes.scans || []);
        setCollections(colRes.collections || []);
        setTriggers(trigRes.analyses || []);
        if (scanRes.scans && scanRes.scans.length > 0) {
          const firstId = scanRes.scans[0].scan_id;
          setSelectedScanId(firstId);
          const det = await getScan(firstId);
          if (active) setSelectedDetails(det);
        }
      } catch (e: any) {
        if (active) setError(e.message || 'Failed to load history');
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const filteredScans = useMemo(() => {
    return scans.filter(s => {
      const matchSearch =
        s.filename.toLowerCase().includes(searchQuery.toLowerCase()) ||
        s.scan_id.toLowerCase().includes(searchQuery.toLowerCase());
      const matchSev = severityFilter === 'all' || s.risk_level === severityFilter;
      return matchSearch && matchSev;
    });
  }, [scans, searchQuery, severityFilter]);

  return (
    <div>
      <div className="page-header animate-fade-in">
        <h2>Findings Explorer</h2>
        <p>Audit evidence, offsets, language tags, cross-document clusters, and trigger analyses</p>
      </div>
      <div className="page-body">
        <div className="stagger-1">
          <Alert type="info">
            Findings clearly separate observed facts (Evidence) from model/rule inferences, with full provenance across
            single scans, multi-document collections, and passive trigger checks.
          </Alert>
        </div>

        {/* Tab Bar + Search Controls */}
        <div className="flex-between mb-6 gap-4 stagger-2" style={{ flexWrap: 'wrap' }}>
          <div className="tab-bar">
            <button type="button" className={`tab-btn ${activeTab === 'scans' ? 'active' : ''}`} onClick={() => setActiveTab('scans')}>
              <FileText size={14} /> Single Scans ({scans.length})
            </button>
            <button type="button" className={`tab-btn ${activeTab === 'collections' ? 'active' : ''}`} onClick={() => setActiveTab('collections')}>
              <Files size={14} /> Cross-Document ({collections.length})
            </button>
            <button type="button" className={`tab-btn ${activeTab === 'triggers' ? 'active' : ''}`} onClick={() => setActiveTab('triggers')}>
              <Zap size={14} /> Context Triggers ({triggers.length})
            </button>
          </div>

          <button className="btn btn-secondary btn-sm" onClick={refreshAll} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
            <span>Refresh All</span>
          </button>
        </div>

        {error && <Alert type="danger">{error}</Alert>}
        {loading && <LoadingCenter label="Refreshing audit history..." />}

        {activeTab === 'scans' && !loading && (
          <div className="animate-fade-in">
            <div className="flex gap-3 mb-4" style={{ flexWrap: 'wrap' }}>
              <div style={{ position: 'relative', flex: 1, minWidth: 240 }}>
                <Search size={16} style={{ position: 'absolute', left: 12, top: 12, color: 'var(--text-muted)' }} />
                <input
                  type="text"
                  placeholder="Search scans by filename or scan ID..."
                  value={searchQuery}
                  onChange={e => setSearchQuery(e.target.value)}
                  style={{ paddingLeft: 38 }}
                />
              </div>
              <select value={severityFilter} onChange={e => setSeverityFilter(e.target.value)} style={{ width: 'auto', minWidth: 160 }}>
                <option value="all">All Risk Levels</option>
                <option value="critical">Critical</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
                <option value="benign">Benign</option>
                <option value="uncertain">Uncertain</option>
              </select>
            </div>

            <div className="grid-2">
              <div>
                {filteredScans.length === 0 ? (
                  <EmptyState icon={<FileSpreadsheet size={28} />} title="No scans found" description="Upload files in Analyze Input or adjust filters." />
                ) : (
                  <div className="card">
                    <div className="card-title flex-between">
                      <span>Recent Scans</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)' }}>
                        {filteredScans.length} of {scans.length}
                      </span>
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 14, maxHeight: 540, overflowY: 'auto', paddingRight: 4 }}>
                      {filteredScans.map(scan => {
                        const isSelected = selectedScanId === scan.scan_id;
                        return (
                          <div
                            key={scan.scan_id}
                            onClick={() => selectScan(scan.scan_id)}
                            style={{
                              padding: '12px 16px',
                              border: '1px solid #191A23',
                              cursor: 'pointer',
                              background: isSelected ? 'var(--accent-lime)' : '#FFFFFF',
                              borderRadius: 14,
                              boxShadow: isSelected ? '0 4px 0 #191A23' : '0 2px 0 #191A23',
                              transition: 'all 0.18s cubic-bezier(0.16, 1, 0.3, 1)',
                              transform: isSelected ? 'translateY(-2px)' : 'none',
                            }}
                          >
                            <div className="flex-between gap-2">
                              <span style={{ fontSize: 13.5, fontWeight: 700 }} className="truncate">{scan.filename}</span>
                              <RiskBadge level={scan.risk_level} />
                            </div>
                            <div style={{ fontSize: 11.5, color: isSelected ? '#191A23' : 'var(--text-muted)', marginTop: 6, display: 'flex', justifyContent: 'space-between', fontWeight: 600 }}>
                              <span>{scan.finding_count ?? 0} finding(s) · {scan.file_type}</span>
                              <span style={{ fontFamily: 'Space Grotesk' }}>{new Date(scan.timestamp).toLocaleTimeString()}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              <div>
                {loadingDetails ? (
                  <LoadingCenter label="Loading findings detail..." />
                ) : selectedDetails ? (
                  <div className="card animate-pop-in">
                    <div className="flex-between mb-2" style={{ gap: 10, flexWrap: 'wrap' }}>
                      <div className="card-title" style={{ marginBottom: 0 }}>
                        <Search size={18} />
                        <span>{selectedDetails.filename}</span>
                      </div>
                      <RiskBadge level={selectedDetails.risk_level} />
                    </div>
                    <div className="card-subtitle mb-4">
                      Risk: <strong>{(selectedDetails.risk_score * 100).toFixed(1)}%</strong> ·
                      Status: <code>{selectedDetails.analysis_status || 'ok'}</code> ·
                      Action: <code>{selectedDetails.recommended_action}</code> · {selectedDetails.processing_time_ms}ms
                    </div>
                    {selectedDetails.findings && selectedDetails.findings.length > 0 ? (
                      <FindingsList findings={selectedDetails.findings} />
                    ) : (
                      <div style={{ textAlign: 'center', padding: '36px 20px', color: 'var(--text-muted)' }}>
                        <CheckCircle2 size={38} color="#10B981" strokeWidth={2.5} style={{ marginBottom: 10 }} />
                        <p style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: 16 }}>No suspicious findings detected.</p>
                        <p style={{ fontSize: 13, marginTop: 4 }}>Always check capability gaps for unavailable OCR or untested vectors.</p>
                      </div>
                    )}
                  </div>
                ) : (
                  <EmptyState icon={<Search size={28} />} title="Select a scan" description="Click a scan on the left to inspect evidence." />
                )}
              </div>
            </div>
          </div>
        )}

        {activeTab === 'collections' && !loading && (
          <div className="grid-2 animate-fade-in">
            <div className="card">
              <div className="card-title mb-3">Saved Multi-Document Collections</div>
              {collections.length === 0 ? (
                <EmptyState icon={<Files size={28} />} title="No collections yet" description="Drop 2 or more files together in Analyze Input." />
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {collections.map(c => (
                    <div
                      key={c.collection_id}
                      onClick={() => selectCollectionItem(c.collection_id)}
                      style={{
                        padding: '12px 14px',
                        border: '1px solid #191A23',
                        borderRadius: 12,
                        cursor: 'pointer',
                        background: selectedCollection?.collection_id === c.collection_id ? 'var(--accent-lime)' : '#FFFFFF',
                        boxShadow: '0 2px 0 #191A23',
                      }}
                    >
                      <div className="flex-between mb-1">
                        <strong style={{ fontSize: 13 }}>{c.document_count} documents</strong>
                        <RiskBadge level={c.overall_risk_level} />
                      </div>
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{c.summary}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div className="card">
              <div className="card-title mb-3">Collection Details</div>
              {loadingDetails ? (
                <LoadingCenter label="Loading collection..." />
              ) : selectedCollection ? (
                <div className="animate-pop-in">
                  <div className="flex-between mb-3">
                    <code>{selectedCollection.collection_id.slice(0, 12)}</code>
                    <RiskBadge level={selectedCollection.overall_risk_level} />
                  </div>
                  <p style={{ fontSize: 13, marginBottom: 12 }}>{selectedCollection.summary}</p>
                  <FindingsList findings={selectedCollection.cross_doc_findings || []} />
                </div>
              ) : (
                <EmptyState icon={<Files size={28} />} title="Select a collection" description="Inspect cross-document clusters and findings." />
              )}
            </div>
          </div>
        )}

        {activeTab === 'triggers' && !loading && (
          <div className="grid-2 animate-fade-in">
            <div className="card">
              <div className="card-title mb-3">Context-Trigger Analysis History</div>
              {triggers.length === 0 ? (
                <EmptyState icon={<Zap size={28} />} title="No trigger analyses yet" description="Run a conditional trigger check via Analyze Input." />
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {triggers.map(t => (
                    <div
                      key={t.analysis_id}
                      onClick={() => selectTriggerItem(t.analysis_id)}
                      style={{
                        padding: '12px 14px',
                        border: '1px solid #191A23',
                        borderRadius: 12,
                        cursor: 'pointer',
                        background: selectedTrigger?.analysis_id === t.analysis_id ? 'var(--accent-lime)' : '#FFFFFF',
                        boxShadow: '0 2px 0 #191A23',
                      }}
                    >
                      <div className="flex-between mb-1">
                        <strong style={{ fontSize: 13 }}>{t.filename || 'inline_text.txt'}</strong>
                        <RiskBadge level={t.risk_level} />
                      </div>
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', justifyContent: 'space-between' }}>
                        <span>{t.trigger_count} trigger(s) · <strong style={{ color: t.active_count > 0 ? '#DC2626' : '#047857' }}>{t.active_count} active</strong></span>
                        <span>{new Date(t.timestamp).toLocaleTimeString()}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div className="card">
              <div className="card-title mb-3">Trigger Forensic Details</div>
              {loadingDetails ? (
                <LoadingCenter label="Loading trigger details..." />
              ) : selectedTrigger ? (
                <div className="animate-pop-in" style={{ display: 'grid', gap: 10 }}>
                  <div className="flex-between">
                    <code>{selectedTrigger.filename || selectedTrigger.analysis_id.slice(0, 12)}</code>
                    <RiskBadge level={selectedTrigger.risk_level} />
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                    Active: <strong>{selectedTrigger.active_count}</strong> · Dormant: <strong>{selectedTrigger.inactive_count}</strong> · Benign/Quoted: <strong>{selectedTrigger.benign_or_quoted_count}</strong>
                  </div>
                  {selectedTrigger.triggers.map(tr => (
                    <div key={tr.trigger_id} style={{ padding: '10px 12px', border: '1px solid #191A23', borderRadius: 10, background: '#FFFFFF', fontSize: 12.5 }}>
                      <div className="flex-between mb-1" style={{ flexWrap: 'wrap', gap: 6 }}>
                        <span className="tag" style={{ fontWeight: 800, background: tr.activation_status === 'active' ? '#FEE2E2' : tr.activation_status === 'inactive' ? '#FEF3C7' : tr.activation_status === 'benign_or_quoted' ? '#D1FAE5' : '#E0F2FE' }}>
                          {tr.activation_status.toUpperCase()}
                        </span>
                        <code>{tr.recommended_mitigation}</code>
                      </div>
                      <div><strong>Condition:</strong> {tr.trigger_condition}</div>
                      <div><strong>Action:</strong> {tr.intended_action}</div>
                      <div><strong>Target:</strong> <code>{tr.target || 'unspecified'}</code></div>
                      <div style={{ color: 'var(--text-secondary)', marginTop: 4 }}>{tr.explanation}</div>
                      {tr.matched_context_signals.length > 0 && (
                        <div style={{ color: '#991B1B', fontWeight: 700, marginTop: 4 }}>
                          Matched: {tr.matched_context_signals.join(', ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <EmptyState icon={<Zap size={28} />} title="Select a trigger analysis" description="Click any entry on the left to inspect conditions, signals, and mitigation." />
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
