import { useEffect, useState, useMemo } from 'react';
import { getScan, getScanHistory } from '../services/api';
import type { ScanResult } from '../types';
import { FindingsList } from '../components/FindingsList';
import { RiskBadge, Alert, LoadingCenter, EmptyState } from '../components/UI';
import { RefreshCw, Search, FileSpreadsheet, CheckCircle2 } from 'lucide-react';

export default function Findings() {
  const [scans, setScans] = useState<any[]>([]);
  const [selectedScanId, setSelectedScanId] = useState<string | null>(null);
  const [selectedDetails, setSelectedDetails] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [error, setError] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [severityFilter, setSeverityFilter] = useState<string>('all');

  const loadHistory = async () => {
    setLoading(true);
    setError('');
    try {
      const data = await getScanHistory(30);
      setScans(data.scans || []);
      if (data.scans && data.scans.length > 0) {
        selectScan(data.scans[0].scan_id);
      }
    } catch (e: any) {
      setError(e.message || 'Failed to load scan history');
    } finally {
      setLoading(false);
    }
  };

  const selectScan = async (scanId: string) => {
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
  };

  useEffect(() => {
    loadHistory();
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
      <div className="page-header">
        <h2>Findings Explorer</h2>
        <p>Granular evidence extraction, detection locations, and risk assessment</p>
      </div>
      <div className="page-body">
        <Alert type="info">
          Findings distinguish observed facts (Evidence) from model inferences (labeled separately).
          Benign counterexamples are retained for baseline evaluation.
        </Alert>

        <div className="flex-between mb-6 gap-4" style={{ flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 12, flex: 1, minWidth: 280 }}>
            <div style={{ position: 'relative', flex: 1 }}>
              <Search
                size={16}
                style={{ position: 'absolute', left: 12, top: 12, color: 'var(--text-muted)' }}
              />
              <input
                type="text"
                placeholder="Search scans by filename or scan ID..."
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
                style={{ paddingLeft: 38 }}
              />
            </div>
            <select
              value={severityFilter}
              onChange={e => setSeverityFilter(e.target.value)}
              style={{ width: 'auto', minWidth: 160 }}
            >
              <option value="all">All Risk Levels</option>
              <option value="critical">Critical</option>
              <option value="high">High</option>
              <option value="medium">Medium</option>
              <option value="low">Low</option>
              <option value="benign">Benign</option>
            </select>
          </div>

          <button className="btn btn-secondary" onClick={loadHistory} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
            <span>Refresh History</span>
          </button>
        </div>

        {error && <Alert type="danger">{error}</Alert>}
        {loading && <LoadingCenter label="Loading scans..." />}

        <div className="grid-2">
          {/* Scan list */}
          <div>
            {filteredScans.length === 0 && !loading ? (
              <EmptyState
                icon={<FileSpreadsheet size={28} />}
                title="No scans found"
                description="Upload files in Analyze Input or adjust your search filter."
              />
            ) : (
              <div className="card">
                <div className="card-title flex-between">
                  <span>Recent Scans</span>
                  <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-muted)' }}>
                    {filteredScans.length} of {scans.length}
                  </span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 14 }}>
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
                          transition: 'all 0.15s ease',
                          transform: isSelected ? 'translateY(-2px)' : 'none',
                        }}
                      >
                        <div className="flex-between">
                          <span style={{ fontSize: 14, color: '#191A23', fontWeight: 700 }}>
                            {scan.filename}
                          </span>
                          <RiskBadge level={scan.risk_level} />
                        </div>
                        <div
                          style={{
                            fontSize: 12,
                            color: isSelected ? '#191A23' : 'var(--text-muted)',
                            marginTop: 6,
                            display: 'flex',
                            justifyContent: 'space-between',
                            fontWeight: 600,
                          }}
                        >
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

          {/* Finding detail */}
          <div>
            {loadingDetails ? (
              <LoadingCenter label="Loading findings detail..." />
            ) : selectedDetails ? (
              <div className="card">
                <div className="flex-between mb-2">
                  <div className="card-title" style={{ marginBottom: 0 }}>
                    <Search size={18} />
                    <span>{selectedDetails.filename}</span>
                  </div>
                  <RiskBadge level={selectedDetails.risk_level} />
                </div>
                <div className="card-subtitle mb-4">
                  Heuristic Risk Score: <strong>{(selectedDetails.risk_score * 100).toFixed(1)}%</strong> ·
                  Action: <code style={{ fontWeight: 700 }}>{selectedDetails.recommended_action}</code> ·
                  Processing: {selectedDetails.processing_time_ms}ms
                </div>

                {selectedDetails.findings && selectedDetails.findings.length > 0 ? (
                  <FindingsList findings={selectedDetails.findings} />
                ) : (
                  <div style={{ textAlign: 'center', padding: '36px 20px', color: 'var(--text-muted)' }}>
                    <div style={{ display: 'inline-flex', marginBottom: 12 }}>
                      <CheckCircle2 size={38} color="#10B981" strokeWidth={2.5} />
                    </div>
                    <p style={{ fontWeight: 700, color: 'var(--text-primary)', fontSize: 16 }}>No suspicious findings detected.</p>
                    <p style={{ fontSize: 13, marginTop: 4 }}>
                      Clean scan does not prove absolute safety. Heuristic checks only.
                    </p>
                  </div>
                )}
              </div>
            ) : (
              <EmptyState
                icon={<Search size={28} />}
                title="Select a scan"
                description="Click on any scan from the left column to view its detailed findings and evidence."
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
