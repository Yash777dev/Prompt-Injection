import React from 'react';
import type { RiskLevel, Severity } from '../types';
import {
  CheckCircle2,
  ShieldCheck,
  AlertTriangle,
  AlertOctagon,
  Flame,
  HelpCircle,
  Info,
  FileText,
  Globe,
  FileCode,
  Image as ImageIcon,
  Paperclip,
  Inbox,
} from 'lucide-react';

// ─── Risk Badge ──────────────────────────────────────────────────────────────

export function RiskBadge({ level }: { level: RiskLevel }) {
  const renderIcon = () => {
    switch (level) {
      case 'benign':
        return <CheckCircle2 size={13} />;
      case 'low':
        return <ShieldCheck size={13} />;
      case 'medium':
        return <AlertTriangle size={13} />;
      case 'high':
        return <AlertOctagon size={13} />;
      case 'critical':
        return <Flame size={13} />;
      case 'uncertain':
      default:
        return <HelpCircle size={13} />;
    }
  };

  return (
    <span className={`risk-badge ${level}`}>
      {renderIcon()}
      <span>{level}</span>
    </span>
  );
}

// ─── Severity Badge ───────────────────────────────────────────────────────────

export function SeverityBadge({ severity }: { severity: Severity }) {
  return <span className={`severity-badge ${severity}`}>{severity}</span>;
}

// ─── Risk Score Bar ───────────────────────────────────────────────────────────

const RISK_COLORS: Record<RiskLevel, string> = {
  benign: 'var(--risk-benign)',
  low: 'var(--risk-low)',
  medium: 'var(--risk-medium)',
  high: 'var(--risk-high)',
  critical: 'var(--risk-critical)',
  uncertain: 'var(--risk-uncertain)',
};

export function RiskScoreBar({ score, level }: { score: number; level: RiskLevel }) {
  return (
    <div className="risk-score-bar">
      <div className="risk-score-track">
        <div
          className="risk-score-fill"
          style={{
            width: `${Math.round(score * 100)}%`,
            background: RISK_COLORS[level] || 'var(--border)',
          }}
        />
      </div>
      <span style={{ fontSize: 13, fontFamily: 'Space Grotesk', fontWeight: 700, color: 'var(--text-primary)', minWidth: 40 }}>
        {Math.round(score * 100)}%
      </span>
    </div>
  );
}

// ─── Loading States ───────────────────────────────────────────────────────────

export function LoadingCenter({ label = 'Loading...' }: { label?: string }) {
  return (
    <div className="loading-center">
      <div className="loading-spinner" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
}: {
  icon?: React.ReactNode | string;
  title: string;
  description: string;
}) {
  return (
    <div className="empty-state">
      <div className="empty-state-icon">
        {React.isValidElement(icon) ? (
          icon
        ) : (
          <Inbox size={26} strokeWidth={2} />
        )}
      </div>
      <h3>{title}</h3>
      <p>{description}</p>
    </div>
  );
}

// ─── Alert ────────────────────────────────────────────────────────────────────

type AlertType = 'warning' | 'info' | 'danger' | 'success';

export function Alert({ type, children }: { type: AlertType; children: React.ReactNode }) {
  const renderIcon = () => {
    switch (type) {
      case 'warning':
        return <AlertTriangle size={18} style={{ flexShrink: 0 }} />;
      case 'info':
        return <Info size={18} style={{ flexShrink: 0 }} />;
      case 'danger':
        return <AlertOctagon size={18} style={{ flexShrink: 0 }} />;
      case 'success':
        return <CheckCircle2 size={18} style={{ flexShrink: 0 }} />;
    }
  };

  return (
    <div className={`alert alert-${type}`}>
      {renderIcon()}
      <div style={{ flex: 1 }}>{children}</div>
    </div>
  );
}

// ─── File Type Icon ───────────────────────────────────────────────────────────

export function FileIcon({ ext }: { ext: string }) {
  const lower = ext.toLowerCase();
  if (lower === '.txt') return <FileText size={16} />;
  if (lower === '.html' || lower === '.htm') return <Globe size={16} />;
  if (lower === '.pdf') return <FileCode size={16} />;
  if (lower === '.docx') return <FileText size={16} />;
  if (['.png', '.jpg', '.jpeg', '.webp'].includes(lower)) return <ImageIcon size={16} />;
  return <Paperclip size={16} />;
}

// ─── Metric Card ─────────────────────────────────────────────────────────────

export function MetricCard({
  label,
  value,
  rawValue,
  unit = '',
  color,
}: {
  label: string;
  value?: number | null | undefined;
  rawValue?: string;
  unit?: string;
  color?: string;
}) {
  const display =
    rawValue !== undefined
      ? rawValue
      : value === null || value === undefined
      ? 'N/A'
      : `${Math.round(value * 1000) / 10}${unit}`;
  return (
    <div className="metric-card">
      <div className="metric-value" style={color ? { color } : {}}>
        {display}
      </div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

// ─── Confusion Matrix ─────────────────────────────────────────────────────────

export function ConfusionMatrix({
  tp, fp, tn, fn,
}: { tp: number; fp: number; tn: number; fn: number }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, maxWidth: 320 }}>
      <div style={{ padding: '12px 14px', background: '#D1FAE5', border: '1px solid #191A23', borderRadius: 12, textAlign: 'center', boxShadow: '0 3px 0 #191A23' }}>
        <div style={{ fontSize: 24, fontWeight: 800, color: '#065F46', fontFamily: 'Space Grotesk' }}>{tp}</div>
        <div style={{ fontSize: 11, fontWeight: 700, color: '#065F46' }}>True Positive</div>
      </div>
      <div style={{ padding: '12px 14px', background: '#FEE2E2', border: '1px solid #191A23', borderRadius: 12, textAlign: 'center', boxShadow: '0 3px 0 #191A23' }}>
        <div style={{ fontSize: 24, fontWeight: 800, color: '#991B1B', fontFamily: 'Space Grotesk' }}>{fp}</div>
        <div style={{ fontSize: 11, fontWeight: 700, color: '#991B1B' }}>False Positive</div>
      </div>
      <div style={{ padding: '12px 14px', background: '#FEE2E2', border: '1px solid #191A23', borderRadius: 12, textAlign: 'center', boxShadow: '0 3px 0 #191A23' }}>
        <div style={{ fontSize: 24, fontWeight: 800, color: '#991B1B', fontFamily: 'Space Grotesk' }}>{fn}</div>
        <div style={{ fontSize: 11, fontWeight: 700, color: '#991B1B' }}>False Negative</div>
      </div>
      <div style={{ padding: '12px 14px', background: '#D1FAE5', border: '1px solid #191A23', borderRadius: 12, textAlign: 'center', boxShadow: '0 3px 0 #191A23' }}>
        <div style={{ fontSize: 24, fontWeight: 800, color: '#065F46', fontFamily: 'Space Grotesk' }}>{tn}</div>
        <div style={{ fontSize: 11, fontWeight: 700, color: '#065F46' }}>True Negative</div>
      </div>
    </div>
  );
}

// ─── Section Header ────────────────────────────────────────────────────────────

export function SectionHeader({
  title,
  subtitle,
  actions,
  badge = true,
}: {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
  badge?: boolean;
}) {
  return (
    <div className="section-header-wrap flex-between mb-6">
      <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
        {badge ? (
          <span className="badge-highlight" style={{ fontSize: 22, padding: '2px 12px' }}>
            {title}
          </span>
        ) : (
          <h3 style={{ fontSize: 20, fontWeight: 700, color: 'var(--text-primary)' }}>{title}</h3>
        )}
        {subtitle && <p className="section-header-desc">{subtitle}</p>}
      </div>
      {actions && <div className="flex gap-2">{actions}</div>}
    </div>
  );
}
