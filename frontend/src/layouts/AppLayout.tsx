import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Upload,
  AlertTriangle,
  Shield,
  Bot,
  FlaskConical,
  Database,
  BookOpen,
  Wifi,
  WifiOff,
  Sparkles,
} from 'lucide-react';
import { useHealth } from '../hooks/useHealth';

interface NavItem {
  to: string;
  label: string;
  icon: React.ReactNode;
  exact?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Dashboard', icon: <LayoutDashboard size={18} strokeWidth={2.2} />, exact: true },
  { to: '/analyze', label: 'Analyze Input', icon: <Upload size={18} strokeWidth={2.2} /> },
  { to: '/findings', label: 'Findings', icon: <AlertTriangle size={18} strokeWidth={2.2} /> },
  { to: '/mitigation', label: 'Mitigation', icon: <Shield size={18} strokeWidth={2.2} /> },
  { to: '/agent', label: 'Agent Playground', icon: <Bot size={18} strokeWidth={2.2} /> },
  { to: '/eval', label: 'Evaluation Lab', icon: <FlaskConical size={18} strokeWidth={2.2} /> },
  { to: '/corpus', label: 'Test Corpus', icon: <Database size={18} strokeWidth={2.2} /> },
  { to: '/research', label: 'Research & Docs', icon: <BookOpen size={18} strokeWidth={2.2} /> },
];

export function AppLayout({ children }: { children: React.ReactNode }) {
  const health = useHealth();

  return (
    <div className="app-shell">
      <nav className="sidebar">
        <div className="sidebar-logo">
          <div className="brand-row">
            <div className="logo-icon">
              {/* Geometric emblem matching WizardZ brand star */}
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 2L14.8 9.2L22 12L14.8 14.8L12 22L9.2 14.8L2 12L9.2 9.2L12 2Z"
                  fill="#191A23"
                  stroke="#191A23"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h1 style={{ letterSpacing: '-0.02em', fontSize: '17px' }}>WizardZ</h1>
              <span style={{ fontSize: '10.5px', fontWeight: 700, color: '#191A23', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                Security Gateway
              </span>
            </div>
          </div>
          <p>Prompt Injection Research</p>
        </div>

        <div className="sidebar-nav">
          <div className="nav-section-label">Navigation</div>
          {NAV_ITEMS.map(item => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.exact}
              className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
            >
              {item.icon}
              <span>{item.label}</span>
            </NavLink>
          ))}
        </div>

        <div className="sidebar-footer">
          {/* Live Backend Status Indicator */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '8px 12px',
              background: health.online ? '#B9FF66' : '#FEE2E2',
              border: '1px solid #191A23',
              borderRadius: 12,
              marginBottom: 12,
              boxShadow: '0 2px 0 #191A23',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              {health.online ? (
                <Wifi size={14} color="#191A23" strokeWidth={2.5} />
              ) : (
                <WifiOff size={14} color="#DC2626" strokeWidth={2.5} />
              )}
              <span
                style={{
                  color: '#191A23',
                  fontWeight: 700,
                  fontSize: 12,
                  letterSpacing: '0.02em',
                }}
              >
                {health.loading ? 'CONNECTING...' : health.online ? 'API ONLINE' : 'API OFFLINE'}
              </span>
            </div>
            {health.version && (
              <span style={{ fontSize: 11, fontWeight: 700, color: '#191A23', fontFamily: 'Space Grotesk' }}>
                v{health.version}
              </span>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
            <Sparkles size={13} color="#191A23" />
            <span style={{ fontSize: 11, color: '#191A23', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              RESEARCH PROTOTYPE
            </span>
          </div>
          <p>Heuristic detection estimates. Defense-in-depth LLM agent gateway.</p>
        </div>
      </nav>

      <main className="main-content">{children}</main>
    </div>
  );
}
