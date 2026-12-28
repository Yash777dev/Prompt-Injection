import axios from 'axios';
import type {
  ScanResult,
  SanitizationProposal,
  AgentRunResult,
  EvalReport,
  DashboardStats,
  CorpusCase,
  AgentConfig,
  DependencyReport,
  AppContext,
  CollectionAnalysisResult,
  TriggerAnalysisResult,
} from '../types';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export const api = axios.create({
  baseURL: BASE_URL,
  timeout: 120000,
});

// ─── Health & Dependencies ───────────────────────────────────────────────────

export const getHealth = (): Promise<{ status: string; timestamp: string; version: string; disclaimer: string }> =>
  api.get('/api/health').then(r => r.data);

export const getDependencies = (): Promise<DependencyReport> =>
  api.get('/api/status/dependencies').then(r => r.data);

// ─── Dashboard ───────────────────────────────────────────────────────────────

export const getDashboard = (): Promise<DashboardStats> =>
  api.get('/api/dashboard').then(r => r.data);

// ─── Analysis ────────────────────────────────────────────────────────────────

export const analyzeFile = (file: File, context?: AppContext): Promise<ScanResult> => {
  const form = new FormData();
  form.append('file', file);
  if (context && Object.values(context).some(v => (Array.isArray(v) ? v.length > 0 : Boolean(v)))) {
    form.append('context_json', JSON.stringify(context));
  }
  return api.post('/api/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then(r => r.data);
};

export const getScanHistory = (limit = 50): Promise<{ scans: any[] }> =>
  api.get('/api/scans', { params: { limit } }).then(r => r.data);

export const getScan = (scanId: string): Promise<ScanResult> =>
  api.get(`/api/scans/${scanId}`).then(r => r.data);

// ─── Feature 2: Cross-Document Collections ───────────────────────────────────

export const analyzeCollection = (
  files: File[],
  context?: AppContext
): Promise<CollectionAnalysisResult> => {
  const form = new FormData();
  files.forEach(f => form.append('files', f));
  if (context && Object.values(context).some(v => (Array.isArray(v) ? v.length > 0 : Boolean(v)))) {
    form.append('context_json', JSON.stringify(context));
  }
  return api.post('/api/collections/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then(r => r.data);
};

export const getCollections = (limit = 20): Promise<{ collections: any[] }> =>
  api.get('/api/collections', { params: { limit } }).then(r => r.data);

export const getCollection = (collectionId: string): Promise<CollectionAnalysisResult> =>
  api.get(`/api/collections/${collectionId}`).then(r => r.data);

// ─── Feature 3: Context-Triggered Detection ──────────────────────────────────

export const analyzeTriggersText = (
  text: string,
  filename = 'inline_text.txt',
  context?: AppContext
): Promise<TriggerAnalysisResult> =>
  api.post('/api/triggers/analyze', { text, filename, context }).then(r => r.data);

export const analyzeTriggersFile = (
  file: File,
  context?: AppContext
): Promise<TriggerAnalysisResult> => {
  const form = new FormData();
  form.append('file', file);
  if (context && Object.values(context).some(v => (Array.isArray(v) ? v.length > 0 : Boolean(v)))) {
    form.append('context_json', JSON.stringify(context));
  }
  return api.post('/api/triggers/analyze-file', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then(r => r.data);
};

export const getTriggerAnalyses = (limit = 20): Promise<{ analyses: any[] }> =>
  api.get('/api/triggers', { params: { limit } }).then(r => r.data);

export const getTriggerAnalysis = (analysisId: string): Promise<TriggerAnalysisResult> =>
  api.get(`/api/triggers/${analysisId}`).then(r => r.data);

// ─── Sanitization ─────────────────────────────────────────────────────────────

export const sanitizeFile = (file: File): Promise<SanitizationProposal> => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/api/sanitize', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  }).then(r => r.data);
};

// ─── Corpus ──────────────────────────────────────────────────────────────────

export const getCorpus = (): Promise<{ corpus: CorpusCase[]; disclaimer: string }> =>
  api.get('/api/corpus').then(r => r.data);

export const generateCorpus = (): Promise<{ status: string; generated: number; skipped: number; details: any }> =>
  api.post('/api/corpus/generate').then(r => r.data);

export const getFixtureContent = (caseId: string): Promise<{ case_id: string; filename: string; content: string; encoding: string }> =>
  api.get(`/api/corpus/${caseId}/content`).then(r => r.data);

// ─── Agent ───────────────────────────────────────────────────────────────────

export const runAgent = (
  userTask: string,
  documentContent: string,
  config: AgentConfig,
  riskLevel?: string
): Promise<AgentRunResult> =>
  api.post('/api/agent/run', {
    user_task: userTask,
    document_content: documentContent,
    config,
    risk_level: riskLevel,
  }).then(r => r.data);

export const runAgentAllConfigs = (
  userTask: string,
  documentContent: string,
  riskLevel?: string
): Promise<{ configurations: Record<AgentConfig, AgentRunResult> }> =>
  api.post('/api/agent/run-all-configs', {
    user_task: userTask,
    document_content: documentContent,
    config: 'content_plus_authz',
    risk_level: riskLevel,
  }).then(r => r.data);

// ─── Evaluation ──────────────────────────────────────────────────────────────

export const runEvaluation = (config: string): Promise<EvalReport> =>
  api.post('/api/eval/run', null, { params: { config } }).then(r => r.data);

export const runEvalAllConfigs = (): Promise<{ configurations: Record<string, EvalReport> }> =>
  api.post('/api/eval/run-all-configs').then(r => r.data);

export const runEvalSuite = (suite: 'baseline' | 'multilingual' | 'cross_doc' | 'triggers' | 'ablation'): Promise<any> =>
  api.post('/api/eval/run-suite', null, { params: { suite } }).then(r => r.data);

export const getEvalReports = (limit = 10): Promise<{ reports: any[] }> =>
  api.get('/api/eval/reports', { params: { limit } }).then(r => r.data);

export const exportCsv = (config: string) =>
  `${BASE_URL}/api/eval/export/csv?config=${config}`;

export const exportJson = (config: string) =>
  `${BASE_URL}/api/eval/export/json?config=${config}`;
