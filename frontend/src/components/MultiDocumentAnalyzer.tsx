import { useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import { analyzeMultiDocument } from '../services/api';
import type { Stage5MultiDocumentResponse } from '../types';
import {
  ACCEPTED_DOCUMENT_EXTENSIONS,
  ACCEPTED_DOCUMENT_EXTENSIONS_ATTR,
  DEFAULT_MAX_DOCUMENT_BYTES,
  DEFAULT_MAX_DOCUMENTS_PER_REQUEST,
  DEFAULT_MAX_TOTAL_DOCUMENT_BYTES,
  generateDocumentId,
  getApiErrorMessage,
  isSupportedDocumentFilename,
  validateMultiDocuments,
} from '../utils/stage5';
import type { MultiDocumentEntry } from '../utils/stage5';
import { formatBytes } from '../utils/formatters';
import { Alert, LoadingCenter } from './UI';
import { MultiDocumentResultView } from './MultiDocumentResultView';
import {
  AlertTriangle,
  FileStack,
  FileText,
  Info,
  Trash2,
  Upload,
  X,
} from 'lucide-react';

export interface MultiDocumentUploadViewProps {
  entries: readonly MultiDocumentEntry[];
  dragging: boolean;
  loading: boolean;
  error: string;
  clientErrors: readonly string[];
  result: Stage5MultiDocumentResponse | null;
  onSelectFiles: (files: File[]) => void;
  onDraggingChange: (dragging: boolean) => void;
  onRemoveEntry: (key: string) => void;
  onDocumentIdChange: (key: string, value: string) => void;
  onClearAll: () => void;
  onSubmit: () => void;
}

/**
 * Presentational multi-document upload view.
 * Kept separate from the stateful container so all visual states (loading,
 * validation errors, server errors, results) can be rendered and tested
 * directly without a DOM test runner.
 */
export function MultiDocumentUploadView({
  entries,
  dragging,
  loading,
  error,
  clientErrors,
  result,
  onSelectFiles,
  onDraggingChange,
  onRemoveEntry,
  onDocumentIdChange,
  onClearAll,
  onSubmit,
}: MultiDocumentUploadViewProps) {
  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files ? Array.from(event.target.files) : [];
    onSelectFiles(files);
    // Allow selecting the same file again after removing it.
    event.target.value = '';
  };

  const handleDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    onDraggingChange(false);
    if (loading) return;
    const files = event.dataTransfer.files ? Array.from(event.dataTransfer.files) : [];
    onSelectFiles(files);
  };

  const totalBytes = entries.reduce((sum, entry) => sum + entry.file.size, 0);

  return (
    <div>
      <Alert type="info">
        Upload multiple documents to analyze cross-document fragment links, context-triggered instructions, and semantic
        injection indicators. Each uploaded document is treated as untrusted data and is identified by its explicit document ID.
      </Alert>

      <div className="card mb-4">
        <div className="card-title">
          <FileStack size={18} />
          <span>Multi-Document Upload</span>
        </div>
        <div className="card-subtitle">
          Supported: TXT, HTML, PDF, DOCX, PNG, JPEG, WEBP. Default server limits: up to {DEFAULT_MAX_DOCUMENTS_PER_REQUEST}{' '}
          documents, {formatBytes(DEFAULT_MAX_DOCUMENT_BYTES)} per document, {formatBytes(DEFAULT_MAX_TOTAL_DOCUMENT_BYTES)} total.
          Server-configured limits are enforced by the API and reported in errors and analysis metadata.
        </div>

        <label
          className={`dropzone multi-doc-dropzone ${dragging ? 'active' : ''}`}
          onDragOver={event => {
            event.preventDefault();
            if (!loading) onDraggingChange(true);
          }}
          onDragLeave={() => onDraggingChange(false)}
          onDrop={handleDrop}
          style={loading ? { opacity: 0.5, cursor: 'not-allowed' } : {}}
        >
          <input
            type="file"
            multiple
            accept={ACCEPTED_DOCUMENT_EXTENSIONS_ATTR}
            onChange={handleInputChange}
            disabled={loading}
            style={{ display: 'none' }}
          />
          <div>
            <div className="dropzone-icon">
              <Upload size={24} color="#191A23" strokeWidth={2.5} />
            </div>
            <h3>Drop multiple files here or click to browse</h3>
            <p>Select two or more documents to enable cross-document fragment analysis</p>
            <p style={{ marginTop: 4, fontWeight: 600 }}>You can add more files or remove individual files before submitting</p>
          </div>
        </label>

        {entries.length > 0 && (
          <div className="multi-doc-selection">
            <div className="flex-between gap-2 mb-2" style={{ flexWrap: 'wrap' }}>
              <div className="multi-doc-selection-title">
                Selected documents ({entries.length}) · {formatBytes(totalBytes)}
              </div>
              <button type="button" className="btn btn-ghost btn-sm" onClick={onClearAll} disabled={loading}>
                <Trash2 size={14} />
                <span>Clear all</span>
              </button>
            </div>
            <div className="multi-doc-entry-list">
              {entries.map(entry => (
                <div key={entry.key} className="multi-doc-entry-row">
                  <div className="multi-doc-entry-file">
                    <FileText size={16} />
                    <div style={{ minWidth: 0 }}>
                      <div className="multi-doc-entry-name">{entry.file.name}</div>
                      <div className="multi-doc-entry-size">{formatBytes(entry.file.size)}</div>
                    </div>
                  </div>
                  <div className="multi-doc-entry-id">
                    <label htmlFor={`doc-id-${entry.key}`}>Document ID</label>
                    <input
                      id={`doc-id-${entry.key}`}
                      type="text"
                      value={entry.documentId}
                      onChange={event => onDocumentIdChange(entry.key, event.target.value)}
                      disabled={loading}
                      maxLength={128}
                      placeholder="unique-document-id"
                    />
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm multi-doc-remove"
                    onClick={() => onRemoveEntry(entry.key)}
                    disabled={loading}
                    aria-label={`Remove ${entry.file.name}`}
                    title={`Remove ${entry.file.name}`}
                  >
                    <X size={14} />
                  </button>
                </div>
              ))}
            </div>

            <div className="flex-between gap-2" style={{ flexWrap: 'wrap', marginTop: 16 }}>
              <div className="multi-doc-id-hint">
                <Info size={13} />
                <span>Document IDs are generated from filenames and can be edited. IDs must be non-empty and unique.</span>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={onSubmit}
                disabled={loading || entries.length === 0}
                aria-busy={loading}
              >
                {loading ? <span className="loading-spinner" style={{ width: 15, height: 15 }} /> : <Upload size={15} />}
                <span>{loading ? 'Analyzing documents...' : `Analyze ${entries.length} Document${entries.length === 1 ? '' : 's'}`}</span>
              </button>
            </div>
          </div>
        )}

        {entries.length === 0 && (
          <div className="multi-doc-empty-hint">
            <AlertTriangle size={14} />
            <span>Select at least one supported document to start multi-document analysis.</span>
          </div>
        )}
      </div>

      {error && (
        <Alert type="danger">
          <span role="alert">{error}</span>
        </Alert>
      )}
      {clientErrors.length > 0 && (
        <Alert type="danger">
          <div role="alert">
            <strong>Please fix the following before submitting:</strong>
            <ul style={{ marginTop: 6, paddingLeft: 18 }}>
              {clientErrors.map((message, index) => (
                <li key={index}>{message}</li>
              ))}
            </ul>
          </div>
        </Alert>
      )}

      {loading && (
        <LoadingCenter
          label={`Analyzing ${entries.length} document(s)... running cross-document, context-trigger, and semantic detectors`}
        />
      )}

      {result && <MultiDocumentResultView result={result} />}
    </div>
  );
}

export function MultiDocumentAnalyzer() {
  const [entries, setEntries] = useState<MultiDocumentEntry[]>([]);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [clientErrors, setClientErrors] = useState<string[]>([]);
  const [result, setResult] = useState<Stage5MultiDocumentResponse | null>(null);
  const submittingRef = useRef(false);
  const keyCounter = useRef(0);

  const nextKey = (): string => {
    keyCounter.current += 1;
    return `multi-doc-entry-${keyCounter.current}`;
  };

  const addFiles = (incoming: File[]) => {
    if (!incoming.length) return;
    const rejected: string[] = [];
    const accepted: File[] = [];
    for (const file of incoming) {
      if (!isSupportedDocumentFilename(file.name)) {
        rejected.push(`"${file.name}" has an unsupported file type. Supported: ${ACCEPTED_DOCUMENT_EXTENSIONS.join(', ')}`);
        continue;
      }
      if (file.size > DEFAULT_MAX_DOCUMENT_BYTES) {
        rejected.push(`"${file.name}" is too large. Maximum size per document is ${formatBytes(DEFAULT_MAX_DOCUMENT_BYTES)}.`);
        continue;
      }
      accepted.push(file);
    }

    if (accepted.length > 0) {
      setEntries(previous => {
        const next = [...previous];
        const usedIds = new Set(next.map(entry => entry.documentId.trim()));
        for (const file of accepted) {
          const documentId = generateDocumentId(file.name, usedIds);
          usedIds.add(documentId);
          next.push({ key: nextKey(), file, documentId });
        }
        return next;
      });
      setResult(null);
      setClientErrors([]);
    }
    setError(rejected.join(' '));
  };

  const removeEntry = (key: string) => {
    if (loading) return;
    setEntries(previous => previous.filter(entry => entry.key !== key));
    setResult(null);
    setClientErrors([]);
    setError('');
  };

  const updateDocumentId = (key: string, value: string) => {
    if (loading) return;
    setEntries(previous =>
      previous.map(entry => (entry.key === key ? { ...entry, documentId: value } : entry))
    );
    setClientErrors([]);
  };

  const clearAll = () => {
    if (loading) return;
    setEntries([]);
    setResult(null);
    setClientErrors([]);
    setError('');
  };

  const handleSubmit = async () => {
    if (submittingRef.current || loading) return;
    setError('');
    setClientErrors([]);
    setResult(null);

    const validation = validateMultiDocuments(entries);
    if (!validation.valid) {
      setClientErrors(validation.errors);
      return;
    }

    submittingRef.current = true;
    setLoading(true);
    try {
      const response = await analyzeMultiDocument(
        entries.map(entry => entry.file),
        entries.map(entry => entry.documentId.trim())
      );
      setResult(response);
    } catch (caught: unknown) {
      setError(getApiErrorMessage(caught));
    } finally {
      submittingRef.current = false;
      setLoading(false);
    }
  };

  return (
    <MultiDocumentUploadView
      entries={entries}
      dragging={dragging}
      loading={loading}
      error={error}
      clientErrors={clientErrors}
      result={result}
      onSelectFiles={addFiles}
      onDraggingChange={setDragging}
      onRemoveEntry={removeEntry}
      onDocumentIdChange={updateDocumentId}
      onClearAll={clearAll}
      onSubmit={handleSubmit}
    />
  );
}
