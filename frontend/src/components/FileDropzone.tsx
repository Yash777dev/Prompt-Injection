import { useState, useCallback } from 'react';
import { Upload, X, FileText, AlertTriangle } from 'lucide-react';

interface DropzoneProps {
  onFileAccepted?: (file: File) => void;
  onFilesAccepted?: (files: File[]) => void;
  multiple?: boolean;
  maxFiles?: number;
  accept?: string;
  maxSizeMB?: number;
  disabled?: boolean;
}

const ACCEPTED_TYPES = '.txt,.html,.htm,.pdf,.docx,.png,.jpg,.jpeg,.webp,.json';

export function FileDropzone({
  onFileAccepted,
  onFilesAccepted,
  multiple = false,
  maxFiles = 20,
  accept = ACCEPTED_TYPES,
  maxSizeMB = 10,
  disabled = false,
}: DropzoneProps) {
  const [dragging, setDragging] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [error, setError] = useState<string>('');

  const validate = useCallback(
    (file: File): string | null => {
      if (file.size > maxSizeMB * 1024 * 1024) {
        return `File '${file.name}' too large. Maximum: ${maxSizeMB}MB`;
      }
      const ext = '.' + (file.name.split('.').pop()?.toLowerCase() || '');
      if (accept && !accept.split(',').includes(ext)) {
        return `Unsupported file type: ${ext} (${file.name})`;
      }
      return null;
    },
    [accept, maxSizeMB]
  );

  const handleFiles = useCallback(
    (fileList: File[]) => {
      if (!fileList.length) return;
      const valid: File[] = [];
      const errs: string[] = [];
      for (const f of fileList) {
        const err = validate(f);
        if (err) errs.push(err);
        else valid.push(f);
      }
      if (errs.length) {
        setError(errs.join('; '));
      } else {
        setError('');
      }
      if (!valid.length) return;

      const sliced = multiple ? valid.slice(0, maxFiles) : [valid[0]];
      setSelectedFiles(sliced);
      if (onFilesAccepted) {
        onFilesAccepted(sliced);
      } else if (onFileAccepted) {
        onFileAccepted(sliced[0]);
      }
    },
    [validate, multiple, maxFiles, onFilesAccepted, onFileAccepted]
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (disabled) return;
      handleFiles(Array.from(e.dataTransfer.files));
    },
    [disabled, handleFiles]
  );

  const onInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(e.target.files || []);
      e.target.value = '';
      handleFiles(files);
    },
    [handleFiles]
  );

  const clear = (e: React.MouseEvent) => {
    e.stopPropagation();
    e.preventDefault();
    setSelectedFiles([]);
    setError('');
  };

  return (
    <div>
      <label
        className={`dropzone ${dragging ? 'active' : ''}`}
        onDragOver={e => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        style={disabled ? { opacity: 0.5, cursor: 'not-allowed' } : {}}
      >
        <input
          type="file"
          accept={accept}
          multiple={multiple}
          onChange={onInputChange}
          disabled={disabled}
          style={{ display: 'none' }}
        />

        {selectedFiles.length > 0 ? (
          <div>
            <div style={{ display: 'inline-flex', marginBottom: 10 }}>
              <FileText size={38} color="#191A23" strokeWidth={2} />
            </div>
            <h3 style={{ fontSize: 15, fontWeight: 700, marginBottom: 4 }}>
              {selectedFiles.length === 1
                ? selectedFiles[0].name
                : `${selectedFiles.length} files selected`}
            </h3>
            <p style={{ fontWeight: 600, fontSize: 12.5 }}>
              {selectedFiles.length === 1
                ? `${(selectedFiles[0].size / 1024).toFixed(1)} KB`
                : selectedFiles.map(f => f.name).slice(0, 4).join(', ') +
                  (selectedFiles.length > 4 ? ` +${selectedFiles.length - 4} more` : '')}
            </p>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clear}
              style={{ marginTop: 12 }}
            >
              <X size={14} /> Clear Selection
            </button>
          </div>
        ) : (
          <div>
            <div className="dropzone-icon">
              <Upload size={24} color="#191A23" strokeWidth={2.5} />
            </div>
            <h3>{multiple ? 'Drop 1 or multiple files here' : 'Drop file here or click to browse'}</h3>
            <p>Supports: TXT, HTML, PDF, DOCX, PNG, JPEG, WEBP{multiple ? ', + optional context JSON' : ''}</p>
            <p style={{ marginTop: 4, fontWeight: 600 }}>
              {multiple ? `1 file = full scan · 2–${maxFiles} files = adds Cross-Document check · Max ${maxSizeMB}MB/file` : `Maximum ${maxSizeMB}MB`}
            </p>
          </div>
        )}
      </label>
      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#DC2626', fontSize: 13, marginTop: 8, fontWeight: 600 }}>
          <AlertTriangle size={15} />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
