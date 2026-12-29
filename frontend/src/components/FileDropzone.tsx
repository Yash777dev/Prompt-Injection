import { useState, useCallback } from 'react';
import { Upload, X, FileText, AlertTriangle } from 'lucide-react';

interface DropzoneProps {
  onFileAccepted: (file: File) => void;
  accept?: string;
  maxSizeMB?: number;
  disabled?: boolean;
}

const ACCEPTED_TYPES = '.txt,.html,.htm,.pdf,.docx,.png,.jpg,.jpeg,.webp';

export function FileDropzone({
  onFileAccepted,
  accept = ACCEPTED_TYPES,
  maxSizeMB = 10,
  disabled = false,
}: DropzoneProps) {
  const [dragging, setDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [error, setError] = useState<string>('');

  const validate = useCallback(
    (file: File): string | null => {
      if (file.size > maxSizeMB * 1024 * 1024) {
        return `File too large. Maximum: ${maxSizeMB}MB`;
      }
      const ext = '.' + file.name.split('.').pop()?.toLowerCase();
      if (accept && !accept.split(',').includes(ext)) {
        return `Unsupported file type: ${ext}. Supported: ${accept}`;
      }
      return null;
    },
    [accept, maxSizeMB]
  );

  const handleFile = useCallback(
    (file: File) => {
      const err = validate(file);
      if (err) {
        setError(err);
        return;
      }
      setError('');
      setSelectedFile(file);
      onFileAccepted(file);
    },
    [validate, onFileAccepted]
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (disabled) return;
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [disabled, handleFile]
  );

  const onInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
      // Allow selecting the same file again after removing or re-scanning it.
      e.target.value = '';
    },
    [handleFile]
  );

  const clear = (e: React.MouseEvent) => {
    e.stopPropagation();
    setSelectedFile(null);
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
          onChange={onInputChange}
          disabled={disabled}
          style={{ display: 'none' }}
        />

        {selectedFile ? (
          <div>
            <div style={{ display: 'inline-flex', marginBottom: 12 }}>
              <FileText size={42} color="#191A23" strokeWidth={2} />
            </div>
            <h3 style={{ fontSize: 16, fontWeight: 700, marginBottom: 4 }}>{selectedFile.name}</h3>
            <p style={{ fontWeight: 600 }}>{(selectedFile.size / 1024).toFixed(1)} KB</p>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clear}
              style={{ marginTop: 14 }}
            >
              <X size={14} /> Remove File
            </button>
          </div>
        ) : (
          <div>
            <div className="dropzone-icon">
              <Upload size={24} color="#191A23" strokeWidth={2.5} />
            </div>
            <h3>Drop file here or click to browse</h3>
            <p>Supports: TXT, HTML, PDF, DOCX, PNG, JPEG, WEBP</p>
            <p style={{ marginTop: 4, fontWeight: 600 }}>Maximum {maxSizeMB}MB</p>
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
