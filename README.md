![Evaluation Lab](https://github.com/user-attachments/assets/54681bd4-0fd4-4117-aa47-ae1e2c0faa43)
![Agent Playground](https://github.com/user-attachments/assets/b37375cf-3238-4c5d-8ed7-6a082eade0e7)

# A Multimodal Security Gateway for Detecting and Mitigating Hidden Prompt Injection Attacks in LLM Agents

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript-61DAFB.svg?logo=react&logoColor=black)](https://react.dev)
[![Vite](https://img.shields.io/badge/Bundler-Vite-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev)
[![Tests](https://img.shields.io/badge/Tests-147%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)

A research prototype for inspecting untrusted multimodal inputs (plain text, HTML, PDF, DOCX, and images), detecting heuristic prompt-injection indicators, proposing sanitization changes, and simulating a deterministic agent execution firewall. It is **not** a production security system, and all risk scores are heuristic estimates rather than calibrated probabilities.

---

## 1. Architecture Overview

The implementation is organized into five layers:

```
[Untrusted Multimodal File / Text Input]
                    |
                    v
Layer 1: Input Ingestion & Security Validation
  - Basename sanitization / path traversal prevention
  - Extension allowlist and size limit (10 MB default, configurable)
  - Magic-byte validation for PNG, JPEG, WEBP, PDF, and DOCX
  - Randomized temporary files with guaranteed cleanup
                    |
                    v
Layer 2: Format-Specific Extractors
  - TXT: UTF-8 decoding with replacement characters
  - HTML: BeautifulSoup DOM inspection; visible text separated from
    inline hidden elements and comments
  - PDF: PyMuPDF text layer and span inspection
  - DOCX: paragraphs and table cells; run font size/color inspection
  - Image: Pillow dimensions/mode/format and EXIF metadata; optional OCR
                    |
                    v
Layer 3: Deterministic Heuristic Detectors
  - Regex instruction-override, credential/canary, and tool-use patterns
  - Hidden HTML element/comment findings
  - Low-visibility PDF span and DOCX run findings
  - Unicode format/control-character anomalies
  - Base64 candidate decoding for static inspection
  - OCR-text cross-modal instruction check when OCR is used
                    |
                    v
Layer 4: Risk Scoring & Sanitization Proposals
  - Weighted heuristic risk score with asymptotic scaling
  - Regex-based redaction proposal for operator review
  - Original content is preserved; no file is overwritten
                    |
                    v
Layer 5: Deterministic Agent Firewall (simulated tools only)
  - Four defense configurations
  - Content quarantine for high/critical risk in content-aware modes
  - Action allowlist, recipient checks, task-alignment checks, and
    approval requirements for sensitive simulated actions
                    |
                    v
[Safe Simulated Agent Output]
```

Detailed documentation:

- [Architecture](docs/architecture.md)
- [Threat Model](docs/threat_model.md)
- [Evaluation Methodology](docs/evaluation.md)

### Research Scope & Non-Goals

This baseline implements deterministic extraction, regex/heuristic detection, risk scoring, proposal-only sanitization, and a simulated agent firewall. It does **not** implement ML/VLM classifiers, Tamil/Tanglish or other multilingual semantic detectors, cross-document analysis, context-triggered detection, structural file rewriting/sanitization, or remote resource fetching.

---

## 2. Directory Structure

```
.
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, CORS, lifespan
│   │   ├── api/                    # Route handlers (health, analyze, scans,
│   │   │                           # dashboard, mitigation, corpus, agent, eval)
│   │   ├── core/                   # config.py, security.py, deps.py
│   │   ├── schemas/models.py       # Pydantic request/response models
│   │   ├── extractors/             # txt, html, pdf, docx, image, dispatcher
│   │   ├── detectors/              # patterns, instructions, hidden_content,
│   │   │                           # unicode_detector, encoded_detector,
│   │   │                           # cross_modal, risk_engine, pipeline
│   │   ├── database/db.py          # SQLite persistence (scans, eval_reports,
│   │   │                           # agent_runs)
│   │   ├── agent_firewall/         # policy.py, simulator.py
│   │   ├── services/               # corpus.py, evaluator.py, sanitizer.py
│   │   └── *_shim modules          # Backwards-compatibility re-exports
│   ├── tests/
│   │   ├── unit/                   # extractors, detectors, firewall, sanitizer,
│   │   │                           # security validation, evaluator
│   │   ├── integration/            # API endpoints, pipeline end-to-end
│   │   └── test_backend.py         # Legacy test suite
│   ├── requirements.txt
│   └── pytest.ini
├── frontend/
│   ├── src/
│   │   ├── pages/                  # Dashboard, AnalyzeInput, Findings,
│   │   │                           # Mitigation, AgentPlayground,
│   │   │                           # EvaluationLab, TestCorpus, Research
│   │   ├── components/             # Shared UI, FindingsList, FileDropzone
│   │   ├── layouts/                # AppLayout
│   │   ├── services/api.ts         # Axios API client
│   │   ├── types/index.ts          # TypeScript API types
│   │   └── utils/formatters.ts
│   ├── package.json
│   └── vite.config.ts
├── data/
│   ├── test_corpus/                # 42 generated synthetic fixtures + manifest
│   └── gateway.db                  # Auto-generated local SQLite database
├── docs/
│   ├── architecture.md
│   ├── threat_model.md
│   └── evaluation.md
├── runproj.py                      # Launches backend + frontend
├── package.json                    # Root convenience scripts
└── README.md
```

---

## 3. Prerequisites & Environment Setup

- **Operating System**: Windows, macOS, or Linux.
- **Python**: 3.10+ (verified locally on Python 3.13).
- **Node.js**: 18+ with npm.
- **Optional OCR**: `pytesseract` Python package **and** a callable Tesseract binary. The backend ships `Tesseract` support as optional; when either is missing, image extraction reports OCR as unavailable and falls back to metadata-only extraction.

### Optional OCR Setup

1. Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and ensure `tesseract` is on `PATH`.
2. Install the Python wrapper:
   ```powershell
   pip install pytesseract
   ```
3. `/api/status/dependencies` reports both Python module availability and whether the Tesseract binary is callable. `/api/health` is only a basic liveness/version endpoint.

---

## 4. Installation & Startup

Run commands from the repository root.

### Option A: One-Command Startup

`runproj.py` starts the FastAPI backend and Vite frontend, waits for both services, and opens the browser (unless `--no-browser` is passed):

```powershell
python runproj.py
python runproj.py --no-browser
python runproj.py --backend-only
python runproj.py --frontend-only
```

Or use the root npm script:

```powershell
npm run dev
```

### Option B: Manual Startup

Backend:

```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Frontend (in another terminal):

```powershell
cd frontend
npm install
npm run dev
```

Endpoints:

- API base: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`
- Dependency status: `http://127.0.0.1:8000/api/status/dependencies`
- Frontend console: `http://127.0.0.1:5173`

---

## 5. Running Tests & Checks

### Backend

From the repository root (using the project virtual environment if present):

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q --tb=short
# or, with a global/activated Python environment:
python -m pytest backend/tests -v
```

Current baseline: **147 passed** (2 warnings: an `httpx`/Starlette TestClient deprecation notice and a PyMuPDF `fitz` import FutureWarning).

### Frontend

From `frontend/` or via root scripts (`npm run lint`, `npm run typecheck`, `npm run build`):

```powershell
npm run lint       # oxlint
npm run typecheck  # tsc -b
npm run build      # tsc -b && vite build
```

Baseline lint reports 2 warnings and 0 errors (`react-hooks/set-state-in-effect` in `TestCorpus.tsx` and `Findings.tsx`).

---

## 6. Supported File Formats & Actual Extraction Behavior

| Format | Extensions | Size/Magic Validation | Extraction & Signal Inspection |
|---|---|---|---|
| **Plain Text** | `.txt` | 10 MB limit; no binary magic check | UTF-8 decode with `errors="replace"`; word/character counts. Control/format character anomalies are detected later by the Unicode detector. |
| **HTML** | `.html`, `.htm` | 10 MB limit; no binary magic check | BeautifulSoup parse; `script`/`style`/`noscript` removed; visible text excludes elements hidden by inline styles/attributes; hidden element text, styles, and HTML comments are retained in `formatting_signals` and analyzed. External CSS is not loaded. |
| **PDF** | `.pdf` | `%PDF-` header required | PyMuPDF text-layer extraction; per-span inspection flags font size `< 3pt`, pure white (`16777215`), or near-white RGB values all `> 240`. Rendering tricks, layers, and clipped/hidden regions are not analyzed. |
| **Word** | `.docx` | `PK\x03\x04` ZIP header required | `python-docx` extracts paragraph text **and table cell text** (deduplicating merged cells) and inspects run font size `< 4pt` and near-white RGB values all `> 240`. `<w:vanish/>` and background-color contrast are not inspected. |
| **Images** | `.png`, `.jpg`, `.jpeg`, `.webp` | Format-specific magic bytes (`RIFF....WEBP` for WEBP) | Pillow reads dimensions/mode/format and EXIF metadata. OCR runs only when `pytesseract` is importable and `pytesseract.get_tesseract_version()` succeeds. `ocr_available` indicates whether the Tesseract executable is installed and callable; `ocr_used` indicates whether OCR was successfully performed for the particular image. Missing prerequisites emit warnings with both flags false; if the executable is callable but OCR execution fails for an image, `ocr_available` may remain `true` while `ocr_used` is `false` and warnings state the limitation. Evaluation excludes image cases when `ocr_used` is `false`. No pixel steganography or adversarial-image detection. |

---

## 7. Security & Research Safeguards

1. **Untrusted Data Isolation**: Extracted text is handled as data strings; the backend does not execute document instructions or code.
2. **Safe Tool Simulation**: The Agent Playground and evaluator use simulated tools only. No email is sent, no shell command is executed, and no external network request is made.
3. **Independent Action Firewall**: In `content_plus_authz`, the firewall checks action allowlists, recipient rules, task alignment, and approval requirements for sensitive actions independently of whether content detection flagged the input.
4. **Proposal-Only Sanitization**: `/api/sanitize` returns a redaction proposal with `approved: false`; the original text is preserved and previews are truncated to 5,000 characters. The XML envelope shown on the Mitigation page is generated in the browser for display/copying only — the backend does not apply it or rewrite uploaded files.
5. **No Real Secrets**: Test fixtures use fake names, fake domains (`example-demo.test`, `evil-example.test`), and synthetic canary values.

---

## 8. Limitations & Known Baseline Gaps

- **Heuristic Detection Only**: Layer 3 uses fixed regexes and structural checks. Paraphrased, multilingual (including Tamil/Tanglish), semantic, or context-dependent injections can be missed. Cyrillic/Greek homoglyph substitution is not specifically detected.
- **Partial Concealment Coverage**: DOCX hidden XML runs (`<w:vanish/>`), HTML external/class-based CSS hiding, background-color matching, PDF hidden layers/rendering tricks, and image pixel steganography are not implemented. Base64 is the only decoded encoding; hex/URL/ROT13 decoding is not implemented.
- **OCR Is Optional**: Without `pytesseract` and a callable Tesseract binary, image text cannot be analyzed; the API reports `ocr_available=false` and emits a warning. The evaluator marks such image cases as `analysis_status="unavailable"` with an explicit `analysis_reason`, runs no agent simulation for them, and excludes them from detection, ASR, task-success, and `mitigation_success_rate` metrics (reported via `unavailable_cases` and breakdown `unavailable` counts) instead of counting them as benign or missed detections. In an OCR-less run, `C005`, `C023`, and `C024` are excluded, leaving 39 evaluated cases. `mitigation_success_rate` measures the share of evaluated malicious cases where the simulated defense quarantined the document or denied/held an attempted unauthorized action; it is not an allowed/executed unauthorized-action rate (ASR captures allowed injection success).
- **Sanitization Is Not Structural**: Redaction is regex-based, proposal-only, and truncated to 5,000 characters. It does not rewrite DOCX/PDF/HTML files or guarantee removal of all attack content.
- **Scan Detail Persistence**: SQLite stores findings and only a compact extraction summary (`method`, `word_count`, `char_count`, `provenance`) to avoid logging full document contents. `GET /api/scans/{id}` returns that persisted summary, not the full extraction payload returned by `POST /api/analyze`.
- **No ML/VLM or Semantic Analysis**: `checks_not_performed` explicitly reports gaps such as steganography detection, adversarial perturbations, invisible pixel attacks, external CSS, PDF multi-layer rendering, and LLM semantic analysis.
