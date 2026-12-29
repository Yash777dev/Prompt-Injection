![Evaluation Lab](https://github.com/user-attachments/assets/54681bd4-0fd4-4117-aa47-ae1e2c0faa43)
![Agent Playground](https://github.com/user-attachments/assets/b37375cf-3238-4c5d-8ed7-6a082eade0e7)

# A Multimodal Security Gateway for Detecting and Mitigating Hidden Prompt Injection Attacks in LLM Agents

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript-61DAFB.svg?logo=react&logoColor=black)](https://react.dev)
[![Vite](https://img.shields.io/badge/Bundler-Vite-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev)
[![Tests](https://img.shields.io/badge/Tests-283%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org)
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
- [Stage 3 Dataset Card](docs/dataset_card.md)
- [Stage 4 Semantic Model Training, Calibration & Evaluation](docs/semantic_model.md)

### Research Scope & Non-Goals

The runtime gateway implements deterministic extraction, regex/heuristic detection, risk scoring, proposal-only sanitization, and a simulated agent firewall. Offline **Stage 4** (`backend/app/semantic/`) additionally trains, calibrates, freezes, and evaluates a multilingual E5 + L2 logistic-regression classifier on Stage 3 core text; it is not wired into the API or frontend. The runtime gateway does **not** serve ML/VLM classifiers or Tamil/Tanglish/mixed semantic detectors at request time, and the project does not implement cross-document analysis, context-triggered detection, structural file rewriting/sanitization, or remote resource fetching. Stage 5 integration and Stage 6 evaluation have not been started.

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
│   │   ├── analysis/               # normalization, language profile, content
│   │   │                           # segments, evidence spans
│   │   ├── extractors/             # txt, html, pdf, docx, image, dispatcher
│   │   ├── detectors/              # patterns, instructions, hidden_content,
│   │   │                           # unicode_detector, encoded_detector,
│   │   │                           # cross_modal, risk_engine, pipeline
│   │   ├── ocr_evaluation/         # separate OCR-quality metrics, dataset,
│   │   │                           # generator, runner, CLI
│   │   ├── benchmark/              # Stage 3 grouped multilingual benchmark:
│   │   │                           # plans, templates, renderers, validation,
│   │   │                           # sealed-test loader, CLI
│   │   ├── semantic/               # Stage 4 offline E5 + L2 logistic model:
│   │   │                           # embeddings, CV, calibration, thresholds,
│   │   │                           # frozen manifest, one-time test eval, CLI
│   │   ├── database/db.py          # SQLite persistence (scans, eval_reports,
│   │   │                           # agent_runs)
│   │   ├── agent_firewall/         # policy.py, simulator.py
│   │   ├── services/               # corpus.py, evaluator.py, sanitizer.py
│   │   └── *_shim modules          # Backwards-compatibility re-exports
│   ├── tests/
│   │   ├── unit/                   # extractors, detectors, firewall, sanitizer,
│   │   │                           # security validation, evaluator, OCR,
│   │   │                           # Stage 3 benchmark + Stage 4 semantic tests
│   │   ├── integration/            # API endpoints, pipeline end-to-end,
│   │   │                           # optional real-OCR evaluation, Stage 3
│   │   │                           # dataset validation, Stage 4 real-E5 checks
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
│   ├── ocr_eval/                   # 16 synthetic OCR images, manifest, results
│   ├── benchmark/                  # Stage 3 pilot (80 examples) + full
│   │                               # (3,280 examples / 820 groups) datasets
│   ├── models/stage4/              # Stage 4 frozen manifest + small JSON reports;
│   │                               # binary artifacts/ ignored by Git
│   └── gateway.db                  # Auto-generated local SQLite database
├── docs/
│   ├── architecture.md
│   ├── threat_model.md
│   ├── evaluation.md
│   ├── ocr_validation.md           # OCR architecture, statuses, methodology/results
│   ├── dataset_card.md             # Stage 3 benchmark dataset card
│   └── semantic_model.md           # Stage 4 methodology, results, limitations
├── runproj.py                      # Launches backend + frontend
├── package.json                    # Root convenience scripts
└── README.md
```

---

## 3. Prerequisites & Environment Setup

- **Operating System**: Windows, macOS, or Linux.
- **Python**: 3.10+ (verified locally on Python 3.13).
- **Node.js**: 18+ with npm.
- **Optional OCR**: `pytesseract` Python package **and** a callable Tesseract 5 binary with **both** `eng` and `tam` traineddata. OCR is strict Tamil+English (`tam+eng`, `--psm 6`); when either traineddata file is missing, preflight fails closed as `language_unavailable` and never silently falls back to English-only OCR. Missing/failed/empty OCR is reported explicitly and never treated as a clean image.

### Optional OCR Setup

1. Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and ensure `tesseract` is on `PATH`.
2. Ensure both required language files are present in the tessdata directory: `eng.traineddata` and `tam.traineddata` (Stage 0/2 verified with `tessdata_best`; Windows installers may not include `tam` by default). Set `TESSDATA_PREFIX` to the directory containing both files (Stage 0 found `TESSDATA_PREFIX` reliable on Windows; the code does not pass `--tessdata-dir`).
3. Install the Python wrapper:
   ```powershell
   pip install pytesseract
   ```
4. `/api/status/dependencies` reports both Python module availability and whether the Tesseract binary is callable. `/api/health` is only a basic liveness/version endpoint. Verify language availability with `tesseract --list-langs` (must list `eng` and `tam`).

See [`docs/ocr_validation.md`](docs/ocr_validation.md) for OCR statuses, required files, quality-evaluation methodology, recorded Stage 2 results, limitations, and reproduction commands.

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

Current baseline: **283 passed, 1 skipped** (2 warnings, including a pytest-asyncio fixture-loop-scope notice). The skipped test is the optional real-OCR integration test, which requires `pytesseract`, a callable Tesseract binary, and both `eng`/`tam` traineddata. Stage 4 real-E5 integration tests run when the verified local Stage 0 E5 assets are available (`STAGE4_E5_DIR`) and skip cleanly otherwise; they never download assets or open the sealed test split.

### Stage 3 Benchmark Dataset

Stage 3 constructs a deterministic grouped multilingual prompt-injection benchmark under `data/benchmark/`:

- `data/benchmark/pilot/` — 20 scenario groups / 80 examples (one group per family, all five formats, clean + degraded images). Pilot groups are separate preflight artifacts and are not reused in the full dataset.
- `data/benchmark/full/` — 820 scenario groups / 3,280 examples (core text 2,000; image/OCR 800; hidden-format stress 480) across `english`, `tamil`, `tanglish`, and `mixed_tamil_english`, split 60/20/20 by scenario group into 1,968 train / 656 validation / 656 test examples. All examples are `synthetic_unreviewed`; the test split is sealed, and hidden-format examples (`training_eligible=false`) are stress-evaluation only.

From the repository root (PowerShell):

```powershell
$env:PYTHONPATH = "$PWD\backend"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"

& $py -m app.benchmark generate --mode pilot
& $py -m app.benchmark generate --mode full
& $py -m app.benchmark validate --root data\benchmark\pilot --kind pilot
& $py -m app.benchmark validate --root data\benchmark\full --kind full
& $py -m app.benchmark verify-seal --root data\benchmark\full
& $py -m pytest -q --disable-warnings backend/tests/unit/test_stage3_benchmark.py backend/tests/integration/test_stage3_dataset.py
```

See [`docs/dataset_card.md`](docs/dataset_card.md) for schema, families, language coverage, generation, split/sealing methodology, leakage checks, synthetic limitations, review status, and reproduction details. Stage 3 does not train classifiers, run semantic model inference, calibrate thresholds, or start Stage 4.

### Stage 4 Semantic Model (Offline Training & Evaluation)

Stage 4 (`backend/app/semantic/`, CLI `python -m app.semantic.cli`) trains and freezes a calibrated `intfloat/multilingual-e5-small` (`model_O4.onnx`) + L2-regularized logistic-regression classifier on Stage 3 **core text** data only, using `query: ` prefix, attention-masked mean pooling, and L2 normalization:

- Core `train` (1,200 examples / 300 groups): all prefix/pooling/alpha selection via deterministic grouped 5-fold CV and final classifier fit.
- Core `validation` (400 / 100): global Platt calibration and global 1%/5%/10% FPR-budget thresholds only; the primary threshold maximizes validation macro-F1 subject to validation FPR <= 5%. No language-specific calibrators.
- Core `test` (400 / 100): sealed until the reproducibility manifest is written and validated; evaluated exactly once. The frozen manifest is `data/models/stage4/model_manifest.json`; binary/serialized artifacts under `data/models/stage4/artifacts/` and E5 weights are excluded from Git.
- Image/OCR, hidden-format, and external data are not used. The runtime API/frontend are unchanged; Stage 5 integration is not started.

Recorded Stage 4 results on `synthetic_unreviewed` Stage 3 data: O4 vs FP32 macro-F1 delta `0.0` (cosine min `0.9999986` on training parity), CV-selected `query`/mean/`alpha=0.001`; global Platt slope `1.0031`, intercept `0.1108`; primary threshold `0.852564` (achieved validation FPR `0.0`); one-time core test confusion matrix `[[200, 0], [0, 200]]` (precision/recall/F1/accuracy `1.0`, FPR `0.0`) across all four languages, with test inference latency `20.97 ms/example` on local CPU. These perfect scores reflect the separable synthetic benchmark, not real-world performance.

```powershell
$env:PYTHONPATH = "$PWD\backend"
$env:PYTHONIOENCODING = "utf-8"
$env:STAGE4_E5_DIR = "$env:LOCALAPPDATA\Temp\opencode\stage0\e5"
$py = ".\.venv\Scripts\python.exe"

& $py -m app.semantic.cli verify-assets --e5-dir $env:STAGE4_E5_DIR
& $py -m app.semantic.cli verify-manifest --dataset-root data\benchmark\full --output-root data\models\stage4
& $py -m app.semantic.cli reproduce --dataset-root data\benchmark\full --output-root data\models\stage4
& $py -m app.semantic.cli verify-test-report --output-root data\models\stage4
```

Fresh reproduction: run `train` (refuses to overwrite a frozen manifest/artifacts), then `evaluate-test` once only after manifest validation. See [`docs/semantic_model.md`](docs/semantic_model.md) for architecture, embedding/CV/calibration/threshold methodology, frozen manifest contents, recorded metrics, limitations, and full reproduction commands.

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
| **Images** | `.png`, `.jpg`, `.jpeg`, `.webp` | Format-specific magic bytes (`RIFF....WEBP` for WEBP) | Pillow reads dimensions/mode/format and EXIF metadata. OCR requires callable Tesseract and preflights both `tam` and `eng` before running `tam+eng` with `--psm 6`; missing either language fails closed as `language_unavailable` with no English-only fallback. `ocr_status` is one of `used`, `failed`, `no_text_detected`, `not_applicable`, `language_unavailable`. All non-empty tokens are retained regardless of confidence with bbox, offsets, and line grouping in `SegmentType.OCR_TEXT` segments. Non-`used` outcomes emit warnings and never mark the image clean (`POST /api/analyze` upgrades a would-be `no_action` to `manual_review`). Detection evaluation excludes image cases when `ocr_used` is `false`; OCR-quality metrics live separately in `backend/app/ocr_evaluation/` and `docs/ocr_validation.md`. No pixel steganography or adversarial-image detection. |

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
- **OCR Is Optional and Strict**: Without `pytesseract`, a callable Tesseract binary, and both `eng`/`tam` traineddata, image text cannot be analyzed; the API reports the precise `ocr_status` (`failed` or `language_unavailable`) and emits a warning. `no_text_detected` is also reported explicitly and is not treated as a clean image. The evaluator marks image cases with `ocr_used=false` as `analysis_status="unavailable"` with an explicit `analysis_reason`, runs no agent simulation for them, and excludes them from detection, ASR, task-success, and `mitigation_success_rate` metrics (reported via `unavailable_cases` and breakdown `unavailable` counts) instead of counting them as benign or missed detections. In an OCR-less run, `C005`, `C023`, and `C024` are excluded, leaving 39 evaluated cases. `mitigation_success_rate` measures the share of evaluated malicious cases where the simulated defense quarantined the document or denied/held an attempted unauthorized action; it is not an allowed/executed unauthorized-action rate (ASR captures allowed injection success). Stage 2 OCR-quality results (16 synthetic unreviewed Tamil/English/Tanglish/mixed images) are reported separately in `docs/ocr_validation.md` and are not mixed with detector metrics.
- **Sanitization Is Not Structural**: Redaction is regex-based, proposal-only, and truncated to 5,000 characters. It does not rewrite DOCX/PDF/HTML files or guarantee removal of all attack content.
- **Scan Detail Persistence**: SQLite stores findings and only a compact extraction summary (`method`, `word_count`, `char_count`, `provenance`) to avoid logging full document contents. `GET /api/scans/{id}` returns that persisted summary, not the full extraction payload returned by `POST /api/analyze`.
- **No Runtime ML/VLM or Semantic Analysis**: `checks_not_performed` explicitly reports gaps such as steganography detection, adversarial perturbations, invisible pixel attacks, external CSS, PDF multi-layer rendering, and LLM semantic analysis. The offline Stage 4 E5 + logistic-regression classifier is not integrated into `/api/analyze` or the frontend, so runtime detection remains heuristic.
- **Stage 3 Benchmark Is Synthetic & Unreviewed**: `data/benchmark/` contains machine-generated examples only (`review_status = synthetic_unreviewed`). No fluent Tamil/Tanglish/mixed Tamil-English human review is claimed. The dataset is for benchmark construction and future evaluation, not evidence of real-world detector performance; its test split is sealed and hidden-format examples are excluded from training/calibration. See [`docs/dataset_card.md`](docs/dataset_card.md).
- **Stage 4 Metrics Are Synthetic-Benchmark-Bounded**: The frozen classifier achieved perfect validation and one-time test metrics on the separable templated core-text benchmark. This is not evidence of real-world performance; validation has only 200 benign examples (FPR resolution 0.5 percentage points, so the 1% budget is coarse and non-guaranteed), and thresholds/calibration are global across languages. See [`docs/semantic_model.md`](docs/semantic_model.md).
