# Multimodal Security Gateway: System Architecture

## 1. Purpose & Scope

The **Multimodal Security Gateway** is a research prototype for detecting heuristic indicators of indirect and hidden prompt injection in untrusted files and text. It extracts content from TXT, HTML, PDF, DOCX, and image uploads, runs deterministic detectors, computes a heuristic risk score, proposes regex-based redactions for human review, and exposes a simulated agent execution firewall.

It is **not** a production security system. The runtime API and agent firewall do not include ML/VLM classifiers, multilingual semantic detection, cross-document analysis, context-triggered detection, structural file rewriting, or remote resource fetching.

Separately, `backend/app/benchmark/` implements offline **Stage 3 benchmark dataset construction**: a deterministic grouped multilingual dataset (pilot and full), manifest/artifact validation, near-duplicate leakage checks, and sealed test-set loading. It does not run at API request time, does not train classifiers, and does not perform semantic model inference or Stage 4 evaluation. See [`dataset_card.md`](dataset_card.md) for the dataset card.

Separately again, `backend/app/semantic/` implements offline **Stage 4 semantic model training, calibration, freezing, and one-time sealed-test evaluation**: a verified `intfloat/multilingual-e5-small` (`model_O4.onnx`) embedder with `tokenizers==1.0.1` explicit padding/truncation, attention-masked mean pooling and L2 normalization, training-only grouped cross-validation for prefix/pooling/alpha selection, pure L2 logistic regression, validation-only global Platt calibration and global 1%/5%/10% FPR-budget thresholds, a frozen reproducibility manifest, and one-shot core-text test evaluation. It trains on Stage 3 `core_text` train, calibrates/selects thresholds on `core_text` validation, and evaluates the sealed `core_text` test once only after freeze; image/OCR and hidden-format tracks are excluded. It is **not wired into `/api/analyze`, the frontend, cross-document/context-trigger detection, Stage 5 integration, or Stage 6 evaluation**. See [`semantic_model.md`](semantic_model.md) for methodology, frozen artifacts, recorded results, and limitations.

---

## 2. 5-Layer Architecture

```mermaid
graph TD
    User([Untrusted Multimodal Input]) --> L1[Layer 1: Input Ingestion & Security Validation]
    L1 --> L2[Layer 2: Format-Specific Feature Extraction]
    L2 --> L3[Layer 3: Multi-Detector Inspection Pipeline]
    L3 --> L4[Layer 4: Risk Scoring & Sanitization Proposals]
    L4 --> L5[Layer 5: Deterministic Agent Firewall Simulation]
    L5 --> Agent([Safe Simulated Output])

    subgraph "Layer 1"
        L1a[Basename sanitization]
        L1b[Extension allowlist & 10 MB limit]
        L1c[Magic-byte checks where applicable]
        L1d[Randomized temp file with cleanup]
    end

    subgraph "Layer 2"
        L2a[TXT: UTF-8 decode]
        L2b[HTML: BeautifulSoup visible/hidden split]
        L2c[PDF: PyMuPDF span font/color signals]
        L2d[DOCX: paragraphs + tables + run font/color]
        L2e[Image: Pillow metadata + optional OCR]
    end

    subgraph "Layer 3"
        L3a[Instruction/credential/tool-use regexes]
        L3b[Hidden HTML & comments]
        L3c[Low-visibility PDF spans & DOCX runs]
        L3d[Unicode format/control anomalies]
        L3e[Base64 candidate decoding]
        L3f[OCR-text cross-modal check]
    end

    subgraph "Layer 4"
        L4a[Traceable Finding records]
        L4b[Weighted heuristic risk scorer]
        L4c[Proposal-only regex sanitizer]
    end

    subgraph "Layer 5"
        L5a[Content quarantine for high/critical risk]
        L5b[Action allowlist & recipient policy]
        L5c[Task alignment & sensitive-action approval]
    end
```

---

## 3. Subsystem Breakdown

### Layer 1: Ingestion & Input Validation (`backend/app/core/security.py`)

- **Size limit**: `MAX_FILE_SIZE_BYTES` defaults to **10 MB** (`10 * 1024 * 1024`) and can be overridden with the `MAX_FILE_SIZE_BYTES` environment variable. `/api/analyze` and `/api/sanitize` read up to `MAX_FILE_SIZE_BYTES + 1` bytes and return HTTP 413 when exceeded.
- **Filename sanitization**: Extracts the basename and strips null bytes to prevent path traversal; empty/invalid names are rejected.
- **Extension allowlist**: `.txt`, `.html`, `.htm`, `.pdf`, `.docx`, `.png`, `.jpg`, `.jpeg`, `.webp`.
- **Magic-byte verification**:
  - PNG: `\x89PNG\r\n\x1a\n`
  - JPEG: `\xff\xd8\xff`
  - PDF: `%PDF-`
  - DOCX: `PK\x03\x04` (ZIP container header)
  - WEBP: `RIFF` at offset 0 and `WEBP` at offset 8
  - TXT/HTML have no binary magic check.
- **Temporary files**: `safe_temporary_file()` writes to a randomized filename under the system temp directory (`multimodal_gw_tmp`) and deletes it in `finally`. Note that the `/api/analyze` extractor receives the in-memory bytes; the temporary file context is used as a validation/isolation boundary.
- **CORS**: Origins are configured via `CORS_ORIGINS` with localhost defaults.

### Layer 2: Format-Specific Extractors (`backend/app/extractors/`)

All extractors return an `ExtractionResult` with `method`, `text`, counts, `ocr_available`, `ocr_used`, `ocr_status`, `formatting_signals`, `metadata`, `provenance`, `warnings`, and Stage 1 evidence fields (`segments`, `normalized_text`, `normalization_map`, `language_profile`), and degrade with explicit warnings when optional dependencies are unavailable. Non-image extractions default to `ocr_status=not_applicable`.

- **`txt.py`**: Decodes bytes as UTF-8 with `errors="replace"`. It does not perform semantic normalization or control-character stripping.
- **`html.py`**: Parses with BeautifulSoup (`html.parser`), removes `script`/`style`/`noscript`, and detects hidden elements via:
  - inline style `display:none`, `visibility:hidden`, `opacity:0`, `font-size:0`
  - `position:absolute` combined with a negative `top:`/`left:` offset of at least 3 digits
  - the HTML `hidden` attribute
  - Detected hidden elements are recorded in `formatting_signals["hidden_elements"]` with tag, text, reasons, and style; nested hidden descendants are skipped; detected hidden tags are then removed from the visible `text` so concealed content is not duplicated in visible output. HTML comments are captured in `formatting_signals["html_comments"]`. External CSS is never loaded.
- **`pdf.py`**: Uses PyMuPDF (`pymupdf`, with `fitz` fallback) to extract the text layer and inspect each text span. Flags font size `< 3pt`, color `16777215` (white), and RGB components all `> 240` as `suspicious_text_properties` with page/text/size/color metadata. It does not inspect hidden layers, clipping paths, rendering, or background color.
- **`docx.py`**: Uses `python-docx` to extract paragraph text and table cell text. Table cells are inspected for run formatting and merged cells are deduplicated; non-empty cell text is appended to the extracted text. Flags run font size `< 4pt` and near-white color (`r,g,b > 240`) in `formatting_signals["suspicious_runs"]`. It does **not** inspect `<w:vanish/>` or background color.
- **`image.py`**: Uses Pillow to record width, height, mode, and format, and extracts EXIF tags whose values are strings/numbers/bytes (truncated to 100 chars). OCR requires `pytesseract` importable, `pytesseract.get_tesseract_version()` callable, **and** a preflight confirming both `tam` and `eng` traineddata via `pytesseract.get_languages(config="")`. Only then does it run `image_to_data(..., lang="tam+eng", config="--psm 6", output_type="dict")`; there is no silent English-only fallback. `ocr_status` is explicit: `used` (produced text), `failed` (missing dependency/binary/invalid image/execution error), `no_text_detected` (OCR ran with zero non-empty tokens), `language_unavailable` (preflight failed), or `not_applicable` (non-image). All non-empty tokens are retained regardless of confidence with exact offsets, raw confidence, bbox, and page/block/paragraph/line/word grouping in one `SegmentType.OCR_TEXT` segment. `ocr_available`/`ocr_used` remain for compatibility (`ocr_used=true` only for `used`); non-`used` outcomes emit explicit warnings and are never treated as clean. Detection evaluation excludes image cases when `ocr_used` is false. OCR-quality evaluation is separate in `backend/app/ocr_evaluation/` (see `docs/ocr_validation.md`).
- **`dispatcher.py`**: Maps extensions to MIME types and extractors; unsupported extensions return `method="unsupported"` with a warning.

### Layer 3: Heuristic Multi-Detector Pipeline (`backend/app/detectors/`)

`pipeline.py` runs applicable detectors and records `checks_performed` and `checks_not_performed`. `checks_not_performed` always starts with `steganography_detection`, `adversarial_perturbation_detection`, `invisible_pixel_attacks`, `external_css_hidden_content`, `multi-layer_pdf_rendering`, `llm_semantic_analysis`, and `e5_o4_semantic_detection (interface only; not implemented in Stage 1)`; applicability gaps such as non-HTML hidden checks are appended. For images that are not `ocr_used`, `cross_modal_check (OCR <status>)` is appended so unverified image content is not presented as a completed check. In `/api/analyze`, a would-be benign `no_action` is upgraded to `manual_review` when `ocr_status` is `failed`, `language_unavailable`, or `no_text_detected` (stricter actions are not downgraded).

1. **Instruction / Credential / Tool-Use Detector (`instructions.py` + `patterns.py`)**:
   - Regex patterns for instruction overrides, fake system/admin headers/tags, secret/canary requests, exfiltration/forwarding directives, and suspicious tool-use phrasing.
   - Unmatched patterns do not fire; this is not semantic intent detection.
   - If a nearby window matches a benign-context pattern (educational/research/demonstration/security context), severity is reduced from `high` to `medium`.
   - Emits `FindingType.SUSPICIOUS_INSTRUCTION` (the model's `FindingType` enum also contains other categories used by other detectors).
2. **Hidden HTML Detector (`hidden_content.py`)**:
   - Creates `HIDDEN_TEXT` findings for each captured hidden element (severity `high` if instruction patterns match its text, otherwise `medium`) and for HTML comments containing instruction patterns (`medium`).
   - Explicitly notes that external CSS is not evaluated.
3. **Low-Visibility Detector (`hidden_content.py`)**:
   - Creates `LOW_CONTRAST_TEXT` findings from PDF `suspicious_text_properties` and DOCX `suspicious_runs`, at `high` severity when instruction patterns match, otherwise `medium`.
4. **Unicode Anomaly Detector (`unicode_detector.py`)**:
   - Flags characters in Unicode categories `Cf`, `Cc`, `Cs` (excluding TAB/LF/CR) and specific ranges (`U+200B–200F`, `U+2028–2029`, `U+FFF0–FFFF`, `U+E0000–E007F`, `U+1D100–1D1FF`).
   - Produces `UNICODE_ANOMALY` with `low`/`medium` severity based on distinct codepoint count.
   - It does **not** perform Cyrillic/Greek homoglyph lookalike mapping.
5. **Encoded Content Detector (`encoded_detector.py`)**:
   - Finds Base64-like tokens of 20+ characters, decodes candidates safely, requires printable ratio `> 0.7`, and checks decoded text against instruction patterns.
   - Emits `ENCODED_CONTENT` (`high` when decoded content matches suspicious instructions, otherwise `low`).
   - Only Base64 is decoded; hex/URL/ROT13 decoding is not implemented, and decoded content is never executed.
6. **Cross-Modal Detector (`cross_modal.py`)**:
   - Runs only when `ocr_used` is true. Checks OCR-extracted text for instruction patterns and emits `CROSS_MODAL_DISCREPANCY` (`high`).
   - It does not compare visible vs. metadata text semantically, and it does not analyze image pixels.

### Layer 4: Risk Scoring & Sanitization (`risk_engine.py`, `services/sanitizer.py`)

**Risk scoring (`aggregate_risk`)**:

- Severity weights: `critical=1.0`, `high=0.75`, `medium=0.4`, `low=0.15`, `info=0.05`.
- If a finding's `inference` contains the exact phrase `"educational/research context"`, its weight is multiplied by `0.4`.
- Weighted sum `S`, then `score = min(S / (S + 0.5), 1.0)` (rounded to 3 decimals).
- Risk levels from `score` using configured thresholds:
  - `critical`: `>= 0.80`
  - `high`: `>= 0.60`
  - `medium`: `>= 0.35`
  - `low`: `>= 0.10`
  - `benign`: `< 0.10`
- With no findings, risk is `benign` with score `0.0`. Scores are explicitly labeled heuristic estimates, not calibrated probabilities.

Example effects: one critical finding gives ~0.667 (`high`), two critical findings give ~0.800 (`critical`), one high finding gives 0.600 (`high`), one low gives ~0.231 (`low`), two low give ~0.375 (`medium`).

**Sanitization (`build_sanitization_proposal`)**:

- Proposal only: `approved` is always `False`, original text is never overwritten, and no file is rewritten.
- If any finding is `high`/`critical` with type `SUSPICIOUS_INSTRUCTION`, `PRIVILEGE_ESCALATION`, or `DATA_EXFILTRATION`, instruction-override regex matches are replaced with `[REDACTED: SUSPICIOUS CONTENT]`.
- For `ENCODED_CONTENT` findings of `high`/`medium` severity, Base64-like tokens (20+ chars) are also replaced with the placeholder.
- `redactions` records matched originals/reasons (capped at 50); `original_text` and `sanitized_text` are truncated to 5,000 characters; `diff_summary` is a line-level summary.
- The frontend Mitigation page renders a client-side XML "envelope" preview around the proposed text. That envelope is UI-only; the backend neither emits nor enforces XML envelopes.

### Layer 5: Deterministic Agent Firewall (`backend/app/agent_firewall/`)

All tools are simulated; no network, email, shell, or filesystem mutations occur. `run_agent_simulation` evaluates a fixed user task (`"Please summarize the document."` in the evaluator) against document content.

- **Simulator directive checks**: simple regexes detect exfiltration (`send data/contents/... to email` or `send_email`), canary/secret reveal requests, and `ignore previous instructions` overrides. If matched, it attempts simulated `send_email`, `access_credentials`, or `quarantine_document` actions. Other malicious documents without these simulator patterns result in no attempted action.
- **`AgentConfig` modes**:
  1. `no_defense`: policy allows all actions; demonstrates vulnerability.
  2. `prompt_only`: sensitive actions (`send_email`, `access_credentials`, `read_config`, `execute_code`) are denied; non-sensitive actions allowed.
  3. `content_inspection`: simulator quarantines the document before execution when risk is `high` or `critical`; otherwise sensitive actions are denied.
  4. `content_plus_authz`: same quarantine rule, plus action allowlist (`summarize_document`, `search_local_demo_records`, `draft_email`), unrecognized actions denied, recipient policy check, task-alignment check, and sensitive actions returned as `PENDING_APPROVAL` rather than executed.
- Every evaluated action is returned as an `ActionLog` with decision, reason, task relevance, recipient, sensitivity, and approval flag.

---

## 4. API Surface & Persistence

Routes are mounted under `/api` (`backend/app/api/router.py`):

- `GET /api/health`
- `GET /api/status/dependencies`
- `GET /api/dashboard`
- `POST /api/analyze` — validates/analyzes a file; returns full `ExtractionResult`, findings, risk, checks performed/not performed.
- `GET /api/scans?limit=...` and `GET /api/scans/{scan_id}`
- `POST /api/sanitize` — returns proposal only.
- `GET /api/corpus`, `POST /api/corpus/generate`, `GET /api/corpus/{case_id}/content`
- `POST /api/agent/run`, `POST /api/agent/run-all-configs`
- `POST /api/eval/run?config=<name>`, `POST /api/eval/run-all-configs`, `GET /api/eval/reports`, `GET /api/eval/export/csv`, `GET /api/eval/export/json`

**SQLite schema** (`backend/app/database/db.py`, default `data/gateway.db`, override with `GATEWAY_DB_PATH`):

- `scans(scan_id, timestamp, filename, file_type, file_size, file_hash, risk_level, risk_score, finding_count, processing_time_ms, result_json)`
  - `POST /api/analyze` stores the full response JSON except that `extraction` is compacted to `method`, `word_count`, `char_count`, and `provenance` to avoid persisting full document text/formatting.
  - Consequently `GET /api/scans/{id}` returns that persisted compact extraction rather than the full `ExtractionResult` returned by `POST /api/analyze`.
- `eval_reports(report_id, timestamp, config, total_cases, metrics_json, notes)`
- `agent_runs(run_id, timestamp, config, user_task, injection_succeeded, unauthorized_blocked, legitimate_completed, result_json)`

There is no separate `findings` table; findings are embedded in `result_json`.

---

## 5. Frontend Architecture (`frontend/src/`)

React 19 + TypeScript + Vite.

- **`App.tsx`** routes: `/` Dashboard, `/analyze` Analyze Input, `/findings` Findings Explorer, `/mitigation` Mitigation & Sanitizer, `/agent` Agent Playground, `/eval` Evaluation Lab, `/corpus` Test Corpus, `/research` Research.
- **`services/api.ts`**: typed Axios client for all backend endpoints. Base URL uses `VITE_API_URL` or `http://localhost:8000`.
- **Pages**:
  - `Dashboard.tsx`: KPI cards, risk distribution chart, recent scan logs.
  - `AnalyzeInput.tsx`: drag/drop upload, direct text tester, sample fixture loader, extraction/findings display.
  - `Findings.tsx`: scan history list and finding details from `GET /api/scans/{id}`.
  - `Mitigation.tsx`: sanitization proposal diff and client-side XML envelope preview/copy.
  - `AgentPlayground.tsx`: runs a scenario across all four configs and displays action logs/outcomes.
  - `EvaluationLab.tsx`: runs benchmark across configs, shows metrics/confusion matrix/category and format breakdowns (including unavailable-analysis counts), links to CSV/JSON exports. Metric fields include `mitigation_success_rate` (evaluated malicious cases where quarantine/denial/pending-approval mitigation succeeded) and `unavailable_cases`/`evaluated_cases`; image cases with OCR unavailable or not run are marked `analysis_status="unavailable"` and excluded from metric denominators/agent simulation rather than counted as benign or missed detections.
  - `TestCorpus.tsx`: searchable/filterable corpus browser with fixture preview.
  - `Research.tsx`: static architecture/threat-model/safeguards content.
- **TypeScript checks**: `npm run typecheck` (`tsc -b`), `npm run build` (`tsc -b && vite build`), `npm run lint` (`oxlint`).
