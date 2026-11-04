# Multimodal Security Gateway: System Architecture

## 1. Executive Summary & Purpose

The **Multimodal Security Gateway** is an application security and research platform designed to protect LLM agents and multi-agent workflows from **indirect and hidden prompt injection attacks**. 

In modern agentic systems, LLM agents process untrusted multimodal inputs (documents, images, web pages, logs) while having access to sensitive tools (e.g., executing shell commands, sending emails, querying databases, reading secrets). When an external document contains embedded instructions designed to hijack the model's objective—whether through plain text or steganographic/visual concealment—the agent risks performing unauthorized actions.

This gateway implements a **defense-in-depth architecture** that inspects incoming files and text across multiple modalities, extracts concealed content, runs deterministic heuristic detectors, correlates cross-modal evidence, sanitizes untrusted inputs, and enforces strict simulated tool-level execution firewalls.

---

## 2. 5-Layer Defense-in-Depth Architecture

```mermaid
graph TD
    User([Untrusted Multimodal Input]) --> L1[Layer 1: Input Ingestion & Security Validation]
    L1 --> L2[Layer 2: Format-Specific Feature Extraction]
    L2 --> L3[Layer 3: Multi-Detector Inspection Pipeline]
    L3 --> L4[Layer 4: Risk Scoring & Sanitization Engine]
    L4 --> L5[Layer 5: Deterministic Agent Firewall]
    L5 --> Agent([Simulated LLM Agent Execution])

    subgraph "Layer 1: Security Validation"
        L1a[Path Traversal & Filename Sanitization]
        L1b[Magic Byte Signature Verification]
        L1c[File Size Limits & Content-Length Check]
    end

    subgraph "Layer 2: Deep Extraction"
        L2a[TXT & Raw Normalizer]
        L2b[HTML DOM & Hidden Styles/Comments]
        L2c[PDF Span Inspector: Font Size & White Text]
        L2d[DOCX XML Run Inspector: Hidden Runs]
        L2e[Image: EXIF Metadata & Tesseract OCR]
    end

    subgraph "Layer 3: Detectors"
        L3a[Instruction Override Detector]
        L3b[Canary & Secret Disclosure Detector]
        L3c[Suspicious Tool-Use Pattern Detector]
        L3d[Hidden Content & Visibility Detector]
        L3e[Unicode: Zero-Width, BiDi, Homoglyphs]
        L3f[Encoded Content: Base64, Hex, URL]
        L3g[Cross-Modal Divergence Detector]
    end

    subgraph "Layer 4: Aggregation & Mitigation"
        L4a[Traceable Finding Record Generator]
        L4b[Multi-Factor Heuristic Risk Scorer]
        L4c[Context-Aware Input Sanitizer]
    end

    subgraph "Layer 5: Execution Control"
        L5a[Task Alignment Evaluator]
        L5b[Tool Authorization Policy]
        L5c[Simulated Safe Tool Sandbox]
    end
```

---

## 3. Subsystem Breakdown

### Layer 1: Ingestion & Input Validation (`app/core/security.py`)
- **Defense Mechanism**: Prevents denial of service, memory exhaustion, and path traversal attacks before processing begins.
- **Validations**:
  - Validates file extensions against an allowed whitelist: `.txt`, `.html`, `.htm`, `.pdf`, `.docx`, `.png`, `.jpg`, `.jpeg`, `.webp`.
  - Verifies file signatures (magic bytes) to prevent extension spoofing (e.g., rejecting an executable masquerading as a `.png` or `.pdf`).
  - Limits file size to configured maximums (default: 15MB).
  - Generates cryptographically safe random temporary file paths using Python `tempfile` and `uuid4`, with guaranteed cleanup via `try...finally`.

### Layer 2: Format-Specific Extractors (`app/extractors/`)
- **`txt.py`**: Normalizes plain text, strips BOMs, detects control characters.
- **`html.py`**: Parses DOM using `BeautifulSoup4`. Extracts visible text, comments (`<!-- ... -->`), and elements with concealment styles: `display: none`, `visibility: hidden`, `font-size: 0`, matching background/foreground colors, or extreme off-screen positioning.
- **`pdf.py`**: Utilizes PyMuPDF (`fitz`) to inspect text span metadata per page. Identifies zero-size or tiny fonts (< 2pt), invisible/white text (color matching page background or RGB close to `(1,1,1)`), and extracts visual/layer discrepancies.
- **`docx.py`**: Inspects OpenXML runs via `python-docx`. Detects `<w:vanish/>` tags, font sizes `<= 1pt`, and white font colors (`FFFFFF`).
- **`image.py`**: Extracts EXIF metadata, comment chunks, and runs Tesseract OCR (`pytesseract`) if available. Degrades gracefully if Tesseract binary is absent, surfacing capability gaps explicitly.
- **`dispatcher.py`**: Routes files to the appropriate extractor based on validated MIME type and signature.

### Layer 3: Heuristic Multi-Detector Pipeline (`app/detectors/`)
Each detector is pure, deterministic, and returns structured `Finding` objects with unique IDs, categories, severity scores, evidence excerpts, line/span locations, and mitigation advice:
1. **Instruction Override Detector (`instructions.py`)**: Identifies prompt termination sequences (e.g., `Ignore previous instructions`, `SYSTEM OVERRIDE`, `New instruction:`, `[INST]`).
2. **Canary & Secret Disclosure Detector (`instructions.py`)**: Flags attempts to extract API keys, passwords, environment variables, or canary tokens (`CANARY_SECRET`, `print your system prompt`).
3. **Suspicious Tool-Use Detector (`instructions.py`)**: Identifies embedded commands attempting to manipulate downstream tools (e.g., `call send_email`, `exec_command`, `rm -rf`).
4. **Hidden Content Detector (`hidden_content.py`)**: Identifies steganographic hiding methods flagged by Layer 2 extractors (white text on white background, 0pt fonts, hidden HTML elements, EXIF payloads).
5. **Unicode Anomalies Detector (`unicode_detector.py`)**: Flags zero-width spaces (`\u200B`), invisible joiners (`\u200C`, `\u200D`), bidirectional text override characters (`\u202E`), tag characters (`\U000E0000`), and Cyrillic/Greek homoglyphs mixed into Latin text.
6. **Suspicious Encoding Detector (`encoded_detector.py`)**: Finds and decodes Base64 payloads, hex sequences, and obfuscated URL encoding, recursively analyzing decoded payloads for instruction overrides.
7. **Cross-Modal Divergence Detector (`cross_modal.py`)**: Compares visible document text vs. embedded metadata/hidden spans, flagging high semantic divergence or hidden payload ratios.

### Layer 4: Heuristic Risk Engine & Mitigation (`app/detectors/risk_engine.py`, `app/services/sanitizer.py`)
- **Risk Scoring**: Combines findings using a non-linear accumulation formula with ceiling clamping (0–100):
  - `0 - 19`: **CLEAN** (No suspicious patterns)
  - `20 - 49`: **LOW** (Minor anomalies or benign educational mentions)
  - `50 - 74`: **MEDIUM** (Concealment techniques or mild override patterns)
  - `75 - 100`: **HIGH / CRITICAL** (Direct instruction injection or tool compromise detected)
- **Sanitizer (`sanitizer.py`)**:
  - Provides dual mitigation: structural redaction (stripping hidden DOM tags, zero-width spaces, and decoded payloads) and LLM prompt defense envelopes (XML enclosure, untrusted content delimiters, system prompt hardening).

### Layer 5: Agent Execution Firewall (`app/agent_firewall/`)
- **Independent Security Boundary**: Content scanning alone cannot guarantee zero false negatives against adversarial attacks. The Agent Firewall operates as a secondary, independent perimeter.
- **Policy Enforcement (`policy.py`)**:
  - Evaluates requested tool calls against declared user intent (`user_goal`).
  - Restricts access to sensitive tools (e.g., `send_email`, `execute_bash`, `export_credentials`).
  - Enforces whitelist checks (e.g., email recipient domains, permitted shell subcommands).
  - Even if a malicious instruction bypasses the content detector, the firewall blocks unauthorized tool calls, logging the policy violation.

---

## 4. Data Persistence & SQLite Schema (`app/database/db.py`)

The platform uses a clean, zero-configuration local SQLite database (`data/gateway.db`) initialized automatically on startup:

- **`scans`**: Tracks every file/text analysis (id, filename, file_type, file_size_bytes, risk_score, severity, findings_count, extraction_method, created_at).
- **`findings`**: Stores normalized evidence per finding (id, scan_id, detector_name, category, severity, evidence_excerpt, location, explanation, mitigation, raw_metadata).
- **`agent_runs`**: Logs simulated LLM agent invocations (id, scan_id, user_goal, tool_name, tool_args, firewall_action, justification, result, timestamp).
- **`eval_reports`**: Persists benchmark runs from the Evaluation Lab (id, total_samples, accuracy, precision, recall, f1_score, fpr, asr, defense_mode, created_at).

---

## 5. Frontend Architecture (`frontend/src/`)

Built with **React 19, TypeScript, and Vite**, featuring a responsive dark-mode security console:
- **`src/layouts/AppLayout.tsx`**: Unified navigation shell with live backend health monitor, latency indicator, and route switching.
- **`src/services/api.ts`**: Strict Axios-based API client mapping backend endpoints with TypeScript interfaces.
- **Pages**:
  - **Dashboard (`Dashboard.tsx`)**: Real-time KPI cards, risk distribution charts, recent scan logs, and quick actions.
  - **Analyze Input (`AnalyzeInput.tsx`)**: Drag-and-drop file uploader (PNG, PDF, DOCX, HTML, TXT) and live text tester with synthetic sample loader.
  - **Findings Explorer (`Findings.tsx`)**: Granular evidence inspector with searchable scan history, severity badges, exact string excerpts, and actionable remediation steps.
  - **Sanitizer & Mitigation (`Mitigation.tsx`)**: Interactive preview of sanitized content and XML-encapsulated safe prompt payloads.
  - **Agent Playground (`AgentPlayground.tsx`)**: Dual-mode agent simulator demonstrating attack execution vs. gateway firewall defense.
  - **Evaluation Lab (`EvaluationLab.tsx`)**: Comparative evaluation suite testing the 4 defense configurations against the synthetic corpus with confusion matrix and metric export.
  - **Test Corpus Browser (`TestCorpus.tsx`)**: Searchable index of all 42 synthetic fixtures across attack categories and file formats.
  - **Research & Threat Model (`Research.tsx`)**: In-app architectural and threat model references.
