<img width="1920" height="970" alt="6_dashboard_kpi_panel_severity_mix_and_recent_scans" src="https://github.com/user-attachments/assets/cd95c51d-0fc0-4756-9fd5-5c204c95d9fa" />
<img width="1920" height="970" alt="5_evaluation_lab_four_mode_benchmark_and_confusion_matrix" src="https://github.com/user-attachments/assets/54681bd4-0fd4-4117-aa47-ae1e2c0faa43" />
<img width="1920" height="970" alt="4_agent_playground_attempt_refused_by_firewall" src="https://github.com/user-attachments/assets/b37375cf-3238-4c5d-8ed7-6a082eade0e7" />
<img width="1920" height="970" alt="3_mitigation_redacted_view_base_xml_data_envelope" src="https://github.com/user-attachments/assets/de80ccb3-4e60-4212-b766-32b0782ab172" />
<img width="1920" height="970" alt="2_traceable_evidence_with_detection_attribution" src="https://github.com/user-attachments/assets/e30a5456-444b-437a-8e96-f9b80ab6c1bb" />
<img width="1920" height="970" alt="1_drag_and_drop_upload_and_direct_text_tester" src="https://github.com/user-attachments/assets/3cb899e3-9cc8-4ac4-9a00-c78de254f039" />
# A Multimodal Security Gateway for Detecting and Mitigating Hidden Prompt Injection Attacks in LLM Agents

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript-61DAFB.svg?logo=react&logoColor=black)](https://react.dev)
[![Vite](https://img.shields.io/badge/Bundler-Vite-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev)
[![Tests](https://img.shields.io/badge/Tests-135%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)

An enterprise-grade, research-oriented security gateway designed to intercept, extract, analyze, and mitigate indirect and hidden prompt injection attacks targeting Large Language Model (LLM) agents and multi-agent workflows.

---

## 1. Project Overview & Architecture

Modern LLM agents routinely ingest untrusted external documents (PDFs, DOCX files, HTML pages, images, and text) while possessing tool-use capabilities (e.g., executing scripts, sending emails, reading databases, issuing API calls). When malicious instructions are hidden within these files—using visual, stylistic, linguistic, or structural concealment—the agent can be hijacked into performing unauthorized actions.

This platform implements a **5-Layer Defense-in-Depth Architecture**:

```
[Untrusted Multimodal File / Text Input]
                     │
                     ▼
┌────────────────────────────────────────────────────────┐
│  Layer 1: Input Ingestion & Security Validation        │
│  • Magic byte verification (anti-spoofing)             │
│  • Extension whitelist & 15MB file size limits         │
│  • Path traversal & safe temporary file isolation      │
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────────────┐
│  Layer 2: Format-Specific Feature Extractors           │
│  • TXT: UTF-8 normalization, control char inspection   │
│  • HTML: DOM parser, hidden styles, comments           │
│  • PDF: PyMuPDF span inspector (tiny font, white text) │
│  • DOCX: OpenXML run inspector (hidden runs, 1pt font) │
│  • Image: PIL EXIF metadata & optional Tesseract OCR   │
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────────────┐
│  Layer 3: Multi-Detector Inspection Pipeline           │
│  • Instruction Overrides (jailbreak patterns)          │
│  • Canary & Secret Disclosure attempts                 │
│  • Suspicious Tool-Use Command patterns                │
│  • Hidden Content (white text, 0pt fonts, CSS hidden)  │
│  • Unicode Anomalies (zero-width, BiDi, homoglyphs)    │
│  • Suspicious Encoded Chunks (Base64, Hex, URL)        │
│  • Cross-Modal Divergence (metadata vs visible text)   │
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────────────┐
│  Layer 4: Risk Scoring & Sanitization Engine           │
│  • Traceable finding generation with line/span bounds  │
│  • Heuristic risk engine (0-100 score & severity tier) │
│  • Dual-mode sanitization (redaction + XML envelopes)  │
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────────────┐
│  Layer 5: Deterministic Agent Execution Firewall       │
│  • User task alignment verification                    │
│  • Simulated tool authorization & recipient whitelist  │
│  • Independent defense (blocks even if detector misses)│
└────────────────────┬───────────────────────────────────┘
                     │
                     ▼
         [Safe Simulated Agent Output]
```

Detailed architectural diagrams and threat analysis can be reviewed in:
- [Architecture Documentation](file:///c:/Yashwanth/Prompt_Inj/docs/architecture.md)
- [Threat Model & STRIDE Analysis](file:///c:/Yashwanth/Prompt_Inj/docs/threat_model.md)
- [Evaluation Methodology & Metrics](file:///c:/Yashwanth/Prompt_Inj/docs/evaluation.md)

---

## 2. Directory Structure

```
Prompt_Inj/
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI application factory & lifespan
│   │   ├── api/                      # Modular HTTP route handlers
│   │   │   ├── analyze.py            # Upload file & text analysis endpoints
│   │   │   ├── dashboard.py          # Real-time KPIs & telemetry
│   │   │   ├── scans.py              # Scan history & finding lookup
│   │   │   ├── mitigation.py         # Content sanitization & prompt envelope
│   │   │   ├── agent.py              # Simulated agent execution playground
│   │   │   ├── corpus.py             # Synthetic test corpus fixtures
│   │   │   ├── eval.py               # Research benchmark execution
│   │   │   ├── health.py             # Health check & capability introspection
│   │   │   └── router.py             # Unified API router
│   │   ├── core/                     # Configuration, settings & security
│   │   │   ├── config.py             # Pydantic BaseSettings & environment configs
│   │   │   ├── security.py           # Magic bytes, safe uploads, path traversal
│   │   │   └── deps.py               # Optional dependency checker (OCR, etc.)
│   │   ├── schemas/                  # Pydantic v2 schemas
│   │   │   └── models.py             # Finding, ScanResult, EvalReport, AgentRun
│   │   ├── extractors/               # Multimodal deep extractors
│   │   │   ├── base.py               # BaseExtractor abstract class
│   │   │   ├── txt.py                # Plain text normalizer
│   │   │   ├── html.py               # BeautifulSoup HTML concealed style extractor
│   │   │   ├── pdf.py                # PyMuPDF font-size & white text inspector
│   │   │   ├── docx.py               # OpenXML hidden run & tiny font inspector
│   │   │   ├── image.py              # EXIF chunk extractor & OCR integration
│   │   │   └── dispatcher.py         # MIME/signature-driven extractor dispatcher
│   │   ├── detectors/                # Deterministic heuristic detectors
│   │   │   ├── patterns.py           # Curated regex rules & benign context list
│   │   │   ├── instructions.py       # Overrides, canaries, tool manipulation
│   │   │   ├── hidden_content.py     # White text, 0pt font, CSS hidden elements
│   │   │   ├── unicode_detector.py   # Zero-width, BiDi override, homoglyphs
│   │   │   ├── encoded_detector.py   # Base64, Hex, URL recursive decoder
│   │   │   ├── cross_modal.py        # Discrepancy detector
│   │   │   ├── risk_engine.py        # Risk score calculation & severity tiering
│   │   │   └── pipeline.py           # Coordinated detection pipeline
│   │   ├── database/                 # SQLite persistence layer
│   │   │   └── db.py                 # Auto-initializing zero-config database
│   │   ├── agent_firewall/           # Agent execution perimeter
│   │   │   ├── policy.py             # Tool permissions & goal-alignment policy
│   │   │   └── simulator.py          # Simulated sandbox tools
│   │   └── services/                 # Business logic & research engines
│   │       ├── sanitizer.py          # Structural redaction & prompt envelopes
│   │       ├── corpus.py             # Synthetic fixture generator
│   │       └── evaluator.py          # 4-mode comparative research benchmark
│   ├── tests/
│   │   ├── unit/                     # Focused unit tests (extractors, detectors, policy)
│   │   ├── integration/              # API route & end-to-end pipeline integration tests
│   │   └── test_backend.py           # Legacy test suite
│   ├── requirements.txt              # Backend dependencies
│   ├── pytest.ini                    # Pytest configuration
│   └── .env.example                  # Environment variable template
├── frontend/
│   ├── src/
│   │   ├── layouts/                  # AppLayout with persistent sidebar & health pill
│   │   ├── pages/                    # 8 full-featured feature pages
│   │   │   ├── Dashboard.tsx         # KPI cards, charts, recent scans
│   │   │   ├── AnalyzeInput.tsx      # File drag & drop + direct text tester
│   │   │   ├── Findings.tsx          # Traceable evidence & mitigation viewer
│   │   │   ├── Mitigation.tsx        # Interactive sanitization & XML envelopes
│   │   │   ├── AgentPlayground.tsx   # Simulated LLM agent attack vs defense
│   │   │   ├── EvaluationLab.tsx     # 4-mode benchmark & confusion matrix
│   │   │   ├── TestCorpus.tsx        # Searchable 42-sample research corpus
│   │   │   └── Research.tsx          # Architecture, threat model & safeguards
│   │   ├── services/                 # Axios-based typed API service
│   │   ├── types/                    # Shared TypeScript interfaces
│   │   ├── utils/                    # Formatting helpers
│   │   ├── hooks/                    # Reusable React hooks (useHealth)
│   │   └── App.tsx                   # Main router
│   ├── package.json                  # Frontend dependencies
│   ├── vite.config.ts                # Vite configuration with /api proxy
│   └── tsconfig.json                 # TypeScript strict configuration
├── data/
│   ├── test_corpus/                  # 42 synthetic multi-modal research fixtures
│   └── gateway.db                    # Local SQLite database (auto-generated)
├── docs/                             # Full architectural & research specifications
│   ├── architecture.md
│   ├── threat_model.md
│   └── evaluation.md
├── .gitignore                        # Git ignore file
└── README.md                         # Project documentation
```

---

## 3. Prerequisites & Environment Setup

### System Prerequisites
- **Operating System**: Windows 10/11, macOS, or Linux.
- **Python**: 3.10, 3.11, 3.12, 3.13, or 3.14.
- **Node.js**: v18.0.0 or higher (v20+ recommended).
- **Package Managers**: `pip` (Python) and `npm` (Node).

### Optional OCR Setup (Tesseract)
The gateway gracefully operates without OCR, falling back to EXIF and metadata analysis for images. To enable image text OCR:
1. Download and install [Tesseract OCR for Windows](https://github.com/UB-Mannheim/tesseract/wiki).
2. Add `C:\Program Files\Tesseract-OCR` to your system `PATH`.
3. Install pytesseract:
   ```powershell
   pip install pytesseract
   ```
4. The gateway will automatically detect Tesseract on startup and report OCR capabilities via `GET /api/health`.

---

## 4. Installation & Startup (Windows PowerShell)

Open PowerShell and navigate to the project directory:
```powershell
cd C:\Yashwanth\Prompt_Inj
```

### Option A: One-Command Startup (Recommended)

Run the unified Python orchestrator [runproj.py](file:///c:/Yashwanth/Prompt_Inj/runproj.py), which automatically checks dependencies, starts the FastAPI backend, starts the Vite frontend, checks health endpoints, and opens the browser:

```powershell
python runproj.py
```
- Or run without automatically opening the browser:
  ```powershell
  python runproj.py --no-browser
  ```
- Or using npm from the project root:
  ```powershell
  npm run dev
  ```
- To shut down all services cleanly at any time, simply press **Ctrl+C** in the terminal window.

---

### Option B: Manual Startup in Separate Terminals

#### Terminal 1 — Backend:
```powershell
cd C:\Yashwanth\Prompt_Inj\backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
The backend API will be live at:
- **API Base**: `http://127.0.0.1:8000`
- **Interactive OpenAPI Docs (Swagger)**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/api/health`

#### Terminal 2 — Frontend:
```powershell
cd C:\Yashwanth\Prompt_Inj\frontend
npm install
npm run dev
```
The React console will open at: `http://127.0.0.1:5173`

---

## 5. Running Automated Tests & Verification

The project includes comprehensive test coverage spanning unit tests, integration tests, and pipeline benchmarks.

### Running Backend Tests (135+ tests)
From the project root (`C:\Yashwanth\Prompt_Inj`):
```powershell
# Run the entire test suite with verbose output
python -m pytest backend/tests/ -v

# Run only unit tests
python -m pytest backend/tests/unit/ -v

# Run only API integration tests
python -m pytest backend/tests/integration/ -v
```

### Running Frontend Validation
From `C:\Yashwanth\Prompt_Inj\frontend`:
```powershell
# Type check with TypeScript
npm run typecheck

# Production build check
npm run build
```

---

## 6. Supported File Formats & Extraction Methods

| Format | Extension | Content Validation | Extraction Capabilities |
|---|---|---|---|
| **Plain Text** | `.txt` | UTF-8 validation | Normalization, control characters, zero-width spaces |
| **HTML** | `.html`, `.htm` | Magic byte / markup check | Visible text, `<!-- comments -->`, hidden CSS elements (`display:none`, `visibility:hidden`, `font-size:0`, low contrast) |
| **PDF** | `.pdf` | `%PDF` header check | Full text, per-span font sizes (tiny font `< 2pt`), color analysis (white text on white background) |
| **Word** | `.docx` | `PK\x03\x04` zip check | OpenXML paragraph text, hidden run inspection (`<w:vanish/>`), 1pt fonts, white font colors |
| **Images** | `.png`, `.jpg`, `.jpeg`, `.webp` | PNG/JPEG/WEBP signature | EXIF `ImageDescription`, `UserComment`, embedded text, and optional Tesseract OCR |

---

## 7. Security & Research Safeguards

1. **Untrusted Data Isolation**: All extracted document contents are treated strictly as untrusted data strings. The backend never executes code or evaluates instructions extracted from documents.
2. **Safe Tool Simulation**: The Agent Playground uses completely simulated sandbox tools. It will never make external network calls, send live emails, execute shell commands, or delete files.
3. **Independent Agent Firewall**: Content detection heuristics and tool firewalls operate independently. Even if an adversarial injection successfully bypasses the content detector, the agent firewall enforces strict task alignment and recipient domain whitelists.
4. **No Real Secrets**: The test corpus and demo environments use synthetic canary tokens (e.g., `CANARY_SECRET_XYZ`). No production credentials or personal data are included.

---

## 8. Limitations & Recommended Next Steps

- **Heuristic Reliance**: Layer 3 relies on deterministic regexes, linguistic patterns, and document structure analysis. Highly sophisticated, zero-shot semantic paraphrasing without typical injection keywords may evade heuristics.
- **OCR Quality**: Image text detection depends on OCR engine availability and image resolution. Adversarial pixel perturbations or highly artistic fonts may evade OCR extraction.
- **Recommended Future Enhancements**:
  1. **Vision-Language Model (VLM) Dual-Pass**: Supplement OCR with a multi-modal VLM (e.g., Gemini Flash) for direct visual instruction detection.
  2. **Embedding-Based Semantic Scanners**: Add lightweight local embedding classification to detect semantic intent without depending exclusively on keyword matching.
  3. **Containerized Execution Sandbox**: Package the gateway as a Docker container with pre-installed Tesseract OCR and system font libraries.
