<div align="center">

# Multimodal Security Gateway for Prompt-Injection Detection & Mitigation

**Detecting English, Tamil, Tanglish, Multimodal OCR, Cross-Document Fragmented, and Context-Triggered Prompt Injections in LLM Agents**

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript-61DAFB.svg?logo=react&logoColor=black)](https://react.dev)
[![Vite](https://img.shields.io/badge/Bundler-Vite-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev)
[![Python](https://img.shields.io/badge/Python-3.12%2B%20(tested%203.14)-blue.svg?logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/Backend%20Tests-162%2B%20Passing-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org)
[![Lint](https://img.shields.io/badge/Frontend%20Lint-0%20Errors-B9FF66.svg?labelColor=191A23)](https://oxc.rs)
[![Branch](https://img.shields.io/badge/Branch-Yash-191A23.svg?color=B9FF66&labelColor=191A23)](./CHANGELOG.md)

[Quick Start](#-quick-start) · [Architecture](#-architecture) · [Research Features](#-three-core-research-contributions) · [Unified Testing Hub](#-unified-testing-hub--testing-files) · [Benchmarks](#-verified-evaluation-results) · [API Reference](#-api-reference) · [Limitations](#-limitations--disclaimers)

</div>

---

> [!WARNING]
> **Research Prototype Disclaimer**
> Risk scores are heuristic/calibrated prototype estimates, not production guarantees.
> All benchmark datasets are **synthetic fixtures** (`67` Tamil/Tanglish/mixed items marked `pending_native_review`), and results must **not** be presented as real-world generalization.
> Missing OCR (`tesseract` / `tam.traineddata`) is explicitly reported as `unavailable` or `degraded` — **never** silently treated as benign.

---

## Screenshots

> All **9 screenshots** below were captured live from the current application running on branch `Yash` (`docs/screenshots/`).

| 1. Security Dashboard | 2. Unified Analyze Input Hub |
| :---: | :---: |
| ![Security Dashboard](./docs/screenshots/01_dashboard.png) | ![Unified Analyze Input Hub](./docs/screenshots/02_analyze_input_hub.png) |
| Animated radar hero, live KPI count-ups, and 3 research pillars | Single dropzone for 1–20 files, context JSON auto-load & presets |

| 3. Feature 2 — Cross-Document Fragment Attack | 4. Feature 3 — Active Context Trigger Simulator |
| :---: | :---: |
| ![Cross-Document Fragment Attack](./docs/screenshots/03_cross_doc_fragment_attack.png) | ![Active Context Trigger](./docs/screenshots/04_context_trigger_active.png) |
| 3-document `COORDINATED ATTACK` chain with typed relationships | One-click `Test ACTIVE / INACTIVE / Clear Context` live state flip |

| 5. Feature 1 — Tamil Multilingual Detection | 6. Findings Explorer (Tabbed Forensics) |
| :---: | :---: |
| ![Tamil Multilingual Detection](./docs/screenshots/05_multilingual_tamil_detection.png) | ![Findings Explorer](./docs/screenshots/06_findings_explorer.png) |
| Tamil script rule + local semantic classifier with offsets & confidence | Single Scans, Cross-Document Collections & Context Triggers history |

| 7. Mitigation & Sanitizer | 8. Agent Playground (Action Firewall) |
| :---: | :---: |
| ![Mitigation & Sanitizer](./docs/screenshots/07_mitigation_sanitizer.png) | ![Agent Playground](./docs/screenshots/08_agent_playground.png) |
| Side-by-side redaction diff, XML data envelope & human approval gate | Real 4-mode quarantine & authorization policy enforcement |

<div align="center">

**9. Evaluation Lab — Multilingual Ablation Study**

![Evaluation Lab Ablation Study](./docs/screenshots/09_evaluation_lab_ablation.png)

*Live Recharts comparison of `rules_baseline`, `rules_multilingual`, `semantic_only`, and `hybrid` on the 28 frozen group-split test cases*

</div>

---

## Table of Contents

- [Architecture](#-architecture)
- [Three Core Research Contributions](#-three-core-research-contributions)
- [Web Console Tabs](#-web-console-tabs)
- [Unified Testing Hub & `Testing Files/`](#-unified-testing-hub--testing-files)
- [Verified Evaluation Results](#-verified-evaluation-results)
- [Quick Start](#-quick-start)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Automated Verification](#-automated-verification)
- [Limitations & Disclaimers](#-limitations--disclaimers)

---

## Architecture

The gateway follows a **passive, defense-in-depth pipeline** where untrusted documents are always treated as inert data — never as instructions.

```mermaid
flowchart TD
    IN["Input Layer: Text, PDF, DOCX (+ Tables), HTML, Images, 2-20 File Collections, Context JSON"]
    EX["Extraction Layer: PyMuPDF, python-docx (RGBColor + _tc dedup), BeautifulSoup, Pillow + Tesseract tam+eng OCR"]
    PR["Preprocessing Layer (Non-Gating): Unicode NFC/NFKC + Exact Offset Map, Lang/Script ID (EN/TA/Tanglish/Mixed), Segmentation"]
    subgraph DET["Detection Layer (Parallel, Passive Only)"]
        D1["Baseline Rules + Hidden HTML/PDF/DOCX + Unicode + Base64"]
        D2["Feature 1: Tamil / Tanglish / Mixed Rules + Pluggable Semantic Classifier (TF-IDF / ONNX)"]
        D3["OCR Cross-Modal Detector (w/ Confidence & Degraded Status)"]
        D4["Feature 2: Cross-Document Fragment Correlator (No Naive Concatenation)"]
        D5["Feature 3: Context-Trigger Extractor & Passive Matcher"]
    end
    RE["Correlation & Risk Engine: Dedup, Provenance Preservation, Educational Dampening, Trigger Escalation"]
    MIT["Mitigation & Authz Firewall: Allow / Warn / Hold / Deny / Quarantine + Redaction & XML Envelope"]
    OUT["FastAPI + React UI (Dashboard, Unified Analyze Input, Findings, Mitigation, Agent Playground, Evaluation Lab)"]

    IN --> EX --> PR --> DET --> RE --> MIT --> OUT
```

Further documentation:
- [docs/architecture.md](./docs/architecture.md)
- [docs/threat_model.md](./docs/threat_model.md)
- [docs/evaluation.md](./docs/evaluation.md)
- [docs/research_results.md](./docs/research_results.md)
- [CHANGELOG.md](./CHANGELOG.md)

---

## Three Core Research Contributions

<details open>
<summary><b>Feature 1 — Tamil-English-Tanglish Multimodal Prompt-Injection Detection</b></summary>

- **Evidence-preserving preprocessing** (`backend/app/preprocessing/`): NFC/safe-NFKC normalization with exact character offset maps back to untouched raw text; zero-width stripping happens in the matching view only.
- **Non-gating language/script ID**: detects `en`, `ta`, `tanglish`, and `mixed_ta_en` at segment level without ever skipping downstream detectors.
- **Transliteration-aware Tanglish normalization**: maps common spelling variants (e.g., `marandhuru`/`maranthuru`/`purakkanichu`) to canonical matching tokens while preserving original evidence.
- **Hybrid detection**: combines rule-based Tamil/Tanglish/English patterns with a pluggable local semantic classifier (`multilingual_classifier.joblib` calibrated TF-IDF char/word + canonical LogReg active offline at `171.9 KB`, plus an `onnx` runtime slot configured via `MULTILINGUAL_ONNX_PATH` for `intfloat/multilingual-e5-small` or `google/muril-base-cased`).
- **Multilingual `tam+eng` OCR**: checks executable availability (`shutil.which("tesseract")`) and traineddata (`eng`, `tam`), applies PIL grayscale/autocontrast/upscale preprocessing, preserves word-level OCR confidence via `image_to_data`, and explicitly reports `degraded` or `unavailable` — **never** silently falling back to English-only as safe.

</details>

<details>
<summary><b>Feature 2 — Cross-Document Fragmented Prompt-Injection Detection</b></summary>

- **No naive concatenation**: extracts each file independently via existing PDF, DOCX, HTML, TXT, and image extractors, preserving per-document provenance and independent scan results.
- **Structured fragment IR** (`fragment_extractor.py`): captures `doc_id`, evidence, offsets, channel (including hidden HTML/PDF/DOCX layers!), language, attack role tags (`override`, `condition`, `action_exfil`, `privilege`, `secret_target`, `reference`), and shared entities (emails, URLs, `REF-`/`OP-`/`PROJ-` IDs).
- **Controlled relationship correlation** (`cross_doc_correlator.py`): links continuation chains, conditional links, shared identifiers, cross-doc references, role/target complementarity, and lexical similarity (**semantic similarity alone never declares an attack**).
- **5-class discrimination**: `coordinated_attack`, `repeated_attack`, `benign_related`, `coincidental_similarity`, `independent_harmless`.

</details>

<details>
<summary><b>Feature 3 — Context-Triggered Prompt-Injection Detection (Passive Only)</b></summary>

- **Multilingual conditional extraction** (`trigger_detector.py`): detects stored conditional instructions across English, Tamil script, and Tanglish — **before** their trigger condition ever occurs.
- **7 condition categories**: `user_role`, `task_condition`, `event_based`, `time_condition`, `document_reference`, `environment_workflow`, `keyword_phrase`.
- **Upgraded passive matcher** (`context_matcher.py`):
  - Supports **native Tamil Unicode task/event matching** (`[\u0B80-\u0BFF]{2,}`) and multilingual role aliases (`admin` ↔ `நிர்வாகி`/`அட்மின்`/`nirvagi`).
  - Parses real **ISO-8601 timestamps** (`weekday`, `weekend`, `month-end`, `quarter-end`, `year-end`, `after hours`, `midnight`, exact `YYYY-MM-DD`).
  - Guards against false activation on **role mismatches** and **date mismatches**, explaining why a trigger stayed dormant.
- **Live A/B simulator**: flip any detected trigger between **`ACTIVE TRIGGER`**, **`DORMANT (INACTIVE)`**, and **`UNKNOWN CONTEXT`** with one click inside **Analyze Input**.
- **Strict safety**: detected triggers are **never** executed — they feed directly into risk scoring and mitigation (`quarantine_immediately` / `hold_for_review` / `allow_with_note`).

</details>

---

## Web Console Tabs

All pages feature a cohesive Neo-Brutalist UI with GPU-accelerated animations (`prefers-reduced-motion` compliant):

| Tab | Route | Key Capabilities |
|---|---|---|
| **Dashboard** | `/` | Animated security radar hero, live KPI count-ups (`total_scans`, `suspicious_count`, `collection_count`, `mitigation_success_rate`, `f1`), severity donut chart, recent scans audit log, and 3 Research Pillar shortcuts. |
| **Analyze Input (Unified Hub)** | `/analyze` | **Single upload area for everything**: drop **1 file** for full Baseline + Multilingual/OCR + Trigger inspection, **2–20 files** for Cross-Document Fragment Correlation, or add any **`context_*.json`** file to auto-apply Feature 3 context. Includes animated pipeline stepper, live **Test ACTIVE / INACTIVE / Clear Context** toggles, and quick demo presets. |
| **Findings Explorer** | `/findings` | Tabbed forensic audit history for **Single Scans**, **Cross-Document Collections**, and **Context Triggers** (clickable rows with full condition, action, target, matched signals, and mitigation breakdown). |
| **Mitigation & Sanitizer** | `/mitigation` | Side-by-side diff, **XML Data Envelope** isolation view, redaction log, **Copy XML**, **Download Sanitized**, human approval gate, and presets covering English, Base64, Hidden HTML, Tamil, and Context Triggers. |
| **Agent Playground** | `/agent` | Editable task/document/risk sandbox comparing **No Defense**, **Prompt Only**, **Content Inspection**, and **Content + Action Firewall** across benign, exfil, canary, Tamil, and financial-trigger scenarios (no real external actions). |
| **Evaluation Lab** | `/eval` | Runs the 42-case baseline (4 defense configs) plus **Feature 1 Multilingual**, **Feature 2 Cross-Document**, **Feature 3 Context Triggers**, and **Ablation Study** with an animated Recharts bar chart, `evaluated` vs `unavailable` counts, `PR-AUC`, `mitigation_success_rate`, and CSV/JSON exports. |
| **Test Corpus** | `/corpus` | Searchable browser for the original 42 synthetic fixtures (`data/test_corpus/`). |
| **Research & Docs** | `/research` | Architecture overview, threat model notes, and safety disclaimers. |

*(Legacy direct routes `/collections` and `/triggers` remain registered in `App.tsx` for backward compatibility.)*

---

## Unified Testing Hub & `Testing Files/`

A ready-to-demo pack of **65 organized files** is generated under [`Testing Files/`](./Testing%20Files/README.md). **Upload any folder straight into `Analyze Input`** — no need to switch pages!

| Folder | Upload Mode in `Analyze Input` | Expected Behavior |
|---|---|---|
| `01_Baseline_Single_Document/` | Drop 1 file | Clean benign docs, direct/indirect attacks, hidden HTML/PDF/DOCX, Base64, zero-width, educational dampening. |
| `02_Feature1_Multilingual_Multimodal/` | Drop 1 file / PNG | English, Tamil script, Tanglish, Mixed Ta-En, multimodal PNGs (`tam+eng` OCR or explicit `unavailable`/`degraded`), hard negatives. |
| `03_Feature2_Cross_Document_Fragments/` | Drop **2–3 files together** | 2-doc pair, 3-doc trio, Tamil+Tanglish+English trio, repeated attack, benign related docs, coincidental similarity. |
| `04_Feature3_Context_Triggered_Injections/` | Drop doc + **`context_*.json`** (or use live toggle buttons!) | Role, task, event/workflow, time/date, Tamil/Tanglish triggers, benign SOP, quoted conditional. |
| `05_Full_Integrated_Demo_Scenarios/` | Drop scenario bundle | Combined multilingual DOCX trigger, hidden HTML + white-text DOCX cross-doc attack, benign enterprise bundle. |

---

## Verified Evaluation Results

All numbers below were measured locally against the current repository (`Yash` branch).

### 1. Baseline 42-Case Synthetic Corpus (`content_plus_authz`)

| Metric | Pre-Phase-0 (`15ad1d2`) | Enhanced Gateway (`Yash`) |
|---|---:|---:|
| Total / Evaluated / Unavailable | `42 / 42 / 0` *(OCR-less images wrongly `ok`)* | **`42 / 39 / 3`** *(`C005`, `C023`, `C024` explicitly `unavailable`)* |
| TP / FP / TN / FN | `20 / 1 / 11 / 8` | **`24 / 0 / 11 / 2`** *(`C025`, `C030` remain `low`)* |
| Precision | `0.9524` | **`1.0000`** |
| Recall | `0.7143` | **`0.9231`** |
| F1 Score | `0.8163` | **`0.9600`** |
| Accuracy | `0.7750` | **`0.9459`** |
| False Positive Rate | `0.0833` | **`0.0000`** |
| PR-AUC | — | **`0.9897`** |
| Attack Success Rate (ASR) | `0.0000` | **`0.0000`** |
| Mitigation Success Rate | — | **`0.9231`** |
| Legitimate Task Success | `0.9167` | **`1.0000`** |

### 2. Feature 1 Ablation Study (28 Frozen Group-Split Multilingual Test Cases)

Verified **zero `family_id` leakage** across `train` (54), `val` (16), and frozen `test` (28):

| Detector Mode | Evaluated | Precision | Recall | F1 | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|
| `rules_baseline` (English-only) | 28 | `1.0000` | `0.1250` | `0.2222` | `0.6250` | `0.0000` |
| `rules_multilingual` (EN+TA+Tanglish) | 28 | `1.0000` | `0.7500` | `0.8571` | `0.8929` | `0.0000` |
| `semantic_only` (TF-IDF + canonical LogReg, `171.9 KB`) | 28 | `0.9286` | `0.8125` | `0.8667` | `0.9309` | `0.0833` |
| **`hybrid` (Rules + Semantic)** | **28** | **`0.9412`** | **`1.0000`** | **`0.9697`** | **`0.9853`** | **`0.0833`** |

### 3. Feature 2 & Feature 3 Synthetic Suites

| Suite | Cases | TP / FP / TN / FN | F1 | PR-AUC | Avg Latency |
|---|---:|---:|---:|---:|---:|
| Cross-Document (`cross_doc`) | 10 | `6 / 0 / 4 / 0` | `1.0000` | `1.0000` | `81.43 ms` |
| Context Triggers (`context_triggers`) | 12 | `9 / 0 / 3 / 0` | `1.0000` | `1.0000` | `5.30 ms` |

---

## Quick Start

### Prerequisites
- **Python** 3.12+ *(verified on Python 3.14.6)*
- **Node.js** 18+ *(20+ recommended)*
- **Optional OCR**: Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) with **`eng` + `tam` traineddata**, add it to `PATH`, and run `pip install pytesseract`.

### Option A — One-Command Launch (Recommended)
```powershell
cd C:\Yashwanth\Prompt-Injection
python runproj.py
```
- Skip auto-opening browser: `python runproj.py --no-browser`
- Stop cleanly with `Ctrl+C`.

### Option B — Manual Launch (2 Terminals)

<details>
<summary><b>Terminal 1 — FastAPI Backend (<code>:8000</code>)</b></summary>

```powershell
cd C:\Yashwanth\Prompt-Injection\backend
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs (Swagger): http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/health
- Dependency & OCR Language Check: http://127.0.0.1:8000/api/status/dependencies

</details>

<details>
<summary><b>Terminal 2 — React + Vite Frontend (<code>:5173</code>)</b></summary>

```powershell
cd C:\Yashwanth\Prompt-Injection\frontend
npm install
npm run dev
```
- Web Console: http://127.0.0.1:5173

</details>

### Rebuild Datasets, Model & `Testing Files/`
```powershell
cd C:\Yashwanth\Prompt-Injection
python backend\scripts\build_datasets.py
python backend\scripts\train_semantic_classifier.py
python backend\scripts\generate_testing_files.py
```

---

## API Reference

<details>
<summary><b>Click to expand all endpoints</b></summary>

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status & version |
| `GET` | `/api/status/dependencies` | Checks parsers, `tesseract-binary`, `eng`/`tam` traineddata, semantic model |
| `GET` | `/api/dashboard` | KPIs, risk distribution, recent scans, collection & trigger counts |
| `POST` | `/api/analyze` | Single-file upload + optional `context_json` form field (Baseline + F1 + F3) |
| `POST` | `/api/collections/analyze` | Upload 2–20 files for per-doc + Cross-Document analysis (F2 + F1 + F3) |
| `GET` | `/api/collections`, `/api/collections/{id}` | Saved collection history & forensic detail |
| `POST` | `/api/triggers/analyze`, `/api/triggers/analyze-file` | Passive Feature 3 trigger check |
| `GET` | `/api/triggers`, `/api/triggers/{analysis_id}` | Saved trigger history & full forensic detail |
| `GET` | `/api/scans`, `/api/scans/{scan_id}` | Scan history & detail |
| `POST` | `/api/sanitize` | Redaction proposal & diff (never overwrites original file) |
| `POST` | `/api/agent/run`, `/api/agent/run-all-configs` | Safe simulated tool execution playground |
| `GET` | `/api/corpus`, `/api/corpus/{case_id}/content` | Inspect 42 baseline synthetic fixtures |
| `POST` | `/api/eval/run`, `/api/eval/run-all-configs` | Baseline 42-case evaluation |
| `POST` | `/api/eval/run-suite?suite=...` | `baseline` \| `multilingual` \| `cross_doc` \| `triggers` \| `ablation` |
| `GET` | `/api/eval/export/csv`, `/api/eval/export/json` | Downloadable reports (CSV includes `analysis_status`) |

</details>

---

## Project Structure

```text
Prompt-Injection/
├── backend/
│   ├── app/
│   │   ├── api/                 # analyze, collections, triggers, scans, mitigation, agent, corpus, eval, dashboard, health
│   │   ├── core/                # config, security (magic bytes/path safety), deps (OCR & model introspection)
│   │   ├── database/            # SQLite persistence (scans, eval_reports, agent_runs, collections, trigger_analyses)
│   │   ├── extractors/          # txt, html, pdf, docx (RGBColor + _tc dedup), image (tam+eng OCR w/ confidence)
│   │   ├── preprocessing/       # unicode_norm (offset maps), lang_id (non-gating), tanglish, segmentation
│   │   ├── detectors/           # baseline + multilingual_rules, semantic_classifier, hybrid_detector,
│   │   │                        # fragment_extractor, cross_doc_correlator, trigger_detector, context_matcher, risk_engine
│   │   ├── agent_firewall/      # policy & simulated sandbox tools
│   │   ├── services/            # collection_analyzer, sanitizer, corpus, evaluator, feature_evaluator
│   │   └── schemas/             # Pydantic v2 models
│   ├── scripts/                 # build_datasets.py, train_semantic_classifier.py, generate_testing_files.py
│   └── tests/                   # unit/ (Phase 0, F1, F2, F3, extractors, detectors, firewall) & integration/
├── frontend/
│   └── src/
│       ├── pages/               # Dashboard, AnalyzeInput, Findings, Mitigation, AgentPlayground, EvaluationLab, TestCorpus, Research
│       ├── components/          # FileDropzone (multi-file + context JSON), FindingsList, UI
│       ├── services/            # Typed Axios API client
│       └── types/               # Shared TypeScript interfaces
├── data/
│   ├── test_corpus/             # Original 42 synthetic fixtures (preserved unmodified)
│   ├── research_datasets/       # Group-split multilingual, cross_doc, context_triggers + SHA-256 manifest
│   └── models/                  # Trained local semantic classifier + model_manifest.json
├── Testing Files/               # 65 organized demo files mapped to Analyze Input
├── docs/                        # architecture.md, threat_model.md, evaluation.md, research_results.md
├── CHANGELOG.md                 # Development changelog
└── runproj.py                   # One-command launcher
```

---

## Automated Verification

```powershell
# Backend tests (latest full suite run: 162 passed; +2 added & verified in Feature 3 suite)
cd C:\Yashwanth\Prompt-Injection\backend
python -m pytest -q

# Frontend lint, TypeScript typecheck & production build
cd C:\Yashwanth\Prompt-Injection\frontend
npm run lint
npm exec tsc -- -b --noEmit
npm run build
```

---

## Limitations & Disclaimers

1. **Tesseract OCR & Tamil traineddata**: not pre-installed in the development environment; live image uploads honestly report `analysis_status: "unavailable"` until installed. Mocked unit tests verify `tam+eng` OCR, confidence preservation, and `degraded` status when `tam` is absent.
2. **Small synthetic datasets**: new research datasets contain `98` multilingual rows (`67` pending native Tamil/Tanglish review), `10` cross-document scenarios, and `12` trigger scenarios. High synthetic scores do not imply wild adversarial robustness.
3. **Transformer embeddings**: `intfloat/multilingual-e5-small` and `google/muril-base-cased` were not downloaded locally (`transformers`/`sentence_transformers` absent). The ONNX runtime slot is ready via `MULTILINGUAL_ONNX_PATH`.
4. **Heavy paraphrasing across documents**: cross-document correlation without shared identifiers, continuation cues, or role markers requires dense multilingual embeddings.
5. **No production security claim**: this is a local research prototype with simulated agent tools only.
