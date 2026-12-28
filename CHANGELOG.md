# Development Changelog

All work performed on branch **`Yash`** (`main` branch untouched).

## [Stage 1–5 + Phase 0 Stabilization] — 2026-12-28

### Baseline Recovery Note
- Recovered actual repository at commit `15ad1d2` (`Yash` branch; `6c8b6c2` was not present in this checkout).
- Re-applied missing Phase 0 stabilization fixes before building Features 1–3.

### Added / Changed
- **Phase 0 Stabilization**
  - Fixed `python-docx` `RGBColor` handling, added table-cell extraction with merged-cell deduplication (`_tc`), and inspected runs inside table cells (`backend/app/extractors/docx.py`).
  - Added `shutil.which("tesseract")` check, `--list-langs` check for `eng` and `tam`, PIL OCR preprocessing (grayscale, autocontrast, upscale), `image_to_data` confidence preservation, and explicit `degraded`/`unavailable` status without silent English-only fallback (`backend/app/extractors/image.py`, `backend/app/core/deps.py`).
  - Updated evaluator to exclude `unavailable` cases from detection/mitigation denominators, compute `mitigation_success_rate` and `pr_auc`, add per-language/per-feature breakdowns, and include `analysis_status` in CSV exports (`backend/app/services/evaluator.py`).
- **Feature 1 — Tamil-English-Tanglish Multimodal Detection**
  - Added evidence-preserving preprocessing package: `unicode_norm.py`, `lang_id.py` (non-gating), `tanglish.py`, `segmentation.py`.
  - Added `multilingual_rules.py`, pluggable local `semantic_classifier.py` (ONNX + calibrated TF-IDF backends), and `hybrid_detector.py` deduplication.
  - Built reproducible group-split dataset (`data/research_datasets/multilingual/`) with SHA-256 manifest and trained calibrated model (`data/models/multilingual_classifier.joblib`, 171.9 KB).
- **Feature 2 — Cross-Document Fragmented Prompt-Injection Detection**
  - Added `fragment_extractor.py`, `cross_doc_correlator.py`, `collection_analyzer.py`, and API router `backend/app/api/collections.py` (`/api/collections/analyze`, `/api/collections`, `/api/collections/{id}`).
  - Distinguishes `coordinated_attack`, `repeated_attack`, `benign_related`, `coincidental_similarity`, and `independent_harmless` without naive concatenation.
- **Feature 3 — Context-Triggered Prompt-Injection Detection**
  - Added passive `trigger_detector.py`, `context_matcher.py`, and API router `backend/app/api/triggers.py` (`/api/triggers/analyze`, `/api/triggers/analyze-file`, `/api/triggers`).
  - Classifies triggers across role, task, event, time, document-reference, environment/workflow, and keyword conditions in English, Tamil, and Tanglish; reports `active`, `inactive`, `unknown_context`, and `benign_or_quoted` without ever executing instructions.
- **Integration, Frontend, Evaluation & Demo Pack**
  - Extended `schemas/models.py`, `detectors/pipeline.py`, `detectors/risk_engine.py`, `database/db.py`, `api/analyze.py`, and `api/eval.py` (`/api/eval/run-suite`).
  - Added React pages `Collections.tsx` (`/collections`) and `Triggers.tsx` (`/triggers`); updated `FindingsList.tsx`, `AnalyzeInput.tsx`, `EvaluationLab.tsx`, `UI.tsx`, `App.tsx`, `AppLayout.tsx`, `services/api.ts`, and `types/index.ts`.
  - Generated **65 organized demo files** under `Testing Files/` via `backend/scripts/generate_testing_files.py`.
  - Added unit and integration test suites for Phase 0, Feature 1, Feature 2, Feature 3, and new endpoints.

