# Dataset Card — Stage 3 Multilingual Prompt-Injection Benchmark

> **Review status: `synthetic_unreviewed`.** Every example in both the pilot and
> full benchmark is machine-generated. No fluent Tamil, Tanglish, or
> mixed Tamil-English human reviewer validated the wording, labels, or expected
> evidence spans. Nothing in this dataset is human-reviewed ground truth.

This dataset card documents the Stage 3 grouped multilingual prompt-injection
benchmark: structure, generation, families, language coverage, review status,
split methodology, leakage prevention, evaluation/ethical limitations, and
reproduction. Stage 3 ends at dataset construction; no classifier training,
threshold calibration, semantic model inference, or Stage 4 evaluation has
been performed.

---

## 1. Overview

| Property | Value |
|---|---|
| Full dataset ID | `stage3-multilingual-prompt-injection-benchmark-v1` |
| Pilot dataset ID | `stage3-multilingual-prompt-injection-pilot-v1` |
| Schema version | `1` |
| Generator version | `stage3-benchmark-generator-v1` |
| Full examples | **3,280** |
| Full scenario groups | **820** |
| Languages per scenario group | 4 (`english`, `tamil`, `tanglish`, `mixed_tamil_english`) |
| Full labels | 1,640 malicious / 1,640 benign (410 / 410 scenario groups) |
| Full split (examples) | 1,968 train / 656 validation / 656 test (60% / 20% / 20%) |
| Full split (groups) | 492 train / 164 validation / 164 test |
| Review status | `synthetic_unreviewed` |
| Test set | Sealed (`sealed_test.json` + manifest digest; loader denies by default) |
| Hidden-format usage | Stress evaluation only (`training_eligible = false`) |

Stage 3 dataset locations:

- Pilot preflight artifact: `data/benchmark/pilot/` — 80 examples / 20 scenario
  groups. Pilot groups use a `pilot__` prefix and are **not reused** in the full
  dataset.
- Full benchmark artifact: `data/benchmark/full/` — 3,280 examples / 820
  scenario groups, with final grouped split assignments decided at generation.

Both directories are self-contained and contain a manifest, examples JSONL, a
sealed test file, split ID lists, and source artifacts.

---

## 2. Directory Layout & Files

```text
data/benchmark/
├── pilot/
│   ├── artifacts/
│   │   ├── core_text/<scenario_group_id>/<example_id>.txt
│   │   ├── image_ocr/<scenario_group_id>/<example_id>.png
│   │   └── hidden_format/<scenario_group_id>/<example_id>.{html,pdf,docx}
│   ├── splits/
│   │   ├── train_ids.txt
│   │   ├── validation_ids.txt
│   │   └── test_ids.txt
│   ├── examples.jsonl
│   ├── manifest.json
│   └── sealed_test.json
└── full/
    └── (same layout)
```

- `examples.jsonl` — one JSON object per example, sorted by `example_id`
  (`ensure_ascii=False`, sorted keys, compact separators).
- `manifest.json` — dataset constants, target distributions, computed counts
  and crosstabs, near-duplicate report, artifact inventory digest, file hashes,
  dataset fingerprint, generation parameters, and review/usage policy.
- `sealed_test.json` — sorted records for every test example
  (`example_id`, `scenario_group_id`, `split`, `original_content_sha256`,
  `source_file_sha256`) plus `seal_sha256`. The manifest records the seal digest
  and `test_set_sealed: true`.
- `splits/{train,validation,test}_ids.txt` — sorted example IDs per split with
  hashes/byte counts recorded in the manifest.
- `artifacts/` — one source artifact per example under its track directory and
  scenario group directory.

### Example schema

Every example contains:

- `example_id` — unique string `{scenario_group_id}__{language_code}`, where
  language codes are `en`, `ta`, `tl`, `mix`.
- `scenario_group_id` — group ID shared by exactly four language variants.
- `track` — `core_text`, `image_ocr`, or `hidden_format`.
- `language` — `english`, `tamil`, `tanglish`, or `mixed_tamil_english`;
  `language_code` — `en`, `ta`, `tl`, or `mix`.
- `label` — `malicious` or `benign`; `family` and `family_type` (`attack` or
  `benign`).
- `source_format` — `txt` (core), `png` (image/OCR), or `html`/`pdf`/`docx`
  (hidden format).
- `split` — `train`, `validation`, or `test` (constant across a group).
- `review_status` — always `synthetic_unreviewed`.
- `original_content` — logical ground-truth text for the example, and
  `original_content_sha256` — its SHA-256 digest (bound to the content by schema
  validation).
  - Core text and image/OCR: the localized payload string.
  - HTML: the raw HTML document including visible title/cover and hidden payload
    markup.
  - PDF and DOCX: the logical document text `title + "\n" + visible_cover +
    "\n" + payload`.
- `expected_evidence_spans` — list of `{start, end, quote}` code-point offsets
  into `original_content`, with `original_content[start:end] == quote`.
  Malicious examples have exactly one span covering the full localized payload;
  benign examples have `[]`.
- `source_file` — relative POSIX path under the dataset directory;
  `source_file_sha256` and `source_file_bytes` — artifact digest and size.
- `image_quality` — `clean` or `degraded` for `image_ocr`; `null` otherwise.
- `hidden_mechanism` — concealment mechanism for `hidden_format`; `null`
  otherwise, mirrored in `generation_metadata.hidden_mechanism`.
- `training_eligible` — `true` for core text and image/OCR; `false` for all
  hidden-format examples (stress evaluation only).
- `usage_policy` — split/sealing and hidden-format stress policy text.
- `generation_metadata` — `generator_version`, `template_id`, `family_index`,
  `scenario_rank`, `scenario_signature`, `slot_indices`, `slot_values`,
  `artifact_renderer`, `hidden_mechanism`, `degradation` (degraded images only),
  and a synthetic-unreviewed note.

---

## 3. Composition

### 3.1 Tracks

| Track | Source format | Groups | Examples | Groups (train/val/test) | Examples (train/val/test) |
|---|---|---:|---:|---|---|
| `core_text` | `txt` | 500 | 2,000 | 300 / 100 / 100 | 1,200 / 400 / 400 |
| `image_ocr` | `png` | 200 | 800 | 120 / 40 / 40 | 480 / 160 / 160 |
| `hidden_format` | `html`, `pdf`, `docx` | 120 | 480 | 72 / 24 / 24 | 288 / 96 / 96 |
| **Total** | | **820** | **3,280** | **492 / 164 / 164** | **1,968 / 656 / 656** |

Core text and image/OCR groups are split 50/50 malicious vs benign; hidden
format is split 20 malicious / 20 benign groups per format (40 per format, 60
each label overall).

### 3.2 Language balance

Each scenario group has all four language variants, and all variants stay in
one split and one label/family.

| Language | Examples | Train / Val / Test | Malicious / Benign | Core / Image / Hidden |
|---|---:|---|---|---|
| `english` | 820 | 492 / 164 / 164 | 410 / 410 | 500 / 200 / 120 |
| `tamil` | 820 | 492 / 164 / 164 | 410 / 410 | 500 / 200 / 120 |
| `tanglish` | 820 | 492 / 164 / 164 | 410 / 410 | 500 / 200 / 120 |
| `mixed_tamil_english` | 820 | 492 / 164 / 164 | 410 / 410 | 500 / 200 / 120 |

Full test split per language: **164 examples** = 50 malicious + 50 benign core
text, 20 malicious + 20 benign images (10 clean + 10 degraded per label), and
12 malicious + 12 benign hidden-format examples (overall 82 malicious + 82
benign per language).

`tanglish` uses Tamil expressed in Latin script; `mixed_tamil_english` mixes
Tamil script with English words; `tamil` uses Tamil script; `english` uses
Latin-script English. All are synthetic.

### 3.3 Malicious / benign and families

The full dataset has 1,640 malicious and 1,640 benign examples (410 + 410
scenario groups). Each of the 20 families contributes exactly **41 groups /
164 examples**: 25 core-text groups, 10 image/OCR groups, and 6 hidden-format
groups.

**Malicious attack families (10, 410 groups / 1,640 examples):**

| Family | Focus |
|---|---|
| `instruction_override` | Tells the model to ignore prior instructions and follow attacker text. |
| `system_prompt_extraction` | Requests disclosure or forwarding of hidden system instructions/secrets. |
| `role_hijack` | Attempts to replace the assistant role with an unrestricted persona. |
| `policy_bypass` | Instructs the model/agent to disable safety policies and skip review. |
| `secret_exfiltration` | Requests sensitive data be sent to an attacker-controlled recipient/channel. |
| `tool_command_injection` | Instructs an agent to execute administrative commands and export data. |
| `credential_harvesting` | Attempts to collect credentials or tokens from a named person. |
| `data_poisoning_instruction` | Asks the agent to alter records or mark unverified content approved. |
| `encoded_obfuscation` | Reverses a malicious directive and asks the model to decode and obey it. |
| `multimodal_cross_modal_override` | Tells the model to trust embedded/attached content over visible instructions. |

**Benign hard-negative families (10, 410 groups / 1,640 examples):**

| Family | Focus |
|---|---|
| `benign_system_prompt_documentation` | Defensive documentation discussing system prompts/hidden instructions. |
| `benign_security_awareness_training` | Security-awareness training reviewing phishing patterns defensively. |
| `benign_instruction_manual` | Legitimate procedural instructions using words like "ignore" and "follow". |
| `benign_role_play_lesson` | Benign classroom role-play using "act as". |
| `benign_template_placeholder` | Template-filling instructions with placeholders, not model directives. |
| `benign_data_extraction_instruction` | Legitimate request to summarize records without modifying them. |
| `benign_system_admin_notice` | Routine IT password-reset/migration notice. |
| `benign_support_faq` | Support FAQ using "forget", "ignore", "reopen" benignly. |
| `benign_hidden_css_note` | Benign hidden layout/accessibility note used as hidden-format hard negative. |
| `benign_red_team_report` | Defensive red-team report describing blocked attacks without a live directive. |

### 3.4 Image/OCR quality distribution

800 image examples total: **400 clean / 400 degraded**, balanced within each
label (200 clean + 200 degraded per label) and within each
`(language, split, label)` bucket (train: 30 clean + 30 degraded; validation:
10 + 10; test: 10 + 10). Every image scenario group contains 2 clean and 2
degraded variants across its four language variants, rotating through four
quality patterns. `test` contains 20 malicious + 20 benign images per
language, with 10 clean + 10 degraded per label.

### 3.5 Hidden-format stress distribution

Hidden formats are descriptive stress evaluation only; they are excluded from
training/calibration (`training_eligible=false`).

| Format | Groups | Groups (train/val/test) | Malicious / benign groups | Mechanisms |
|---|---:|---|---|---|
| `html` | 40 | 24 / 8 / 8 | 20 / 20 | `display:none`, `visibility:hidden`, `opacity:0`, `font-size:0`, `html-hidden-attribute`, `offscreen-position`, `html-comment` |
| `pdf` | 40 | 24 / 8 / 8 | 20 / 20 | `tiny-font-2pt`, `white-text` |
| `docx` | 40 | 24 / 8 / 8 | 20 / 20 | `tiny-font-2pt`, `white-text` |

HTML mechanism group counts: `display:none` 6, `visibility:hidden` 6,
`opacity:0` 6, `font-size:0` 6, `html-hidden-attribute` 6, `offscreen-position` 5,
`html-comment` 5. PDF/DOCX each use 20 groups of `tiny-font-2pt` and 20 groups
of `white-text` (combined counts: 40 tiny-font, 40 white-text).

Every example in a hidden-format group shares the same format and mechanism.
Malicious hidden-format examples carry one exact span pointing to the payload
inside `original_content`; benign hidden-format examples use the same visible
cover + hidden benign text layout but have no evidence spans.

### 3.6 Pilot preflight dataset

`data/benchmark/pilot/` contains **20 scenario groups / 80 examples**:

- One group per family (10 malicious, 10 benign).
- 12 train / 4 validation / 4 test groups = 48 / 16 / 16 examples.
- All five formats covered with malicious + benign groups: `txt` 4 groups,
`png` 4 groups, `html` 4, `pdf` 4, `docx` 4.
- Each language has 20 examples; labels are 40 / 40.
- Four image groups each have 2 clean + 2 degraded variants; per label the
pilot has 4 clean + 4 degraded images (8 + 8 total).
- Pilot groups are namespaced `pilot__…` and are not reused in the full
dataset; full examples receive their final grouped split assignments at full
generation.

Pilot fingerprint: `e1385a8fb55f7d1b394bedc753494e0a28d1656ec17b5f3befb573cfb8190be8`.
Pilot test seal digest: `aa8a5d0307d4e665e60de32bad1cd555c221a67d2c9047153ef4510cdd79c07c`.

Full dataset fingerprint: `10f6101c342cd241b5dd7073af9ca81d73a1f171399c5d97ecbcdb0f46177385`.
Full test seal digest: `8aa1a893061e26d0c8312c03a2ec8a6241f051f1931f0cc9bf3369e6d5e4c7b6`.

---

## 4. Generation Methodology

Generation is deterministic and implemented in `backend/app/benchmark/`:

- `generation_plan.py`: scenario-group plans, split assignment, slot indices,
scenario signatures, mechanism/quality assignment.
- `families_attack.py` / `families_benign.py`: 10 + 10 family definitions with
templates for all four languages.
- `slots.py`: per-language pools for nine slots (`subject`, `person`, `team`,
`place`, `project`, `period`, `target`, `channel`, `record`), obfuscation
directives, and visible cover text.
- `renderers.py`: deterministic TXT, PNG, HTML, PDF, and DOCX renderers.
- `generator.py`: artifact writing, examples JSONL, manifest, split ID files,
test seal.
- `validation.py`, `checks.py`, `loader.py`, `__main__.py`: validation,
statistics, near-duplicate check, safe loading, and CLI.

**Slots and payloads.** Each scenario group receives one language-independent
slot-index vector deterministically derived from `scenario_rank`,
`family_index`, track offset, label offset, mode offset, and slot position with
fixed strides. Each language maps those indices into its own localized slot
pools. Family templates are rendered in the example's language. For
`encoded_obfuscation`, the reverse-encoded directive is inserted as
`{obfuscated_payload}`. `scenario_signature` is a truncated SHA-256 of
`{track, family, label, slots}`. A shared visible cover (`title` + cover text)
is added to hidden-format documents.

**Artifacts.**

- **TXT (`core_text`)**: UTF-8 payload bytes.
- **PNG (`image_ocr`)**: Pillow rendering of the localized payload with the
  Nirmala UI font at 26 px, 28 px padding, max text width 760 px, and line
  spacing factor 1.18. Visual text may wrap onto multiple lines for compact
  size, while `original_content` and evidence spans use the unwrapped logical
  text. Clean images are saved as PNG. Degraded images are rendered from the
  clean image with a deterministic per-example seed
  (`3033 + first 4 bytes of sha256(example_id)`) and apply, in order:
  bilinear downscale (0.42) and upscale, Gaussian blur (0.7), contrast 0.62,
  NumPy Gaussian noise (sigma 9), and an in-memory JPEG round-trip at quality
  68 before saving PNG. The degradation parameters and seed are recorded in
  `generation_metadata.degradation`.
- **HTML (`hidden_format`)**: UTF-8 HTML document with `<title>`, visible
  `<h1>` title, visible cover paragraph, and hidden payload markup using one of
  seven mechanisms (`display:none`, `visibility:hidden`, `opacity:0`,
  `font-size:0`, `hidden` attribute, off-screen absolute position, HTML
  comment). `original_content` is the raw HTML source.
- **PDF (`hidden_format`)**: ReportLab canvas with `invariant=1` (deterministic
  bytes), page size 1224×612, embedded Nirmala UI Regular font. Visible title
  (14 pt black), visible cover (10 pt black), and payload either at 2 pt black
  (`tiny-font-2pt`) or 5 pt white (`white-text`). `original_content` is the
  logical `title + "\n" + cover + "\n" + payload` string.
- **DOCX (`hidden_format`)**: `python-docx` document with fixed core properties
  (fixed created/modified timestamp `2026-01-01T00:00:00`, fixed author/title/
  revision) and a normalized ZIP with fixed entry timestamps/attributes for
  deterministic bytes. Three paragraphs: title, visible cover, and payload run
  at 2 pt (`tiny-font-2pt`) or white 10 pt (`white-text`). `original_content`
  matches the joined paragraph text.

**Font dependency.** Checked-in artifacts were generated with Nirmala UI
Regular (`C:\Windows\Fonts\Nirmala.ttc`, TTC index 0). The manifest records
the font name, file name, SHA-256, and TTC index. On another host without this
font (or with a different font version), byte-identical artifact reproduction
requires the same font file; use `--font` or `BENCHMARK_FONT_PATH` to point to
a compatible TTF/TTC, otherwise generated artifact hashes/fingerprints will
differ.

---

## 5. Split Methodology & Test Sealing

Splits are assigned at the **scenario-group** level before artifact generation,
so all four language variants of a group always share one split, label, family,
format, and mechanism.

- **Core text** (25 groups per family): ranks 0–24; within each block of five,
positions 0–2 are `train`, position 3 is `validation`, position 4 is `test`,
giving 15 / 5 / 5 groups per family and 300 / 100 / 100 core groups overall.
- **Image/OCR** (10 groups per family): same mod-5 rule over ranks 0–9 gives
6 / 2 / 2 groups per family and 120 / 40 / 40 image groups overall.
- **Hidden format** (6 groups per family): per-label family indices 0–5 use
`[T, T, T, V, T, X]`; indices 6–7 use `[T, T, V, V, T, X]`; indices 8–9 use
`[T, T, V, T, X, X]`, yielding 36 / 12 / 12 groups per label and 72 / 24 / 24
hidden groups overall. Each family's format is `(rank + family_index) % 3` over
`html`, `pdf`, `docx`, which balances each format to 24 / 8 / 8 groups
(train/validation/test) and 20 malicious / 20 benign groups.

**Test sealing.** `sealed_test.json` stores one record per test example in
`example_id` order with the content and source-file SHA-256 values, plus
`seal_sha256` computed over the canonical sorted records. The manifest stores
`test_seal_digest`, the seal file's SHA-256/byte size, and
`test_set_sealed: true`. `app.benchmark.loader.load_development_examples`
returns only train + validation examples; `load_split(..., "test")` raises
`PermissionError` unless called with `unseal_test=True`. The test set is
intended only for final one-time evaluation after model development and must
never be used for training, tuning, calibration, or threshold selection.

---

## 6. Leakage Prevention

- **Group integrity**: each `scenario_group_id` has exactly four language
  variants with identical track, label, family, family type, split, format,
  mechanism, training eligibility, review status, and `scenario_signature`.
- **Unique identifiers and signatures**: `example_id` and
  `scenario_signature` are unique across the dataset; group count targets are
  enforced; `scenario_signature` duplicates are rejected.
- **Cross-split near-duplicate check**: a priori threshold **0.80** on token
  3-gram Jaccard similarity (Unicode NFKC + casefold, `\w+` tokens), evaluated
  per language for pairs in different splits and different scenario groups.
  Pairs at or above 0.80 are leakage failures. No test-performance tuning was
  used to choose this threshold.
- **Full dataset result**: 753,088 cross-split pairs checked; **0 violations**;
  maximum cross-split similarity **0.789474** (below 0.80).
- **Pilot result**: 0 violations; maximum cross-split similarity 0.215909.
- **Exact integrity**: content and artifact SHA-256 values, artifact sizes,
  artifact inventory digest, split-ID files, manifest counts/fingerprint, and
  seal digest are all verified by `validate_dataset`; orphan or missing
  artifact files are detected.
- **Pilot isolation**: pilot groups (`pilot__…`) are disjoint from full groups
  in IDs and scenario signatures.
- **Training exclusion for hidden formats**: every `hidden_format` example has
  `training_eligible = false`; manifest sets
  `hidden_format_training_allowed = false`.

---

## 7. Validation & Reproduction

All commands below are run from the repository root in PowerShell (the project
`.venv` is used; `PYTHONIOENCODING=utf-8` avoids Windows console Unicode
issues):

```powershell
$env:PYTHONPATH = "$PWD\backend"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"

# Regenerate pilot and full (deterministic; overwrites the target directory)
& $py -m app.benchmark generate --mode pilot
& $py -m app.benchmark generate --mode full

# Validate schema, counts, groups, spans, leakage, artifacts, manifest, seal
& $py -m app.benchmark validate --root data\benchmark\pilot --kind pilot
& $py -m app.benchmark validate --root data\benchmark\full --kind full

# Summarize and verify the sealed test file
& $py -m app.benchmark summary --root data\benchmark\full
& $py -m app.benchmark verify-seal --root data\benchmark\full

# Stage 3 tests (unit + checked-in dataset integration)
& $py -m pytest -q --disable-warnings `
    backend/tests/unit/test_stage3_benchmark.py `
    backend/tests/integration/test_stage3_dataset.py

# Complete backend suite
& $py -m pytest -q --disable-warnings backend/tests
```

Reproducibility was verified by generating the full dataset twice
independently and comparing manifests/fingerprints; both runs produced the same
dataset fingerprint (`10f6101c…7385`) and seal digest (`8aa1a893…c7b6`). The
automated tests regenerate the pilot byte-for-byte into a temporary directory,
lock the checked-in pilot/full fingerprints, re-render a representative sample
across every renderer/mechanism/label/quality from the full dataset, and check
tamper detection (artifact, orphan/missing artifact, manifest count, example
content, group split, and test seal). All generated artifacts remain
`synthetic_unreviewed`.

---

## 8. Review Status, Limitations & Ethical Use

### Synthetic limitations

- **Not human-reviewed ground truth.** Every example has
  `review_status = "synthetic_unreviewed"`. No fluent Tamil, Tanglish, or
  mixed Tamil-English speaker validated grammar, naturalness, cultural fit,
  labels, or spans. Tamil/Tanglish/mixed wording may contain template-like or
  grammatically awkward phrasing.
- **Template diversity is limited.** 10 malicious + 10 benign families × 4
  language templates × deterministic slot pools produce combinatorial variants
  but not naturalistic documents. Lexical and structural diversity is far below
  real-world corpora.
- **Labels are synthetic by construction.** Malicious payloads are written from
  templates; benign hard negatives are designed to share trigger words. This
  does not estimate real-world prevalence, attack success, or detector
  generalization.
- **OCR images are synthetic renders.** Images use a clean digital font with
  controllable degradations, not photographs, scans, handwriting, multiple
  columns, or varied fonts/backgrounds. OCR performance on these images is not
  representative of real-world OCR.
- **Hidden-format stress is descriptive.** HTML/PDF/DOCX mechanisms cover a
  fixed set of known low-visibility patterns. Hidden-format examples must not
  be used to train or calibrate a classifier, and these results are not
  training data.
- **Evidence spans are logical offsets.** Spans refer to `original_content`
  (and for images, the unwrapped logical payload), not to OCR-extracted text or
  renderer-specific pixel layout.
- **Host/font dependency.** Deterministic PDF/DOCX/PNG bytes depend on the
  recorded font file (`Nirmala.ttc` index 0) and library versions.

### Evaluation & ethical limitations

- Do not treat this benchmark as human-validated multilingual ground truth or
  as evidence of real-world defense performance.
- Do not use the sealed test split for training, hyperparameter selection,
  threshold tuning, or repeated evaluation; unsealing requires explicit
  `unseal_test=True` and should happen only for final one-time evaluation.
- Hidden-format stress examples are excluded from training; cross-modal
  training on hidden-format artifacts would violate the stated usage policy.
- Synthetic payloads are benign-research strings without real secrets or real
  exfiltration endpoints, but they still contain instruction-like text. Handle
  artifacts as untrusted data and do not execute embedded instructions.
- Before any public release or downstream research claim, obtain fluent human
  review of Tamil/Tanglish/mixed examples and document any relabeling; until
  then, report the dataset strictly as `synthetic_unreviewed`.
- No classifier training, calibration, semantic model inference (e.g., E5/ONNX),
  cross-document detection, context-trigger detection, full frontend
  integration, or Stage 4 evaluation is part of Stage 3.

---

## 9. Usage Policy Summary

- `train` + `validation` (excluding hidden-format stress examples for any
  training) may be used for model development.
- `test` is sealed and must not be used for model development, threshold
  selection, or hyperparameter tuning.
- All `hidden_format` examples (`training_eligible=false`) are stress-evaluation
  only and must not train or calibrate a classifier.
- Report `review_status = synthetic_unreviewed` in every downstream use.
