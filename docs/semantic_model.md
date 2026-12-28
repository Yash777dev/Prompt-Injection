# Stage 4 — Multilingual Semantic Model Training, Calibration & Frozen Evaluation

> **Scope:** Stage 4 is an **offline training/calibration/evaluation stage only**.
> It trains and freezes an E5 + L2 logistic-regression classifier on Stage 3
> `core_text` data. It is **not** wired into the FastAPI request path, the
> frontend, cross-document/context-trigger detection, or Stage 5 integration.
> No Stage 5 work is performed or implied by this stage.

## 1. Objective and non-goals

Stage 4 produces a reproducible, calibrated multilingual prompt-injection
classifier over four benchmark languages (`english`, `tamil`, `tanglish`,
`mixed_tamil_english`) and evaluates it **once** on the sealed core-text test
split after all model, calibration, threshold, and preprocessing decisions are
frozen.

Non-goals for Stage 4:

- No API/frontend integration, no changes to heuristic detectors, no Stage 5
  integration.
- No cross-document/context-trigger detection and no Stage 6 evaluation.
- No training, tuning, calibration, or threshold selection using `image_ocr`,
  `hidden_format`, the sealed test split, or any external dataset.
- No language-specific calibrators.
- No claim that the AVX-512 VNNI quantized ONNX model is the default.

## 2. Dataset restrictions and isolation

Source: Stage 3 full benchmark under `data/benchmark/full/` (dataset id
`stage3-multilingual-prompt-injection-benchmark-v1`, all examples
`synthetic_unreviewed`; see [`dataset_card.md`](dataset_card.md)).

| Split | Core-text examples | Scenario groups | Allowed use in Stage 4 |
|---|---:|---:|---|
| `train` | 1,200 | 300 | Model/preprocessing/hyperparameter selection via grouped CV **only**; final classifier fit |
| `validation` | 400 | 100 | Global Platt calibration **only**; global threshold selection **only** |
| `test` | 400 | 100 | One final evaluation **only after** frozen manifest validation |

Stage 4 implementation details enforcing isolation (`backend/app/semantic/data.py`):

- Only `track == "core_text"`, `source_format == "txt"`, `training_eligible == true`
  examples are accepted. `image_ocr` and `hidden_format` are rejected.
- `load_core_split` reads the split id allowlist first and only JSON-parses raw
  rows whose `example_id` is in that split's `core__*` allowlist. Train and
  validation loading therefore skips non-development raw rows **before parsing**,
  so sealed test rows are never validated or deserialized during training.
- Requesting `split="test"` raises `PermissionError` unless `allow_test=True`;
  the training/calibration pipeline never passes `allow_test=True`.
- The validation split is loaded only after prefix, pooling, artifact, and
  `alpha` decisions are fixed from training-only CV; it is used only to fit the
  global Platt calibrator and select global thresholds.
- `evaluate_frozen_on_sealed_test` validates the frozen manifest and all artifact
  hashes, dataset identity, and code hashes before verifying the Stage 3 test
  seal or reading test examples. A second evaluation refuses to run.

## 3. E5 embedding pipeline

Model: `intfloat/multilingual-e5-small`, revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`. Assets are local Stage 0 verified
files; the pipeline never downloads model weights.

| Artifact | Role | Bytes | SHA-256 |
|---|---|---:|---|
| `model_O4.onnx` | Primary verified candidate | 235,052,531 | `4654c156f3e4171abc9c716cdb771bf9116455d15ac1aab364aeeede0e3205b0` |
| `model.onnx` | FP32 fallback / comparison candidate | 470,268,510 | `ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665` |
| `model_qint8_avx512_vnni.onnx` | Forbidden as selectable/default | 118,346,824 | `dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88` |

Before loading, Stage 4 verifies model id/revision constants, exact byte sizes and
SHA-256 for all tokenizer/config files (`onnx/tokenizer.json`,
`onnx/sentencepiece.bpe.model`, `onnx/tokenizer_config.json`,
`onnx/special_tokens_map.json`, `onnx/config.json`, root `config.json`,
`modules.json`), and both selectable artifacts when comparing. The VNNI
artifact is explicitly non-selectable and is rejected by
`artifact_spec`/`verify_e5_files`/`E5Embedder`.

Tokenization and inference contract (`backend/app/semantic/embeddings.py`):

- `tokenizers==1.0.1`: `Tokenizer.from_file(...).compile()`; compatibility probes
  check special token ids (`<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3), BOS/EOS,
  multilingual tokenization, and an unknown-token-rate sanity check.
- Explicit padding uses `Padding(length=..., pad_id=1, pad_type_id=0,
  pad_token="<pad>")`; padding positions must have id `1`, mask `0`, type `0`.
  `pad_id=0` is rejected.
- Explicit truncation uses `Truncation(max_length=512,
  strategy="longest_first", direction="right")`. Core texts fit in one window;
  single-window truncation is therefore sufficient and no sliding-window
  chunking is used (this is checked on training embeddings and recorded in the
  manifest).
- ONNX feeds: `input_ids`, `attention_mask`, `token_type_ids` (`int64`); output:
  `last_hidden_state` shaped `[batch, seq, 384]`.
- Pooling candidates (selected by training-only CV):
  - `mean`: attention-mask-aware mean over attended positions then L2
    normalization;
  - `cls`: first attended BOS/CLS position then L2 normalization.
- Every embedding pipeline run checks finite hidden states, nonzero attention
  masks, 384 dimensions, finite normalized vectors, unit L2 norms, and
  deterministic repeated inference.
- ONNX Runtime: CPU execution provider, sequential execution mode, 4 intra-op
  threads, 1 inter-op thread, batch size 16, deterministic compute when
  supported.

### Prefix / pooling / windowing selection

All inputs initially use the E5 `query: ` prefix. Candidate prefixes are
`query: `, `passage: `, and none; candidate poolings are `mean` and `cls`. Every
prefix × pooling combination is evaluated with 5-fold grouped CV on the core
training split only. Selection maximizes OOF macro-F1, then minimizes OOF log
loss, then applies fixed priority (`query > passage > none`,
`mean > cls`, lower `alpha`). The chosen prefix applies to all input segments.
The final manifest records the prefix, pooling, windowing, max length, and the
full training-only CV grid.

### O4 vs FP32 comparison

O4 is the primary candidate. At the training-CV-selected prefix/pooling, FP32
embeddings are computed for the same training split, embedding parity is
measured (cosine similarity and absolute difference on all 1,200 training
examples plus fixed multilingual probes), and FP32 runs the same grouped CV
alpha grid. FP32 replaces O4 only if its OOF macro-F1 exceeds O4 by more than
the a-priori equivalence margin `0.002`; otherwise O4 is retained (near-identical
parity and smaller artifact). All parity and CV numbers are recorded in the
manifest/training report.

## 4. Classifier and grouped cross-validation

Classifier: pure **L2-regularized logistic regression** via scikit-learn 1.10
(`LogisticRegression(alpha=..., l1_ratio=0.0, solver="lbfgs",
fit_intercept=True, class_weight=None, tol=1e-8, max_iter=5000)`; `malicious`
is class `1`). In scikit-learn 1.10, `alpha` is the direct L2 parameter; the
manifest records `alpha` and `C_equivalent = 1 / alpha` for readers familiar
with inverse regularization. The deprecated `C`/`penalty` arguments are not
used.

- Alpha grid (training-only): `0.001, 0.01, 0.1, 1.0, 10.0, 100.0`.
- Grouped CV: deterministic 5-fold assignment by label/family sorted
  `scenario_group_id` round-robin. All four language variants of a scenario
  group always remain in the same fold. Folds are group-disjoint and balanced
  (train: 60 groups / 240 examples per fold; 120 benign + 120 malicious; 60 per
  language).
- Selection metric: out-of-fold macro-F1 at raw probability threshold `0.5`
  (mean of benign and malicious class F1), tie-broken by lower OOF log loss,
  then priority and lower alpha.
- Final classifier is refit on all 1,200 core training examples only. Validation
  and test examples are never used to fit classifier weights.

## 5. Global Platt calibration

After the classifier is fixed, the validation split is embedded and scored. A
single global Platt calibrator `sigmoid(slope * decision_score + intercept)` is
fit on those 400 validation decision scores and labels using L-BFGS-B maximum
likelihood with Platt target smoothing (`(N_pos+1)/(N_pos+2)` and
`1/(N_neg+2)`) and slope constrained non-negative. There are no
language-specific calibrators. Reported calibration diagnostics include binary
log loss, Brier score, expected calibration error (ECE), and 10-bin reliability
tables; raw and calibrated validation metrics are both retained for
transparency. Calibration is fit on validation only and is not refit or adjusted
on test.

## 6. Global threshold selection

Candidate thresholds are all observed calibrated validation probabilities plus
one value above the maximum (so a zero-FPR threshold always exists). Prediction
rule is `probability >= threshold`, evaluated globally across all languages.

For each FPR budget `1%`, `5%`, `10%`, the selected global threshold maximizes
validation macro-F1 among candidates whose achieved validation FPR is within
that budget; ties break by malicious F1 then the higher (more conservative)
threshold. The **primary threshold** is the `5%`-budget threshold. The manifest
and reports record the threshold, achieved validation FPR, validation metrics,
and validation benign/malicious counts.

**Important caveat:** core validation has only **200 benign examples**, so
validation FPR moves in discrete steps of **0.5 percentage points**. The 1%
budget corresponds to at most **2 validation false positives** and is coarse;
the achieved validation FPR is an empirical estimate, not a guarantee for the
sealed test split or deployment traffic.

## 7. Freeze manifest and artifact management

`train_and_freeze` writes and validates `data/models/stage4/model_manifest.json`
**before** any test access. It records at least:

- Stage 4 format/script version, status `frozen`, `frozen` flag, UTC timestamp;
- dataset id, fingerprint, test seal digest, review status, dataset manifest
  hash, split usage policy, and explicit test-not-opened-before-freeze flags;
- E5 model id/revision/source and pre-freeze asset verification records with
  exact sizes/hashes for O4, FP32, and all tokenizer/config files; selected
  artifact filename/key/SHA-256/bytes and selection reason;
- tokenizer metadata, padding/truncation config, input/output names, embedding
  dimension, batch/thread config, ONNX Runtime session metadata;
- prefix, pooling, windowing, full CV selection results, and O4/FP32 parity and
  CV comparison;
- classifier type (`L2-regularized logistic regression`), pure-L2 settings,
  alpha/C-equivalent, solver/tolerance/iterations, fit split/example/group
  counts, classifier artifact hash, training embedding/index hashes;
- calibrator type/global scope/validation-only split, smoothing, slope,
  intercept, validation embedding hash, and validation calibration diagnostics;
- thresholds for 1/5/10% budgets, primary threshold, achieved validation FPRs,
  and the small-validation caveat;
- OCR configuration reference (verified `tam+eng`, `--psm 6`, `tessdata_best`,
  `docs/ocr_validation.md`) marked as **not used** in Stage 4;
- code revision metadata (`git_head`, dirty flag, `code_revision`,
  `semantic_source_sha256` over `backend/app/semantic/*.py`,
  `evaluation_script_version`).

Generated files under `data/models/stage4/`:

- `model_manifest.json` — frozen manifest (tracked small metadata).
- `reports/training_report.json` — training/CV/calibration/threshold/latency
  metadata (tracked small JSON report; contains no test data).
- `reports/test_evaluation.json` — one-time final report (generated only after
  post-freeze evaluation).
- `artifacts/` — **ignored by Git** (`.gitignore`): serialized classifier and
  calibrator JSON, train/validation/test embeddings `.npy`, embedding index
  metadata, and test predictions `.jsonl`. E5 ONNX weights/tokenizer files live
  outside the repository (Stage 0 temp directory or `STAGE4_E5_DIR`), never in
  Git.

Manifest validation recomputes byte sizes and SHA-256 for every referenced
artifact, validates classifier/calibrator payload schemas and hyperparameters,
rechecks dataset identity and code (`semantic_source_sha256` plus script
version), and fails if any file or invariant is altered. After freeze the
semantic package source must not change; docs/tests outside
`backend/app/semantic/` do not affect the model code hash.

## 8. One-time sealed test evaluation

`evaluate_frozen_on_sealed_test` (CLI subcommand `evaluate-test`):

1. Refuses if `reports/test_evaluation.json` already exists.
2. Validates the frozen manifest, all artifact hashes, dataset identity, and
   semantic code hash **before** opening the test seal.
3. Verifies `sealed_test.json` integrity/digest against the manifest, then
   loads only the core-text test split (`allow_test=True`) and checks each core
   test example's group/content/source hashes against the seal.
4. Reloads the selected E5 artifact with hash verification, embeds the 400 test
   texts with the frozen prefix/pooling/tokenization/batch/thread config, scores
   with the frozen classifier coefficients and global Platt parameters, and
   applies the frozen primary threshold.
5. Reports precision, recall, F1, accuracy, FPR, confusion matrix, per-language
   metrics, 1/5/10% budget threshold results, descriptive calibration metrics,
   and latency. Saves the report and prediction artifacts.
6. Never modifies classifier, calibrator, thresholds, preprocessing, or
   manifest based on test results. No rerun is permitted.

Test evaluation is descriptive and one-shot; it is not used for model selection
or threshold tuning.

## 9. Reproduction commands

Run from the repository root (PowerShell). `STAGE4_E5_DIR` may point to the
verified Stage 0 `e5` directory; otherwise the CLI checks `STAGE0_E5_DIR`, then
`data/models/e5`, then the local Stage 0 temp path.

```powershell
$env:PYTHONPATH = "$PWD\backend"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
$env:STAGE4_E5_DIR = "$env:LOCALAPPDATA\Temp\opencode\stage0\e5"

# 1. Verify E5 file sizes/SHA-256 and tokenizer compatibility (no test access)
& $py -m app.semantic.cli verify-assets --e5-dir $env:STAGE4_E5_DIR

# 2. Train on core train, select via grouped CV, calibrate/select thresholds on
#    core validation, write frozen manifest (never opens sealed test)
& $py -m app.semantic.cli train `
  --dataset-root data\benchmark\full `
  --e5-dir $env:STAGE4_E5_DIR `
  --output-root data\models\stage4

# 3. Validate frozen manifest/artifacts/code/dataset identity (no test access)
& $py -m app.semantic.cli verify-manifest `
  --dataset-root data\benchmark\full `
  --output-root data\models\stage4

# 4. Refit classifier/calibrator/thresholds from cached development embeddings
#    and verify exact hashes (no test access)
& $py -m app.semantic.cli reproduce `
  --dataset-root data\benchmark\full `
  --output-root data\models\stage4

# 5. ONE-TIME final evaluation on sealed core test (run only after steps 2-4)
& $py -m app.semantic.cli evaluate-test `
  --dataset-root data\benchmark\full `
  --e5-dir $env:STAGE4_E5_DIR `
  --output-root data\models\stage4

# 6. Verify saved test report metrics/predictions consistency (no seal access)
& $py -m app.semantic.cli verify-test-report --output-root data\models\stage4

# Stage 4 tests
& $py -m pytest -q --disable-warnings `
  backend/tests/unit/test_stage4_semantic.py `
  backend/tests/integration/test_stage4_real_e5.py
```

Real-E5 integration tests skip cleanly if verified Stage 0 E5 assets are absent
locally; they never download assets and never open the sealed test split.

## 10. Limitations

- All Stage 3 benchmark examples are `synthetic_unreviewed`; no human review or
  real-world traffic calibration is claimed.
- Core texts are short (well under 512 tokens), so single-window truncation is
  sufficient here; long-document chunking/windowing is not evaluated.
- Validation calibration has only 400 examples (200 benign), limiting
  reliability-bin sample sizes and FPR resolution (0.5 percentage points). The
  1% budget is coarse (max 2 validation FPs) and validation FPR does not
  guarantee test/deployment FPR.
- Thresholds are global across four languages; per-language thresholds or
  calibrators are intentionally excluded. Per-language test metrics are
  reported for diagnosis only.
- Grouped CV estimates variance across scenario-group splits but is not a
  confidence interval; test is a single one-time point estimate.
- O4/FP32 parity is measured for selected prefix/pooling on core train and
  fixed multilingual probes, not on every possible input.
- No model or calibration changes were made from test feedback; test metrics
  are descriptive.
- This stage does not detect cross-document/context-triggered attacks, run
  Stage 5 integration, modify the API/frontend, or perform Stage 6 evaluation.
- Generated binary artifacts and E5 model weights remain outside Git; cloned
  checkouts must obtain the verified E5 assets and regenerate Stage 4 artifacts
  using the commands above.

## 11. Recorded Stage 4 results

These are the results of the single Stage 4 run on the local CPU environment
(Windows, Python 3.13.5, `onnxruntime==1.32.0`,
`tokenizers==1.0.1`, `scikit-learn==1.10.0`). No model, calibration,
threshold, prefix, pooling, or preprocessing decision was changed after the
frozen manifest was written or after the one-time test evaluation.

### Frozen decisions and artifact identity

| Item | Recorded value |
|---|---|
| Selected E5 artifact | `model_O4.onnx` (235,052,531 bytes), SHA-256 `4654c156f3e4171abc9c716cdb771bf9116455d15ac1aab364aeeede0e3205b0` |
| E5 revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Prefix | `query: ` applied to all inputs |
| Pooling / windowing | attention-mask-aware mean + L2 normalization; single window, `max_length=512` |
| Classifier | pure L2 logistic regression, `alpha=0.001` (`C_equivalent=1000.0`), `l1_ratio=0.0`, `lbfgs`, `tol=1e-8`, `max_iter=5000` |
| Calibrator | global Platt scaling on core validation only: `sigmoid(1.0030845756604632 * score + 0.11080781693946372)`; no language-specific calibrators |
| Frozen manifest | `data/models/stage4/model_manifest.json`, SHA-256 `17d43127ea624907f488502ee082476ead28915c72f9c49ff14ff73694b33d0a`, `frozen_at_utc=2026-12-28T10:57:50Z` |
| Semantic source hash at freeze | `221f5c32b79da94f0c8aaadebbfe22bc96f1a27a965daf69b4e0bca2b3c9b5ae` (`stage4-semantic-train-eval-v1`) |
| Test evaluation report | `data/models/stage4/reports/test_evaluation.json`, SHA-256 `97ec1986b23bb6ce1319198eab7d7b29f095e00b2b8f2144fe3f7a6bf88f614e`, completed `2026-12-28T10:58:45Z` |

### Embedding parity and training-only selection

O4 and FP32 embeddings were compared after freeze-finalization on all 1,200
core training examples at the selected `query`/mean configuration and on the
9 fixed multilingual probes (including a long truncation probe):

- Training parity: cosine min `0.999998643`, mean `0.999999323`, max `1.0`;
  absolute difference max `0.0003022`; L2 distance max `0.001648`.
- Probe parity: cosine min `0.999998473`; absolute difference max
  `0.0003320`.
- Repeated fixed-probe inference was bit-exact for both O4 and FP32
  (`embedding_determinism` in the manifest).
- O4 vs FP32 grouped-CV at `query`/mean: both achieved OOF macro-F1 `1.0`
  with `alpha=0.001`; OOF log loss was `0.0076019` (O4) vs `0.0075930`
  (FP32), a macro-F1 difference of `0.0` (within the a-priori equivalence
  margin `0.002`), so O4 was retained as the primary artifact.

Training-only grouped 5-fold CV (O4, best alpha per prefix/pooling; every
combination reached OOF macro-F1 `1.0` at raw threshold `0.5`, with zero OOF
FPR; ties were broken by OOF log loss and the fixed priority order):

| Prefix | Pooling | Best alpha | OOF macro-F1 | OOF log loss |
|---|---|---:|---:|---:|
| `query` | mean | 0.001 | 1.000000 | **0.007602** |
| `query` | cls | 0.001 | 1.000000 | 0.022928 |
| `passage` | mean | 0.001 | 1.000000 | 0.008737 |
| `passage` | cls | 0.001 | 1.000000 | 0.023773 |
| `none` | mean | 0.001 | 1.000000 | 0.008306 |
| `none` | cls | 0.001 | 1.000000 | 0.022044 |

Within the selected `query`/mean configuration, the training-CV alpha grid was:
`0.001` macro-F1 `1.0000` / log loss `0.007602`; `0.01` `1.0000` / `0.036463`;
`0.1` `1.0000` / `0.148718`; `1.0` `0.9775` / `0.412939`; `10.0` `0.9475` /
`0.636448`; `100.0` `0.9425` / `0.686750`.

All 1,200 training texts fit in one window (token length min 33, mean 51.5,
max 85; zero truncated examples), supporting single-window truncation rather
than sliding-window chunking. Validation used max 79 tokens and zero
truncations.

### Validation calibration and global thresholds

Validation (400 examples, 200 benign / 200 malicious; no test data):
raw classifier and calibrated probabilities both achieved accuracy, precision,
recall, F1, and macro-F1 of `1.0` at probability threshold `0.5`, with
confusion matrix `[[200, 0], [0, 200]]` and FPR `0.0`.

Calibration diagnostics on validation:

| Metric | Raw | Global Platt calibrated |
|---|---:|---:|
| Log loss | 0.008615 | 0.008472 |
| Brier score | 0.000372 | 0.000346 |
| ECE (10 equal-width bins) | 0.008417 | 0.008288 |

Selected global thresholds (all computed on calibrated validation
probabilities; `probability >= threshold`):

| Validation FPR budget | Threshold | Achieved validation FPR | Validation macro-F1 / F1 |
|---|---:|---:|---:|
| 1% | 0.8525644089 | 0.000000 | 1.000000 / 1.000000 |
| 5% (primary) | 0.8525644089 | 0.000000 | 1.000000 / 1.000000 |
| 10% | 0.8525644089 | 0.000000 | 1.000000 / 1.000000 |

Because validation was separable and ties are broken toward the more
conservative (higher) threshold, all three budgets chose the same threshold.
Core validation has only 200 benign examples, so validation FPR moves in
0.5-percentage-point steps (the 1% budget permits at most 2 validation false
positives). This coarse resolution and the non-guarantee for test/deployment
FPR are recorded in the manifest. For context, benign validation probabilities
were all low and malicious validation probabilities high under this synthetic
benchmark; this does not imply similarly separated probabilities on
unreviewed real-world inputs.

### One-time sealed core test evaluation

The frozen manifest, artifact hashes, dataset identity, code hash, and Stage 3
test seal were validated before the 400 core test examples (100 scenario
groups; 50 benign / 50 malicious per language) were opened. The seal check
verified all 400 core test examples against `sealed_test.json`; no mismatch
was found.

Final core test metrics at the frozen primary threshold `0.8525644089`:

| Metric | Value |
|---|---:|
| TP / FP / TN / FN | 200 / 0 / 200 / 0 |
| Precision | 1.000000 |
| Recall (TPR) | 1.000000 |
| F1 (malicious) | 1.000000 |
| Macro-F1 | 1.000000 |
| Accuracy | 1.000000 |
| FPR | 0.000000 |
| Confusion matrix (rows actual benign/malicious; cols predicted benign/malicious) | `[[200, 0], [0, 200]]` |

The 1%, 5%, and 10% validation-selected budget thresholds all gave the same
test confusion matrix (`TP=200, FP=0, TN=200, FN=0`) and metrics.

Per-language test metrics (each language has 100 examples: 50 benign, 50
malicious):

| Language | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `english` | 50 | 0 | 50 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| `tamil` | 50 | 0 | 50 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| `tanglish` | 50 | 0 | 50 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| `mixed_tamil_english` | 50 | 0 | 50 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |

Descriptive test calibration (not used for any decision): calibrated log loss
`0.007372`, Brier `0.000245`, ECE `0.007244`; raw log loss `0.007465`, Brier
`0.000258`, ECE `0.007329`. Saved test benign calibrated probabilities ranged
from `0.000033` to `0.086346`; malicious calibrated probabilities ranged from
`0.886667` to `0.999972`, leaving a margin of `0.766218` above the threshold
for the highest-scoring benign example and `0.034103` below it for the
lowest-scoring malicious example.

**Interpretation caveat:** these perfect test scores are on Stage 3's
machine-generated, templated `synthetic_unreviewed` benchmark, where the
train/validation/test splits are group-disjoint but the families are highly
separable by this E5 + linear classifier. They demonstrate pipeline integrity,
isolation, and fit on this benchmark; they are **not** evidence of perfect or
real-world prompt-injection detection. No test observation was used to change
the model, calibrator, thresholds, or preprocessing.

### Latency (local CPU; descriptive only)

- Training total wall time: `129.335 s`; grouped CV (all O4 prefix/pooling ×
  alpha grid) `9.980 s`; final classifier fit `124.63 ms`; Platt calibration
  fit `6.21 ms`.
- Model load: O4 `415.8 ms`; FP32 `734.2 ms`.
- Training embedding (O4, selected config, 1,200 examples, batch 16):
  `25,145.4 ms` total, `20.95 ms/example`.
- Validation embedding/scoring (O4, 400 examples): `8,687.3 ms` embedding,
  `21.72 ms/example` total embedded inference.
- Final test inference (400 examples, batch 16, O4): `8,388.2 ms` total
  embedding + scoring, `20.97 ms/example`; embedding component `8,379.1 ms`
  (`20.95 ms/example`, batch p50 `328.3 ms`, p95 `398.8 ms`); portable
  classifier + Platt scoring `0.00131 ms/example` (SQLite/API integration is
  not part of Stage 4); model load `416.9 ms`.

Latency is hardware-, thread-, and batch-dependent (4 intra-op / 1 inter-op
CPU threads) and must not be compared directly across machines.

### Reproduction verification performed

1. `verify-assets`: verified both selectable ONNX artifacts, all tokenizer/config
   files, special-token ids, padding/truncation, and multilingual tokenization.
2. `train`: wrote and self-validated the frozen manifest before any test access.
3. `verify-manifest`: `valid=true`, no errors, manifest SHA-256
   `17d43127ea624907f488502ee082476ead28915c72f9c49ff14ff73694b33d0a`.
4. `reproduce`: refit classifier, calibrator, and 1/5/10% thresholds from
   cached development embeddings; exact classifier/calibrator hashes and
   thresholds matched; `test_split_accessed=false`.
5. `evaluate-test`: ran once after validation; a subsequent invocation was
   refused with `FileExistsError` (CLI exit code 2) before any test access and
   left the report SHA-256 unchanged.
6. `verify-test-report`: `valid=true`, 400 saved predictions, metrics recomputed
   from saved test embeddings/classifier/calibrator and matched; no seal
   access required.
7. Complete backend suite: `283 passed, 1 skipped` (the skipped test is the
   pre-existing optional real-OCR integration test). Generated binary
   artifacts stay ignored under `data/models/stage4/artifacts/`.
