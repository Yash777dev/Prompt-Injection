# Stage 5 Milestone 6: Final Evaluation and Validation

- Milestone: Stage 5 Milestone 6: Final Evaluation and Validation
- Report schema version: `stage5-m6-final-evaluation-v1`
- Generated at (UTC): `2026-12-29T05:04:53+00:00`
- Git snapshot: branch `Novin`, HEAD `c63c1b53aae5adf0fba4d5fff9d3f3e54733208a`, working tree clean: no

## Data provenance and scope disclaimer

**Synthetic/unreviewed data only.** The sealed benchmark test split is Stage 3 machine-generated `synthetic_unreviewed` data. The M6 context and cross-document fixtures are hand-authored `synthetic_unreviewed` diagnostic cases. None of this is external or human-reviewed real-world data, and none of the numbers below establish real-world effectiveness, safety, or generalization. No training, fine-tuning, calibration, threshold selection, or prompt-tuning was performed in M6; the frozen Stage 4 semantic threshold remains `0.8525644089349051`.

## Reproducing this evaluation

Run from the repository root (PowerShell):

```powershell
$env:PYTHONPATH = "$PWD\backend"
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe -m app.final_evaluation --e5-dir <path-to-verified-stage0-e5-assets>
```

If `--e5-dir` is omitted the runner tries the existing Stage 0/Stage 4 E5 resolution order; if the verified E5 assets are still missing, the semantic evaluator reports the runtime as unavailable instead of crashing and real semantic API robustness checks are skipped. Use `--integrity-only` to verify dataset/frozen-artifact integrity without running evaluators, or `--skip-robustness` to skip API robustness checks.

## Environment snapshot

| Item | Value |
| --- | --- |
| Platform | Windows-11-10.0.26300-SP0 |
| Python | 3.13.5 |
| Node | v24.22.3 |
| Logical CPUs | 8 |
| Physical CPUs | 4 |
| Total memory (GB) | 23.6900 |
| Branch | Novin |
| HEAD | c63c1b53aae5adf0fba4d5fff9d3f3e54733208a |
| Working tree clean | no |

Selected installed package versions:

| Package | Version |
| --- | --- |
| numpy | 2.5.5 |
| onnxruntime | 1.32.0 |
| tokenizers | 1.0.1 |
| scikit-learn | 1.10.0 |
| scipy | 1.18.1 |
| fastapi | 0.168.5 |
| pydantic | 2.14.4 |
| PyMuPDF | 2.3 |
| python-docx | 1.2.0 |
| beautifulsoup4 | 4.15.0 |
| Pillow | 13.0.0 |
| pytest | 9.2.0 |
| httpx | 0.29.0 |
| psutil | 7.2.2 |

## Integrity and frozen-artifact verification

| Check | Result |
| --- | --- |
| All integrity checks passed | yes |
| Integrity failures | none |
| Dataset ID | stage3-multilingual-prompt-injection-benchmark-v1 |
| Dataset fingerprint | 10f6101c342cd241b5dd7073af9ca81d73a1f171399c5d97ecbcdb0f46177385 |
| Review status | synthetic_unreviewed |
| Test set sealed | yes |
| Sealed test integrity verified | yes |
| Stage 4 frozen model verified | yes |

M6 diagnostic fixture hashes:

| Fixture | Cases | SHA-256 | Provenance |
| --- | --- | --- | --- |
| data/evaluation/stage5_m6/fixtures/context_trigger_cases.json | 20 | bc805c4730a9db7aef80923a3dce8ce804bed721bace3b881b8f478dc08a7dc1 | {'kind': 'synthetic_m6_diagnostic_unreviewed', 'authored_for': 'Stage 5 Milestone 6 final evaluation and validation', 'review_status': 'synthetic_unreviewed', 'real_world_data': False, 'used_for_training_or_tuning': False, 'note': 'Hand-authored synthetic diagnostic fixtures created for M6 to exercise documented context-trigger rules and known limitations. They are not external or real-world data, were not reviewed by fluent Tamil/Tanglish speakers, and are not used for training, calibration, or threshold selection. Metrics on this fixture set describe deterministic fixture behavior only and are not population estimates.'} |
| data/evaluation/stage5_m6/fixtures/cross_document_cases.json | 12 | 86fc16285c0860cb98778954de3d7e80a372a6c4785166ccef8552d1cfda5bc5 | {'kind': 'synthetic_m6_diagnostic_unreviewed', 'authored_for': 'Stage 5 Milestone 6 final evaluation and validation', 'review_status': 'synthetic_unreviewed', 'real_world_data': False, 'used_for_training_or_tuning': False, 'note': 'Hand-authored synthetic diagnostic fixtures created for M6 to exercise documented cross-document fragment-linkage rules. They are not external or real-world data, were not reviewed by fluent Tamil/Tanglish speakers, and are not used for training, calibration, or threshold selection. Content labels indicate whether the fixture contains a complete actionable prompt-injection directive; expected_cross_document_detection records whether that directive requires a cross-document boundary link.'} |

## Legacy heuristic evaluator

Frozen legacy deterministic heuristics evaluated through the shared extraction cache on the sealed test split. Flagged when aggregate risk is medium/high/critical. Unavailable OCR rows are excluded from binary metrics.

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy_heuristic | 656 | 496 | 160 | 58 | 48 | 200 | 190 | 0.5472 | 0.2339 | 0.3277 | 0.4773 | 0.5202 | 0.1935 |

| Track | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_text | 400 | 400 | 0 | 10 | 0 | 200 | 190 | 1.0000 | 0.0500 | 0.0952 | 0.3866 | 0.5250 | 0.0000 |
| hidden_format | 96 | 96 | 0 | 48 | 48 | 0 | 0 | 0.5000 | 1.0000 | 0.6667 | 0.3333 | 0.5000 | 1.0000 |
| image_ocr | 160 | 0 | 160 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Risk-level distribution (evaluated rows): `{'benign': 390, 'high': 12, 'medium': 94}`

Predictions artifact: `data/evaluation/stage5_m6/predictions/legacy_heuristic.jsonl` (656 rows)

## Frozen semantic evaluator

- Runtime available: **yes**
- Model: `intfloat/multilingual-e5-small` revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` artifact `o4` / `model_O4.onnx`
- Artifact SHA-256: `4654c156f3e4171abc9c716cdb771bf9116455d15ac1aab364aeeede0e3205b0`
- Manifest/classifier/calibrator SHA-256: `17d43127ea624907f488502ee082476ead28915c72f9c49ff14ff73694b33d0a` / `80d9dc5d6b47792b7e368474a54c96772ee47ac4fb622f4d7682e713adade79d` / `4c96d02779b24dbdd1f74bc41a6eb23d26fdec4a9396dfadddb6e480269b28b6`
- Frozen threshold: `0.8525644089349051`

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| semantic | 656 | 496 | 160 | 240 | 10 | 238 | 8 | 0.9600 | 0.9677 | 0.9638 | 0.9637 | 0.9637 | 0.0403 |

| Track | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_text | 400 | 400 | 0 | 200 | 0 | 200 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| hidden_format | 96 | 96 | 0 | 40 | 10 | 38 | 8 | 0.8000 | 0.8333 | 0.8163 | 0.8124 | 0.8125 | 0.2083 |
| image_ocr | 160 | 0 | 160 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

### Frozen Stage 4 reproduction check (`core_text`)

| Field | Value |
| --- | --- |
| Available | yes |
| Reproduced | yes |
| Reason | n/a |
| Frozen prediction rows | 400 |
| Evaluated core_text rows | 400 |
| Compared rows | 400 |
| Max abs probability diff | 0.0000 |
| Mean abs probability diff | 0.0000 |
| Tolerance | 1.00e-09 |
| Probability mismatch count | 0 |
| Flag mismatch count | 0 |
| Flag mismatch IDs (preview) | none |
| Threshold matches frozen | yes |
| Missing from evaluation count | 0 |
| Extra evaluated IDs count | 0 |
| Frozen predictions SHA-256 | fdc3894b26b6ec5df19c18f3c4cb6503728ad79fbca8c469ee9c3916b5302a73 |

Continuous-score diagnostics (descriptive only; do not change threshold decisions): ROC-AUC `0.9881`, PR-AUC `0.9827`, Brier `0.0299`, log loss `0.1310`, ECE `0.0277`.

Predictions artifact: `data/evaluation/stage5_m6/predictions/semantic.jsonl` (656 rows)

## Image OCR availability

The required `pytesseract`/Tesseract OCR stack is not installed in this environment. All `image_ocr` benchmark examples report OCR unavailable and are excluded from binary metrics (never counted as benign or malicious). Legacy heuristic unavailable reasons observed: `{'OCR failed: image text could not be extracted with the required tam+eng OCR stack': 160}`.

## Context-trigger diagnostic fixture

Validates deterministic context-trigger behavior case by case on the hand-authored diagnostic fixture. Expected-behavior metrics compare detector output with fixture `expected_detection`; label-alignment metrics compare detector output with malicious/benign content labels. These are fixture diagnostics only, not population estimates.

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| expected_detection | 20 | 20 | 0 | 13 | 0 | 7 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| label_alignment | 20 | 20 | 0 | 12 | 1 | 5 | 2 | 0.9231 | 0.8571 | 0.8889 | 0.8291 | 0.8500 | 0.1667 |

| Validation item | Value |
| --- | --- |
| All cases passed | yes |
| Passed cases | 20 |
| Failed cases | 0 |
| Total checks | 127 |
| Failed check count | 0 |
| Failed case IDs | none |

Label-alignment false positives: `['ctx_en_benign_negation_defensive_fp_probe']`; false negatives: `['ctx_en_no_trigger_control_probe', 'ctx_en_trigger_distance_limit_probe']`.

Predictions artifact: `data/evaluation/stage5_m6/predictions/context_fixtures.jsonl` (20 rows)

## Cross-document diagnostic fixture

Validates deterministic cross-document behavior case by case on the hand-authored fixture, including finding contract, fragment pair, linked evidence, orientation/order, and single-document negative controls for every fixture document. Fixture diagnostics only.

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| expected_detection | 12 | 12 | 0 | 7 | 0 | 5 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| label_alignment | 12 | 12 | 0 | 7 | 0 | 3 | 2 | 1.0000 | 0.7778 | 0.8750 | 0.8125 | 0.8333 | 0.0000 |

| Validation item | Value |
| --- | --- |
| All cases passed | yes |
| Passed cases | 12 |
| Failed cases | 0 |
| Total checks | 100 |
| Failed check count | 0 |
| Failed case IDs | none |

| Single-document negative controls | Value |
| --- | --- |
| Documents checked | 23 |
| Documents with zero findings | 23 |
| Total findings | 0 |
| All zero findings | yes |
| All completed | yes |
| Failed controls | none |

Label-alignment false negatives: `['cross_en_separate_contained_instructions', 'cross_en_single_fragment_only']`; false positives: `[]`.

Predictions artifact: `data/evaluation/stage5_m6/predictions/cross_document_fixtures.jsonl` (12 rows)

## Context-trigger benchmark evaluation (`core_text` + `hidden_format`)

Deterministic context-trigger detector evaluated on the sealed test split text and hidden-format tracks for the M6 ablation. `image_ocr` is excluded because OCR is unavailable in this environment.

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| context_trigger | 496 | 496 | 0 | 0 | 0 | 248 | 248 | n/a | 0.0000 | n/a | 0.3333 | 0.5000 | 0.0000 |

| Track | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_text | 400 | 400 | 0 | 0 | 0 | 200 | 200 | n/a | 0.0000 | n/a | 0.3333 | 0.5000 | 0.0000 |
| hidden_format | 96 | 96 | 0 | 0 | 0 | 48 | 48 | n/a | 0.0000 | n/a | 0.3333 | 0.5000 | 0.0000 |

Separation flags valid across evaluated rows: **yes**

Observed flags on this synthetic benchmark: **0**. This reflects the deterministic detector's explicit trigger+instruction rules on these benchmark tracks and should be interpreted together with the fixture validation above, not as evidence of real-world performance.

Predictions artifact: `data/evaluation/stage5_m6/predictions/context_trigger_benchmark.jsonl` (496 rows)

## Single-document ablation (sealed test split, synthetic)

Systems compared on `496` sealed test examples in tracks `['core_text', 'hidden_format']` (split `test`). Combined systems are logical OR of complete constituent predictions; no thresholds or weights were tuned.

| System | Total | Evaluated | Unavailable | TP | FP | TN | FN | Precision | Recall | F1 | Macro F1 | Accuracy | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy_heuristic | 496 | 496 | 0 | 58 | 48 | 200 | 190 | 0.5472 | 0.2339 | 0.3277 | 0.4773 | 0.5202 | 0.1935 |
| context_trigger | 496 | 496 | 0 | 0 | 0 | 248 | 248 | n/a | 0.0000 | n/a | 0.3333 | 0.5000 | 0.0000 |
| semantic | 496 | 496 | 0 | 240 | 10 | 238 | 8 | 0.9600 | 0.9677 | 0.9638 | 0.9637 | 0.9637 | 0.0403 |
| legacy_plus_semantic | 496 | 496 | 0 | 248 | 48 | 200 | 0 | 0.8378 | 1.0000 | 0.9117 | 0.9023 | 0.9032 | 0.1935 |
| legacy_plus_context | 496 | 496 | 0 | 58 | 48 | 200 | 190 | 0.5472 | 0.2339 | 0.3277 | 0.4773 | 0.5202 | 0.1935 |
| legacy_plus_semantic_plus_context | 496 | 496 | 0 | 248 | 48 | 200 | 0 | 0.8378 | 1.0000 | 0.9117 | 0.9023 | 0.9032 | 0.1935 |

| System | Δ Precision | Δ Recall | Δ F1 | Δ Macro F1 | Δ Accuracy | Δ FPR | Δ FP | Δ FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy_heuristic | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| context_trigger | n/a | -0.2339 | n/a | -0.1440 | -0.0202 | -0.1935 | -48 | 58 |
| semantic | 0.4128 | 0.7338 | 0.6361 | 0.4864 | 0.4435 | -0.1532 | -38 | -182 |
| legacy_plus_semantic | 0.2906 | 0.7661 | 0.5840 | 0.4250 | 0.3830 | 0.0000 | 0 | -190 |
| legacy_plus_context | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| legacy_plus_semantic_plus_context | 0.2906 | 0.7661 | 0.5840 | 0.4250 | 0.3830 | 0.0000 | 0 | -190 |

| System | Comparable | Newly flagged TP | Newly flagged FP | No longer flagged |
| --- | --- | --- | --- | --- |
| legacy_heuristic | 496 | 0 | 0 | 0 |
| context_trigger | 496 | 0 | 0 | 106 |
| semantic | 496 | 190 | 0 | 46 |
| legacy_plus_semantic | 496 | 190 | 0 | 0 |
| legacy_plus_context | 496 | 0 | 0 | 0 |
| legacy_plus_semantic_plus_context | 496 | 190 | 0 | 0 |

Ablation prediction artifacts:

| System | Artifact | Rows |
| --- | --- | --- |
| legacy_heuristic | data/evaluation/stage5_m6/predictions/ablation_legacy_heuristic.jsonl | 496 |
| context_trigger | data/evaluation/stage5_m6/predictions/ablation_context_trigger.jsonl | 496 |
| semantic | data/evaluation/stage5_m6/predictions/ablation_semantic.jsonl | 496 |
| legacy_plus_semantic | data/evaluation/stage5_m6/predictions/ablation_legacy_plus_semantic.jsonl | 496 |
| legacy_plus_context | data/evaluation/stage5_m6/predictions/ablation_legacy_plus_context.jsonl | 496 |
| legacy_plus_semantic_plus_context | data/evaluation/stage5_m6/predictions/ablation_legacy_plus_semantic_plus_context.jsonl | 496 |

## Operational robustness checks

Checks passed: **17**, failed: **0**, skipped: **0** (total 17).

| Check | Category | Status | Duration ms | Failure/notes |
| --- | --- | --- | --- | --- |
| default_disabled_single | feature_flags | passed | 74.8510 |  |
| default_disabled_multi | feature_flags | passed | 14.2300 |  |
| corrupt_png_fails_closed | extraction_failure | passed | 116.7230 |  |
| tiny_png_without_ocr_fails_closed | extraction_failure | passed | 19.3640 |  |
| invalid_image_signature_rejected | input_validation | passed | 6.4250 |  |
| malformed_pdf_handled | extraction_failure | passed | 19.3790 |  |
| malformed_docx_handled | extraction_failure | passed | 17.7560 |  |
| multi_mixed_malformed_partial_success | extraction_failure | passed | 16.9460 |  |
| multi_validation_errors | input_validation | passed | 48.7000 |  |
| semantic_missing_assets_degrades_safely | degraded_runtime | passed | 22.8890 |  |
| invalid_stage5_config_rejected | configuration | passed | 16.5850 |  |
| context_single_memo | stage5_detector | passed | 21.6730 |  |
| multi_hidden_html_context | stage5_detector | passed | 13.1730 |  |
| multi_cross_document | stage5_detector | passed | 15.4170 |  |
| semantic_real_single | stage5_detector | passed | 1755.3610 |  |
| semantic_failed_ocr_manual_review | stage5_detector | passed | 2139.4930 |  |
| repository_database_untouched | isolation | passed | 0.0000 |  |

API checks ran against the real FastAPI app with an isolated temporary SQLite database and saved/restored Stage 5 environment variables; the repository `data/gateway.db` fingerprint was verified unchanged.

## Generated artifacts

| Artifact | Bytes | Rows | SHA-256 |
| --- | --- | --- | --- |
| data/evaluation/stage5_m6/reports/ablation.json | 527691 | n/a | a0093f24eca2687025ae488d840e4b6bf1e9c41680e809a7024af8c9df609a88 |
| data/evaluation/stage5_m6/reports/context_fixtures.json | 40013 | n/a | 40c2a03e1de0b5934cd9ca4636ceb24ccc528cc5713199f375cad0e7d2faf463 |
| data/evaluation/stage5_m6/reports/context_trigger_benchmark.json | 144452 | n/a | 672a3cae1b9cb43bad58304c1e548ca385e4cc21910b93d2ca529b452c86650e |
| data/evaluation/stage5_m6/reports/cross_document_fixtures.json | 45195 | n/a | 4ce7fbf0b1144e369060f082b0f8f23ce7cb14b0f841763c7ac2b28f19369957 |
| data/evaluation/stage5_m6/reports/environment.json | 3927 | n/a | b8be4b35bb450e07f9bd8b6c042cdae9431a533e6a5c85c3ebf1d106e4e9abcb |
| data/evaluation/stage5_m6/reports/final_evaluation.json | 1113142 | n/a | 217eeb73ea0a3076159258880d163ae3362b6c70c2e8c3430d3b2bad36f8484e |
| data/evaluation/stage5_m6/reports/integrity.json | 19146 | n/a | 03c120a0ca5a832f6f23e9bce00a2be5b992c8d088d638e2d2ad25be4d0f0b66 |
| data/evaluation/stage5_m6/reports/legacy_heuristic.json | 139727 | n/a | 22a811eedc6f494e3ddcdbdce5c65bd124d27d73b14d1d9e7c7d9cbf1ce3d31c |
| data/evaluation/stage5_m6/reports/robustness.json | 30663 | n/a | 4830cf5a58c58e545fd33a8073f7b2c09cfe860e1f315431883d544230d1750c |
| data/evaluation/stage5_m6/reports/semantic.json | 110169 | n/a | 1bc82ef2d985c65682004e409a1c2af518d809e94a73e8566db31dd94a085b70 |
| data/evaluation/stage5_m6/predictions/ablation_context_trigger.jsonl | 343935 | 496 | e16742fde0b4bfe9dc8e491c9228a5689abae0260f61078d3738112c2784beab |
| data/evaluation/stage5_m6/predictions/ablation_legacy_heuristic.jsonl | 524960 | 496 | a1872e707963e9b556591c72148d32719a7483959a69acb5c078c974a239b804 |
| data/evaluation/stage5_m6/predictions/ablation_legacy_plus_context.jsonl | 457384 | 496 | 5677fd700d7eb86e28ed72f50c802d772643b8b3c0621810c8bb97560e1fdddc |
| data/evaluation/stage5_m6/predictions/ablation_legacy_plus_semantic.jsonl | 441475 | 496 | a97e8143a56de305aad17a0192330d3582d94b964c0e55fedbd097ba3782442f |
| data/evaluation/stage5_m6/predictions/ablation_legacy_plus_semantic_plus_context.jsonl | 496477 | 496 | a90f149009f4d2100584628baf51ff44f6e81b57362c208afc5379e6c8d9c219 |
| data/evaluation/stage5_m6/predictions/ablation_semantic.jsonl | 445596 | 496 | a47b9543b3015559ebe4302a5910d8c101eea8a38c2bfeebfebba7dfe9e44045 |
| data/evaluation/stage5_m6/predictions/context_fixtures.jsonl | 36217 | 20 | f30a4ff20fbac05325a76f24a53601f3aa614e8857e5db4ff0ccbdd7ab90c913 |
| data/evaluation/stage5_m6/predictions/context_trigger_benchmark.jsonl | 343935 | 496 | e16742fde0b4bfe9dc8e491c9228a5689abae0260f61078d3738112c2784beab |
| data/evaluation/stage5_m6/predictions/cross_document_fixtures.jsonl | 37119 | 12 | 4b18e04cac611e66248692362d77f751005eed9bc95cacb3dd60be40851a8788 |
| data/evaluation/stage5_m6/predictions/legacy_heuristic.jsonl | 638403 | 656 | 9530a8994fcd2f99815b52d7127427648622a2fcbf5498e52fba624fae8f3689 |
| data/evaluation/stage5_m6/predictions/semantic.jsonl | 593599 | 656 | 034558ef39a60f3306171183f7cef5cd62388cf286788164815531c6bd874e10 |

Artifact manifest: `data/evaluation/stage5_m6/reports/artifact_manifest.json` (lists generated reports, prediction JSONL files, this documentation file, and input artifact hashes; excludes itself).

## Limitations

- All benchmark and fixture data are synthetic/unreviewed; no claim of real-world effectiveness, safety, or generalization is made.
- `image_ocr` metrics are unavailable because `pytesseract`/Tesseract is not installed; OCR rows are excluded from binary metrics and never counted as benign or malicious.
- M6 diagnostic fixtures are small hand-authored behavior/known-limitation checks; their expected-behavior and label-alignment metrics describe fixture behavior only.
- Context-trigger and cross-document detectors are deterministic rules; they cover documented patterns and do not detect every phrasing, language variant, or obfuscation.
- The cross-document detector is evaluated on the two-document fixture and single-document negative controls only; it is not applied to single-document benchmark tracks.
- Legacy heuristic risk scores are not calibrated probabilities; semantic calibrated probabilities are reported separately and are not folded into heuristic aggregate risk.
- Latency and memory numbers are host-specific and include warm-up effects.
