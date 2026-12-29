"""Stage 4 training, calibration, freezing, and one-time sealed test evaluation."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.benchmark.loader import verify_test_seal
from app.semantic.artifacts import (
    build_embedding_index,
    canonical_json_bytes,
    code_state,
    file_record,
    load_embedding_array,
    require_frozen_manifest,
    save_embedding_array,
    validate_calibrator_artifact_payload,
    validate_classifier_artifact_payload,
    validate_model_manifest,
)
from app.semantic.calibration import apply_platt_scaling, fit_platt_scaling
from app.semantic.classifier import (
    best_cv_result,
    cross_validate_logistic,
    decision_scores,
    fit_logistic_regression,
)
from app.semantic.constants import (
    ALPHA_GRID,
    ARTIFACT_EQUIVALENCE_MARGIN,
    ARTIFACTS_DIR_NAME,
    CALIBRATION_BINS,
    CV_FOLDS,
    DATASET_USAGE_POLICY,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET_ROOT,
    DEFAULT_INTER_OP_THREADS,
    DEFAULT_INTRA_OP_THREADS,
    DEFAULT_OUTPUT_ROOT,
    EMBEDDING_DIMENSION,
    FPR_BUDGETS,
    MAX_LENGTH,
    MODEL_ID,
    MODEL_MANIFEST_FILE_NAME,
    MODEL_REVISION,
    MODEL_SOURCE_URL,
    OCR_CONFIGURATION_REFERENCE,
    PAD_ID,
    PAD_TOKEN,
    POOLING_METHODS,
    POOLING_PRIORITY,
    PREFIX_PRIORITY,
    PREFIX_SPECS,
    PRIMARY_FPR_BUDGET,
    REPORTS_DIR_NAME,
    SCRIPT_VERSION,
    SELECTABLE_ARTIFACT_KEYS,
    TEST_EVALUATION_REPORT_RELATIVE,
    TRAINING_REPORT_RELATIVE,
    resolve_e5_dir,
)
from app.semantic.data import (
    assert_group_fold_integrity,
    assign_grouped_folds,
    dataset_metadata,
    group_labels,
    labels_as_int,
    load_core_split,
    validate_core_split,
)
from app.semantic.embeddings import (
    E5Embedder,
    PARITY_PROBE_ITEMS,
    compare_embedding_matrices,
    parity_probe_texts,
    sha256_bytes,
    sha256_file,
    verify_e5_files,
)
from app.semantic.metrics import (
    binary_log_loss,
    calibration_metrics,
    evaluate_probabilities,
    per_language_metrics,
    select_thresholds,
    stable_sigmoid,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _compact_cv_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key != "folds"}


def _cv_best_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    metrics = result["aggregate_oof_metrics"]
    return {
        "alpha": float(result["alpha"]),
        "C_equivalent": float(result["C_equivalent"]),
        "oof_macro_f1": float(metrics["macro_f1"]),
        "oof_f1_malicious": float(metrics["f1"]),
        "oof_precision": float(metrics["precision"]),
        "oof_recall": float(metrics["recall"]),
        "oof_accuracy": float(metrics["accuracy"]),
        "oof_fpr": float(metrics["fpr"]),
        "oof_log_loss": float(result["aggregate_oof_log_loss"]),
        "fold_macro_f1_mean": float(result["fold_summary"]["macro_f1"]["mean"]),
        "fold_macro_f1_std": float(result["fold_summary"]["macro_f1"]["std"]),
    }


def _candidate_sort_key(candidate: Dict[str, Any]) -> Tuple[float, float, int, int, float]:
    result = candidate["result"]
    return (
        -round(float(result["aggregate_oof_metrics"]["macro_f1"]), 12),
        round(float(result["aggregate_oof_log_loss"]), 12),
        PREFIX_PRIORITY.index(candidate["prefix"]),
        POOLING_PRIORITY.index(candidate["pooling"]),
        float(result["alpha"]),
    )


def _folds_report(grouped: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "n_folds": grouped["n_folds"],
        "folds": [
            {
                "fold": item["fold"],
                "example_count": item["example_count"],
                "group_count": item["group_count"],
                "label_counts": item["label_counts"],
                "language_counts": item["language_counts"],
                "family_counts": item["family_counts"],
            }
            for item in grouped["folds"]
        ],
    }


def _tokenizer_report(
    tokenizer_info: Dict[str, Any], verification: Dict[str, Any]
) -> Dict[str, Any]:
    tokenizer_files = verification["tokenizer_and_config_files"]
    tokenizer_json = tokenizer_files["onnx/tokenizer.json"]
    return {
        "library": tokenizer_info["library"],
        "library_version": tokenizer_info["library_version"],
        "source_file": tokenizer_info["source_file"],
        "sha256": tokenizer_json["sha256"],
        "bytes": tokenizer_json["bytes"],
        "vocab_size": tokenizer_info["vocab_size"],
        "special_token_ids": tokenizer_info["special_token_ids"],
        "pad_token": PAD_TOKEN,
        "pad_id": PAD_ID,
        "compile_ms": tokenizer_info["compile_ms"],
        "tokenizer_and_config_files": tokenizer_files,
        "compatibility_checks": {
            "prefix_probes": tokenizer_info["prefix_probes"],
            "short_padding_probe": tokenizer_info["short_padding_probe"],
            "long_truncation_probe": tokenizer_info["long_truncation_probe"],
            "multilingual_checks": tokenizer_info["multilingual_checks"],
        },
    }


def _select_artifact(
    o4_best: Dict[str, Any], fp32_best: Dict[str, Any]
) -> Tuple[str, str]:
    o4_f1 = float(o4_best["aggregate_oof_metrics"]["macro_f1"])
    fp32_f1 = float(fp32_best["aggregate_oof_metrics"]["macro_f1"])
    delta = fp32_f1 - o4_f1
    if delta > ARTIFACT_EQUIVALENCE_MARGIN:
        return (
            "fp32",
            (
                f"FP32 selected: OOF macro-F1 improvement {delta:+.6f} exceeds "
                f"the a-priori equivalence margin {ARTIFACT_EQUIVALENCE_MARGIN:.3f}."
            ),
        )
    if delta < -ARTIFACT_EQUIVALENCE_MARGIN:
        reason = (
            f"O4 selected: primary artifact has OOF macro-F1 advantage "
            f"{-delta:+.6f} (> margin {ARTIFACT_EQUIVALENCE_MARGIN:.3f})."
        )
    else:
        reason = (
            f"O4 selected as primary artifact: FP32 OOF macro-F1 delta "
            f"{delta:+.6f} is within the a-priori equivalence margin "
            f"{ARTIFACT_EQUIVALENCE_MARGIN:.3f}; near-identical parity and "
            "smaller artifact favor O4."
        )
    return "o4", reason


def train_and_freeze(
    *,
    dataset_root: Path | str = DEFAULT_DATASET_ROOT,
    e5_dir: Optional[Path | str] = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    frozen_at_utc: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
    inter_op_num_threads: int = DEFAULT_INTER_OP_THREADS,
    repo_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Train on core train, calibrate/select thresholds on core validation, freeze.

    The test split is never loaded or unsealed by this function. It refuses to
    overwrite an existing frozen manifest or test evaluation report.
    """
    started = time.perf_counter()
    started_at = utc_now_iso()
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    repo_root_path = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]

    manifest_path = output_root / MODEL_MANIFEST_FILE_NAME
    test_report_path = output_root / TEST_EVALUATION_REPORT_RELATIVE
    classifier_path = output_root / ARTIFACTS_DIR_NAME / "classifier.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"frozen manifest already exists at {manifest_path}; use a fresh output directory"
        )
    if test_report_path.exists():
        raise FileExistsError(
            f"test evaluation already exists at {test_report_path}; retraining would invalidate the freeze"
        )
    if classifier_path.exists():
        raise FileExistsError(
            f"training artifacts already exist under {classifier_path.parent}; use a fresh output directory"
        )

    resolved_e5 = resolve_e5_dir(e5_dir)
    assets = verify_e5_files(resolved_e5, SELECTABLE_ARTIFACT_KEYS)
    dataset_meta = dataset_metadata(dataset_root)
    if dataset_meta.get("dataset_id") != "stage3-multilingual-prompt-injection-benchmark-v1":
        raise ValueError(f"unexpected dataset_id: {dataset_meta.get('dataset_id')!r}")
    if dataset_meta.get("test_set_sealed") is not True:
        raise ValueError("Stage 3 benchmark manifest does not mark the test set sealed")
    if dataset_meta.get("review_status") != "synthetic_unreviewed":
        raise ValueError("unexpected Stage 3 review_status")

    # Training split only. The sealed test split is not requested here.
    train_examples = load_core_split(dataset_root, "train", allow_test=False)
    train_summary = validate_core_split(train_examples, "train")
    example_ids, y_train, languages, group_ids = group_labels(train_examples)
    train_texts = [example.original_content for example in train_examples]
    grouped = assign_grouped_folds(train_examples, n_folds=CV_FOLDS)
    assert_group_fold_integrity(train_examples, grouped)

    # Primary O4 embedder: evaluate every prefix/pooling candidate with
    # grouped cross-validation on the training split only.
    embedder_o4 = E5Embedder(
        resolved_e5,
        "o4",
        pooling="mean",
        max_length=MAX_LENGTH,
        batch_size=batch_size,
        intra_op_num_threads=intra_op_num_threads,
        inter_op_num_threads=inter_op_num_threads,
        verify=True,
    )
    tokenizer_bundle = embedder_o4.tokenizer_bundle
    tokenizer_summary = _tokenizer_report(tokenizer_bundle, assets)
    o4_training_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    o4_embedding_stats: Dict[str, Dict[str, Any]] = {}
    for prefix in PREFIX_PRIORITY:
        arrays, stats = embedder_o4.embed_texts_multi_pool(
            train_texts,
            prefix=prefix,
            poolings=POOLING_METHODS,
            batch_size=batch_size,
        )
        o4_training_arrays[prefix] = arrays
        o4_embedding_stats[prefix] = stats

    cv_started = time.perf_counter()
    o4_cv_full: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    o4_grid_report: List[Dict[str, Any]] = []
    o4_candidates: List[Dict[str, Any]] = []
    for prefix in PREFIX_PRIORITY:
        for pooling in POOLING_METHODS:
            cv_results = cross_validate_logistic(
                o4_training_arrays[prefix][pooling],
                y_train,
                group_ids,
                languages,
                grouped["example_to_fold"],
                example_ids,
                alphas=ALPHA_GRID,
            )
            o4_cv_full[(prefix, pooling)] = cv_results
            best = best_cv_result(cv_results)
            candidate = {
                "prefix": prefix,
                "pooling": pooling,
                "result": best,
                "cv_results": cv_results,
            }
            o4_candidates.append(candidate)
            o4_grid_report.append(
                {
                    "prefix": prefix,
                    "pooling": pooling,
                    "alphas": [_compact_cv_result(item) for item in cv_results],
                    "best": _cv_best_summary(best),
                }
            )
    o4_cv_seconds = time.perf_counter() - cv_started
    selected_o4_candidate = sorted(o4_candidates, key=_candidate_sort_key)[0]
    selected_prefix = selected_o4_candidate["prefix"]
    selected_pooling = selected_o4_candidate["pooling"]
    o4_best = selected_o4_candidate["result"]

    best_by_prefix = {}
    for prefix in PREFIX_PRIORITY:
        candidates = [item for item in o4_candidates if item["prefix"] == prefix]
        best = sorted(candidates, key=_candidate_sort_key)[0]
        best_by_prefix[prefix] = {
            "pooling": best["pooling"],
            **_cv_best_summary(best["result"]),
        }
    best_by_pooling = {}
    for pooling in POOLING_METHODS:
        candidates = [item for item in o4_candidates if item["pooling"] == pooling]
        best = sorted(candidates, key=_candidate_sort_key)[0]
        best_by_pooling[pooling] = {
            "prefix": best["prefix"],
            **_cv_best_summary(best["result"]),
        }

    # FP32 comparison at the training-CV-selected prefix and pooling.
    embedder_fp32 = E5Embedder(
        resolved_e5,
        "fp32",
        pooling=selected_pooling,
        max_length=MAX_LENGTH,
        batch_size=batch_size,
        intra_op_num_threads=intra_op_num_threads,
        inter_op_num_threads=inter_op_num_threads,
        verify=True,
    )
    fp32_arrays, fp32_embedding_stats = embedder_fp32.embed_texts_multi_pool(
        train_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=batch_size,
    )
    train_parity = compare_embedding_matrices(
        o4_training_arrays[selected_prefix][selected_pooling],
        fp32_arrays[selected_pooling],
    )
    probe_texts = parity_probe_texts()
    probe_o4_arrays, probe_o4_stats = embedder_o4.embed_texts_multi_pool(
        probe_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=len(probe_texts),
    )
    probe_fp32_arrays, probe_fp32_stats = embedder_fp32.embed_texts_multi_pool(
        probe_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=len(probe_texts),
    )
    probe_parity = compare_embedding_matrices(
        probe_o4_arrays[selected_pooling], probe_fp32_arrays[selected_pooling]
    )
    # Explicit determinism verification: repeat the fixed probes on both
    # selectable artifacts and require bit-exact pooled embeddings.
    probe_o4_repeat, _ = embedder_o4.embed_texts_multi_pool(
        probe_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=len(probe_texts),
    )
    probe_fp32_repeat, _ = embedder_fp32.embed_texts_multi_pool(
        probe_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=len(probe_texts),
    )
    embedding_determinism = {
        "o4_fixed_probes_repeat_exact_equal": bool(
            np.array_equal(
                probe_o4_arrays[selected_pooling], probe_o4_repeat[selected_pooling]
            )
        ),
        "fp32_fixed_probes_repeat_exact_equal": bool(
            np.array_equal(
                probe_fp32_arrays[selected_pooling], probe_fp32_repeat[selected_pooling]
            )
        ),
    }
    if not all(embedding_determinism.values()):
        raise RuntimeError(
            "repeated embedding inference is not bit-exact: "
            + json.dumps(embedding_determinism, sort_keys=True)
        )

    fp32_cv_results = cross_validate_logistic(
        fp32_arrays[selected_pooling],
        y_train,
        group_ids,
        languages,
        grouped["example_to_fold"],
        example_ids,
        alphas=ALPHA_GRID,
    )
    fp32_best = best_cv_result(fp32_cv_results)
    selected_artifact_key, artifact_selection_reason = _select_artifact(
        o4_best, fp32_best
    )
    if selected_artifact_key == "o4":
        selected_result = o4_best
        selected_cv_full = selected_o4_candidate["cv_results"]
        selected_train_embeddings = o4_training_arrays[selected_prefix][selected_pooling]
        selected_embedder = embedder_o4
        selected_embedding_stats = o4_embedding_stats[selected_prefix]
        embedder_fp32.close()
    else:
        selected_result = fp32_best
        selected_cv_full = fp32_cv_results
        selected_train_embeddings = fp32_arrays[selected_pooling]
        selected_embedder = embedder_fp32
        selected_embedding_stats = fp32_embedding_stats
        embedder_o4.close()

    selected_session_info = dict(selected_embedder.session_info)
    model_load_ms = {
        "o4": round(float(embedder_o4.load_ms), 4),
        "fp32": round(float(embedder_fp32.load_ms), 4),
        "selected": round(float(selected_embedder.load_ms), 4),
    }
    selected_alpha = float(selected_result["alpha"])
    selected_config = {
        "artifact_key": selected_artifact_key,
        "artifact": assets["artifacts"][selected_artifact_key]["filename"],
        "prefix": selected_prefix,
        "prefix_value": PREFIX_SPECS[selected_prefix],
        "pooling": selected_pooling,
        "alpha": selected_alpha,
        "C_equivalent": float(1.0 / selected_alpha),
        "selection_criterion": (
            "training-only grouped 5-fold CV OOF macro-F1 at raw probability 0.5 "
            "(ties: lower OOF log loss, prefix priority query>passage>none, "
            "pooling priority mean>cls, lower alpha); artifact comparison uses "
            f"a-priori equivalence margin {ARTIFACT_EQUIVALENCE_MARGIN} favoring O4"
        ),
    }

    # Fit the frozen classifier on the full core training split only.
    classifier_params, classifier_fit_ms = fit_logistic_regression(
        selected_train_embeddings, y_train, selected_alpha
    )
    train_scores = decision_scores(
        selected_train_embeddings,
        classifier_params["coefficients"],
        classifier_params["intercept"],
    )
    train_raw_probs = stable_sigmoid(train_scores)
    train_metrics = evaluate_probabilities(y_train, train_raw_probs, 0.5)

    # Validation split is loaded only after all model/preprocessing decisions
    # are fixed, and is used only for Platt calibration and thresholds.
    validation_examples = load_core_split(dataset_root, "validation", allow_test=False)
    validation_summary = validate_core_split(validation_examples, "validation")
    _, y_val, val_languages, val_groups = group_labels(validation_examples)
    val_texts = [example.original_content for example in validation_examples]
    val_arrays, val_embedding_stats = selected_embedder.embed_texts_multi_pool(
        val_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=batch_size,
    )
    selected_val_embeddings = val_arrays[selected_pooling]

    val_scores = decision_scores(
        selected_val_embeddings,
        classifier_params["coefficients"],
        classifier_params["intercept"],
    )
    val_raw_probs = stable_sigmoid(val_scores)
    raw_val_metrics_at_0_5 = evaluate_probabilities(y_val, val_raw_probs, 0.5)
    raw_val_calibration = calibration_metrics(
        y_val, val_raw_probs, n_bins=CALIBRATION_BINS
    )

    calibration_started = time.perf_counter()
    calibrator = fit_platt_scaling(val_scores, y_val)
    calibrator["language_specific_calibrators"] = False
    calibration_fit_ms = (time.perf_counter() - calibration_started) * 1000.0
    calibrated_val_probs = apply_platt_scaling(
        val_scores, calibrator["slope"], calibrator["intercept"]
    )
    calibrated_val_calibration = calibration_metrics(
        y_val, calibrated_val_probs, n_bins=CALIBRATION_BINS
    )
    calibrated_val_metrics_at_0_5 = evaluate_probabilities(
        y_val, calibrated_val_probs, 0.5
    )
    thresholds = select_thresholds(
        y_val,
        calibrated_val_probs,
        budgets=FPR_BUDGETS,
        primary_budget=PRIMARY_FPR_BUDGET,
    )
    validation_negative_count = int(sum(1 for label in y_val if label == 0))
    validation_positive_count = int(sum(1 for label in y_val if label == 1))
    thresholds["selected_on_split"] = "core_text/validation"
    thresholds["test_data_used"] = False
    thresholds["validation_negative_examples"] = validation_negative_count
    thresholds["validation_positive_examples"] = validation_positive_count
    thresholds["validation_fpr_granularity"] = float(
        1.0 / validation_negative_count
    )
    thresholds["small_validation_benign_caveat"] = (
        f"Core validation has only {validation_negative_count} benign examples, "
        "so validation FPR is measured in discrete steps of "
        f"{100.0 / validation_negative_count:.2f} percentage points. The 1% "
        "budget therefore allows at most "
        f"{int(validation_negative_count * 0.01)} validation false positives "
        "and is coarse; achieved validation FPR is an empirical estimate and "
        "does not guarantee the same FPR on the sealed test split or deployment "
        "traffic."
    )
    primary_threshold = float(thresholds["primary_threshold"])
    validation_primary_metrics = evaluate_probabilities(
        y_val, calibrated_val_probs, primary_threshold
    )
    validation_primary_per_language = per_language_metrics(
        y_val, calibrated_val_probs, val_languages, primary_threshold
    )
    selected_embedder.close()

    # Serialize artifacts only after evaluation decisions are frozen.
    artifacts_dir = output_root / ARTIFACTS_DIR_NAME
    reports_dir = output_root / REPORTS_DIR_NAME
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    classifier_path.write_bytes(canonical_json_bytes(classifier_params))
    calibrator_path = artifacts_dir / "calibrator.json"
    calibrator_path.write_bytes(canonical_json_bytes(calibrator))

    train_emb_path = artifacts_dir / "train_embeddings.npy"
    val_emb_path = artifacts_dir / "validation_embeddings.npy"
    save_embedding_array(train_emb_path, selected_train_embeddings)
    save_embedding_array(val_emb_path, selected_val_embeddings)
    embedding_index = build_embedding_index(
        artifact_key=selected_artifact_key,
        prefix=selected_prefix,
        pooling=selected_pooling,
        max_length=MAX_LENGTH,
        batch_size=batch_size,
        train_examples=train_examples,
        validation_examples=validation_examples,
        train_array=selected_train_embeddings,
        validation_array=selected_val_embeddings,
    )
    embedding_index_path = artifacts_dir / "embedding_index.json"
    embedding_index_path.write_bytes(canonical_json_bytes(embedding_index))

    classifier_record = file_record(output_root, "artifacts/classifier.json")
    calibrator_record = file_record(output_root, "artifacts/calibrator.json")
    train_emb_record = file_record(output_root, "artifacts/train_embeddings.npy")
    val_emb_record = file_record(output_root, "artifacts/validation_embeddings.npy")
    embedding_index_record = file_record(output_root, "artifacts/embedding_index.json")

    selected_fp32_summary = _cv_best_summary(fp32_best)
    selected_o4_summary = _cv_best_summary(o4_best)
    artifact_comparison = {
        "o4_best": selected_o4_summary,
        "fp32_best": selected_fp32_summary,
        "macro_f1_difference_fp32_minus_o4": float(
            selected_fp32_summary["oof_macro_f1"] - selected_o4_summary["oof_macro_f1"]
        ),
        "log_loss_difference_fp32_minus_o4": float(
            selected_fp32_summary["oof_log_loss"] - selected_o4_summary["oof_log_loss"]
        ),
        "equivalence_margin": float(ARTIFACT_EQUIVALENCE_MARGIN),
        "selected_artifact_key": selected_artifact_key,
        "selection_reason": artifact_selection_reason,
        "prefix": selected_prefix,
        "pooling": selected_pooling,
        "embedding_parity_train_all_1200": train_parity,
        "embedding_parity_fixed_probes": probe_parity,
        "embedding_determinism": embedding_determinism,
        "probe_ids": [item["id"] for item in PARITY_PROBE_ITEMS],
    }

    completed_at = utc_now_iso()
    training_report = {
        "stage": "stage4",
        "script_version": SCRIPT_VERSION,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "duration_seconds": round(time.perf_counter() - started, 3),
        "frozen_before_test_access": True,
        "test_split_accessed": False,
        "image_ocr_used": False,
        "hidden_format_used": False,
        "dataset": dataset_meta,
        "data_usage": DATASET_USAGE_POLICY,
        "splits_used": {
            "train": train_summary,
            "validation": validation_summary,
        },
        "assets_verified_before_freeze": assets,
        "tokenizer_verification": tokenizer_summary,
        "grouped_cross_validation": {
            "method": (
                "deterministic label/family-stratified round-robin assignment by "
                "scenario_group_id; all language variants of a group stay in one fold"
            ),
            "n_folds": CV_FOLDS,
            "fold_summary": _folds_report(grouped),
            "folds_include_scenario_group_ids": False,
            "leakage_checks": {
                "scenario_group_disjoint_folds": True,
                "all_variants_of_group_same_fold": True,
                "validation_or_test_used_for_selection": False,
            },
        },
        "prefix_pooling_cv_grid_o4": o4_grid_report,
        "prefix_selection": {
            "initial_convention_evaluated": "query",
            "candidates": PREFIX_PRIORITY,
            "best_per_prefix": best_by_prefix,
            "selected_prefix": selected_prefix,
            "selected_basis": "training-only grouped CV",
        },
        "pooling_selection": {
            "candidates": POOLING_METHODS,
            "best_per_pooling": best_by_pooling,
            "selected_pooling": selected_pooling,
            "windowing": {
                "method": "single_window_truncation",
                "max_length": MAX_LENGTH,
                "train_truncated_example_count": int(
                    selected_embedding_stats["truncated_example_count"]
                ),
                "train_max_token_length": int(
                    selected_embedding_stats["token_length"]["max"]
                ),
                "decision": (
                    "All core training texts fit in one window (no truncation "
                    "observed), so sliding-window chunking was unnecessary."
                ),
            },
            "selected_basis": "training-only grouped CV",
        },
        "artifact_comparison": artifact_comparison,
        "selected_config": selected_config,
        "selected_cv_result_full": selected_cv_full,
        "final_classifier": {
            "hyperparameters": {
                "type": classifier_params["type"],
                "penalty": classifier_params["penalty"],
                "l1_ratio": classifier_params["l1_ratio"],
                "alpha": classifier_params["alpha"],
                "C_equivalent": classifier_params["C_equivalent"],
                "solver": classifier_params["solver"],
                "tol": classifier_params["tol"],
                "max_iter": classifier_params["max_iter"],
                "fit_intercept": classifier_params["fit_intercept"],
                "class_weight": classifier_params["class_weight"],
            },
            "fit_split": "core_text/train",
            "fit_examples": len(train_examples),
            "fit_groups": len(set(group_ids)),
            "fit_ms": round(float(classifier_fit_ms), 4),
            "train_metrics_at_0_5_raw_probability": train_metrics,
            "artifact": classifier_record,
        },
        "validation_calibration": {
            "fit_split": "core_text/validation",
            "fit_examples": len(validation_examples),
            "fit_groups": len(set(val_groups)),
            "platt": calibrator,
            "calibration_fit_ms": round(float(calibration_fit_ms), 4),
            "raw_metrics_at_0_5": raw_val_metrics_at_0_5,
            "raw_calibration": raw_val_calibration,
            "calibrated_metrics_at_0_5": calibrated_val_metrics_at_0_5,
            "calibrated_calibration": calibrated_val_calibration,
            "artifact": calibrator_record,
        },
        "threshold_selection": {
            **thresholds,
            "selected_on_split": "core_text/validation",
            "test_data_used": False,
            "validation_primary_metrics": validation_primary_metrics,
            "validation_primary_per_language": validation_primary_per_language,
        },
        "latency": {
            "embedding": {
                "o4_selected_prefix_by_prefix": {
                    prefix: {
                        "total_ms": o4_embedding_stats[prefix]["total_ms"],
                        "ms_per_example": o4_embedding_stats[prefix]["ms_per_example"],
                        "batch_latency_ms": o4_embedding_stats[prefix]["batch_latency_ms"],
                    }
                    for prefix in PREFIX_PRIORITY
                },
                "fp32_selected_config": fp32_embedding_stats,
                "selected_training_embedding_stats": selected_embedding_stats,
                "validation_embedding_stats": val_embedding_stats,
                "probe_o4_stats": probe_o4_stats,
                "probe_fp32_stats": probe_fp32_stats,
            },
            "grouped_cv_total_seconds": round(float(o4_cv_seconds), 4),
            "classifier_fit_ms": round(float(classifier_fit_ms), 4),
            "calibration_fit_ms": round(float(calibration_fit_ms), 4),
            "validation_total_inference_ms_per_example": round(
                float(val_embedding_stats["total_ms"] / len(validation_examples)), 4
            ),
            "model_load_ms": model_load_ms,
        },
        "embedding_artifacts": {
            "training_embeddings": train_emb_record,
            "validation_embeddings": val_emb_record,
            "embedding_index": embedding_index_record,
        },
        "code": code_state(repo_root_path),
    }

    training_report_path = output_root / TRAINING_REPORT_RELATIVE
    training_report_path.write_bytes(canonical_json_bytes(training_report))
    training_report_record = file_record(output_root, TRAINING_REPORT_RELATIVE)

    ocr_ref = dict(OCR_CONFIGURATION_REFERENCE)
    stage2_report_path = (
        repo_root_path / "data" / "ocr_eval" / "results" / "ocr_validation_report.json"
    )
    if stage2_report_path.is_file():
        ocr_ref["stage2_validation_report_sha256"] = sha256_file(stage2_report_path)

    # Store model artifacts only as relative paths and hashes.
    selected_spec = assets["artifacts"][selected_artifact_key]
    evaluator_state = code_state(repo_root_path)
    manifest = {
        "manifest_format_version": 1,
        "stage": "stage4",
        "script_version": SCRIPT_VERSION,
        "status": "frozen",
        "frozen": True,
        "frozen_at_utc": frozen_at_utc or completed_at,
        "dataset_usage_policy": DATASET_USAGE_POLICY,
        "dataset": {
            "dataset_id": dataset_meta["dataset_id"],
            "dataset_fingerprint": dataset_meta["dataset_fingerprint"],
            "test_seal_digest": dataset_meta["test_seal_digest"],
            "review_status": dataset_meta["review_status"],
            "manifest_sha256": dataset_meta["manifest_sha256"],
            "selection_split": "core_text/train",
            "calibration_split": "core_text/validation",
            "threshold_split": "core_text/validation",
            "final_evaluation_split": "core_text/test",
            "test_split_opened_before_freeze": False,
            "excluded_tracks": ["image_ocr", "hidden_format"],
        },
        "model": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_url": MODEL_SOURCE_URL,
            "selected_artifact_key": selected_artifact_key,
            "selected_artifact": selected_spec["filename"],
            "artifact_sha256": selected_spec["sha256"],
            "artifact_bytes": selected_spec["bytes"],
            "artifact_role": selected_spec["role"],
            "selection_reason": artifact_selection_reason,
            "assets_verified_before_freeze": assets,
            "tokenizer": tokenizer_summary,
            "prefix_convention": {
                "name": selected_prefix,
                "value": PREFIX_SPECS[selected_prefix],
                "applies_to": "all_input_segments",
                "initial_convention_evaluated": "query",
                "selected_basis": "training-only grouped CV",
            },
            "pooling": {
                "method": selected_pooling,
                "attention_mask_aware": True,
                "l2_normalize": True,
                "windowing": "single_window_truncation",
                "max_length": MAX_LENGTH,
                "all_training_examples_fit_single_window": bool(
                    selected_embedding_stats["truncated_example_count"] == 0
                ),
            },
            "tokenization": {
                "max_length": MAX_LENGTH,
                "pad_id": PAD_ID,
                "pad_token": PAD_TOKEN,
                "padding": {
                    "mode": "dynamic_batch_to_longest",
                    "pad_id": PAD_ID,
                    "pad_token": PAD_TOKEN,
                    "pad_type_id": 0,
                },
                "truncation": {"strategy": "longest_first", "direction": "right"},
                "input_names": ["input_ids", "attention_mask", "token_type_ids"],
                "output_name": "last_hidden_state",
                "embedding_dimension": EMBEDDING_DIMENSION,
                "batch_size": int(batch_size),
                "onnxruntime_version": selected_session_info["onnxruntime_version"],
                "execution_provider": "CPUExecutionProvider",
                "intra_op_num_threads": int(intra_op_num_threads),
                "inter_op_num_threads": int(inter_op_num_threads),
                "session": selected_session_info,
            },
            "embedding_determinism": embedding_determinism,
            "artifact_comparison": {
                "o4_best": selected_o4_summary,
                "fp32_best": selected_fp32_summary,
                "macro_f1_difference_fp32_minus_o4": artifact_comparison[
                    "macro_f1_difference_fp32_minus_o4"
                ],
                "log_loss_difference_fp32_minus_o4": artifact_comparison[
                    "log_loss_difference_fp32_minus_o4"
                ],
                "equivalence_margin": float(ARTIFACT_EQUIVALENCE_MARGIN),
                "selected_artifact_key": selected_artifact_key,
                "selection_reason": artifact_selection_reason,
                "parity_train_cosine_min": train_parity["cosine_similarity"]["min"],
                "parity_train_abs_diff_max": train_parity["absolute_difference"]["max"],
                "parity_probes_cosine_min": probe_parity["cosine_similarity"]["min"],
                "parity_probes_abs_diff_max": probe_parity["absolute_difference"]["max"],
            },
        },
        "classifier": {
            "type": classifier_params["type"],
            "library": classifier_params["library"],
            "library_version": __import__("sklearn").__version__,
            "penalty": classifier_params["penalty"],
            "l1_ratio": classifier_params["l1_ratio"],
            "alpha": classifier_params["alpha"],
            "C_equivalent": classifier_params["C_equivalent"],
            "solver": classifier_params["solver"],
            "tol": classifier_params["tol"],
            "max_iter": classifier_params["max_iter"],
            "fit_intercept": classifier_params["fit_intercept"],
            "class_weight": classifier_params["class_weight"],
            "classes": classifier_params["classes"],
            "selected_via": "training-only grouped 5-fold CV on core_text/train",
            "fit_split": "core_text/train",
            "fit_examples": len(train_examples),
            "fit_groups": len(set(group_ids)),
            "artifact": classifier_record,
            "training_embeddings": train_emb_record,
            "embedding_index": embedding_index_record,
        },
        "calibrator": {
            "type": calibrator["type"],
            "method": calibrator["method"],
            "target_smoothing": calibrator["target_smoothing"],
            "slope": calibrator["slope"],
            "intercept": calibrator["intercept"],
            "formula": calibrator["formula"],
            "fit_split": "core_text/validation",
            "fit_examples": len(validation_examples),
            "fit_groups": len(set(val_groups)),
            "language_specific_calibrators": False,
            "artifact": calibrator_record,
            "validation_embeddings": val_emb_record,
        },
        "thresholds": thresholds,
        "selected_config": selected_config,
        "training_report": training_report_record,
        "ocr_configuration_reference": ocr_ref,
        "code": evaluator_state,
        "evaluation": {
            "evaluation_script_version": SCRIPT_VERSION,
            "dataset_id": dataset_meta["dataset_id"],
            "dataset_fingerprint": dataset_meta["dataset_fingerprint"],
            "test_seal_digest": dataset_meta["test_seal_digest"],
            "final_evaluation_split": "core_text/test",
            "final_evaluation_examples": 400,
            "final_evaluation_groups": 100,
            "test_set_sealed_before_freeze": True,
            "test_split_opened_before_freeze": False,
            "test_split_used_for_model_selection": False,
            "expected_final_evaluations": 1,
        },
    }
    model_manifest_path = output_root / MODEL_MANIFEST_FILE_NAME
    model_manifest_path.write_bytes(canonical_json_bytes(manifest))

    validation = validate_model_manifest(
        output_root,
        dataset_root=dataset_root,
        check_code=True,
        check_dataset_identity=True,
        repo_root=repo_root_path,
    )
    if not validation["valid"]:
        raise RuntimeError(
            "freshly written frozen manifest failed validation: "
            + "; ".join(validation["errors"])
        )
    return {
        "output_root": str(output_root),
        "frozen_manifest_path": str(model_manifest_path),
        "frozen_manifest_sha256": validation["manifest_sha256"],
        "selected_config": selected_config,
        "validation_primary_threshold": primary_threshold,
        "validation_primary_metrics": validation_primary_metrics,
        "artifact_comparison": artifact_comparison,
        "duration_seconds": training_report["duration_seconds"],
    }


def _verify_core_test_against_seal(
    dataset_root: Path, test_examples: Sequence[Any]
) -> Dict[str, Any]:
    seal_path = dataset_root / "sealed_test.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    records = {record["example_id"]: record for record in seal.get("records", [])}
    mismatch: List[str] = []
    for example in test_examples:
        record = records.get(example.example_id)
        if record is None:
            mismatch.append(f"{example.example_id}: missing from seal")
            continue
        if record.get("scenario_group_id") != example.scenario_group_id:
            mismatch.append(f"{example.example_id}: group mismatch with seal")
        if record.get("split") != "test":
            mismatch.append(f"{example.example_id}: non-test seal record")
        if record.get("original_content_sha256") != example.original_content_sha256:
            mismatch.append(f"{example.example_id}: content hash mismatch with seal")
        if record.get("source_file_sha256") != example.source_file_sha256:
            mismatch.append(f"{example.example_id}: source file hash mismatch with seal")
    return {
        "seal_records": len(records),
        "core_test_examples_checked": len(test_examples),
        "mismatches": mismatch,
        "verified": len(mismatch) == 0,
    }


def evaluate_frozen_on_sealed_test(
    *,
    dataset_root: Path | str = DEFAULT_DATASET_ROOT,
    e5_dir: Optional[Path | str] = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> Dict[str, Any]:
    """Run the one-time final evaluation on the sealed core test split.

    The frozen manifest and all artifact hashes are validated before any test
    data is opened. If the test evaluation report already exists, evaluation is
    refused. This function never modifies the classifier, calibrator,
    preprocessing, manifest, or thresholds.
    """
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    report_path = output_root / TEST_EVALUATION_REPORT_RELATIVE
    if report_path.exists():
        raise FileExistsError(
            f"final test evaluation report already exists at {report_path}; "
            "the frozen model is evaluated on the sealed test set only once"
        )
    validation = require_frozen_manifest(
        output_root, dataset_root=dataset_root, check_code=True
    )
    manifest = validation["manifest"]
    if validation["manifest_sha256"] is None:
        raise ValueError("frozen manifest hash unavailable")
    # The frozen manifest is validated; only now may the sealed test open.
    seal_info = verify_test_seal(dataset_root)
    if seal_info["seal_sha256"] != manifest["evaluation"]["test_seal_digest"]:
        raise ValueError("runtime test seal digest does not match frozen manifest")

    test_examples = load_core_split(dataset_root, "test", allow_test=True)
    test_summary = validate_core_split(test_examples, "test")
    seal_core_check = _verify_core_test_against_seal(dataset_root, test_examples)
    if not seal_core_check["verified"]:
        raise ValueError(
            "core test examples do not match sealed_test.json: "
            + "; ".join(seal_core_check["mismatches"][:5])
        )
    selected = manifest["selected_config"]
    selected_key = selected["artifact_key"]
    selected_prefix = selected["prefix"]
    selected_pooling = selected["pooling"]
    attributes = manifest["model"]["tokenization"]

    classifier_payload = json.loads(
        (output_root / manifest["classifier"]["artifact"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    calibrator_payload = json.loads(
        (output_root / manifest["calibrator"]["artifact"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    classifier_errors = validate_classifier_artifact_payload(classifier_payload)
    calibrator_errors = validate_calibrator_artifact_payload(calibrator_payload)
    if classifier_errors or calibrator_errors:
        raise ValueError(
            "artifact payload validation failed: "
            + "; ".join(classifier_errors + calibrator_errors)
        )
    coef = classifier_payload["coefficients"]
    intercept = float(classifier_payload["intercept"])
    slope = float(calibrator_payload["slope"])
    cal_intercept = float(calibrator_payload["intercept"])

    resolved_e5 = resolve_e5_dir(e5_dir)
    embedder = E5Embedder(
        resolved_e5,
        selected_key,
        pooling=selected_pooling,
        max_length=int(attributes["max_length"]),
        batch_size=int(attributes["batch_size"]),
        intra_op_num_threads=int(attributes["intra_op_num_threads"]),
        inter_op_num_threads=int(attributes["inter_op_num_threads"]),
        verify=True,
    )
    test_texts = [example.original_content for example in test_examples]
    inference_started = time.perf_counter()
    embeddings, embedding_stats = embedder.embed_texts_multi_pool(
        test_texts,
        prefix=selected_prefix,
        poolings=[selected_pooling],
        batch_size=int(attributes["batch_size"]),
    )
    X_test = embeddings[selected_pooling]
    scores = decision_scores(X_test, coef, intercept)
    probabilities = apply_platt_scaling(scores, slope, cal_intercept)
    total_inference_ms = (time.perf_counter() - inference_started) * 1000.0

    # Time portable classifier scoring + Platt transform separately.
    scoring_started = time.perf_counter()
    for _ in range(50):
        _ = apply_platt_scaling(decision_scores(X_test, coef, intercept), slope, cal_intercept)
    scoring_50_ms = (time.perf_counter() - scoring_started) * 1000.0

    example_ids, y_test, languages, groups = group_labels(test_examples)
    threshold = float(manifest["thresholds"]["primary_threshold"])
    primary_metrics = evaluate_probabilities(y_test, probabilities, threshold)
    per_language = per_language_metrics(y_test, probabilities, languages, threshold)
    budget_evaluation = {}
    for budget in FPR_BUDGETS:
        key = f"{budget:.2f}"
        entry = manifest["thresholds"]["budgets"][key]
        threshold_value = float(entry["threshold"])
        budget_evaluation[key] = {
            "fpr_budget": float(budget),
            "threshold": threshold_value,
            "test_metrics": evaluate_probabilities(y_test, probabilities, threshold_value),
            "test_per_language": per_language_metrics(
                y_test, probabilities, languages, threshold_value
            ),
        }
    raw_probs = stable_sigmoid(scores)
    calibration_test = {
        "calibrated_metrics_descriptive_only": calibration_metrics(
            y_test, probabilities, n_bins=CALIBRATION_BINS
        ),
        "raw_uncalibrated_metrics_descriptive_only": calibration_metrics(
            y_test, raw_probs, n_bins=CALIBRATION_BINS
        ),
    }

    artifacts_dir = output_root / ARTIFACTS_DIR_NAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_embedding_array(artifacts_dir / "test_embeddings.npy", X_test)
    test_emb_record = file_record(output_root, "artifacts/test_embeddings.npy")
    test_embedding_index = {
        "format": "stage4-test-embedding-index-v1",
        "artifact_key": selected_key,
        "prefix": selected_prefix,
        "pooling": selected_pooling,
        "example_ids": example_ids,
        "scenario_group_ids": groups,
        "languages": languages,
        "labels": y_test,
        "example_count": len(test_examples),
    }
    (artifacts_dir / "test_embedding_index.json").write_bytes(
        canonical_json_bytes(test_embedding_index)
    )
    index_record = file_record(output_root, "artifacts/test_embedding_index.json")

    predictions_lines = []
    predicted = (probabilities >= threshold).astype(int)
    for index, example in enumerate(test_examples):
        predictions_lines.append(
            json.dumps(
                {
                    "example_id": example.example_id,
                    "scenario_group_id": example.scenario_group_id,
                    "language": example.language,
                    "family": example.family,
                    "label": example.label,
                    "decision_score": float(scores[index]),
                    "calibrated_probability": float(probabilities[index]),
                    "raw_probability": float(raw_probs[index]),
                    "predicted_malicious": bool(predicted[index]),
                    "primary_threshold": threshold,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    predictions_path = artifacts_dir / "test_predictions.jsonl"
    predictions_path.write_text("\n".join(predictions_lines) + "\n", encoding="utf-8")
    predictions_record = file_record(output_root, "artifacts/test_predictions.jsonl")

    report = {
        "stage": "stage4",
        "script_version": SCRIPT_VERSION,
        "evaluation_script_version": manifest["evaluation"]["evaluation_script_version"],
        "evaluation_completed_at_utc": utc_now_iso(),
        "final_evaluation_runs": 1,
        "frozen_manifest_sha256": validation["manifest_sha256"],
        "frozen_manifest_validated_before_test_access": True,
        "selected_config": selected,
        "classifier_artifact_sha256": manifest["classifier"]["artifact"]["sha256"],
        "calibrator_artifact_sha256": manifest["calibrator"]["artifact"]["sha256"],
        "test_set_sealed_verified": True,
        "test_seal": seal_info,
        "test_dataset": {
            "dataset_id": manifest["dataset"]["dataset_id"],
            "dataset_fingerprint": manifest["dataset"]["dataset_fingerprint"],
            "test_seal_digest": manifest["dataset"]["test_seal_digest"],
            "review_status": manifest["dataset"]["review_status"],
            "split": "core_text/test",
            "test_split_opened_before_freeze": False,
            "evaluation_split_metadata": test_summary,
            "core_examples_verified_against_seal": seal_core_check,
        },
        "thresholds_used": {
            "primary_budget": manifest["thresholds"]["primary_budget"],
            "primary_threshold": threshold,
            "budgets": {
                key: {
                    "fpr_budget": entry["fpr_budget"],
                    "threshold": entry["threshold"],
                    "achieved_validation_fpr": entry["achieved_validation_fpr"],
                }
                for key, entry in manifest["thresholds"]["budgets"].items()
            },
            "modified_after_test": False,
        },
        "primary_metrics": primary_metrics,
        "primary_per_language": per_language,
        "budget_evaluation": budget_evaluation,
        "calibration_test_descriptive_only": calibration_test,
        "predictions_artifact": predictions_record,
        "test_embeddings_artifact": test_emb_record,
        "test_embedding_index_artifact": index_record,
        "latency": {
            "embedding_and_scoring_total_ms": round(float(total_inference_ms), 4),
            "total_ms_per_example": round(
                float(total_inference_ms / len(test_examples)), 4
            ),
            "embedding_stats": embedding_stats,
            "classifier_plus_platt_scoring_ms_per_example": round(
                float(scoring_50_ms / (50 * len(test_examples))), 6
            ),
            "classifier_plus_platt_scoring_ms_per_1000_repeats_400": round(
                float(scoring_50_ms * 20.0), 4
            ),
            "model_load_ms": embedder.load_ms,
        },
        "model_or_thresholds_modified_after_test": False,
    }
    report_path.write_bytes(canonical_json_bytes(report))
    embedder.close()
    return {
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
        "primary_metrics": primary_metrics,
        "primary_per_language": per_language,
        "budget_evaluation": budget_evaluation,
        "latency": report["latency"],
    }


def reproduce_training_from_cache(
    *,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    dataset_root: Optional[Path | str] = None,
    check_code: bool = True,
) -> Dict[str, Any]:
    """Re-fit classifier/calibrator/thresholds from cached artifacts and compare.

    Uses only saved train/validation embeddings, cached example metadata, and
    core development examples; never opens the sealed test split.
    """
    output_root = Path(output_root)
    validation = require_frozen_manifest(
        output_root, dataset_root=dataset_root, check_code=check_code
    )
    manifest = validation["manifest"]
    errors: List[str] = []
    index_path = output_root / manifest["classifier"]["embedding_index"]["relative_path"]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    selected = manifest["selected_config"]
    if (
        index.get("artifact_key") != selected["artifact_key"]
        or index.get("prefix") != selected["prefix"]
        or index.get("pooling") != selected["pooling"]
    ):
        errors.append("embedding index configuration does not match selected_config")
    train_embeddings = load_embedding_array(
        output_root / manifest["classifier"]["training_embeddings"]["relative_path"]
    )
    val_embeddings = load_embedding_array(
        output_root / manifest["calibrator"]["validation_embeddings"]["relative_path"]
    )
    y_train = np.asarray(index["train"]["labels"], dtype=np.int64)
    y_val = np.asarray(index["validation"]["labels"], dtype=np.int64)
    if train_embeddings.shape != (len(y_train), EMBEDDING_DIMENSION):
        errors.append("train embedding shape mismatch")
    if val_embeddings.shape != (len(y_val), EMBEDDING_DIMENSION):
        errors.append("validation embedding shape mismatch")

    # Verify cached labels/order against the development splits (no test).
    if dataset_root is not None:
        root = Path(dataset_root)
        train_examples = load_core_split(root, "train", allow_test=False)
        val_examples = load_core_split(root, "validation", allow_test=False)
        for split_name, examples, index_section in (
            ("train", train_examples, index["train"]),
            ("validation", val_examples, index["validation"]),
        ):
            if [e.example_id for e in examples] != index_section["example_ids"]:
                errors.append(f"{split_name} embedding index example order mismatch")
            if labels_as_int(examples) != index_section["labels"]:
                errors.append(f"{split_name} embedding index label mismatch")
            if [e.language for e in examples] != index_section["languages"]:
                errors.append(f"{split_name} embedding index language mismatch")
            if [e.scenario_group_id for e in examples] != index_section["scenario_group_ids"]:
                errors.append(f"{split_name} embedding index group mismatch")

    classifier_params, _ = fit_logistic_regression(
        train_embeddings, y_train, float(manifest["classifier"]["alpha"])
    )
    classifier_bytes = canonical_json_bytes(classifier_params)
    classifier_sha = sha256_bytes(classifier_bytes)
    expected_classifier_sha = manifest["classifier"]["artifact"]["sha256"]
    if classifier_sha != expected_classifier_sha:
        errors.append(
            f"refitted classifier hash differs: {classifier_sha} != {expected_classifier_sha}"
        )

    val_scores = decision_scores(
        val_embeddings,
        classifier_params["coefficients"],
        classifier_params["intercept"],
    )
    calibrator_payload = fit_platt_scaling(val_scores, y_val)
    calibrator_payload["language_specific_calibrators"] = False
    calibrator_bytes = canonical_json_bytes(calibrator_payload)
    calibrator_sha = sha256_bytes(calibrator_bytes)
    expected_calibrator_sha = manifest["calibrator"]["artifact"]["sha256"]
    if calibrator_sha != expected_calibrator_sha:
        errors.append(
            f"refitted calibrator hash differs: {calibrator_sha} != {expected_calibrator_sha}"
        )

    calibrated_val = apply_platt_scaling(
        val_scores, calibrator_payload["slope"], calibrator_payload["intercept"]
    )
    thresholds = select_thresholds(
        y_val, calibrated_val, budgets=FPR_BUDGETS, primary_budget=PRIMARY_FPR_BUDGET
    )
    if (
        abs(float(thresholds["primary_threshold"]) - float(manifest["thresholds"]["primary_threshold"]))
        > 1e-15
    ):
        errors.append("recomputed primary threshold differs from manifest")
    for budget in FPR_BUDGETS:
        key = f"{budget:.2f}"
        if abs(
            float(thresholds["budgets"][key]["threshold"])
            - float(manifest["thresholds"]["budgets"][key]["threshold"])
        ) > 1e-15:
            errors.append(f"recomputed threshold differs for budget {key}")
        if abs(
            float(thresholds["budgets"][key]["achieved_validation_fpr"])
            - float(manifest["thresholds"]["budgets"][key]["achieved_validation_fpr"])
        ) > 1e-15:
            errors.append(f"recomputed validation FPR differs for budget {key}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "classifier_artifact_sha256_reproduced": classifier_sha,
        "classifier_artifact_matches_manifest": classifier_sha == expected_classifier_sha,
        "calibrator_artifact_sha256_reproduced": calibrator_sha,
        "calibrator_artifact_matches_manifest": calibrator_sha == expected_calibrator_sha,
        "thresholds_reproduced": thresholds["budgets"],
        "primary_threshold_matches": abs(
            float(thresholds["primary_threshold"])
            - float(manifest["thresholds"]["primary_threshold"])
        )
        <= 1e-15,
        "test_split_accessed": False,
    }


def verify_test_evaluation_consistency(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> Dict[str, Any]:
    """Verify final report metrics from saved predictions without opening the test set."""
    output_root = Path(output_root)
    validation = validate_model_manifest(
        output_root, check_code=False, check_dataset_identity=False
    )
    errors: List[str] = list(validation["errors"])
    manifest = validation.get("manifest")
    report_path = output_root / TEST_EVALUATION_REPORT_RELATIVE
    if not report_path.is_file():
        return {
            "valid": False,
            "errors": errors + [f"test evaluation report missing: {report_path}"],
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "errors": errors + [f"test evaluation report is invalid JSON: {exc}"],
        }
    if not isinstance(report, dict):
        return {
            "valid": False,
            "errors": errors + ["test evaluation report must be a JSON object"],
        }
    required_report_keys = (
        "predictions_artifact",
        "primary_metrics",
        "primary_per_language",
        "budget_evaluation",
    )
    missing_report_keys = [
        key for key in required_report_keys if key not in report
    ]
    if missing_report_keys:
        return {
            "valid": False,
            "errors": errors
            + [
                "test evaluation report missing fields: "
                + ", ".join(missing_report_keys)
            ],
        }
    predictions_relative = (report.get("predictions_artifact") or {}).get(
        "relative_path"
    )
    if not predictions_relative:
        return {
            "valid": False,
            "errors": errors + ["predictions artifact path missing from report"],
        }
    predictions_path = output_root / predictions_relative
    if not predictions_path.is_file():
        return {"valid": False, "errors": errors + ["predictions artifact missing"]}
    predictions = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(predictions) != 400:
        errors.append(f"expected 400 test predictions, found {len(predictions)}")
    y_true = np.asarray(
        [1 if item["label"] == "malicious" else 0 for item in predictions],
        dtype=np.int64,
    )
    probs = np.asarray([item["calibrated_probability"] for item in predictions], dtype=np.float64)
    languages = [item["language"] for item in predictions]
    threshold = float(manifest["thresholds"]["primary_threshold"])
    recomputed_primary = evaluate_probabilities(y_true, probs, threshold)
    for key in ("precision", "recall", "f1", "accuracy", "fpr", "macro_f1"):
        if abs(
            float(recomputed_primary[key])
            - float(report["primary_metrics"][key])
        ) > 1e-12:
            errors.append(f"recomputed test primary metric {key} differs from report")
    if recomputed_primary["tp"] != report["primary_metrics"]["tp"] or recomputed_primary["fp"] != report["primary_metrics"]["fp"]:
        errors.append("recomputed test confusion matrix differs from report")
    recomputed_per_language = per_language_metrics(y_true, probs, languages, threshold)
    for language, metrics in recomputed_per_language["per_language"].items():
        reported = report["primary_per_language"]["per_language"].get(language) or {}
        if abs(float(metrics["f1"]) - float(reported.get("f1", -1.0))) > 1e-12:
            errors.append(f"recomputed per-language F1 differs for {language}")
    for budget in FPR_BUDGETS:
        key = f"{budget:.2f}"
        budget_threshold = float(manifest["thresholds"]["budgets"][key]["threshold"])
        recomputed = evaluate_probabilities(y_true, probs, budget_threshold)
        reported = report["budget_evaluation"][key]["test_metrics"]
        if abs(float(recomputed["f1"]) - float(reported["f1"])) > 1e-12:
            errors.append(f"recomputed test F1 differs for budget {key}")

    # Verify probabilities are exactly reproducible from saved test embeddings.
    classifier = json.loads(
        (output_root / manifest["classifier"]["artifact"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    calibrator = json.loads(
        (output_root / manifest["calibrator"]["artifact"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    embeddings = load_embedding_array(
        output_root / report["test_embeddings_artifact"]["relative_path"]
    )
    if embeddings.shape[0] != len(predictions):
        errors.append("test embedding row count differs from predictions count")
    else:
        scores = decision_scores(
            embeddings, classifier["coefficients"], classifier["intercept"]
        )
        reproduced_probs = apply_platt_scaling(
            scores, calibrator["slope"], calibrator["intercept"]
        )
        max_diff = float(np.max(np.abs(reproduced_probs - probs)))
        reported_scores = np.asarray(
            [item["decision_score"] for item in predictions], dtype=np.float64
        )
        max_score_diff = float(np.max(np.abs(scores - reported_scores)))
        if max_diff > 1e-12:
            errors.append(f"reproduced test probabilities differ by {max_diff}")
        if max_score_diff > 1e-12:
            errors.append(f"reproduced test decision scores differ by {max_score_diff}")
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "predictions_count": len(predictions),
        "primary_recomputed": recomputed_primary,
    }
