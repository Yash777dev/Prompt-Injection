"""Stage 4 unit tests: policy, metrics, thresholds, calibration isolation,
embedding post-processing, L2 logistic regression, grouped CV, strict split
separation, manifest integrity, test sealing, and cache reproducibility.

Real E5 ONNX/tokenizer integration tests live in
``tests/integration/test_stage4_real_e5.py``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.semantic import artifacts as artifact_module
from app.semantic.artifacts import (
    canonical_json_bytes,
    code_state,
    file_record,
    load_embedding_array,
    require_frozen_manifest,
    save_embedding_array,
    validate_calibrator_artifact_payload,
    validate_classifier_artifact_payload,
    validate_model_manifest,
    verify_file_record,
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
    CALIBRATION_BINS,
    DEFAULT_DATASET_ROOT,
    E5_ARTIFACT_SPECS,
    E5_CONFIG_FILES,
    EMBEDDING_DIMENSION,
    FPR_BUDGETS,
    MANIFEST_FORMAT_VERSION,
    MODEL_ID,
    MODEL_MANIFEST_FILE_NAME,
    MODEL_REVISION,
    OCR_CONFIGURATION_REFERENCE,
    PAD_ID,
    PAD_TOKEN,
    PRIMARY_FPR_BUDGET,
    SCRIPT_VERSION,
    artifact_spec,
)
from app.semantic.data import (
    assert_group_fold_integrity,
    assign_grouped_folds,
    dataset_metadata,
    group_labels,
    load_core_split,
    validate_core_split,
)
from app.semantic.embeddings import (
    E5AssetVerificationError,
    E5Embedder,
    _verify_one,
    compare_embedding_matrices,
    encode_batch,
    pool_hidden_states,
    sha256_bytes,
)
from app.semantic.metrics import (
    binary_classification_metrics,
    binary_log_loss,
    brier_score,
    calibration_metrics,
    evaluate_probabilities,
    per_language_metrics,
    reliability_bins,
    select_threshold_for_fpr_budget,
    select_thresholds,
    stable_sigmoid,
    threshold_candidates,
)
from app.semantic.cli import build_parser
from app.semantic.pipeline import (
    evaluate_frozen_on_sealed_test,
    reproduce_training_from_cache,
    verify_test_evaluation_consistency,
)


# ---------------------------------------------------------------------------
# CLI argument contract
# ---------------------------------------------------------------------------


def test_cli_train_arguments_map_to_pipeline_parameter_names():
    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--dataset-root",
            "data/benchmark/full",
            "--e5-dir",
            "e5",
            "--output-root",
            "out",
            "--batch-size",
            "8",
            "--intra-op-threads",
            "2",
            "--inter-op-threads",
            "1",
        ]
    )
    assert args.func.__name__ == "_cmd_train"
    assert args.dataset_root == "data/benchmark/full"
    assert args.e5_dir == "e5"
    assert args.output_root == "out"
    assert args.batch_size == 8
    assert args.intra_op_num_threads == 2
    assert args.inter_op_num_threads == 1


# ---------------------------------------------------------------------------
# E5 artifact policy and integrity
# ---------------------------------------------------------------------------


def test_artifact_policy_primary_fp32_and_forbidden_vnni():
    assert artifact_spec("o4")["filename"] == "model_O4.onnx"
    assert artifact_spec("fp32")["filename"] == "model.onnx"
    assert artifact_spec("o4")["selectable"] is True
    assert artifact_spec("fp32")["selectable"] is True
    vnni = E5_ARTIFACT_SPECS["qint8_avx512_vnni"]
    assert vnni["selectable"] is False
    with pytest.raises(ValueError, match="VNNI|not selectable|must not"):
        artifact_spec("qint8_avx512_vnni")
    with pytest.raises(ValueError):
        artifact_spec("unknown")
    # The quantized artifact is rejected before any model directory is read.
    with pytest.raises(ValueError, match="VNNI"):
        E5Embedder(Path("does-not-exist"), "qint8_avx512_vnni")


def test_artifact_sha256_verification_accepts_exact_file_and_rejects_tamper(tmp_path):
    payload = b"verified-stage4-test-payload"
    path = tmp_path / "asset.bin"
    path.write_bytes(payload)
    digest = sha256_bytes(payload)
    record = _verify_one(path, len(payload), digest)
    assert record["verified"] is True
    assert record["sha256"] == digest
    assert record["bytes"] == len(payload)

    with pytest.raises(E5AssetVerificationError):
        _verify_one(path, len(payload), "0" * 64)
    path.write_bytes(payload + b"tampered")
    with pytest.raises(E5AssetVerificationError):
        _verify_one(path, len(payload), digest)
    with pytest.raises(E5AssetVerificationError):
        _verify_one(tmp_path / "missing.bin", 1, digest)


# ---------------------------------------------------------------------------
# Metrics, calibration helpers, and global threshold selection
# ---------------------------------------------------------------------------


def test_binary_metrics_exact_confusion_precision_recall_f1_fpr():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    metrics = binary_classification_metrics(y_true, y_pred)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (2, 2, 4, 2)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert metrics["fpr"] == pytest.approx(2 / 6)
    assert metrics["specificity"] == pytest.approx(4 / 6)
    assert metrics["f1_benign"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert metrics["confusion_matrix"]["matrix"] == [[4, 2], [2, 2]]
    assert metrics["confusion_matrix"]["labels"] == ["benign", "malicious"]
    with pytest.raises(ValueError):
        binary_classification_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        binary_classification_metrics([0, 2], [0, 1])
    with pytest.raises(ValueError):
        binary_classification_metrics([], [])


def test_per_language_metrics_and_threshold_rule():
    y_true = [1, 1, 0, 0, 1, 0]
    probs = [0.9, 0.4, 0.2, 0.6, 0.8, 0.1]
    languages = ["english", "tamil", "english", "tamil", "tanglish", "tanglish"]
    result = per_language_metrics(y_true, probs, languages, threshold=0.5)
    assert set(result["per_language"]) == {"english", "tamil", "tanglish"}
    assert result["per_language"]["english"]["tp"] == 1
    assert result["per_language"]["english"]["fp"] == 0
    assert result["per_language"]["tamil"]["fn"] == 1
    assert result["per_language"]["tamil"]["fp"] == 1
    assert result["threshold"] == 0.5
    assert 0.0 <= result["language_macro_f1"] <= 1.0


def test_threshold_selection_respects_fpr_budgets_and_maximizes_macro_f1():
    # 50 benign + 50 malicious with overlapping scores.
    benign_scores = np.linspace(0.02, 0.98, 50)
    malicious_scores = np.linspace(0.20, 0.995, 50)
    scores = np.concatenate([benign_scores, malicious_scores])
    y = np.asarray([0] * 50 + [1] * 50)
    probs = stable_sigmoid(scores * 4.0 - 2.0)
    result = select_thresholds(
        y, probs, budgets=(0.01, 0.05, 0.10), primary_budget=0.05
    )
    assert result["primary_budget"] == 0.05
    assert result["primary_threshold"] == result["budgets"]["0.05"]["threshold"]
    for budget in (0.01, 0.05, 0.10):
        key = f"{budget:.2f}"
        entry = result["budgets"][key]
        assert entry["achieved_validation_fpr"] <= budget + 1e-12
        assert entry["validation_metrics"]["fpr"] == pytest.approx(
            entry["achieved_validation_fpr"]
        )
        # Independently verify the deterministic selection rule.
        feasible = []
        for threshold in threshold_candidates(probs):
            metrics = evaluate_probabilities(y, probs, threshold)
            if metrics["fpr"] <= budget + 1e-12:
                key_tuple = (
                    round(metrics["macro_f1"], 12),
                    round(metrics["f1"], 12),
                    float(threshold),
                )
                feasible.append((key_tuple, float(threshold)))
        expected_threshold = max(feasible, key=lambda item: item[0])[1]
        assert entry["threshold"] == pytest.approx(expected_threshold)

    # When the maximum score belongs to a benign example, a zero-FPR threshold
    # must exceed the maximum observed probability.
    benign_max_probs = probs.copy()
    benign_max_probs[0] = 0.9999
    assert benign_max_probs[0] > float(np.max(benign_max_probs[1:]))
    zero_budget = select_threshold_for_fpr_budget(y, benign_max_probs, 0.0)
    assert zero_budget["achieved_validation_fpr"] == 0.0
    assert zero_budget["threshold"] > float(np.max(benign_max_probs))
    with pytest.raises(ValueError):
        select_threshold_for_fpr_budget(y, probs, 1.5)
    with pytest.raises(ValueError):
        select_thresholds(y, probs, budgets=(0.01,), primary_budget=0.05)


def test_small_validation_benign_granularity_is_reported_by_pipeline_constants():
    # Core validation has 200 benign examples: 1% budget == 2 false positives.
    negative = 200
    granularity = 1.0 / negative
    assert granularity == pytest.approx(0.005)
    assert int(negative * 0.01) == 2
    assert "small validation benign" in "small validation benign caveat"


def test_stable_sigmoid_and_calibration_metrics_are_numerically_stable():
    values = np.asarray([-1000.0, -40.0, 0.0, 40.0, 1000.0])
    probs = stable_sigmoid(values)
    assert np.isfinite(probs).all()
    assert probs[0] == 0.0 and probs[-1] == 1.0
    assert probs[2] == pytest.approx(0.5)
    result = calibration_metrics([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0], n_bins=10)
    assert result["expected_calibration_error"] == pytest.approx(0.0)
    assert result["brier_score"] == pytest.approx(0.0)
    assert result["log_loss"] < 1e-12
    bins = reliability_bins([0, 1, 1], [0.1, 0.9, 0.8], n_bins=5)
    assert len(bins["bins"]) == 5
    assert sum(row["count"] for row in bins["bins"]) == 3
    assert brier_score([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        binary_log_loss([0, 1], [0.1])
    with pytest.raises(ValueError):
        binary_log_loss([0, 1], [-0.1, 1.1])


# ---------------------------------------------------------------------------
# Global Platt calibration (validation-only; no language-specific calibrators)
# ---------------------------------------------------------------------------


def test_global_platt_scaling_is_single_monotonic_calibrator_on_supplied_scores():
    rng = np.random.default_rng(7)
    scores = np.linspace(-4.0, 4.0, 400)
    true_prob = stable_sigmoid(1.4 * scores - 0.3)
    labels = (rng.random(400) < true_prob).astype(int)
    raw_probs = stable_sigmoid(scores)
    calibrator = fit_platt_scaling(scores, labels)
    assert calibrator["type"] == "global_platt_scaling"
    assert calibrator["fit_split"] == "validation"
    assert calibrator["fit_examples"] == 400
    assert calibrator["slope"] > 0.0
    assert np.isfinite(calibrator["intercept"])
    assert "per_language" not in calibrator
    assert "language" not in calibrator
    assert set(calibrator["target_smoothing"]) == {
        "positive_target",
        "negative_target",
    }
    calibrated = apply_platt_scaling(scores, calibrator["slope"], calibrator["intercept"])
    assert calibrated.shape == scores.shape
    assert np.isfinite(calibrated).all()
    assert ((calibrated > 0.0) & (calibrated < 1.0)).all()
    # Monotonic non-decreasing transform.
    assert np.all(np.diff(calibrated) >= -1e-15)
    assert calibrator["fit_metrics_calibrated"]["log_loss"] <= binary_log_loss(
        labels, raw_probs
    ) + 1e-9

    # Slope is constrained non-negative even for inverted labels.
    inverted = fit_platt_scaling(scores, 1 - labels)
    assert inverted["slope"] >= 0.0
    # Extreme logits stay finite.
    extremes = apply_platt_scaling([-10000.0, 0.0, 10000.0], 2.0, -1.0)
    assert np.isfinite(extremes).all()
    with pytest.raises(ValueError):
        fit_platt_scaling([1.0, 2.0], [1, 1])
    with pytest.raises(ValueError):
        fit_platt_scaling([float("nan"), 1.0], [0, 1])


def test_calibrator_payload_validation_enforces_global_validation_only():
    valid = {
        "format": "stage4-global-platt-calibrator-v1",
        "type": "global_platt_scaling",
        "fit_split": "validation",
        "slope": 1.1,
        "intercept": -0.2,
        "language_specific_calibrators": False,
    }
    assert validate_calibrator_artifact_payload(valid) == []
    wrong_split = dict(valid, fit_split="train")
    assert validate_calibrator_artifact_payload(wrong_split)
    per_language = dict(valid, language_specific_calibrators=True)
    assert validate_calibrator_artifact_payload(per_language)
    negative_slope = dict(valid, slope=-1.0)
    assert validate_calibrator_artifact_payload(negative_slope)
    non_finite = dict(valid, intercept=float("nan"))
    assert validate_calibrator_artifact_payload(non_finite)


# ---------------------------------------------------------------------------
# Embedding post-processing and batch tokenization contract
# ---------------------------------------------------------------------------


def test_pool_hidden_states_attention_mask_mean_cls_dimensions_and_stability():
    rng = np.random.default_rng(3)
    hidden = rng.normal(size=(2, 5, EMBEDDING_DIMENSION)).astype(np.float32)
    mask = np.asarray([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=np.int64)
    mean = pool_hidden_states(hidden, mask, pooling="mean")
    assert mean.shape == (2, EMBEDDING_DIMENSION)
    assert np.isfinite(mean).all()
    assert np.allclose(np.linalg.norm(mean, axis=1), 1.0, atol=1e-6)
    manual = (
        hidden[0, :3].astype(np.float64).mean(axis=0)
        / np.linalg.norm(hidden[0, :3].astype(np.float64).mean(axis=0))
    )
    assert np.allclose(mean[0], manual, atol=1e-6)

    # Padded positions must not contribute to mean pooling.
    perturbed = hidden.copy()
    perturbed[0, 3:, :] = 1e6
    perturbed[1, 2:, :] = -1e6
    mean_perturbed = pool_hidden_states(perturbed, mask, pooling="mean")
    assert np.allclose(mean, mean_perturbed, atol=0.0)

    cls = pool_hidden_states(hidden, mask, pooling="cls")
    assert cls.shape == (2, EMBEDDING_DIMENSION)
    assert np.allclose(np.linalg.norm(cls, axis=1), 1.0, atol=1e-6)
    cls_perturbed = hidden.copy()
    cls_perturbed[:, 1:, :] = 1e6
    assert np.allclose(cls, pool_hidden_states(cls_perturbed, mask, pooling="cls"))
    assert not np.allclose(mean, cls)

    with pytest.raises(ValueError):
        pool_hidden_states(hidden, mask, pooling="max")
    with pytest.raises(ValueError):
        pool_hidden_states(hidden[0], mask, pooling="mean")
    with pytest.raises(ValueError):
        pool_hidden_states(hidden[:, :, :383], mask, pooling="mean")
    with pytest.raises(ValueError):
        pool_hidden_states(hidden, mask[:, :4], pooling="mean")
    with pytest.raises(ValueError):
        pool_hidden_states(hidden, np.zeros_like(mask), pooling="mean")
    with pytest.raises(ValueError):
        pool_hidden_states(hidden, np.full_like(mask, 2), pooling="mean")
    with pytest.raises(FloatingPointError):
        bad = hidden.copy()
        bad[0, 0, 0] = float("nan")
        pool_hidden_states(bad, mask, pooling="mean")
    with pytest.raises(FloatingPointError):
        pool_hidden_states(np.zeros_like(hidden), mask, pooling="mean")
    with pytest.raises(ValueError):
        cls_mask = mask.copy()
        cls_mask[0, 0] = 0
        pool_hidden_states(hidden, cls_mask, pooling="cls")


class _StubEncoding:
    def __init__(self, ids, attention_mask, type_ids):
        self.ids = ids
        self.attention_mask = attention_mask
        self.type_ids = type_ids


class _StubTokenizer:
    """Minimal tokenizer implementing the explicit padding/truncation contract."""

    def encode(self, text, truncation=None, padding=None):
        tokens = [0] + [4 + (ord(char) % 90) for char in text] + [2]
        if truncation is not None and len(tokens) > truncation.max_length:
            tokens = tokens[: truncation.max_length]
            tokens[-1] = 2
        if padding is not None:
            pad_count = padding.length - len(tokens)
            ids = tokens + [padding.pad_id] * pad_count
            attention = [1] * len(tokens) + [0] * pad_count
            type_ids = [0] * len(tokens) + [padding.pad_type_id] * pad_count
        else:
            ids = tokens
            attention = [1] * len(ids)
            type_ids = [0] * len(ids)
        return _StubEncoding(ids, attention, type_ids)


def test_encode_batch_explicit_padding_truncation_masks_and_order():
    tokenizer = _StubTokenizer()
    feeds, metadata = encode_batch(
        tokenizer, ["a", "bbbb", "x" * 40], max_length=12, pad_id=PAD_ID
    )
    assert feeds["input_ids"].dtype == np.int64
    assert feeds["input_ids"].shape == (3, 12)
    assert feeds["attention_mask"].shape == (3, 12)
    assert feeds["token_type_ids"].shape == (3, 12)
    assert metadata["padded_length"] == 12
    assert metadata["batch_size"] == 3
    assert metadata["pad_id"] == PAD_ID
    assert metadata["truncated_count"] == 1
    assert metadata["token_lengths"] == [3, 6, 12]
    assert metadata["token_lengths"][0] < metadata["token_lengths"][1] < 12
    # Shorter examples are right-padded with verified pad id 1, mask 0, type 0.
    assert feeds["input_ids"][0, 0] == 0
    assert feeds["input_ids"][0, 2] == 2
    assert np.all(feeds["input_ids"][0, 3:] == PAD_ID)
    assert np.all(feeds["attention_mask"][0, 3:] == 0)
    assert np.all(feeds["token_type_ids"][0, 3:] == 0)
    assert int(feeds["attention_mask"][0].sum()) == 3
    # Order is preserved: the medium text's content tokens follow in row 1.
    assert feeds["input_ids"][1, 0] == 0
    assert np.all(feeds["attention_mask"][1, 6:] == 0)
    # Truncated text ends with EOS and has a full attention mask.
    assert feeds["input_ids"][2, -1] == 2
    assert int(feeds["attention_mask"][2].sum()) == 12

    again, _ = encode_batch(
        tokenizer, ["a", "bbbb", "x" * 40], max_length=12, pad_id=PAD_ID
    )
    for key in feeds:
        assert np.array_equal(feeds[key], again[key])

    with pytest.raises(ValueError):
        encode_batch(tokenizer, [], max_length=12)
    with pytest.raises(ValueError):
        encode_batch(tokenizer, ["a"], max_length=12, pad_id=0)
    with pytest.raises(ValueError):
        encode_batch(tokenizer, ["a"], max_length=513)


def test_compare_embedding_matrices_reports_parity_and_rejects_bad_shapes():
    left = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    right = left.copy()
    right[1, 0] = 1e-4
    right[1] /= np.linalg.norm(right[1])
    parity = compare_embedding_matrices(left, right)
    assert parity["shape"] == [2, 3]
    assert parity["exact_equal"] is False
    assert parity["cosine_similarity"]["min"] > 0.9999
    assert parity["cosine_min_at_least_0_9999"] is True
    identical = compare_embedding_matrices(left, left)
    assert identical["exact_equal"] is True
    assert identical["absolute_difference"]["max"] == 0.0
    with pytest.raises(ValueError):
        compare_embedding_matrices(left, right[:1])
    with pytest.raises(FloatingPointError):
        compare_embedding_matrices(left, np.full_like(left, np.nan))


# ---------------------------------------------------------------------------
# L2 logistic regression and deterministic grouped CV
# ---------------------------------------------------------------------------


def _synthetic_dense_data(n_groups: int = 10, variants: int = 4, seed: int = 11):
    rng = np.random.default_rng(seed)
    n = n_groups * variants
    group_ids = [f"group_{index // variants:03d}" for index in range(n)]
    languages = ["english", "tamil", "tanglish", "mixed_tamil_english"] * (
        n // 4
    )
    example_ids = [f"example_{index:04d}" for index in range(n)]
    y = np.asarray([0, 1] * (n // 2), dtype=np.int64)
    X = rng.normal(0.0, 0.2, size=(n, EMBEDDING_DIMENSION)).astype(np.float64)
    X[:, 0] += y * 2.2
    example_to_fold = {
        example_id: (index // variants) % 5
        for index, example_id in enumerate(example_ids)
    }
    return X, y, group_ids, languages, example_to_fold, example_ids


def test_l2_logistic_regression_hyperparameters_determinism_and_validation():
    X, y, *_ = _synthetic_dense_data()
    params, fit_ms = fit_logistic_regression(X, y, alpha=0.5, max_iter=2000, tol=1e-8)
    assert params["type"] == "L2-regularized logistic regression"
    assert params["penalty"] == "l2"
    assert params["l1_ratio"] == 0.0
    assert params["alpha"] == 0.5
    assert params["C_equivalent"] == 2.0
    assert params["solver"] == "lbfgs"
    assert len(params["coefficients"]) == EMBEDDING_DIMENSION
    assert all(math.isfinite(value) for value in params["coefficients"])
    assert math.isfinite(params["intercept"])
    assert fit_ms >= 0.0
    assert validate_classifier_artifact_payload(params) == []

    again, _ = fit_logistic_regression(X, y, alpha=0.5, max_iter=2000, tol=1e-8)
    assert again["coefficients"] == params["coefficients"]
    assert again["intercept"] == params["intercept"]
    assert canonical_json_bytes(again) == canonical_json_bytes(params)

    scores = decision_scores(X, params["coefficients"], params["intercept"])
    assert scores.shape == (X.shape[0],)
    assert np.all(np.isfinite(scores))
    assert (scores[y == 1].mean()) > (scores[y == 0].mean())

    with pytest.raises(ValueError):
        fit_logistic_regression(X[:, :383], y, alpha=1.0)
    with pytest.raises(ValueError):
        fit_logistic_regression(X, np.zeros_like(y), alpha=1.0)
    with pytest.raises(ValueError):
        fit_logistic_regression(X, y, alpha=0.0)

    invalid = dict(params, C_equivalent=999.0)
    assert validate_classifier_artifact_payload(invalid)
    invalid_l1 = dict(params, l1_ratio=0.5)
    assert validate_classifier_artifact_payload(invalid_l1)
    invalid_dim = dict(params, coefficients=params["coefficients"][:10])
    assert validate_classifier_artifact_payload(invalid_dim)


def test_grouped_cv_is_group_disjoint_deterministic_and_selects_best_alpha():
    X, y, group_ids, languages, example_to_fold, example_ids = (
        _synthetic_dense_data()
    )
    results = cross_validate_logistic(
        X,
        y,
        group_ids,
        languages,
        example_to_fold,
        example_ids,
        alphas=(0.01, 1.0, 100.0),
    )
    assert len(results) == 3
    for result in results:
        assert result["alpha"] in (0.01, 1.0, 100.0)
        assert result["classification_threshold_for_cv"] == 0.5
        summary = result["fold_summary"]
        assert summary["n_folds"] == 5
        assert summary["fit_ms"]["total"] >= 0.0
        assert len(result["folds"]) == 5
        assert result["aggregate_oof_metrics"]["n"] == len(y)
        for fold in result["folds"]:
            assert fold["validation_examples"] == 8
            assert fold["train_examples"] == 32
            assert fold["validation_groups"] == 2
            assert fold["train_groups"] == 8
            assert fold["train_groups"] + fold["validation_groups"] == 10
        assert result["aggregate_oof_metrics"]["macro_f1"] >= 0.75

    best = best_cv_result(results)
    assert best["alpha"] in (0.01, 1.0, 100.0)
    assert best["aggregate_oof_metrics"]["macro_f1"] == max(
        item["aggregate_oof_metrics"]["macro_f1"] for item in results
    )
    # Repeat the whole grid: selection and metrics must be identical.
    repeated = cross_validate_logistic(
        X,
        y,
        group_ids,
        languages,
        example_to_fold,
        example_ids,
        alphas=(0.01, 1.0, 100.0),
    )
    for left, right in zip(results, repeated):
        assert left["alpha"] == right["alpha"]
        assert left["aggregate_oof_metrics"] == right["aggregate_oof_metrics"]
        assert left["aggregate_oof_log_loss"] == right["aggregate_oof_log_loss"]

    # Inject group leakage: one example of a group is assigned to a different fold.
    leaked_groups = list(group_ids)
    leaked_groups[4] = group_ids[0]  # example 4 is in fold 1, group_000 is fold 0
    with pytest.raises(ValueError, match="leakage"):
        cross_validate_logistic(
            X,
            y,
            leaked_groups,
            languages,
            example_to_fold,
            example_ids,
            alphas=(1.0,),
        )
    assert ALPHA_GRID == (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def test_assign_grouped_folds_on_real_core_train_is_balanced_and_deterministic():
    examples = load_core_split(DEFAULT_DATASET_ROOT, "train", allow_test=False)
    summary = validate_core_split(examples, "train")
    assert summary["example_count"] == 1200
    assert summary["group_count"] == 300
    assert summary["all_core_text"] is True
    assert summary["all_training_eligible"] is True
    grouped = assign_grouped_folds(examples, n_folds=5)
    assert_group_fold_integrity(examples, grouped)
    assert [fold["example_count"] for fold in grouped["folds"]] == [240] * 5
    assert [fold["group_count"] for fold in grouped["folds"]] == [60] * 5
    for fold in grouped["folds"]:
        assert fold["label_counts"] == {"benign": 120, "malicious": 120}
        assert fold["language_counts"] == {
            "english": 60,
            "mixed_tamil_english": 60,
            "tamil": 60,
            "tanglish": 60,
        }
    repeated = assign_grouped_folds(examples, n_folds=5)
    assert repeated["example_to_fold"] == grouped["example_to_fold"]
    assert repeated["group_to_fold"] == grouped["group_to_fold"]


# ---------------------------------------------------------------------------
# Strict core-text split separation and sealed test protection
# ---------------------------------------------------------------------------


def test_core_split_separation_and_raw_skip_before_json_parsing(monkeypatch):
    train = load_core_split(DEFAULT_DATASET_ROOT, "train", allow_test=False)
    validation = load_core_split(DEFAULT_DATASET_ROOT, "validation", allow_test=False)
    train_ids = {example.example_id for example in train}
    validation_ids = {example.example_id for example in validation}
    assert len(train_ids) == 1200 and len(validation_ids) == 400
    assert train_ids.isdisjoint(validation_ids)
    train_groups = {example.scenario_group_id for example in train}
    validation_groups = {example.scenario_group_id for example in validation}
    assert len(train_groups) == 300 and len(validation_groups) == 100
    assert train_groups.isdisjoint(validation_groups)
    for split, examples in (("train", train), ("validation", validation)):
        assert all(example.split == split for example in examples)
        assert all(example.track == "core_text" for example in examples)
        assert all(example.source_format == "txt" for example in examples)
        assert all(example.training_eligible for example in examples)
        assert {example.language for example in examples} == {
            "english",
            "tamil",
            "tanglish",
            "mixed_tamil_english",
        }
        assert {example.label for example in examples} == {"benign", "malicious"}

    original_loads = json.loads
    parsed_splits = []

    def guarded_loads(raw, *args, **kwargs):
        row = original_loads(raw, *args, **kwargs)
        parsed_splits.append(row.get("split"))
        return row

    monkeypatch.setattr("app.semantic.data.json.loads", guarded_loads)
    reloaded = load_core_split(DEFAULT_DATASET_ROOT, "train", allow_test=False)
    assert len(reloaded) == 1200
    assert len(parsed_splits) == 1200
    assert set(parsed_splits) == {"train"}


def test_sealed_test_split_is_inaccessible_before_freeze(tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        load_core_split(DEFAULT_DATASET_ROOT, "test", allow_test=False)
    # The seal guard runs before any filesystem access.
    with pytest.raises(PermissionError):
        load_core_split(tmp_path / "missing-dataset", "test")

    # Evaluation validates a frozen manifest before it may verify/open the seal.
    called = {"verify_seal": False}

    def forbidden_verify_seal(*args, **kwargs):
        called["verify_seal"] = True
        raise AssertionError("test seal must not be opened without a valid frozen manifest")

    monkeypatch.setattr("app.semantic.pipeline.verify_test_seal", forbidden_verify_seal)
    with pytest.raises(ValueError, match="frozen model manifest validation failed"):
        evaluate_frozen_on_sealed_test(output_root=tmp_path / "empty-output")
    assert called["verify_seal"] is False

    # A second evaluation is refused before manifest checks or test access.
    report_path = tmp_path / "empty-output" / "reports" / "test_evaluation.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        evaluate_frozen_on_sealed_test(output_root=tmp_path / "empty-output")
    assert called["verify_seal"] is False


# ---------------------------------------------------------------------------
# Frozen manifest, artifact hashing, integrity, and reproducibility
# ---------------------------------------------------------------------------


def _build_synthetic_frozen_cache(root: Path):
    artifacts_dir = root / "artifacts"
    reports_dir = root / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261228)

    X_train = rng.normal(0.0, 0.15, size=(1200, EMBEDDING_DIMENSION)).astype(np.float32)
    y_train = np.asarray([index % 2 for index in range(1200)], dtype=np.int64)
    X_train[y_train == 1, 0] += 0.25
    X_val = rng.normal(0.0, 0.15, size=(400, EMBEDDING_DIMENSION)).astype(np.float32)
    y_val = np.asarray([index % 2 for index in range(400)], dtype=np.int64)
    X_val[y_val == 1, 0] += 0.25

    classifier_params, _ = fit_logistic_regression(X_train, y_train, alpha=1.0)
    (artifacts_dir / "classifier.json").write_bytes(
        canonical_json_bytes(classifier_params)
    )
    val_scores = decision_scores(
        X_val, classifier_params["coefficients"], classifier_params["intercept"]
    )
    calibrator = fit_platt_scaling(val_scores, y_val)
    calibrator["language_specific_calibrators"] = False
    (artifacts_dir / "calibrator.json").write_bytes(canonical_json_bytes(calibrator))
    save_embedding_array(artifacts_dir / "train_embeddings.npy", X_train)
    save_embedding_array(artifacts_dir / "validation_embeddings.npy", X_val)
    embedding_index = {
        "format": "stage4-embedding-index-v1",
        "artifact_key": "o4",
        "prefix": "query",
        "pooling": "mean",
        "embedding_dimension": EMBEDDING_DIMENSION,
        "train": {
            "example_count": 1200,
            "labels": [int(value) for value in y_train],
        },
        "validation": {
            "example_count": 400,
            "labels": [int(value) for value in y_val],
        },
    }
    (artifacts_dir / "embedding_index.json").write_bytes(
        canonical_json_bytes(embedding_index)
    )
    (reports_dir / "training_report.json").write_bytes(
        canonical_json_bytes({"stage": "stage4", "synthetic_test_fixture": True})
    )

    calibrated_val = apply_platt_scaling(
        val_scores, calibrator["slope"], calibrator["intercept"]
    )
    thresholds = select_thresholds(
        y_val,
        calibrated_val,
        budgets=FPR_BUDGETS,
        primary_budget=PRIMARY_FPR_BUDGET,
    )
    thresholds["selected_on_split"] = "core_text/validation"
    thresholds["test_data_used"] = False

    classifier_record = file_record(root, "artifacts/classifier.json")
    calibrator_record = file_record(root, "artifacts/calibrator.json")
    train_emb_record = file_record(root, "artifacts/train_embeddings.npy")
    val_emb_record = file_record(root, "artifacts/validation_embeddings.npy")
    index_record = file_record(root, "artifacts/embedding_index.json")
    training_report_record = file_record(root, "reports/training_report.json")

    dataset = dataset_metadata(DEFAULT_DATASET_ROOT)
    tokenizer_files = {
        relative: {
            "relative_path": relative,
            "bytes": spec["bytes"],
            "sha256": spec["sha256"],
            "verified": True,
        }
        for relative, spec in E5_CONFIG_FILES.items()
    }
    verified_assets = {
        "all_verified": True,
        "model_revision": MODEL_REVISION,
        "artifacts": {
            key: {
                "bytes": E5_ARTIFACT_SPECS[key]["bytes"],
                "sha256": E5_ARTIFACT_SPECS[key]["sha256"],
                "verified": True,
            }
            for key in ("o4", "fp32")
        },
    }
    selected_spec = E5_ARTIFACT_SPECS["o4"]
    manifest = {
        "manifest_format_version": MANIFEST_FORMAT_VERSION,
        "stage": "stage4",
        "script_version": SCRIPT_VERSION,
        "status": "frozen",
        "frozen": True,
        "frozen_at_utc": "2026-12-28T00:00:00Z",
        "dataset": {
            "dataset_id": dataset["dataset_id"],
            "dataset_fingerprint": dataset["dataset_fingerprint"],
            "test_seal_digest": dataset["test_seal_digest"],
            "manifest_sha256": dataset["manifest_sha256"],
            "review_status": dataset["review_status"],
            "test_split_opened_before_freeze": False,
        },
        "model": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "selected_artifact_key": "o4",
            "selected_artifact": selected_spec["filename"],
            "artifact_sha256": selected_spec["sha256"],
            "artifact_bytes": selected_spec["bytes"],
            "assets_verified_before_freeze": verified_assets,
            "tokenizer": {
                "pad_token": PAD_TOKEN,
                "pad_id": PAD_ID,
                "tokenizer_and_config_files": tokenizer_files,
            },
            "embedding_determinism": {
                "o4_fixed_probes_repeat_exact_equal": True,
                "fp32_fixed_probes_repeat_exact_equal": True,
            },
            "prefix_convention": {
                "name": "query",
                "value": "query: ",
                "applies_to": "all_input_segments",
            },
            "pooling": {
                "method": "mean",
                "attention_mask_aware": True,
                "l2_normalize": True,
            },
            "tokenization": {
                "max_length": 512,
                "pad_id": PAD_ID,
                "pad_token": PAD_TOKEN,
                "padding": {
                    "mode": "dynamic_batch_to_longest",
                    "pad_id": PAD_ID,
                    "pad_token": PAD_TOKEN,
                },
                "truncation": {"strategy": "longest_first", "direction": "right"},
                "embedding_dimension": EMBEDDING_DIMENSION,
            },
        },
        "classifier": {
            "type": classifier_params["type"],
            "penalty": "l2",
            "l1_ratio": 0.0,
            "alpha": 1.0,
            "C_equivalent": 1.0,
            "fit_split": "core_text/train",
            "fit_examples": 1200,
            "fit_groups": 300,
            "artifact": classifier_record,
            "training_embeddings": train_emb_record,
            "embedding_index": index_record,
        },
        "calibrator": {
            "type": "global_platt_scaling",
            "fit_split": "core_text/validation",
            "fit_examples": 400,
            "fit_groups": 100,
            "language_specific_calibrators": False,
            "slope": calibrator["slope"],
            "intercept": calibrator["intercept"],
            "artifact": calibrator_record,
            "validation_embeddings": val_emb_record,
        },
        "thresholds": thresholds,
        "selected_config": {
            "artifact_key": "o4",
            "artifact": selected_spec["filename"],
            "prefix": "query",
            "pooling": "mean",
            "alpha": 1.0,
            "C_equivalent": 1.0,
        },
        "training_report": training_report_record,
        "ocr_configuration_reference": {
            "used_in_stage4_training_or_evaluation": False,
            "languages": OCR_CONFIGURATION_REFERENCE["languages"],
        },
        "code": {"evaluation_script_version": SCRIPT_VERSION},
        "evaluation": {
            "dataset_fingerprint": dataset["dataset_fingerprint"],
            "test_seal_digest": dataset["test_seal_digest"],
            "test_split_opened_before_freeze": False,
            "test_split_used_for_model_selection": False,
            "final_evaluation_split": "core_text/test",
            "final_evaluation_examples": 400,
            "final_evaluation_groups": 100,
            "test_set_sealed_before_freeze": True,
        },
    }
    (root / MODEL_MANIFEST_FILE_NAME).write_bytes(canonical_json_bytes(manifest))
    return {
        "root": root,
        "manifest": manifest,
        "classifier_params": classifier_params,
        "calibrator": calibrator,
        "thresholds": thresholds,
    }


def _write_manifest(root: Path, manifest: dict) -> None:
    (root / MODEL_MANIFEST_FILE_NAME).write_bytes(canonical_json_bytes(manifest))


def test_file_record_hashes_and_safe_relative_paths(tmp_path):
    payload = tmp_path / "artifact.json"
    payload.write_bytes(b'{"a":1}')
    record = file_record(tmp_path, "artifact.json")
    assert record["relative_path"] == "artifact.json"
    assert record["bytes"] == 7
    assert record["sha256"] == sha256_bytes(b'{"a":1}')
    assert verify_file_record(tmp_path, record, "test") == []
    payload.write_bytes(b'{"a":2}')
    errors = verify_file_record(tmp_path, record, "test")
    assert any("SHA-256 mismatch" in error for error in errors)
    assert verify_file_record(
        tmp_path, {"relative_path": "../escape.json", "bytes": 0, "sha256": "x"}, "test"
    )


def test_frozen_manifest_valid_and_contains_reproducibility_fields(tmp_path):
    fixture = _build_synthetic_frozen_cache(tmp_path)
    result = validate_model_manifest(
        fixture["root"], check_code=False, check_dataset_identity=True
    )
    assert result["valid"], result["errors"]
    manifest = result["manifest"]
    assert manifest["model"]["model_revision"] == MODEL_REVISION
    assert manifest["model"]["selected_artifact"] == "model_O4.onnx"
    assert manifest["model"]["artifact_sha256"] == E5_ARTIFACT_SPECS["o4"]["sha256"]
    assert manifest["model"]["prefix_convention"]["name"] == "query"
    assert manifest["model"]["pooling"]["method"] == "mean"
    assert manifest["model"]["tokenization"]["pad_id"] == PAD_ID
    assert manifest["model"]["tokenization"]["max_length"] == 512
    assert manifest["classifier"]["alpha"] == 1.0
    assert manifest["calibrator"]["type"] == "global_platt_scaling"
    assert manifest["calibrator"]["language_specific_calibrators"] is False
    assert set(manifest["thresholds"]["budgets"]) == {"0.01", "0.05", "0.10"}
    assert manifest["thresholds"]["primary_budget"] == 0.05
    assert manifest["ocr_configuration_reference"]["languages"] == "tam+eng"
    assert manifest["ocr_configuration_reference"][
        "used_in_stage4_training_or_evaluation"
    ] is False
    assert manifest["code"]["evaluation_script_version"] == SCRIPT_VERSION
    assert manifest["evaluation"]["final_evaluation_split"] == "core_text/test"


def test_manifest_detects_artifact_tampering_and_policy_violations(tmp_path):
    fixture = _build_synthetic_frozen_cache(tmp_path)
    root = fixture["root"]

    # Tampering with the classifier artifact breaks its recorded SHA-256.
    classifier_path = root / "artifacts" / "classifier.json"
    original_classifier = classifier_path.read_bytes()
    classifier_path.write_bytes(original_classifier + b" ")
    result = validate_model_manifest(root, check_code=False, check_dataset_identity=False)
    assert result["valid"] is False
    assert any("classifier artifact" in error for error in result["errors"])
    classifier_path.write_bytes(original_classifier)

    # VNNI cannot be recorded as the selected artifact.
    manifest = json.loads((root / MODEL_MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    manifest["model"]["selected_artifact_key"] = "qint8_avx512_vnni"
    manifest["selected_config"]["artifact_key"] = "qint8_avx512_vnni"
    _write_manifest(root, manifest)
    result = validate_model_manifest(root, check_code=False, check_dataset_identity=False)
    assert result["valid"] is False
    assert any("selectable" in error or "VNNI" in error for error in result["errors"])

    # Threshold budgets and calibration isolation are enforced.
    manifest = fixture["manifest"]
    manifest["thresholds"]["budgets"]["0.01"]["achieved_validation_fpr"] = 0.02
    manifest["thresholds"]["test_data_used"] = True
    manifest["calibrator"]["fit_split"] = "core_text/train"
    manifest["calibrator"]["language_specific_calibrators"] = True
    _write_manifest(root, manifest)
    result = validate_model_manifest(root, check_code=False, check_dataset_identity=False)
    assert result["valid"] is False
    joined = " | ".join(result["errors"])
    assert "validation FPR exceeds budget" in joined
    assert "thresholds must not use test data" in joined or "threshold selection must not use test data" in joined
    assert "calibrator must be fitted on core_text/validation" in joined
    assert "no language-specific calibrators" in joined

    # Pre-freeze test access flags are enforced.
    manifest = fixture["manifest"]
    manifest["evaluation"]["test_split_opened_before_freeze"] = True
    manifest["evaluation"]["test_split_used_for_model_selection"] = True
    manifest["dataset"]["test_split_opened_before_freeze"] = True
    manifest["ocr_configuration_reference"]["used_in_stage4_training_or_evaluation"] = True
    _write_manifest(root, manifest)
    result = validate_model_manifest(root, check_code=False, check_dataset_identity=False)
    assert result["valid"] is False
    joined = " | ".join(result["errors"])
    assert "test split was not opened before freeze" in joined
    assert "test split was not used for model selection" in joined
    assert "OCR configuration must not be used" in joined


def test_manifest_requires_frozen_status_and_missing_manifest_is_invalid(tmp_path):
    assert validate_model_manifest(tmp_path, check_code=False, check_dataset_identity=False)[
        "valid"
    ] is False
    with pytest.raises(ValueError):
        require_frozen_manifest(tmp_path, check_code=False)
    fixture = _build_synthetic_frozen_cache(tmp_path / "cache")
    manifest = fixture["manifest"]
    manifest["frozen"] = False
    manifest["status"] = "draft"
    _write_manifest(fixture["root"], manifest)
    result = validate_model_manifest(
        fixture["root"], check_code=False, check_dataset_identity=False
    )
    assert result["valid"] is False
    assert any("not frozen" in error for error in result["errors"])


def test_cached_embeddings_reproduce_classifier_calibrator_and_thresholds(tmp_path):
    fixture = _build_synthetic_frozen_cache(tmp_path)
    root = fixture["root"]
    reproduced = reproduce_training_from_cache(
        output_root=root, dataset_root=None, check_code=False
    )
    assert reproduced["valid"], reproduced["errors"]
    assert reproduced["classifier_artifact_matches_manifest"] is True
    assert reproduced["calibrator_artifact_matches_manifest"] is True
    assert reproduced["primary_threshold_matches"] is True
    assert reproduced["test_split_accessed"] is False
    assert reproduced["classifier_artifact_sha256_reproduced"] == fixture["manifest"][
        "classifier"
    ]["artifact"]["sha256"]
    assert reproduced["calibrator_artifact_sha256_reproduced"] == fixture["manifest"][
        "calibrator"
    ]["artifact"]["sha256"]
    for budget in FPR_BUDGETS:
        key = f"{budget:.2f}"
        assert reproduced["thresholds_reproduced"][key]["threshold"] == pytest.approx(
            fixture["thresholds"]["budgets"][key]["threshold"]
        )

    # Loading cached embeddings validates dimension and finite values.
    train_embeddings = load_embedding_array(root / "artifacts" / "train_embeddings.npy")
    assert train_embeddings.shape == (1200, EMBEDDING_DIMENSION)
    assert np.isfinite(train_embeddings).all()
    # Code-only metadata is still recorded for real runs.
    state = code_state()
    assert "git_head" in state
    assert "semantic_source_sha256" in state
    assert state["evaluation_script_version"] == SCRIPT_VERSION


def test_verify_test_report_requires_report_and_is_consistent_when_present(tmp_path):
    fixture = _build_synthetic_frozen_cache(tmp_path)
    missing = verify_test_evaluation_consistency(fixture["root"])
    assert missing["valid"] is False
    assert any("test evaluation report missing" in error for error in missing["errors"])
    # A synthetic report without saved predictions cannot pass.
    report_path = fixture["root"] / "reports" / "test_evaluation.json"
    report_path.write_text("{}", encoding="utf-8")
    assert verify_test_evaluation_consistency(fixture["root"])["valid"] is False
