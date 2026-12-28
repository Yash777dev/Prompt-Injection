"""L2-regularized logistic regression training and grouped cross-validation."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.semantic.constants import (
    ALPHA_GRID,
    EMBEDDING_DIMENSION,
    L1_RATIO,
    MAX_ITER,
    TOLERANCE,
)
from app.semantic.metrics import (
    binary_log_loss,
    evaluate_probabilities,
    per_language_metrics,
    predict_from_probabilities,
    stable_sigmoid,
)

CLASSIFIER_FORMAT = "stage4-l2-logistic-regression-v1"
CLASS_LABELS = ["benign", "malicious"]


def _validate_features_and_labels(
    X: Sequence[Sequence[float]] | np.ndarray, y: Sequence[int] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(X, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64).reshape(-1)
    if features.ndim != 2:
        raise ValueError("feature matrix must be rank-2")
    if features.shape[0] != labels.shape[0] or features.shape[0] == 0:
        raise ValueError("feature and label rows must be non-empty and aligned")
    if features.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"expected {EMBEDDING_DIMENSION} features, got {features.shape[1]}"
        )
    if not np.isfinite(features).all():
        raise ValueError("feature matrix contains non-finite values")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    return features, labels


def fit_logistic_regression(
    X: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    alpha: float,
    *,
    max_iter: int = MAX_ITER,
    tol: float = TOLERANCE,
) -> tuple[Dict[str, Any], float]:
    """Fit binary L2 logistic regression with ``malicious`` as positive class.

    scikit-learn 1.10 parameterizes pure L2 regularization with ``alpha`` and
    ``l1_ratio=0.0``; ``C_equivalent = 1 / alpha`` is recorded for readers
    familiar with the older inverse-regularization convention.
    """
    features, labels = _validate_features_and_labels(X, y)
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite value")
    if len(set(labels.tolist())) != 2:
        raise ValueError("logistic regression requires both benign and malicious examples")
    started = time.perf_counter()
    estimator = LogisticRegression(
        alpha=alpha,
        l1_ratio=L1_RATIO,
        solver="lbfgs",
        tol=float(tol),
        max_iter=int(max_iter),
        fit_intercept=True,
        class_weight=None,
    )
    estimator.fit(features, labels)
    fit_ms = (time.perf_counter() - started) * 1000.0
    if list(estimator.classes_) != [0, 1]:
        raise RuntimeError(f"unexpected class ordering: {estimator.classes_}")
    coef = np.asarray(estimator.coef_, dtype=np.float64).reshape(-1)
    intercept = float(np.asarray(estimator.intercept_, dtype=np.float64).reshape(-1)[0])
    if coef.shape != (EMBEDDING_DIMENSION,):
        raise RuntimeError(f"unexpected coefficient shape: {coef.shape}")
    if not (np.isfinite(coef).all() and np.isfinite(intercept)):
        raise FloatingPointError("logistic regression produced non-finite parameters")
    # Validate that our portable scoring expression matches sklearn exactly.
    scores = decision_scores(features, coef, intercept)
    reference = np.asarray(estimator.decision_function(features), dtype=np.float64)
    if not np.allclose(scores, reference, rtol=1e-10, atol=1e-10):
        raise RuntimeError("portable decision function disagrees with sklearn")
    params = {
        "format": CLASSIFIER_FORMAT,
        "type": "L2-regularized logistic regression",
        "library": "scikit-learn",
        "penalty": "l2",
        "l1_ratio": float(L1_RATIO),
        "alpha": alpha,
        "C_equivalent": float(1.0 / alpha),
        "solver": "lbfgs",
        "tol": float(tol),
        "max_iter": int(max_iter),
        "fit_intercept": True,
        "class_weight": None,
        "classes": list(CLASS_LABELS),
        "feature_dimension": EMBEDDING_DIMENSION,
        "coefficients": [float(value) for value in coef.tolist()],
        "intercept": intercept,
        "n_iter": int(np.ravel(estimator.n_iter_)[0]) if hasattr(estimator, "n_iter_") else None,
    }
    return params, float(fit_ms)


def decision_scores(
    X: Sequence[Sequence[float]] | np.ndarray,
    coef: Sequence[float] | np.ndarray,
    intercept: float,
) -> np.ndarray:
    features = np.asarray(X, dtype=np.float64)
    weights = np.asarray(coef, dtype=np.float64).reshape(-1)
    if features.ndim != 2 or features.shape[1] != weights.shape[0]:
        raise ValueError("feature matrix and coefficient dimension mismatch")
    if features.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError("unexpected feature dimension")
    if not (np.isfinite(features).all() and np.isfinite(weights).all() and np.isfinite(intercept)):
        raise ValueError("non-finite values in features or classifier parameters")
    return features @ weights + float(intercept)


def cross_validate_logistic(
    X: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    scenario_group_ids: Sequence[str],
    languages: Sequence[str],
    example_to_fold: Dict[str, int],
    example_ids: Sequence[str],
    alphas: Sequence[float] = ALPHA_GRID,
) -> List[Dict[str, Any]]:
    """Run deterministic grouped K-fold CV over candidate ``alpha`` values.

    Returns one result per alpha. Every example receives exactly one
    out-of-fold prediction from a model trained on the other folds, and no
    scenario group appears in both training and held-out portions of a fold.
    """
    features, labels = _validate_features_and_labels(X, y)
    n_examples = features.shape[0]
    groups = np.asarray(list(scenario_group_ids), dtype=object).reshape(-1)
    langs = np.asarray(list(languages), dtype=object).reshape(-1)
    ids = np.asarray(list(example_ids), dtype=object).reshape(-1)
    if not (groups.shape[0] == langs.shape[0] == ids.shape[0] == n_examples):
        raise ValueError("features, labels, groups, languages, and ids must align")
    if len(set(ids.tolist())) != n_examples:
        raise ValueError("example ids must be unique")
    fold_ids = np.asarray(
        [example_to_fold.get(str(example_id), -1) for example_id in ids.tolist()],
        dtype=np.int64,
    )
    if (fold_ids < 0).any():
        raise ValueError("missing fold assignment for one or more examples")
    unique_folds = sorted(set(int(fold) for fold in fold_ids.tolist()))
    if len(unique_folds) < 2:
        raise ValueError("grouped cross-validation requires at least two folds")

    # Precompute and verify group-disjoint folds once.
    fold_indices: Dict[int, np.ndarray] = {}
    for fold in unique_folds:
        val_mask = fold_ids == fold
        train_mask = ~val_mask
        if not val_mask.any() or not train_mask.any():
            raise ValueError(f"fold {fold} has an empty train or validation partition")
        train_groups = set(groups[train_mask].tolist())
        val_groups = set(groups[val_mask].tolist())
        if train_groups & val_groups:
            raise ValueError(f"scenario group leakage detected for fold {fold}")
        fold_indices[fold] = np.where(val_mask)[0]

    results: List[Dict[str, Any]] = []
    for alpha in alphas:
        alpha = float(alpha)
        oof_probabilities = np.zeros(n_examples, dtype=np.float64)
        fold_results: List[Dict[str, Any]] = []
        fit_times_ms: List[float] = []
        for fold in unique_folds:
            val_idx = fold_indices[fold]
            train_mask = np.ones(n_examples, dtype=bool)
            train_mask[val_idx] = False
            train_idx = np.where(train_mask)[0]
            params, fit_ms = fit_logistic_regression(
                features[train_idx], labels[train_idx], alpha
            )
            fit_times_ms.append(fit_ms)
            scores = decision_scores(
                features[val_idx], params["coefficients"], params["intercept"]
            )
            probabilities = stable_sigmoid(scores)
            oof_probabilities[val_idx] = probabilities
            fold_metrics = evaluate_probabilities(labels[val_idx], probabilities, 0.5)
            fold_results.append(
                {
                    "fold": int(fold),
                    "train_examples": int(train_idx.size),
                    "validation_examples": int(val_idx.size),
                    "train_groups": int(len(set(groups[train_idx].tolist()))),
                    "validation_groups": int(len(set(groups[val_idx].tolist()))),
                    "fit_ms": round(float(fit_ms), 4),
                    "raw_log_loss_at_0_5": binary_log_loss(
                        labels[val_idx], probabilities
                    ),
                    "metrics_at_0_5_raw_probability": fold_metrics,
                }
            )

        if (oof_probabilities <= 0).any() or (oof_probabilities >= 1).any():
            # Not an error for extreme scores, but log loss uses clipping.
            pass
        oof_metrics = evaluate_probabilities(labels, oof_probabilities, 0.5)
        oof_log_loss = binary_log_loss(labels, oof_probabilities)
        oof_per_language = per_language_metrics(labels, oof_probabilities, langs, 0.5)
        fold_macro = np.asarray(
            [item["metrics_at_0_5_raw_probability"]["macro_f1"] for item in fold_results],
            dtype=np.float64,
        )
        fold_f1 = np.asarray(
            [item["metrics_at_0_5_raw_probability"]["f1"] for item in fold_results],
            dtype=np.float64,
        )
        fold_fpr = np.asarray(
            [item["metrics_at_0_5_raw_probability"]["fpr"] for item in fold_results],
            dtype=np.float64,
        )
        fold_logloss = np.asarray(
            [item["raw_log_loss_at_0_5"] for item in fold_results], dtype=np.float64
        )
        results.append(
            {
                "alpha": alpha,
                "C_equivalent": float(1.0 / alpha),
                "classification_threshold_for_cv": 0.5,
                "aggregate_oof_metrics": oof_metrics,
                "aggregate_oof_log_loss": oof_log_loss,
                "aggregate_oof_per_language": oof_per_language,
                "fold_summary": {
                    "n_folds": len(unique_folds),
                    "macro_f1": {
                        "mean": float(fold_macro.mean()),
                        "std": float(fold_macro.std(ddof=0)),
                        "min": float(fold_macro.min()),
                        "max": float(fold_macro.max()),
                    },
                    "f1_malicious": {
                        "mean": float(fold_f1.mean()),
                        "std": float(fold_f1.std(ddof=0)),
                    },
                    "fpr": {
                        "mean": float(fold_fpr.mean()),
                        "std": float(fold_fpr.std(ddof=0)),
                    },
                    "log_loss": {
                        "mean": float(fold_logloss.mean()),
                        "std": float(fold_logloss.std(ddof=0)),
                    },
                    "fit_ms": {
                        "mean": float(np.mean(fit_times_ms)),
                        "total": float(np.sum(fit_times_ms)),
                    },
                },
                "folds": fold_results,
            }
        )
    return results


def best_cv_result(
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministically select best alpha result: macro F1 desc, log loss asc, alpha asc."""
    if not results:
        raise ValueError("no cross-validation results")
    ordered = sorted(
        results,
        key=lambda item: (
            -round(item["aggregate_oof_metrics"]["macro_f1"], 12),
            round(item["aggregate_oof_log_loss"], 12),
            item["alpha"],
        ),
    )
    return ordered[0]
