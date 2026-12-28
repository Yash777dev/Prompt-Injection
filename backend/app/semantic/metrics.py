"""Detection metrics, threshold selection, and calibration diagnostics."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
CONFUSION_LABELS = ("benign", "malicious")


def _as_binary_arrays(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.size == 0:
        raise ValueError("metrics require at least one example")
    if not np.isin(true, (0, 1)).all() or not np.isin(pred, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    return true, pred


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def binary_classification_metrics(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> Dict[str, Any]:
    """Return precision, recall, F1, accuracy, FPR, confusion matrix, etc.

    Positive class is ``1`` (``malicious``). FPR is measured on benign
    examples: ``fp / (fp + tn)``. ``macro_f1`` is the mean of the malicious and
    benign class F1 scores (standard binary macro F1).
    """
    true, pred = _as_binary_arrays(y_true, y_pred)
    tp = int(np.sum((true == 1) & (pred == 1)))
    fp = int(np.sum((true == 0) & (pred == 1)))
    tn = int(np.sum((true == 0) & (pred == 0)))
    fn = int(np.sum((true == 1) & (pred == 0)))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1_malicious = _safe_div(2 * precision * recall, precision + recall)
    specificity = _safe_div(tn, tn + fp)
    precision_benign = _safe_div(tn, tn + fn)
    recall_benign = specificity
    f1_benign = _safe_div(
        2 * precision_benign * recall_benign, precision_benign + recall_benign
    )
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)

    return {
        "n": int(true.size),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_malicious),
        "f1_malicious": float(f1_malicious),
        "f1_benign": float(f1_benign),
        "macro_f1": float((f1_malicious + f1_benign) / 2.0),
        "accuracy": float(accuracy),
        "fpr": float(fpr),
        "false_positive_rate": float(fpr),
        "fnr": float(fnr),
        "tpr": float(recall),
        "specificity": float(specificity),
        "support_benign": int(tn + fp),
        "support_malicious": int(tp + fn),
        "confusion_matrix": {
            "labels": list(CONFUSION_LABELS),
            "matrix": [[tn, fp], [fn, tp]],
            "layout": "rows=actual [benign, malicious], cols=predicted [benign, malicious]",
        },
    }


def predict_from_probabilities(
    probabilities: Sequence[float], threshold: float
) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size == 0:
        raise ValueError("probabilities must not be empty")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities contain non-finite values")
    return (probs >= float(threshold)).astype(np.int64)


def evaluate_probabilities(
    y_true: Sequence[int], probabilities: Sequence[float], threshold: float
) -> Dict[str, Any]:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if probs.shape != true.shape:
        raise ValueError("y_true and probabilities must have the same shape")
    return binary_classification_metrics(true, predict_from_probabilities(probs, threshold))


def per_language_metrics(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    languages: Sequence[str],
    threshold: float,
) -> Dict[str, Any]:
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    langs = np.asarray(list(languages), dtype=object).reshape(-1)
    if not (true.shape == probs.shape == langs.shape):
        raise ValueError("y_true, probabilities, and languages must align")
    per_language: Dict[str, Any] = {}
    for language in sorted(set(langs.tolist())):
        mask = langs == language
        per_language[str(language)] = evaluate_probabilities(
            true[mask], probs[mask], threshold
        )
    language_macro_f1 = (
        float(np.mean([m["macro_f1"] for m in per_language.values()]))
        if per_language
        else 0.0
    )
    return {
        "threshold": float(threshold),
        "per_language": per_language,
        "language_macro_f1": language_macro_f1,
    }


def threshold_candidates(probabilities: Sequence[float]) -> List[float]:
    """Candidate thresholds with prediction rule ``probability >= threshold``.

    Includes every observed validation probability plus one value above the
    maximum so a zero-FPR threshold always exists.
    """
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size == 0:
        raise ValueError("probabilities must not be empty")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities contain non-finite values")
    observed = sorted(set(float(p) for p in probs.tolist()))
    upper = float(np.nextafter(max(observed), math.inf))
    return observed + [upper]


def select_threshold_for_fpr_budget(
    y_true: Sequence[int], probabilities: Sequence[float], fpr_budget: float
) -> Dict[str, Any]:
    """Select a global threshold under an FPR budget.

    Selection rule: among all candidate thresholds whose achieved validation
    FPR is <= ``fpr_budget``, maximize validation macro F1; ties are broken by
    malicious-class F1 and then by the higher (more conservative) threshold.
    """
    if not (0.0 <= fpr_budget <= 1.0):
        raise ValueError("fpr_budget must be in [0, 1]")
    true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if true.shape != probs.shape:
        raise ValueError("y_true and probabilities must have the same shape")

    best: Tuple[Tuple[float, float, float], float, Dict[str, Any]] | None = None
    for threshold in threshold_candidates(probs):
        metrics = evaluate_probabilities(true, probs, threshold)
        if metrics["fpr"] <= float(fpr_budget) + 1e-12:
            key = (
                round(metrics["macro_f1"], 12),
                round(metrics["f1"], 12),
                float(threshold),
            )
            if best is None or key > best[0]:
                best = (key, float(threshold), metrics)
    if best is None:
        raise RuntimeError("no threshold candidate satisfies the FPR budget")
    _, threshold, metrics = best
    return {
        "fpr_budget": float(fpr_budget),
        "threshold": float(threshold),
        "achieved_validation_fpr": float(metrics["fpr"]),
        "validation_metrics": metrics,
    }


def select_thresholds(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    budgets: Iterable[float] = (0.01, 0.05, 0.10),
    primary_budget: float = 0.05,
) -> Dict[str, Any]:
    budget_list = [float(b) for b in budgets]
    if primary_budget not in budget_list:
        raise ValueError("primary_budget must be present in budgets")
    table = {
        f"{budget:.2f}": select_threshold_for_fpr_budget(y_true, probabilities, budget)
        for budget in budget_list
    }
    primary_key = f"{float(primary_budget):.2f}"
    primary = table[primary_key]
    return {
        "rule": (
            "maximize validation macro F1 subject to validation FPR <= budget; "
            "tie-break by malicious F1 then higher threshold"
        ),
        "primary_budget": float(primary_budget),
        "primary_threshold": primary["threshold"],
        "primary": primary,
        "budgets": table,
    }


def stable_sigmoid(values: Sequence[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def binary_log_loss(y_true: Sequence[int], probabilities: Sequence[float]) -> float:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if true.shape != probs.shape or true.size == 0:
        raise ValueError("y_true and probabilities must be non-empty and aligned")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("probabilities must be finite values in [0, 1]")
    # Stable binary log loss, clipped only at machine precision.
    z = np.clip(probs, 1e-15, 1.0 - 1e-15)
    losses = -(true * np.log(z) + (1.0 - true) * np.log(1.0 - z))
    return float(np.mean(losses))


def brier_score(y_true: Sequence[int], probabilities: Sequence[float]) -> float:
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if true.shape != probs.shape or true.size == 0:
        raise ValueError("y_true and probabilities must be non-empty and aligned")
    return float(np.mean((probs - true) ** 2))


def reliability_bins(
    y_true: Sequence[int], probabilities: Sequence[float], n_bins: int = 10
) -> Dict[str, Any]:
    """Equal-width probability reliability bins with population and ECE."""
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if true.shape != probs.shape or true.size == 0:
        raise ValueError("y_true and probabilities must be non-empty and aligned")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    total = float(true.size)
    for index in range(n_bins):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count:
            mean_prob = float(probs[mask].mean())
            empirical = float(true[mask].mean())
            gap = abs(mean_prob - empirical)
            ece += (count / total) * gap
            rows.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": count,
                    "mean_predicted_probability": mean_prob,
                    "empirical_malicious_rate": empirical,
                    "abs_gap": float(gap),
                }
            )
        else:
            rows.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "mean_predicted_probability": None,
                    "empirical_malicious_rate": None,
                    "abs_gap": None,
                }
            )
    return {"n_bins": n_bins, "ece": float(ece), "bins": rows}


def calibration_metrics(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    return {
        "log_loss": binary_log_loss(y_true, probabilities),
        "brier_score": brier_score(y_true, probabilities),
        "expected_calibration_error": float(
            reliability_bins(y_true, probabilities, n_bins=n_bins)["ece"]
        ),
        "reliability": reliability_bins(y_true, probabilities, n_bins=n_bins),
    }
