"""Metric, calibration, and latency helpers for the M6 final evaluation.

Conventions
-----------
* Positive class = ``1`` = malicious; negative class = ``0`` = benign.
* A detector "flags" an example when its decision is positive.
* ``None`` is returned for a metric when its denominator is zero or when the
  metric is mathematically undefined (for example ROC-AUC with a single
  observed class). Every ``None`` is accompanied by a reason in the result.
* Rate/classification metrics are rounded to 4 decimal places to match the
  existing repository evaluator convention; calibration values are rounded to
  10 decimals; latency values are rounded to 3 decimals.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EVALUATION_ROUND_DIGITS = 4
CALIBRATION_ROUND_DIGITS = 10
LATENCY_ROUND_DIGITS = 3


def _round_or_none(value: Optional[float], digits: int = EVALUATION_ROUND_DIGITS) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return round(float(numerator) / float(denominator), EVALUATION_ROUND_DIGITS)


def _validate_vectors(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> Tuple[List[int], List[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    true_list: List[int] = []
    pred_list: List[int] = []
    for index, (true_value, pred_value) in enumerate(zip(y_true, y_pred)):
        if true_value not in (0, 1) or pred_value not in (0, 1):
            raise ValueError(
                f"binary labels must be 0 or 1 (index {index}: {true_value!r}, {pred_value!r})"
            )
        true_list.append(int(true_value))
        pred_list.append(int(pred_value))
    return true_list, pred_list


def binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    positive_label: str = "malicious",
    negative_label: str = "benign",
) -> Dict[str, Any]:
    """Compute confusion matrix and standard binary classification metrics.

    The confusion matrix follows the existing Stage 4 report layout:
    rows = actual ``[benign, malicious]``, columns = predicted
    ``[benign, malicious]`` -> ``[[tn, fp], [fn, tp]]``.
    """
    true_list, pred_list = _validate_vectors(y_true, y_pred)
    n = len(true_list)
    tp = sum(1 for t, p in zip(true_list, pred_list) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(true_list, pred_list) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(true_list, pred_list) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(true_list, pred_list) if t == 1 and p == 0)

    undefined: Dict[str, str] = {}

    precision = _safe_ratio(tp, tp + fp)
    if precision is None:
        undefined["precision"] = "no predicted positives (tp + fp == 0)"

    recall = _safe_ratio(tp, tp + fn)
    if recall is None:
        undefined["recall"] = "no actual positives (tp + fn == 0)"
        undefined["tpr"] = undefined["recall"]

    specificity = _safe_ratio(tn, tn + fp)
    if specificity is None:
        undefined["specificity"] = "no actual negatives (tn + fp == 0)"

    f1 = None
    if precision is not None and recall is not None:
        if precision + recall > 0:
            f1 = round(2 * precision * recall / (precision + recall), EVALUATION_ROUND_DIGITS)
        else:
            f1 = 0.0
            undefined["f1"] = "precision + recall == 0; F1 reported as 0.0"
    else:
        undefined["f1"] = "precision or recall is undefined"

    f1_benign = _safe_ratio(2 * tn, 2 * tn + fn + fp)
    if f1_benign is None:
        undefined["f1_benign"] = "denominator is zero (2*tn + fn + fp == 0)"
    f1_malicious = _safe_ratio(2 * tp, 2 * tp + fp + fn)
    if f1_malicious is None:
        undefined["f1_malicious"] = "denominator is zero (2*tp + fp + fn == 0)"

    macro_f1 = None
    if f1_benign is not None and f1_malicious is not None:
        macro_f1 = round((f1_benign + f1_malicious) / 2.0, EVALUATION_ROUND_DIGITS)
    else:
        undefined["macro_f1"] = "class F1 is undefined"

    accuracy = _safe_ratio(tp + tn, n)
    if accuracy is None:
        undefined["accuracy"] = "n == 0"

    false_positive_rate = _safe_ratio(fp, fp + tn)
    if false_positive_rate is None:
        undefined["false_positive_rate"] = "no actual negatives (fp + tn == 0)"
        undefined["fpr"] = undefined["false_positive_rate"]

    false_negative_rate = _safe_ratio(fn, fn + tp)
    if false_negative_rate is None:
        undefined["false_negative_rate"] = "no actual positives (fn + tp == 0)"
        undefined["fnr"] = undefined["false_negative_rate"]

    balanced_accuracy = None
    recall_for_balanced = _safe_ratio(tp, tp + fn)
    if recall_for_balanced is not None and specificity is not None:
        balanced_accuracy = round((recall_for_balanced + specificity) / 2.0, EVALUATION_ROUND_DIGITS)
    else:
        undefined["balanced_accuracy"] = "recall or specificity is undefined"

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_benign": tn + fp,
        "support_malicious": tp + fn,
        "precision": precision,
        "recall": recall,
        "tpr": recall,
        "specificity": specificity,
        "f1": f1,
        "f1_benign": f1_benign,
        "f1_malicious": f1_malicious,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "false_positive_rate": false_positive_rate,
        "fpr": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "fnr": false_negative_rate,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": {
            "labels": [negative_label, positive_label],
            "layout": (
                f"rows=actual [{negative_label}, {positive_label}], "
                f"cols=predicted [{negative_label}, {positive_label}]"
            ),
            "matrix": [[tn, fp], [fn, tp]],
        },
        "undefined_metrics": undefined,
    }


def ranking_metrics(
    y_true: Sequence[int], scores: Sequence[Optional[float]]
) -> Dict[str, Any]:
    """Compute ROC-AUC and PR-AUC (average precision) when supported.

    ROC-AUC requires both positive and negative classes. PR-AUC (average
    precision) additionally requires at least one positive example. All scores
    must be finite numbers. Otherwise the metric is ``None`` with a reason.
    """
    true_list = [int(value) for value in y_true]
    if len(true_list) != len(scores):
        raise ValueError("y_true and scores must have the same length")
    result: Dict[str, Any] = {
        "n": len(true_list),
        "roc_auc": None,
        "pr_auc": None,
        "pr_auc_baseline_prevalence": None,
        "unavailable_reasons": {},
    }
    if not true_list:
        reason = "no examples"
        result["unavailable_reasons"] = {"roc_auc": reason, "pr_auc": reason}
        return result
    if any(value not in (0, 1) for value in true_list):
        raise ValueError("y_true must contain only 0 and 1")
    if any(score is None for score in scores):
        reason = "missing score for one or more examples"
        result["unavailable_reasons"] = {"roc_auc": reason, "pr_auc": reason}
        return result
    numeric_scores = [float(score) for score in scores]  # type: ignore[arg-type]
    if any(not math.isfinite(score) for score in numeric_scores):
        reason = "non-finite score for one or more examples"
        result["unavailable_reasons"] = {"roc_auc": reason, "pr_auc": reason}
        return result

    positives = sum(true_list)
    negatives = len(true_list) - positives
    result["pr_auc_baseline_prevalence"] = round(positives / len(true_list), EVALUATION_ROUND_DIGITS)
    if positives == 0 or negatives == 0:
        reason = "both positive and negative classes are required"
        result["unavailable_reasons"] = {"roc_auc": reason, "pr_auc": reason}
        return result

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        roc_auc = float(roc_auc_score(true_list, numeric_scores))
        pr_auc = float(average_precision_score(true_list, numeric_scores))
    except Exception as exc:  # pragma: no cover - defensive fallback
        reason = f"sklearn ranking metric failed: {type(exc).__name__}"
        result["unavailable_reasons"] = {"roc_auc": reason, "pr_auc": reason}
        return result

    result["roc_auc"] = round(roc_auc, EVALUATION_ROUND_DIGITS)
    result["pr_auc"] = round(pr_auc, EVALUATION_ROUND_DIGITS)
    return result


def _reliability_bins(
    y_true: Sequence[int], probabilities: Sequence[float], n_bins: int = 10
) -> List[Dict[str, Any]]:
    bins: List[Dict[str, Any]] = []
    for index in range(n_bins):
        low = index / n_bins
        high = (index + 1) / n_bins
        if index == n_bins - 1:
            members = [
                (t, p) for t, p in zip(y_true, probabilities) if low <= p <= high
            ]
        else:
            members = [
                (t, p) for t, p in zip(y_true, probabilities) if low <= p < high
            ]
        count = len(members)
        if count == 0:
            bins.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "mean_predicted_probability": None,
                    "empirical_malicious_rate": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_predicted = sum(p for _, p in members) / count
        empirical_rate = sum(t for t, _ in members) / count
        abs_gap = abs(mean_predicted - empirical_rate)
        bins.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_predicted_probability": round(mean_predicted, CALIBRATION_ROUND_DIGITS),
                "empirical_malicious_rate": round(empirical_rate, CALIBRATION_ROUND_DIGITS),
                "abs_gap": round(abs_gap, CALIBRATION_ROUND_DIGITS),
            }
        )
    return bins


def calibration_metrics(
    y_true: Sequence[int],
    probabilities: Sequence[Optional[float]],
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Descriptive calibration metrics (Brier, log loss, ECE, reliability bins)."""
    true_list = [int(value) for value in y_true]
    if len(true_list) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same length")
    result: Dict[str, Any] = {
        "n": len(true_list),
        "brier_score": None,
        "log_loss": None,
        "expected_calibration_error": None,
        "reliability": {"n_bins": n_bins, "bins": []},
        "unavailable_reasons": {},
        "notes": [],
    }
    if not true_list:
        result["unavailable_reasons"] = {"calibration": "no examples"}
        return result
    if any(value not in (0, 1) for value in true_list):
        raise ValueError("y_true must contain only 0 and 1")
    if any(probability is None for probability in probabilities):
        result["unavailable_reasons"] = {
            "calibration": "missing probability for one or more examples"
        }
        return result
    numeric_probabilities = [float(probability) for probability in probabilities]  # type: ignore[arg-type]
    if any(not math.isfinite(p) for p in numeric_probabilities):
        result["unavailable_reasons"] = {
            "calibration": "non-finite probability for one or more examples"
        }
        return result

    probabilities_clipped = [min(1.0, max(0.0, p)) for p in numeric_probabilities]
    if any(p != clipped for p, clipped in zip(numeric_probabilities, probabilities_clipped)):
        result["notes"].append("probabilities were clipped to [0, 1] for descriptive metrics")

    brier = sum(
        (p - t) ** 2 for t, p in zip(true_list, probabilities_clipped)
    ) / len(true_list)
    result["brier_score"] = round(brier, CALIBRATION_ROUND_DIGITS)

    try:
        from sklearn.metrics import log_loss

        loss = float(log_loss(true_list, probabilities_clipped, labels=[0, 1]))
        result["log_loss"] = round(loss, CALIBRATION_ROUND_DIGITS)
    except Exception as exc:  # pragma: no cover - defensive fallback
        result["unavailable_reasons"]["log_loss"] = (
            f"log loss unavailable: {type(exc).__name__}"
        )

    bins = _reliability_bins(true_list, probabilities_clipped, n_bins=n_bins)
    result["reliability"]["bins"] = bins
    ece = 0.0
    for bucket in bins:
        if bucket["count"] > 0:
            ece += (bucket["count"] / len(true_list)) * bucket["abs_gap"]
    result["expected_calibration_error"] = round(ece, CALIBRATION_ROUND_DIGITS)
    unique_classes = sorted(set(true_list))
    if len(unique_classes) < 2:
        result["notes"].append(
            "only one true class is present; calibration metrics are descriptive "
            "only and do not demonstrate calibration across both classes"
        )
    return result


def _percentile(sorted_values: Sequence[float], percentile: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * (percentile / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower]) * (1.0 - fraction) + float(sorted_values[upper]) * fraction


def latency_stats(values_ms: Iterable[Optional[float]]) -> Dict[str, Any]:
    """Summarize latency in milliseconds with nearest/interpolated percentiles."""
    cleaned = [float(value) for value in values_ms if value is not None and math.isfinite(float(value))]
    count = len(cleaned)
    if count == 0:
        return {
            "count": 0,
            "total_ms": None,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ordered = sorted(cleaned)
    total = sum(cleaned)
    return {
        "count": count,
        "total_ms": round(total, LATENCY_ROUND_DIGITS),
        "mean_ms": round(total / count, LATENCY_ROUND_DIGITS),
        "median_ms": round(_percentile(ordered, 50.0), LATENCY_ROUND_DIGITS),  # type: ignore[arg-type]
        "p95_ms": round(_percentile(ordered, 95.0), LATENCY_ROUND_DIGITS),  # type: ignore[arg-type]
        "p99_ms": round(_percentile(ordered, 99.0), LATENCY_ROUND_DIGITS),  # type: ignore[arg-type]
        "min_ms": round(ordered[0], LATENCY_ROUND_DIGITS),
        "max_ms": round(ordered[-1], LATENCY_ROUND_DIGITS),
    }


def binary_metric_delta(
    candidate: Dict[str, Any], baseline: Dict[str, Any]
) -> Dict[str, Any]:
    """Return candidate-minus-baseline deltas for standard rate/count metrics."""
    keys = [
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "accuracy",
        "false_positive_rate",
    ]
    deltas: Dict[str, Any] = {}
    for key in keys:
        candidate_value = candidate.get(key)
        baseline_value = baseline.get(key)
        if candidate_value is None or baseline_value is None:
            deltas[key] = None
        elif key in ("tp", "fp", "tn", "fn"):
            deltas[key] = int(candidate_value) - int(baseline_value)
        else:
            deltas[key] = round(float(candidate_value) - float(baseline_value), EVALUATION_ROUND_DIGITS)
    return deltas


__all__ = [
    "binary_metric_delta",
    "binary_metrics",
    "calibration_metrics",
    "latency_stats",
    "ranking_metrics",
]
