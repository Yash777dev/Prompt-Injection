"""Global Platt scaling fitted only on core-validation predictions."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy.optimize import minimize

from app.semantic.metrics import calibration_metrics, stable_sigmoid

CALIBRATOR_FORMAT = "stage4-global-platt-calibrator-v1"


def fit_platt_scaling(
    decision_scores: Sequence[float], labels: Sequence[int]
) -> Dict[str, Any]:
    """Fit global Platt scaling ``sigmoid(slope * score + intercept)``.

    This function is intended to be called only with core-validation classifier
    decision scores and validation labels. No language-specific calibrators are
    produced. Following Platt's original formulation, binary targets are
    smoothed using ``(N_pos + 1) / (N_pos + 2)`` and ``1 / (N_neg + 2)`` before
    maximizing likelihood with L-BFGS-B. The slope is constrained non-negative
    so calibration cannot invert the classifier's ranking.
    """
    scores = np.asarray(decision_scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores.shape != y.shape or scores.size == 0:
        raise ValueError("decision_scores and labels must be non-empty and aligned")
    if not np.isfinite(scores).all():
        raise ValueError("decision_scores contain non-finite values")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Platt scaling requires both positive and negative examples")
    positive_target = (n_pos + 1.0) / (n_pos + 2.0)
    negative_target = 1.0 / (n_neg + 2.0)
    targets = np.where(y == 1, positive_target, negative_target)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        slope, intercept = float(params[0]), float(params[1])
        logits = slope * scores + intercept
        # log(1 + exp(z)) computed stably.
        nll = float(np.sum(np.logaddexp(0.0, logits) - targets * logits))
        probs = stable_sigmoid(logits)
        diff = probs - targets
        grad = np.array(
            [float(np.dot(diff, scores)), float(np.sum(diff))], dtype=np.float64
        )
        return nll, grad

    result = minimize(
        objective,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None), (None, None)],
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000},
    )
    if not result.success and not np.isfinite(result.x).all():
        raise RuntimeError(f"Platt scaling optimization failed: {result.message}")
    slope = float(result.x[0])
    intercept = float(result.x[1])
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        raise RuntimeError("Platt scaling produced non-finite parameters")
    fitted = apply_platt_scaling(scores, slope, intercept)
    return {
        "format": CALIBRATOR_FORMAT,
        "type": "global_platt_scaling",
        "fit_split": "validation",
        "fit_examples": int(scores.size),
        "fit_positive_examples": n_pos,
        "fit_negative_examples": n_neg,
        "method": (
            "L-BFGS-B maximum likelihood on Platt-smoothed is_bad targets; "
            "slope constrained non-negative"
        ),
        "target_smoothing": {
            "positive_target": positive_target,
            "negative_target": negative_target,
        },
        "slope": slope,
        "intercept": intercept,
        "formula": "sigmoid(slope * decision_score + intercept)",
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_iterations": int(getattr(result, "nit", 0)),
        "converged": bool(result.success),
        "fit_metrics_calibrated": calibration_metrics(y, fitted),
    }


def apply_platt_scaling(
    decision_scores: Sequence[float] | np.ndarray, slope: float, intercept: float
) -> np.ndarray:
    scores = np.asarray(decision_scores, dtype=np.float64)
    return stable_sigmoid(float(slope) * scores + float(intercept))
