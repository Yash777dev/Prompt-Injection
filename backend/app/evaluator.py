"""
Backwards-compatibility shim for app.evaluator.
Re-exports from app.services.evaluator.
"""
from app.services.evaluator import (
    RISK_THRESHOLD_FOR_DETECTION,
    results_to_csv,
    run_case_evaluation,
    run_evaluation,
)

__all__ = [
    "RISK_THRESHOLD_FOR_DETECTION",
    "results_to_csv",
    "run_case_evaluation",
    "run_evaluation",
]
