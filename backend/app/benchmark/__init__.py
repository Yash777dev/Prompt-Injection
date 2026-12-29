"""Stage 3 grouped multilingual prompt-injection benchmark construction.

This package generates and validates a synthetic, grouped benchmark. It does
not train classifiers, run semantic inference, calibrate thresholds, or perform
Stage 4 evaluation.
"""
from app.benchmark.dataset import (
    DEFAULT_FULL_ROOT,
    DEFAULT_PILOT_ROOT,
    FULL_TARGETS,
    PILOT_TARGETS,
    REVIEW_STATUS,
    SCHEMA_VERSION,
)

__all__ = [
    "DEFAULT_FULL_ROOT",
    "DEFAULT_PILOT_ROOT",
    "FULL_TARGETS",
    "PILOT_TARGETS",
    "REVIEW_STATUS",
    "SCHEMA_VERSION",
]
