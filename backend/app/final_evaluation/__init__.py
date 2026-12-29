"""Stage 5 Milestone 6: final evaluation and validation package.

This package is evaluation-only. It reads the frozen Stage 3 benchmark and the
frozen Stage 4 semantic model through the existing loader/detector contracts,
runs the frozen legacy and Stage 5 detectors, validates operational behavior,
and writes reproducible reports under ``data/evaluation/stage5_m6/`` and
``docs/stage5_m6_evaluation.md``.

It never trains, fine-tunes, recalibrates, or changes thresholds, and it never
writes into frozen Stage 3/Stage 4 artifact or report locations.
"""
from __future__ import annotations

REPORT_SCHEMA_VERSION = "stage5-m6-final-evaluation-v1"
MILESTONE_NAME = "Stage 5 Milestone 6: Final Evaluation and Validation"

__all__ = ["MILESTONE_NAME", "REPORT_SCHEMA_VERSION"]
