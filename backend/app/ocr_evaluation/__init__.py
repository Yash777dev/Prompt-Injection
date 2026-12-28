"""
Stage 2 OCR-quality evaluation framework.

This package is deliberately separate from prompt-injection detection metrics
and from the semantic-detector interface. It measures OCR availability,
character/word error rates, ground-truth suspicious-snippet recall, confidence
distributions, clean-vs-degraded performance, and token evidence retention.
"""
from app.ocr_evaluation.dataset import (
    DEFAULT_MANIFEST_PATH,
    load_manifest,
    validate_manifest,
)
from app.ocr_evaluation.metrics import (
    character_error_rate,
    confidence_distribution,
    levenshtein_distance,
    normalize_for_snippet_matching,
    snippet_recall,
    word_error_rate,
)
from app.ocr_evaluation.runner import (
    evaluate_case,
    evaluate_dataset,
    run_ocr_evaluation,
)

__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "character_error_rate",
    "confidence_distribution",
    "evaluate_case",
    "evaluate_dataset",
    "levenshtein_distance",
    "load_manifest",
    "normalize_for_snippet_matching",
    "run_ocr_evaluation",
    "snippet_recall",
    "validate_manifest",
    "word_error_rate",
]
