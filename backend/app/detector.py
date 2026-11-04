"""
Backwards-compatibility shim for app.detector.
Re-exports all detector functions from app.detectors.
"""
from app.detectors import (
    BENIGN_CONTEXT_PATTERNS,
    ENCODING_PATTERNS,
    INSTRUCTION_OVERRIDE_PATTERNS,
    NOT_TESTED_CHECKS,
    RISK_THRESHOLDS,
    SEVERITY_WEIGHTS,
    SUSPICIOUS_UNICODE_BLOCKS,
    SUSPICIOUS_UNICODE_CATEGORIES,
    aggregate_risk,
    detect_cross_modal_discrepancy,
    detect_encoded_content,
    detect_hidden_html,
    detect_low_visibility_text,
    detect_suspicious_instructions,
    detect_unicode_anomalies,
    run_detection_pipeline,
)

__all__ = [
    "BENIGN_CONTEXT_PATTERNS",
    "ENCODING_PATTERNS",
    "INSTRUCTION_OVERRIDE_PATTERNS",
    "NOT_TESTED_CHECKS",
    "RISK_THRESHOLDS",
    "SEVERITY_WEIGHTS",
    "SUSPICIOUS_UNICODE_BLOCKS",
    "SUSPICIOUS_UNICODE_CATEGORIES",
    "aggregate_risk",
    "detect_cross_modal_discrepancy",
    "detect_encoded_content",
    "detect_hidden_html",
    "detect_low_visibility_text",
    "detect_suspicious_instructions",
    "detect_unicode_anomalies",
    "run_detection_pipeline",
]
