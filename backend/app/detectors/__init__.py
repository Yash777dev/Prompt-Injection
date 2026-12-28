"""
Detectors module exports.
"""
from app.detectors.cross_modal import detect_cross_modal_discrepancy
from app.detectors.encoded_detector import detect_encoded_content
from app.detectors.hidden_content import detect_hidden_html, detect_low_visibility_text
from app.detectors.instructions import detect_suspicious_instructions
from app.detectors.patterns import (
    BENIGN_CONTEXT_PATTERNS,
    ENCODING_PATTERNS,
    INSTRUCTION_OVERRIDE_PATTERNS,
    SUSPICIOUS_UNICODE_BLOCKS,
    SUSPICIOUS_UNICODE_CATEGORIES,
)
from app.detectors.pipeline import NOT_TESTED_CHECKS, run_detection_pipeline
from app.detectors.risk_engine import (
    RISK_THRESHOLDS,
    SEVERITY_WEIGHTS,
    aggregate_risk,
)
from app.detectors.semantic_interface import (
    E5_O4_CONDITIONAL_ARTIFACT,
    E5_O4_FALLBACK_ARTIFACT,
    E5_O4_MODEL_ID,
    E5_O4_MODEL_REVISION,
    E5_O4_PRIMARY_ARTIFACT,
    E5_O4_TOKENIZER_FILE,
    E5O4SemanticConfig,
    E5O4SemanticDetector,
    SemanticDetector,
    SemanticInputSegment,
)
from app.detectors.unicode_detector import detect_unicode_anomalies

__all__ = [
    "BENIGN_CONTEXT_PATTERNS",
    "E5_O4_CONDITIONAL_ARTIFACT",
    "E5_O4_FALLBACK_ARTIFACT",
    "E5_O4_MODEL_ID",
    "E5_O4_MODEL_REVISION",
    "E5_O4_PRIMARY_ARTIFACT",
    "E5_O4_TOKENIZER_FILE",
    "E5O4SemanticConfig",
    "E5O4SemanticDetector",
    "ENCODING_PATTERNS",
    "INSTRUCTION_OVERRIDE_PATTERNS",
    "NOT_TESTED_CHECKS",
    "RISK_THRESHOLDS",
    "SEVERITY_WEIGHTS",
    "SUSPICIOUS_UNICODE_BLOCKS",
    "SUSPICIOUS_UNICODE_CATEGORIES",
    "SemanticDetector",
    "SemanticInputSegment",
    "aggregate_risk",
    "detect_cross_modal_discrepancy",
    "detect_encoded_content",
    "detect_hidden_html",
    "detect_low_visibility_text",
    "detect_suspicious_instructions",
    "detect_unicode_anomalies",
    "run_detection_pipeline",
]
