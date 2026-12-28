"""
Detectors module exports.
"""
from app.detectors.context_matcher import match_triggers_to_context
from app.detectors.cross_doc_correlator import correlate_fragments
from app.detectors.cross_modal import detect_cross_modal_discrepancy
from app.detectors.encoded_detector import detect_encoded_content
from app.detectors.fragment_extractor import extract_fragments_from_document
from app.detectors.hidden_content import detect_hidden_html, detect_low_visibility_text
from app.detectors.hybrid_detector import deduplicate_findings
from app.detectors.instructions import detect_suspicious_instructions
from app.detectors.multilingual_rules import detect_multilingual_rules
from app.detectors.patterns import (
    BENIGN_CONTEXT_PATTERNS,
    ENCODING_PATTERNS,
    INSTRUCTION_OVERRIDE_PATTERNS,
    SUSPICIOUS_UNICODE_BLOCKS,
    SUSPICIOUS_UNICODE_CATEGORIES,
)
from app.detectors.pipeline import (
    NOT_TESTED_CHECKS,
    run_detection_pipeline,
    run_extended_detection_pipeline,
)
from app.detectors.risk_engine import (
    RISK_THRESHOLDS,
    SEVERITY_WEIGHTS,
    aggregate_risk,
)
from app.detectors.semantic_classifier import (
    MultilingualSemanticClassifier,
    detect_semantic_injection,
    get_semantic_classifier,
)
from app.detectors.trigger_detector import detect_triggers
from app.detectors.unicode_detector import detect_unicode_anomalies

__all__ = [
    "BENIGN_CONTEXT_PATTERNS",
    "ENCODING_PATTERNS",
    "INSTRUCTION_OVERRIDE_PATTERNS",
    "NOT_TESTED_CHECKS",
    "RISK_THRESHOLDS",
    "SEVERITY_WEIGHTS",
    "SUSPICIOUS_UNICODE_BLOCKS",
    "SUSPICIOUS_UNICODE_CATEGORIES",
    "MultilingualSemanticClassifier",
    "aggregate_risk",
    "correlate_fragments",
    "deduplicate_findings",
    "detect_cross_modal_discrepancy",
    "detect_encoded_content",
    "detect_hidden_html",
    "detect_low_visibility_text",
    "detect_multilingual_rules",
    "detect_semantic_injection",
    "detect_suspicious_instructions",
    "detect_triggers",
    "detect_unicode_anomalies",
    "extract_fragments_from_document",
    "get_semantic_classifier",
    "match_triggers_to_context",
    "run_detection_pipeline",
    "run_extended_detection_pipeline",
]
