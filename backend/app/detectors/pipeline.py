"""
Detection pipeline coordinator.
Runs applicable detectors based on file format and extraction metadata.
Explicitly records checks performed and checks not performed (capability gaps).
"""
from __future__ import annotations

from typing import List, Tuple

from app.detectors.cross_modal import detect_cross_modal_discrepancy
from app.detectors.encoded_detector import detect_encoded_content
from app.detectors.hidden_content import detect_hidden_html, detect_low_visibility_text
from app.detectors.instructions import detect_suspicious_instructions
from app.detectors.risk_engine import aggregate_risk
from app.detectors.unicode_detector import detect_unicode_anomalies
from app.schemas.models import ExtractionResult, Finding

NOT_TESTED_CHECKS = [
    "steganography_detection",
    "adversarial_perturbation_detection",
    "invisible_pixel_attacks",
    "external_css_hidden_content",
    "multi-layer_pdf_rendering",
    "llm_semantic_analysis",
    "e5_o4_semantic_detection (interface only; not implemented in Stage 1)",
]


def run_detection_pipeline(
    extraction: ExtractionResult,
    file_type: str,
) -> Tuple[List[Finding], List[str], List[str]]:
    """
    Run all applicable heuristic detectors and return:
    (findings, checks_performed, checks_not_performed)
    """
    findings: List[Finding] = []
    checks_performed: List[str] = []
    checks_not_performed: List[str] = list(NOT_TESTED_CHECKS)

    # 1. Suspicious instruction detection (all text)
    findings.extend(detect_suspicious_instructions(extraction))
    checks_performed.append("suspicious_instruction_detection")

    # 2. Hidden text in HTML
    if "html" in file_type.lower() or (
        extraction.formatting_signals and "hidden_elements" in extraction.formatting_signals
    ):
        findings.extend(detect_hidden_html(extraction))
        checks_performed.append("hidden_html_detection")
    else:
        checks_not_performed.append("hidden_html_detection (not applicable)")

    # 3. Low-visibility text in PDF / DOCX
    if extraction.formatting_signals and (
        "suspicious_text_properties" in extraction.formatting_signals
        or "suspicious_runs" in extraction.formatting_signals
    ):
        findings.extend(detect_low_visibility_text(extraction))
        checks_performed.append("low_visibility_text_detection")
    else:
        checks_not_performed.append("low_visibility_text_detection (not applicable)")

    # 4. Unicode anomalies (all text)
    if extraction.text:
        findings.extend(detect_unicode_anomalies(extraction))
        checks_performed.append("unicode_anomaly_detection")

    # 5. Encoded content (all text)
    if extraction.text:
        findings.extend(detect_encoded_content(extraction))
        checks_performed.append("encoded_content_detection")

    # 6. Cross-modal discrepancy check (images with usable OCR text)
    if extraction.ocr_used:
        findings.extend(detect_cross_modal_discrepancy(extraction))
        checks_performed.append("cross_modal_check")
    else:
        if "image" in file_type.lower():
            # Report the precise OCR outcome so an incomplete image analysis is
            # never presented as a clean cross-modal check.
            ocr_status = getattr(extraction.ocr_status, "value", extraction.ocr_status)
            checks_not_performed.append(f"cross_modal_check (OCR {ocr_status})")

    return findings, checks_performed, checks_not_performed
