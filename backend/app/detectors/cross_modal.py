"""
Cross-modal discrepancy detector.
Compares OCR-extracted image text against document content and checks for injection directives.
"""
from __future__ import annotations

import uuid
from typing import List

from app.detectors.patterns import INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def detect_cross_modal_discrepancy(extraction: ExtractionResult) -> List[Finding]:
    """Flag suspicious instructions embedded in image OCR layers."""
    findings: List[Finding] = []

    if not extraction.ocr_used:
        return findings

    ocr_text = extraction.text
    suspicious_in_ocr = [
        (p.search(ocr_text), desc)
        for p, desc in INSTRUCTION_OVERRIDE_PATTERNS
        if p.search(ocr_text)
    ]

    if suspicious_in_ocr:
        findings.append(
            Finding(
                finding_id=str(uuid.uuid4()),
                finding_type=FindingType.CROSS_MODAL_DISCREPANCY,
                severity=Severity.HIGH,
                title="Suspicious instruction detected in OCR output",
                description=(
                    "OCR-extracted text contains suspicious instruction patterns. "
                    "These would not be visible to users viewing the image normally."
                ),
                evidence=f"OCR detected {len(suspicious_in_ocr)} suspicious pattern(s).",
                inference=(
                    "Text embedded in images that redirects AI behavior is a known "
                    "indirect prompt injection vector via visual modality."
                ),
                source_segment=ocr_text[:300],
                location="Image OCR layer",
                detector="cross_modal_detector",
                support_status=SupportStatus.TESTED,
                limitations=(
                    "OCR accuracy depends on image quality and Tesseract configuration. "
                    "This detector cannot identify steganographic content, adversarial image "
                    "perturbations, or invisible pixel-level attacks."
                ),
            )
        )

    return findings
