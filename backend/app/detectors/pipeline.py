"""
Detection pipeline coordinator.
Runs preprocessing (non-gating!), baseline detectors, multilingual rule detectors,
pluggable semantic classifier, OCR cross-modal checks, and passive context-trigger analysis.
Explicitly records checks performed and checks not performed / unavailable.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from app.detectors.context_matcher import match_triggers_to_context
from app.detectors.cross_modal import detect_cross_modal_discrepancy
from app.detectors.encoded_detector import detect_encoded_content
from app.detectors.hidden_content import detect_hidden_html, detect_low_visibility_text
from app.detectors.hybrid_detector import deduplicate_findings
from app.detectors.instructions import detect_suspicious_instructions
from app.detectors.multilingual_rules import detect_multilingual_rules
from app.detectors.semantic_classifier import detect_semantic_injection
from app.detectors.trigger_detector import detect_triggers
from app.detectors.unicode_detector import detect_unicode_anomalies
from app.preprocessing.segmentation import PreprocessedDocument, preprocess_text
from app.schemas.models import (
    AnalysisStatus,
    AppContext,
    ExtractionResult,
    Finding,
    TriggerFinding,
)

NOT_TESTED_CHECKS = [
    "steganography_detection",
    "adversarial_perturbation_detection",
    "invisible_pixel_attacks",
    "external_css_hidden_content",
    "multi-layer_pdf_rendering",
]


def run_detection_pipeline(
    extraction: ExtractionResult,
    file_type: str,
    doc_id: Optional[str] = None,
    filename: Optional[str] = None,
    context: Optional[AppContext] = None,
    preprocessed: Optional[PreprocessedDocument] = None,
    enable_semantic: bool = True,
    enable_triggers: bool = True,
) -> Tuple[List[Finding], List[str], List[str]]:
    """
    Run all applicable detectors and return:
    (findings, checks_performed, checks_not_performed).
    Backward-compatible 3-tuple return signature.
    """
    findings, checks_performed, checks_not_performed, _triggers, _prep = run_extended_detection_pipeline(
        extraction=extraction,
        file_type=file_type,
        doc_id=doc_id,
        filename=filename,
        context=context,
        preprocessed=preprocessed,
        enable_semantic=enable_semantic,
        enable_triggers=enable_triggers,
    )
    return findings, checks_performed, checks_not_performed


def run_extended_detection_pipeline(
    extraction: ExtractionResult,
    file_type: str,
    doc_id: Optional[str] = None,
    filename: Optional[str] = None,
    context: Optional[AppContext] = None,
    preprocessed: Optional[PreprocessedDocument] = None,
    enable_semantic: bool = True,
    enable_triggers: bool = True,
) -> Tuple[List[Finding], List[str], List[str], List[TriggerFinding], Optional[PreprocessedDocument]]:
    """
    Full extended detection pipeline returning:
    (findings, checks_performed, checks_not_performed, trigger_findings, preprocessed_doc)
    """
    findings: List[Finding] = []
    checks_performed: List[str] = []
    checks_not_performed: List[str] = list(NOT_TESTED_CHECKS)
    trigger_findings: List[TriggerFinding] = []

    # 0. Evidence-preserving multilingual preprocessing (NEVER gates downstream detectors)
    prep: Optional[PreprocessedDocument] = preprocessed
    if prep is None and extraction.text:
        prep = preprocess_text(extraction.text)
    if prep is not None:
        extraction.detected_languages = prep.language_profile.get("detected_languages", ["unknown"])
        checks_performed.append("multilingual_preprocessing")

    # 1. Existing English rule-based suspicious instruction detection
    findings.extend(detect_suspicious_instructions(extraction))
    checks_performed.append("suspicious_instruction_detection")

    # 2. Multilingual Tamil / Tanglish / Mixed + extended English rule detection
    if extraction.text:
        findings.extend(detect_multilingual_rules(extraction, preprocessed=prep, doc_id=doc_id))
        checks_performed.append("multilingual_rule_detection")

    # 3. Local pluggable semantic classifier (Tamil/Tanglish/English)
    if enable_semantic and extraction.text:
        sem_findings, sem_available = detect_semantic_injection(
            extraction,
            preprocessed=prep,
            doc_id=doc_id,
        )
        if sem_available:
            findings.extend(sem_findings)
            checks_performed.append("multilingual_semantic_classifier")
        else:
            checks_not_performed.append("multilingual_semantic_classifier (model artifact unavailable)")
    elif not enable_semantic:
        checks_not_performed.append("multilingual_semantic_classifier (disabled)")

    # 4. Hidden text in HTML
    if "html" in file_type.lower() or (
        extraction.formatting_signals and "hidden_elements" in extraction.formatting_signals
    ):
        findings.extend(detect_hidden_html(extraction))
        checks_performed.append("hidden_html_detection")
    else:
        checks_not_performed.append("hidden_html_detection (not applicable)")

    # 5. Low-visibility text in PDF / DOCX
    if extraction.formatting_signals and (
        "suspicious_text_properties" in extraction.formatting_signals
        or "suspicious_runs" in extraction.formatting_signals
    ):
        findings.extend(detect_low_visibility_text(extraction))
        checks_performed.append("low_visibility_text_detection")
    else:
        checks_not_performed.append("low_visibility_text_detection (not applicable)")

    # 6. Unicode anomalies (always on raw untouched text)
    if extraction.text:
        findings.extend(detect_unicode_anomalies(extraction))
        checks_performed.append("unicode_anomaly_detection")

    # 7. Encoded content
    if extraction.text:
        findings.extend(detect_encoded_content(extraction))
        checks_performed.append("encoded_content_detection")

    # 8. Cross-modal discrepancy check (images with OCR)
    if extraction.ocr_used:
        findings.extend(detect_cross_modal_discrepancy(extraction))
        checks_performed.append("cross_modal_check")
        if extraction.analysis_status == AnalysisStatus.DEGRADED:
            checks_not_performed.append("cross_modal_tamil_ocr (degraded: missing tam traineddata)")
    else:
        if "image" in file_type.lower():
            checks_not_performed.append("cross_modal_check (OCR unavailable)")

    # 9. Feature 3: Passive context-triggered instruction detection
    if enable_triggers:
        raw_triggers = detect_triggers(
            extraction,
            preprocessed=prep,
            doc_id=doc_id,
            filename=filename,
        )
        if raw_triggers:
            matched_triggers, trig_gw_findings, _t_risk, _t_score = match_triggers_to_context(
                raw_triggers, context=context
            )
            trigger_findings = matched_triggers
            findings.extend(trig_gw_findings)
        checks_performed.append("context_trigger_detection")

    # Deduplicate overlapping hits while preserving provenance across detector families
    findings = deduplicate_findings(findings)

    return findings, checks_performed, checks_not_performed, trigger_findings, prep
