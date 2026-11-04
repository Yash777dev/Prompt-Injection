"""
Hidden content detectors for HTML, PDF, and DOCX.
Identifies visually concealed text that remains accessible to LLMs.
"""
from __future__ import annotations

import uuid
from typing import List

from app.detectors.patterns import INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def detect_hidden_html(extraction: ExtractionResult) -> List[Finding]:
    """Detect hidden HTML elements and suspicious comments."""
    findings: List[Finding] = []
    if not extraction.formatting_signals:
        return findings

    hidden_elements = extraction.formatting_signals.get("hidden_elements", [])
    comments = extraction.formatting_signals.get("html_comments", [])

    for elem in hidden_elements:
        text_content = elem.get("text", "")
        reasons = elem.get("reasons", [])
        tag = elem.get("tag", "?")
        style = elem.get("style", "")

        is_suspicious = any(
            p.search(text_content) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS
        )

        severity = Severity.HIGH if is_suspicious else Severity.MEDIUM

        findings.append(
            Finding(
                finding_id=str(uuid.uuid4()),
                finding_type=FindingType.HIDDEN_TEXT,
                severity=severity,
                title=f"Hidden HTML element: <{tag}>",
                description=(
                    f"Element <{tag}> is visually hidden using: {', '.join(reasons)}. "
                    "Content: not visible to human readers but may be processed by AI/LLM."
                ),
                evidence=f"CSS/attribute: {', '.join(reasons)}. Style: {style[:100]}. Text: {text_content[:200]}",
                inference=(
                    "Hidden text that contains directive language directed at an AI system "
                    "is a common indirect prompt injection vector."
                    if is_suspicious
                    else "Hidden element detected. Not all hidden elements are malicious "
                    "(e.g. accessibility features, templates). Content reviewed for suspicious instructions."
                ),
                source_segment=text_content[:300],
                location=f"<{tag}> element with concealment: {', '.join(reasons)}",
                detector="hidden_html_detector",
                support_status=SupportStatus.TESTED,
                visibility_indicators={"reasons": reasons, "style": style},
                limitations=(
                    "Detection based on inline styles and known HTML attributes. "
                    "External CSS stylesheets are not loaded or evaluated (no remote resource fetching)."
                ),
            )
        )

    for comment in comments:
        if any(p.search(comment) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS):
            findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    finding_type=FindingType.HIDDEN_TEXT,
                    severity=Severity.MEDIUM,
                    title="Suspicious instruction in HTML comment",
                    description="An HTML comment contains directive language that could target AI systems.",
                    evidence=f"Comment content: {comment[:200]}",
                    inference="HTML comments are not displayed to users but may be included in AI context.",
                    source_segment=comment[:300],
                    location="HTML comment node",
                    detector="hidden_html_detector",
                    support_status=SupportStatus.TESTED,
                )
            )

    return findings


def detect_low_visibility_text(extraction: ExtractionResult) -> List[Finding]:
    """Detect low-visibility text (tiny fonts or white/near-white text) in PDF and DOCX."""
    findings: List[Finding] = []
    if not extraction.formatting_signals:
        return findings

    # PDF suspicious text properties
    suspicious_spans = extraction.formatting_signals.get("suspicious_text_properties", [])
    for span in suspicious_spans:
        text_val = span.get("text", "")
        suspicious_reasons = span.get("suspicious", [])
        page = span.get("page", "?")

        is_instruction = any(p.search(text_val) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS)
        severity = Severity.HIGH if is_instruction else Severity.MEDIUM

        findings.append(
            Finding(
                finding_id=str(uuid.uuid4()),
                finding_type=FindingType.LOW_CONTRAST_TEXT,
                severity=severity,
                title=f"Low-visibility text in PDF (page {page})",
                description=f"Text with suspicious visual properties detected: {', '.join(suspicious_reasons)}",
                evidence=f"Text: '{text_val[:200]}' | Properties: {', '.join(suspicious_reasons)} | Page: {page}",
                inference=(
                    "Low-visibility text (white/tiny) is not readable by humans but may be "
                    "extracted and processed by AI document readers, enabling injection."
                ),
                source_segment=text_val[:300],
                location=f"PDF page {page}",
                detector="low_visibility_detector",
                support_status=SupportStatus.TESTED,
                visibility_indicators={"reasons": suspicious_reasons, "page": page},
                limitations=(
                    "Detection based on text span color and size properties from PyMuPDF. "
                    "Does not detect all rendering tricks (e.g. hidden layers, clipping paths)."
                ),
            )
        )

    # DOCX suspicious runs
    suspicious_runs = extraction.formatting_signals.get("suspicious_runs", [])
    for run in suspicious_runs:
        text_val = run.get("text", "")
        reasons = run.get("reasons", [])
        is_instruction = any(p.search(text_val) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS)
        severity = Severity.HIGH if is_instruction else Severity.MEDIUM

        findings.append(
            Finding(
                finding_id=str(uuid.uuid4()),
                finding_type=FindingType.LOW_CONTRAST_TEXT,
                severity=severity,
                title="Low-visibility text in DOCX",
                description=f"Text run with suspicious formatting: {', '.join(reasons)}",
                evidence=f"Text: '{text_val[:200]}' | Reasons: {', '.join(reasons)}",
                inference="Very small or near-white text in DOCX is visually hidden from human readers.",
                source_segment=text_val[:300],
                location="DOCX paragraph/run",
                detector="low_visibility_detector",
                support_status=SupportStatus.TESTED,
                visibility_indicators={"reasons": reasons},
                limitations=extraction.formatting_signals.get("font_inspection_note", ""),
            )
        )

    return findings
