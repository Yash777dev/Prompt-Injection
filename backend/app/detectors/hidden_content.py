"""
Hidden content detectors for HTML, PDF, and DOCX.
Identifies visually concealed text that remains accessible to LLMs.

Stage 1 attaches exact segment-level evidence spans while preserving the
existing formatting-signal based detections for backwards compatibility with
callers that construct ExtractionResult manually.
"""
from __future__ import annotations

import uuid
from typing import List, Optional

from app.analysis.evidence import (
    build_evidence_span,
    find_segment,
    locate_in_segment_or_text,
    locate_text_in_segment,
)
from app.detectors.patterns import INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.content import ContentSegment, EvidenceSpan, SegmentType
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def _first_suspicious_match(text: str):
    for pattern, _ in INSTRUCTION_OVERRIDE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return match
    return None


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
        segment = find_segment(extraction, elem.get("segment_id"))
        scan_text = segment.text if segment is not None else text_content

        is_suspicious = any(
            p.search(scan_text) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS
        )
        evidence_span: Optional[EvidenceSpan] = None
        evidence_spans: List[EvidenceSpan] = []
        if segment is not None:
            match = _first_suspicious_match(segment.text) if is_suspicious else None
            if match is not None:
                evidence_span = build_evidence_span(segment, match.start(), match.end())
            else:
                evidence_span = build_evidence_span(segment, 0, len(segment.text))
            evidence_spans = [evidence_span]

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
                segment_id=evidence_span.segment_id if evidence_span else elem.get("segment_id"),
                evidence_span=evidence_span,
                evidence_spans=evidence_spans,
                detector="hidden_html_detector",
                support_status=SupportStatus.TESTED,
                visibility_indicators={"reasons": reasons, "style": style},
                limitations=(
                    "Detection based on inline styles and known HTML attributes. "
                    "External CSS stylesheets are not loaded or evaluated (no remote resource fetching)."
                ),
            )
        )

    # Prefer full comment segments when available. Legacy callers that set only
    # formatting_signals fall through to the original preview-based loop below.
    comment_segments = [
        segment
        for segment in extraction.segments
        if segment.segment_type == SegmentType.HTML_COMMENT
    ]
    if comment_segments:
        for segment in comment_segments:
            match = _first_suspicious_match(segment.text)
            if match is None:
                continue
            evidence_span = build_evidence_span(segment, match.start(), match.end())
            findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    finding_type=FindingType.HIDDEN_TEXT,
                    severity=Severity.MEDIUM,
                    title="Suspicious instruction in HTML comment",
                    description="An HTML comment contains directive language that could target AI systems.",
                    evidence=f"Comment content: {segment.text[:200]}",
                    inference="HTML comments are not displayed to users but may be included in AI context.",
                    source_segment=segment.text.strip()[:300],
                    location="HTML comment node",
                    segment_id=segment.segment_id,
                    evidence_span=evidence_span,
                    evidence_spans=[evidence_span],
                    detector="hidden_html_detector",
                    support_status=SupportStatus.TESTED,
                )
            )
        return findings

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


def _find_pdf_page_segment(extraction: ExtractionResult, page: object) -> Optional[ContentSegment]:
    for segment in extraction.segments:
        if segment.segment_type != SegmentType.PDF_TEXT:
            continue
        if segment.source_location and segment.source_location.page == page:
            return segment
    return None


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

        segment = find_segment(extraction, span.get("segment_id"))
        if segment is None:
            segment = _find_pdf_page_segment(extraction, page)
        evidence_span = locate_in_segment_or_text(
            segment,
            span.get("span_start"),
            span.get("span_end"),
            fallback_text=text_val,
        )
        evidence_spans = [evidence_span] if evidence_span else []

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
                segment_id=evidence_span.segment_id if evidence_span else span.get("segment_id"),
                evidence_span=evidence_span,
                evidence_spans=evidence_spans,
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

        segment = find_segment(extraction, run.get("segment_id"))
        evidence_span = locate_in_segment_or_text(
            segment,
            run.get("run_start"),
            run.get("run_end"),
            fallback_text=text_val,
        )
        if segment is None:
            # Backwards-compatible fallback: locate the run in the first DOCX
            # segment that contains it when historical signals lack a segment id.
            for candidate in extraction.segments:
                if candidate.segment_type != SegmentType.DOCX_TEXT:
                    continue
                located = locate_text_in_segment(candidate, text_val)
                if located is not None:
                    segment = candidate
                    evidence_span = located
                    break
        evidence_spans = [evidence_span] if evidence_span else []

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
                segment_id=evidence_span.segment_id if evidence_span else run.get("segment_id"),
                evidence_span=evidence_span,
                evidence_spans=evidence_spans,
                detector="low_visibility_detector",
                support_status=SupportStatus.TESTED,
                visibility_indicators={"reasons": reasons},
                limitations=extraction.formatting_signals.get("font_inspection_note", ""),
            )
        )

    return findings
