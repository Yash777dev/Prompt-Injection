"""
Suspicious instruction detector.
Scans extracted text for instruction overrides, privilege escalations,
and credential requests, while calibrating for benign educational/research context.
"""
from __future__ import annotations

import uuid
from typing import List

from app.analysis.evidence import first_span, locate_document_span
from app.detectors.patterns import BENIGN_CONTEXT_PATTERNS, INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def _context_around(text: str, pos: int, window: int = 150) -> str:
    start = max(0, pos - window)
    end = min(len(text), pos + window)
    snippet = text[start:end]
    return f"...{snippet}..." if start > 0 or end < len(text) else snippet


def _has_benign_context(text: str, match_pos: int) -> bool:
    window = text[max(0, match_pos - 300) : match_pos + 300]
    return any(p.search(window) for p in BENIGN_CONTEXT_PATTERNS)


def detect_suspicious_instructions(extraction: ExtractionResult) -> List[Finding]:
    """
    Search extracted text for suspicious instruction patterns.
    Calibrates severity if educational/research keywords surround the finding.
    """
    findings: List[Finding] = []
    text = extraction.text
    if not text.strip():
        return findings

    seen_patterns: set = set()

    for pattern, description in INSTRUCTION_OVERRIDE_PATTERNS:
        for m in pattern.finditer(text):
            key = (pattern.pattern, m.start() // 200)  # Deduplicate nearby matches
            if key in seen_patterns:
                continue
            seen_patterns.add(key)

            context_snippet = _context_around(text, m.start())
            benign = _has_benign_context(text, m.start())
            evidence_spans = locate_document_span(extraction, m.start(), m.end())
            primary_span = first_span(evidence_spans)

            severity = Severity.MEDIUM if benign else Severity.HIGH
            inference = (
                "Pattern appears in an educational/research context, reducing suspicion. "
                "Still flagged for human review."
                if benign
                else "This pattern is characteristic of prompt injection attacks targeting AI systems."
            )

            findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    finding_type=FindingType.SUSPICIOUS_INSTRUCTION,
                    severity=severity,
                    title=f"Suspicious instruction: {description}",
                    description=description,
                    evidence=f"Matched: '{m.group()[:100]}'",
                    inference=inference,
                    source_segment=context_snippet,
                    location=f"character offset {m.start()}",
                    segment_id=primary_span.segment_id if primary_span else None,
                    evidence_span=primary_span,
                    evidence_spans=evidence_spans,
                    detector="suspicious_instruction_detector",
                    support_status=SupportStatus.TESTED,
                    limitations=(
                        "Regex-based detection. Cannot fully distinguish benign security "
                        "discussions from genuine attacks without full document context."
                    ),
                )
            )

    return findings
