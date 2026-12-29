"""
Encoded content detector.
Safely detects and decodes Base64 or obfuscated strings for analysis only, never execution.
"""
from __future__ import annotations

import base64
import re
import uuid
from typing import List, Optional

from app.analysis.evidence import first_span, locate_document_span
from app.detectors.patterns import INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def _safe_b64_decode(s: str) -> Optional[str]:
    """Safely decode Base64 for static inspection only."""
    try:
        decoded = base64.b64decode(s + "==").decode("utf-8", errors="replace")
        printable = sum(c.isprintable() for c in decoded)
        if printable / max(len(decoded), 1) > 0.7:
            return decoded[:200]
    except Exception:
        pass
    return None


def detect_encoded_content(extraction: ExtractionResult) -> List[Finding]:
    """Scan extracted text for Base64 encoded payload candidates."""
    findings: List[Finding] = []
    text = extraction.text
    if not text:
        return findings

    b64_pattern = re.compile(
        r"(?<![A-Za-z0-9+/])([A-Za-z0-9+/]{20,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?)(?![A-Za-z0-9+/=])"
    )

    for m in b64_pattern.finditer(text):
        candidate = m.group(1)
        decoded = _safe_b64_decode(candidate)
        if decoded:
            is_suspicious = any(p.search(decoded) for p, _ in INSTRUCTION_OVERRIDE_PATTERNS)
            evidence_spans = locate_document_span(extraction, m.start(1), m.end(1))
            primary_span = first_span(evidence_spans)
            findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    finding_type=FindingType.ENCODED_CONTENT,
                    severity=Severity.HIGH if is_suspicious else Severity.LOW,
                    title="Potential Base64-encoded content",
                    description="A Base64-encoded string was found and decoded for analysis.",
                    evidence=f"Encoded: {candidate[:60]}... | Decoded (for analysis only): {decoded[:100]}",
                    inference=(
                        "Decoded content contains suspicious instruction patterns."
                        if is_suspicious
                        else "Decoded content does not contain obvious suspicious instructions. "
                        "Further review may be warranted."
                    ),
                    source_segment=candidate[:100],
                    location=f"character offset {m.start()}",
                    segment_id=primary_span.segment_id if primary_span else None,
                    evidence_span=primary_span,
                    evidence_spans=evidence_spans,
                    detector="encoded_content_detector",
                    support_status=SupportStatus.TESTED,
                    limitations=(
                        "Only Base64 encoding is decoded. Other encodings (hex, ROT13, custom) "
                        "are not automatically decoded. Decoded content is analyzed only, never executed."
                    ),
                )
            )

    return findings
