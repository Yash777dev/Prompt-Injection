"""
Unicode anomaly detector.
Detects zero-width characters, control characters, directionality marks,
and tag blocks used for evasion or token manipulation.
"""
from __future__ import annotations

import unicodedata
import uuid
from typing import Any, Dict, List

from app.analysis.evidence import first_span, locate_document_span
from app.detectors.patterns import SUSPICIOUS_UNICODE_BLOCKS, SUSPICIOUS_UNICODE_CATEGORIES
from app.schemas.models import ExtractionResult, Finding, FindingType, Severity, SupportStatus


def _context_around(text: str, pos: int, window: int = 50) -> str:
    start = max(0, pos - window)
    end = min(len(text), pos + window)
    return text[start:end]


def detect_unicode_anomalies(extraction: ExtractionResult) -> List[Finding]:
    """Inspect text for unusual Unicode control/format characters."""
    findings: List[Finding] = []
    text = extraction.text
    if not text:
        return findings

    suspicious_chars: List[Dict[str, Any]] = []

    for i, ch in enumerate(text):
        cp = ord(ch)
        cat = unicodedata.category(ch)

        is_suspicious = False
        reason = ""

        if cat in SUSPICIOUS_UNICODE_CATEGORIES:
            # Exclude standard whitespace controls (tab, LF, CR)
            if cp not in (0x09, 0x0A, 0x0D):
                is_suspicious = True
                reason = f"Unicode category {cat} (U+{cp:04X})"

        for start, end in SUSPICIOUS_UNICODE_BLOCKS:
            if start <= cp <= end:
                is_suspicious = True
                reason = f"Suspicious Unicode block U+{cp:04X}"
                break

        if is_suspicious:
            context = _context_around(text, i, 50)
            suspicious_chars.append(
                {
                    "char": repr(ch),
                    "codepoint": f"U+{cp:04X}",
                    "name": unicodedata.name(ch, "UNKNOWN"),
                    "category": cat,
                    "reason": reason,
                    "context": context,
                    "offset": i,
                }
            )

    if not suspicious_chars:
        return findings

    # Deduplicate by codepoint
    seen_cp: set = set()
    deduped = []
    for item in suspicious_chars:
        if item["codepoint"] not in seen_cp:
            seen_cp.add(item["codepoint"])
            deduped.append(item)

    severity = Severity.MEDIUM if len(deduped) > 3 else Severity.LOW

    # Localize the first occurrence of each distinct suspicious codepoint.
    # The finding remains a single aggregate finding (preserving legacy risk
    # behavior), while exact evidence spans identify where each code point is.
    evidence_spans = []
    seen_span_keys = set()
    for item in deduped:
        offset = int(item["offset"])
        for span in locate_document_span(extraction, offset, offset + 1):
            key = (span.segment_id, span.start, span.end)
            if key not in seen_span_keys:
                seen_span_keys.add(key)
                evidence_spans.append(span)
    primary_span = first_span(evidence_spans)

    findings.append(
        Finding(
            finding_id=str(uuid.uuid4()),
            finding_type=FindingType.UNICODE_ANOMALY,
            severity=severity,
            title=f"Suspicious Unicode characters detected ({len(suspicious_chars)} occurrences)",
            description=(
                "Document contains Unicode control/format characters that may be "
                "used for text obfuscation or rendering manipulation."
            ),
            evidence=f"Characters: {[c['codepoint'] for c in deduped[:10]]}",
            inference=(
                "Unicode format characters (zero-width spaces, invisible characters, tag blocks) "
                "can be used to hide content or disrupt tokenization."
            ),
            source_segment=str(deduped[:5]),
            location="Text content (various offsets)",
            segment_id=primary_span.segment_id if primary_span else None,
            evidence_span=primary_span,
            evidence_spans=evidence_spans,
            detector="unicode_anomaly_detector",
            support_status=SupportStatus.TESTED,
            limitations=(
                "Not all Unicode format characters indicate malicious intent. "
                "Some are used legitimately in multilingual text, math, and music notation."
            ),
        )
    )

    return findings
