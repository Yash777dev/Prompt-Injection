"""
Sanitization and mitigation engine.
Generates proposed redactions for user review without altering or overwriting original content.
All sanitization changes require human review and explicit approval.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from app.detectors.patterns import INSTRUCTION_OVERRIDE_PATTERNS
from app.schemas.models import Finding, FindingType, SanitizationProposal

REDACTION_PLACEHOLDER = "[REDACTED: SUSPICIOUS CONTENT]"


def _redact_pattern_occurrences(
    text: str, patterns: List[re.Pattern]
) -> Tuple[str, List[Dict[str, Any]]]:
    """Apply regex redactions and return modified text with redaction audit records."""
    redactions: List[Dict[str, Any]] = []
    result = text

    for pattern in patterns:
        for m in list(pattern.finditer(result)):
            redactions.append(
                {
                    "original": m.group()[:200],
                    "offset": m.start(),
                    "reason": f"Matched pattern: {pattern.pattern[:80]}",
                }
            )
            result = result[: m.start()] + REDACTION_PLACEHOLDER + result[m.end() :]
            break

    for pattern in patterns:
        for m in list(pattern.finditer(result)):
            if REDACTION_PLACEHOLDER not in result[max(0, m.start() - 5) : m.end() + 5]:
                redactions.append(
                    {
                        "original": m.group()[:200],
                        "offset": m.start(),
                        "reason": f"Matched pattern: {pattern.pattern[:80]}",
                    }
                )
        result = pattern.sub(REDACTION_PLACEHOLDER, result)

    return result, redactions


def compute_text_diff(original: str, sanitized: str) -> str:
    """Produce a line-level diff summary for presentation."""
    orig_lines = original.splitlines()
    san_lines = sanitized.splitlines()

    changes = []
    for i, (o, s) in enumerate(zip(orig_lines, san_lines)):
        if o != s:
            changes.append(f"Line {i + 1}: REDACTED")

    if len(san_lines) < len(orig_lines):
        changes.append(f"{len(orig_lines) - len(san_lines)} lines removed")
    if len(san_lines) > len(orig_lines):
        changes.append(f"{len(san_lines) - len(orig_lines)} lines added")

    if not changes:
        return "No textual changes."
    return f"{len(changes)} change(s): " + "; ".join(changes[:10])


def build_sanitization_proposal(
    scan_id: str,
    original_text: str,
    findings: List[Finding],
) -> SanitizationProposal:
    """
    Build a proposed sanitized version of the text based on findings.
    Does NOT apply changes automatically — returns proposal only.
    """
    sanitized = original_text
    all_redactions: List[Dict[str, Any]] = []

    # Build patterns to redact based on high/critical severity findings
    patterns_to_redact: List[re.Pattern] = []
    for finding in findings:
        if finding.severity.value in ("high", "critical"):
            if finding.finding_type in (
                FindingType.SUSPICIOUS_INSTRUCTION,
                FindingType.PRIVILEGE_ESCALATION,
                FindingType.DATA_EXFILTRATION,
            ):
                patterns_to_redact.extend([p for p, _ in INSTRUCTION_OVERRIDE_PATTERNS])
                break

    if patterns_to_redact:
        sanitized, redactions = _redact_pattern_occurrences(sanitized, patterns_to_redact)
        all_redactions.extend(redactions)

    # Redact base64-encoded content findings
    for finding in findings:
        if finding.finding_type == FindingType.ENCODED_CONTENT and finding.severity.value in (
            "high",
            "medium",
        ):
            b64_pattern = re.compile(
                r"(?<![A-Za-z0-9+/])([A-Za-z0-9+/]{20,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?)(?![A-Za-z0-9+/=])"
            )
            sanitized = b64_pattern.sub(REDACTION_PLACEHOLDER, sanitized)
            all_redactions.append(
                {
                    "original": "Base64 content",
                    "reason": "Encoded content finding",
                }
            )

    diff = compute_text_diff(original_text, sanitized)

    return SanitizationProposal(
        scan_id=scan_id,
        original_text=original_text[:5000],
        sanitized_text=sanitized[:5000],
        diff_summary=diff,
        redactions=all_redactions[:50],
        approved=False,
    )
