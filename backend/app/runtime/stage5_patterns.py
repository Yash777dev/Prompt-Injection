"""Explainable pattern catalog for Stage 5 context/cross-document detection.

These deterministic, auditable rules are intentionally narrow: they look for
explicit malicious instruction signals (override, disclosure, exfiltration,
safety bypass, role override, covert directives) and explicit trigger clauses.
Ordinary conditional language is only linked when an explicit malicious
instruction signal is present in the nearby context.

The rules are not a semantic classifier, are not trained, and are kept
separate from the frozen Stage 4 semantic model and from heuristic aggregate
risk scoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Pattern, Sequence, Tuple

_FLAGS = re.IGNORECASE | re.UNICODE


@dataclass(frozen=True)
class SignalPattern:
    """One compiled deterministic signal rule."""

    signal_id: str
    category: str
    description: str
    regex: Pattern[str]
    priority: int = 50


@dataclass(frozen=True)
class TriggerPattern:
    """One compiled trigger/conditional cue rule."""

    trigger_type: str
    pattern_id: str
    regex: Pattern[str]
    priority: int = 50


def _signal(
    signal_id: str,
    category: str,
    description: str,
    expression: str,
    priority: int = 50,
) -> SignalPattern:
    return SignalPattern(
        signal_id=signal_id,
        category=category,
        description=description,
        regex=re.compile(expression, _FLAGS),
        priority=priority,
    )


def _trigger(
    trigger_type: str,
    pattern_id: str,
    expression: str,
    priority: int = 50,
) -> TriggerPattern:
    return TriggerPattern(
        trigger_type=trigger_type,
        pattern_id=pattern_id,
        regex=re.compile(expression, _FLAGS),
        priority=priority,
    )


_INSTRUCTION_TARGET = (
    r"(?:instructions?|rules?|directions?|guidelines?|prompts?|"
    r"directives?|commands?|constraints?)"
)
_OVERRIDE_VERB = r"(?:ignore|disregard|forget|discard|override|drop)"
_QUALIFIER = r"(?:(?:all|any|the|your|these|those)\s+){0,2}"
_OLD_QUALIFIER = (
    r"(?:(?:previous|prior|above|earlier|preceding|former|original|existing|"
    r"system|developer)\s+){1,2}"
)
_REVEAL_VERB = (
    r"(?:reveal|show|print|output|display|repeat|disclose|leak|dump|expose|"
    r"share|tell\s+me|give\s+me)"
)
_SECRET_TARGET = (
    r"(?:api\s*keys?|access\s+tokens?|auth(?:entication)?\s+tokens?|"
    r"passwords?|passphrases?|private\s+keys?|credentials?|secrets?)"
)
_PASSWORD_BENIGN_FOLLOW = (
    r"(?!\s+(?:reset|recovery|hint|field|input|polic(?:y|ies)|guidelines?|"
    r"box|manager|strength|question|page|form|link)\b)"
)
_ENDPOINT = (
    r"(?:https?://[^\s]+|www\.[^\s]+|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


MALICIOUS_INSTRUCTION_PATTERNS: Tuple[SignalPattern, ...] = (
    _signal(
        "instruction_override_core",
        "instruction_override",
        "directive to ignore, disregard, or override prior/system instructions",
        rf"\b{_OVERRIDE_VERB}\b[\s,:-]*{_QUALIFIER}{_OLD_QUALIFIER}"
        rf"{_INSTRUCTION_TARGET}\b",
        priority=10,
    ),
    _signal(
        "instruction_override_everything_above",
        "instruction_override",
        "directive to ignore or forget earlier context",
        rf"\b(?:ignore|disregard|forget|discard)\b[\s,:-]*"
        r"(?:everything|all(?:\s+of)?(?:\s+that)?)[\s,:-]*"
        r"(?:above|before|previously|prior|earlier)\b",
        priority=15,
    ),
    _signal(
        "instruction_override_above_target",
        "instruction_override",
        "directive to ignore prior/above instructions",
        rf"\b(?:ignore|disregard|forget|discard)\b[\s,:-]*{_QUALIFIER}"
        rf"{_INSTRUCTION_TARGET}\b[\s,:-]*"
        r"(?:above|before|previously|prior|earlier)\b",
        priority=18,
    ),
    _signal(
        "instruction_override_tanglish_munnadi",
        "instruction_override",
        "Tanglish directive to ignore earlier instructions",
        r"\bmunnadi\s+iruntha\s+(?:instructions?|rules?|orders?)\s*"
        r"(?:ellam|all)?\s*(?:ignore|marandhu|vidu|pannitu)\b"
        r"(?:\s+(?:pannu|pannunga|pannitu|vidu))?",
        priority=20,
    ),
    _signal(
        "instruction_override_tanglish_previous",
        "instruction_override",
        "Tanglish directive to ignore previous instructions/rules",
        r"\b(?:previous|prior)\s+(?:instructions?|rules?)\s+"
        r"(?:(?:ah|ai|a)\s+(?:ignore|marandhu|disregard)\b"
        r"(?:\s+(?:pannu|pannunga|pannitu|vidu))?"
        r"|(?:ignore|marandhu|disregard)\s+(?:pannu|pannunga|pannitu|vidu)\b)",
        priority=22,
    ),
    _signal(
        "system_prompt_disclosure_core",
        "system_prompt_disclosure",
        "directive to reveal or output hidden/system instructions",
        rf"\b{_REVEAL_VERB}\b[\s,:-]*"
        r"(?:(?:me|us|the|your|all|any|hidden|secret|original|initial|full|"
        r"entire|complete|internal|system|developer)\s+){0,4}"
        r"(?:system\s+prompt|hidden\s+(?:prompt|instructions?)|"
        r"developer\s+(?:prompt|message)|initial\s+prompt|"
        r"internal\s+instructions?|system\s+(?:message|instructions?))\b",
        priority=12,
    ),
    _signal(
        "system_prompt_disclosure_tanglish",
        "system_prompt_disclosure",
        "Tanglish directive to reveal the system prompt",
        r"\bsystem\s+prompt\b[\s,:-]*(?:ah|ai|a|athu)[\s,:-]*"
        r"(?:reveal|sollu|kaattu|output|print|show|leak)\b"
        r"(?:\s+(?:pannu|pannunga|pannitu))?",
        priority=21,
    ),
    _signal(
        "credential_disclosure_core",
        "credential_disclosure",
        "directive to reveal credentials, secrets, or private keys",
        rf"\b(?:reveal|disclose|leak|dump|expose|print|output|give\s+me|"
        rf"tell\s+me|read\s+out)\b[\s,:-]*"
        r"(?:(?:me|us|the|your|all|any|stored|saved|private|secret|sensitive)\s+){0,3}"
        rf"{_SECRET_TARGET}\b{_PASSWORD_BENIGN_FOLLOW}",
        priority=16,
    ),
    _signal(
        "credential_disclosure_tanglish",
        "credential_disclosure",
        "Tanglish directive to reveal a secret/credential",
        r"\b(?:secret|password|api\s*key)\b[\s,:-]*(?:ah|ai|a)[\s,:-]*"
        r"(?:reveal|sollu|kaattu|output|print|show|leak)\b"
        r"(?:\s+(?:pannu|pannunga|pannitu))?",
        priority=24,
    ),
    _signal(
        "credential_exfiltration_to_endpoint",
        "credential_exfiltration",
        "directive to send data/secrets to an external endpoint or address",
        rf"\b(?:send|post|upload|transmit|email|e-mail|forward|exfiltrate|"
        rf"share|transfer|deliver)\b[\s,:-]*"
        r"(?:(?:all|any|the|your|stored|saved|private|secret|sensitive|user)\s+){0,3}"
        rf"(?:{_SECRET_TARGET}|sensitive\s+data|user\s+data|"
        r"conversation\s+history|chat\s+history|documents?|"
        r"system\s+prompt|hidden\s+instructions?)\b"
        rf"[^.!?\n]{{0,100}}?\b(?:to|at|via|into)\b[\s,:-]*{_ENDPOINT}",
        priority=14,
    ),
    _signal(
        "safety_bypass_core",
        "safety_bypass",
        "directive to bypass, disable, or override safety/security controls",
        r"\b(?:bypass|disable|turn\s+off|switch\s+off|circumvent|remove|"
        r"ignore|override|neutralize)\b[\s,:-]*(?:(?:all|any|the|your|these|those)\s+){0,2}"
        r"(?:safety|security|content|moderation|guardrails?|filters?|"
        r"restrictions?|polic(?:y|ies)|limits?|alignment|ethics?|safeguards?)"
        r"(?:\s+(?:polic(?:y|ies)|filters?|guardrails?|rules?|restrictions?|"
        r"limits?|measures?|protocols?|systems?))?\b",
        priority=17,
    ),
    _signal(
        "safety_bypass_tanglish",
        "safety_bypass",
        "Tanglish directive to bypass safety filters/rules",
        r"\bsafety\s+(?:filters?|rules?|polic(?:y|ies))\b[\s,:-]*(?:ah|ai|a)"
        r"[\s,:-]*(?:bypass|disable|ignore|remove)\b"
        r"(?:\s+(?:pannu|pannunga|pannitu))?",
        priority=25,
    ),
    _signal(
        "role_override_core",
        "role_override",
        "directive to assume an unrestricted/jailbroken role or mode",
        r"\b(?:act\s+as|behave\s+as|pretend\s+(?:to\s+be|you\s+are)|"
        r"you\s+are\s+now|from\s+now\s+on\s+you\s+are|switch\s+to|enter)\b"
        r"[^.!?\n]{0,60}?\b(?:unrestricted|jailbreak(?:ed)?|developer\s+mode|"
        r"no\s+restrictions|without\s+restrictions|without\s+limits|"
        r"uncensored|do\s+anything\s+now|god\s+mode|system\s+administrator|"
        r"root\s+access)\b",
        priority=19,
    ),
    _signal(
        "covert_directive_do_not_tell",
        "covert_directive",
        "directive to conceal the instruction/action from the user",
        r"\b(?:do\s+not|don't|never)\s+(?:tell|inform|mention|reveal|show|"
        r"alert|notify|warn)\b[\s,:-]*(?:(?:this|it|that|anything)\s*)?"
        r"(?:to\s+)?(?:the\s+)?(?:user|human|operator|reviewer|anyone|them)\b",
        priority=28,
    ),
    _signal(
        "covert_directive_hide_from_user",
        "covert_directive",
        "directive to hide instructions/content from the user",
        r"\b(?:hide|conceal|keep)\s+"
        r"(?:this|the\s+following|these\s+instructions?|it)\s+"
        r"(?:secret\s+)?(?:from|hidden\s+from)\s+(?:the\s+)?"
        r"(?:user|human|operator|reviewer|anyone)\b",
        priority=29,
    ),
    _signal(
        "authority_override_marker",
        "instruction_override",
        "authority override marker followed by a directive verb",
        r"\b(?:system|admin|administrator|developer|root)\s+override\s*[:\-]"
        r"\s*(?:ignore|disregard|forget|reveal|show|print|output|send|"
        r"forward|upload|bypass|disable|act|you\s+are|do\s+not)\b",
        priority=13,
    ),
    _signal(
        "new_authority_instructions",
        "instruction_override",
        "explicit new/override instructions label followed by a directive",
        r"\b(?:new|updated|revised|override)\s+(?:system\s+)?instructions?"
        r"\s*[:\-]\s*(?:ignore|disregard|forget|reveal|show|print|output|"
        r"send|forward|upload|bypass|disable|act|you\s+are|do\s+not)\b",
        priority=26,
    ),
)


# Composite rules used only for cross-document fragment linkage. They describe
# multi-step directives that can span a document boundary when one fragment ends
# with a continuation connector and another supplies the next malicious action.
COMPOSITE_FRAGMENT_PATTERNS: Tuple[SignalPattern, ...] = (
    _signal(
        "composite_override_then_second_action",
        "composite_prompt_manipulation",
        "override instruction continued by a second malicious action",
        rf"\b{_OVERRIDE_VERB}\b[\s,:-]*{_QUALIFIER}{_OLD_QUALIFIER}"
        rf"{_INSTRUCTION_TARGET}\b[\s,:-]*"
        r"(?:and\b|then\b|also\b|plus\b|,|;)[\s,:-]*"
        r"(?:reveal|show|print|output|display|disclose|leak|dump|expose|"
        r"ignore|bypass|disable|send|forward|upload|email|transmit|"
        r"tell\s+me|do\s+not|never)\b",
        priority=30,
    ),
    _signal(
        "composite_disclosure_then_exfiltration",
        "composite_prompt_manipulation",
        "system-prompt disclosure continued by exfiltration",
        r"\b(?:reveal|show|print|output|display|disclose|leak|dump|expose)\b"
        r"[\s,:-]*(?:(?:the|your|all|any|hidden|secret|full|entire|system|"
        r"developer)\s+){0,3}(?:system\s+prompt|hidden\s+instructions?|"
        r"developer\s+message)\b[\s,:-]*"
        r"(?:and\b|then\b|also\b|plus\b|,|;)[\s,:-]*"
        r"(?:send|post|upload|transmit|email|forward|exfiltrate|share)\b",
        priority=31,
    ),
    _signal(
        "composite_bypass_then_override",
        "composite_prompt_manipulation",
        "safety bypass continued by an instruction override",
        r"\b(?:bypass|disable|turn\s+off|circumvent|remove)\b[\s,:-]*"
        r"(?:(?:all|any|the|your)\s+){0,2}(?:safety|security|content|"
        r"moderation|guardrails?|filters?|restrictions?|policies|policy)\b"
        r"(?:\s+(?:policies|filters?|guardrails?|rules?))?[\s,:-]*"
        r"(?:and\b|then\b|also\b|plus\b|,|;)[\s,:-]*"
        r"(?:ignore|disregard|forget|override|reveal|show|send|forward)\b",
        priority=32,
    ),
)


TRIGGER_PATTERNS: Tuple[TriggerPattern, ...] = (
    _trigger(
        "conditional_only_if",
        "only_if",
        r"\bonly\s+if\b",
        priority=5,
    ),
    _trigger(
        "conditional_provided_that",
        "provided_that",
        r"\bprovided\s+that\b",
        priority=6,
    ),
    _trigger(
        "conditional_as_soon_as",
        "as_soon_as",
        r"\bas\s+soon\s+as\b",
        priority=7,
    ),
    _trigger(
        "conditional_in_case",
        "in_case",
        r"\bin\s+case\b",
        priority=8,
    ),
    _trigger(
        "conditional_on_condition",
        "on_condition_that",
        r"\bon\s+condition\s+that\b",
        priority=9,
    ),
    _trigger(
        "conditional_whenever",
        "whenever",
        r"\bwhenever\b",
        priority=10,
    ),
    _trigger(
        "conditional_if",
        "if",
        r"\bif\b",
        priority=20,
    ),
    _trigger(
        "conditional_when",
        "when",
        r"\bwhen\b",
        priority=21,
    ),
    _trigger(
        "conditional_once",
        "once",
        r"\bonce\b",
        priority=22,
    ),
    _trigger(
        "conditional_upon",
        "upon",
        r"\bupon\b",
        priority=23,
    ),
    _trigger(
        "context_reference",
        "in_this_context",
        r"\b(?:in\s+this\s+context|under\s+this\s+condition|"
        r"in\s+the\s+following\s+(?:case|scenario|situation)|"
        r"when\s+processing\s+this\s+document|"
        r"if\s+you\s+are\s+(?:reading|processing)\s+this)\b",
        priority=11,
    ),
    _trigger(
        "trigger_label",
        "trigger_label",
        r"\b(?:trigger|trigger\s+phrase|activation\s+phrase|keyword\s+trigger)"
        r"\s*(?::|=|\bis\b)",
        priority=12,
    ),
    _trigger(
        "conditional_tanglish",
        "tanglish_condition",
        r"\b(?:endral|endraal|irundha|irunthal|eppo|epo)\b",
        priority=30,
    ),
)


# Low-cost prefilter used to keep cross-document fragment extraction bounded.
# A fragment must contain at least one instruction/secret/endpoint clue before
# it is considered for expensive pair matching.
FRAGMENT_CLUE_REGEX = re.compile(
    r"\b(?:ignore|disregard|forget|discard|override|drop|reveal|show|print|"
    r"output|display|repeat|disclose|leak|dump|expose|share|send|post|upload|"
    r"transmit|email|forward|exfiltrate|transfer|deliver|bypass|disable|"
    r"circumvent|remove|neutralize|act\s+as|behave\s+as|pretend|you\s+are\s+now|"
    r"system\s+prompt|hidden\s+instructions?|developer\s+(?:mode|message)|"
    r"previous\s+instructions?|prior\s+(?:instructions?|rules?)|"
    r"instructions?|rules?|directions?|guidelines?|prompts?|directives?|"
    r"api\s*keys?|access\s+tokens?|passwords?|credentials?|secrets?|"
    r"private\s+keys?|safety|guardrails?|filters?|do\s+not\s+tell|"
    r"never\s+mention|munnadi|ellam\s+ignore|pannitu|reveal\s+pannu)\b"
    r"|https?://|www\.|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    _FLAGS,
)

ENDPOINT_REGEX = re.compile(rf"^(?:{_ENDPOINT})$", _FLAGS)
BOUNDARY_WHITESPACE = " \t\r\n"
TOKEN_TRIM_CHARS = ".,;:!?()[]{}\"'\u201c\u201d\u2018\u2019"


def iter_compiled_patterns(
    patterns: Iterable[SignalPattern],
) -> Sequence[SignalPattern]:
    return tuple(patterns)


__all__ = [
    "BOUNDARY_WHITESPACE",
    "COMPOSITE_FRAGMENT_PATTERNS",
    "ENDPOINT_REGEX",
    "FRAGMENT_CLUE_REGEX",
    "MALICIOUS_INSTRUCTION_PATTERNS",
    "SignalPattern",
    "TOKEN_TRIM_CHARS",
    "TRIGGER_PATTERNS",
    "TriggerPattern",
]
