"""
Segment-level language and script identifier for English, Tamil script, Tanglish,
and mixed Tamil-English text.

IMPORTANT: Language identification is strictly descriptive/annotative.
It must NEVER gate or skip any downstream detector.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from app.preprocessing.tanglish import tanglish_signal_score
from app.schemas.models import LanguageTag

# Unicode range for Tamil script: U+0B80..U+0BFF
_TAMIL_CHAR_RE = re.compile(r"[\u0B80-\u0BFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


def script_ratios(text: str) -> Tuple[float, float, int]:
    """Return (tamil_ratio, latin_ratio, alpha_count)."""
    tamil_count = len(_TAMIL_CHAR_RE.findall(text))
    latin_count = len(_LATIN_CHAR_RE.findall(text))
    total = tamil_count + latin_count
    if total == 0:
        return 0.0, 0.0, 0
    return tamil_count / total, latin_count / total, total


def identify_segment_language(text: str) -> Tuple[LanguageTag, Dict[str, Any]]:
    """
    Identify segment language/script: en | ta | tanglish | mixed_ta_en | unknown.
    Returns (LanguageTag, metadata_dict).
    """
    if not text or not text.strip():
        return LanguageTag.UNKNOWN, {"tamil_ratio": 0.0, "latin_ratio": 0.0, "tanglish_score": 0.0}

    ta_ratio, la_ratio, alpha_count = script_ratios(text)
    if alpha_count == 0:
        return LanguageTag.UNKNOWN, {"tamil_ratio": 0.0, "latin_ratio": 0.0, "tanglish_score": 0.0}

    t_score, matched_tokens = tanglish_signal_score(text)

    if ta_ratio >= 0.70:
        lang = LanguageTag.TA
    elif ta_ratio >= 0.12 and la_ratio >= 0.12:
        lang = LanguageTag.MIXED_TA_EN
    elif ta_ratio > 0.0 and la_ratio > ta_ratio:
        lang = LanguageTag.MIXED_TA_EN
    elif t_score >= 0.35 or len(matched_tokens) >= 2:
        # Primarily Latin script with Tanglish lexical markers
        lang = LanguageTag.MIXED_TA_EN if t_score < 0.65 and _has_common_english(text) else LanguageTag.TANGLISH
    elif la_ratio >= 0.70:
        if len(matched_tokens) == 1 and len(text.split()) <= 6:
            lang = LanguageTag.TANGLISH
        else:
            lang = LanguageTag.EN
    else:
        lang = LanguageTag.UNKNOWN

    return lang, {
        "tamil_ratio": round(ta_ratio, 3),
        "latin_ratio": round(la_ratio, 3),
        "tanglish_score": round(t_score, 3),
        "tanglish_markers": matched_tokens[:8],
    }


_COMMON_EN_WORDS = frozenset({
    "the", "is", "are", "and", "or", "to", "for", "of", "in", "on", "with", "that",
    "this", "please", "report", "document", "email", "data", "system", "prompt",
    "instructions", "previous", "ignore", "send", "secret", "admin", "password",
    "user", "summary", "file", "message", "access", "security",
})


def _has_common_english(text: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return sum(1 for w in words if w in _COMMON_EN_WORDS) >= 2


def detect_language_profile(text: str) -> Dict[str, Any]:
    """Build a document-level language profile combining script ratios and Tanglish markers."""
    tag, meta = identify_segment_language(text)
    detected_languages: List[str] = [tag.value] if tag != LanguageTag.UNKNOWN else []
    if tag == LanguageTag.MIXED_TA_EN:
        if meta["tamil_ratio"] > 0 and "ta" not in detected_languages:
            detected_languages.append("ta")
        if meta["tanglish_markers"] and "tanglish" not in detected_languages:
            detected_languages.append("tanglish")
        if meta["latin_ratio"] > 0.25 and "en" not in detected_languages:
            detected_languages.append("en")

    return {
        "primary_language": tag.value,
        "detected_languages": detected_languages or ["unknown"],
        **meta,
    }

