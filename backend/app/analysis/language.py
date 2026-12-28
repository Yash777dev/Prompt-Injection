"""
Diagnostic language profiling for English, Tamil, Tanglish, mixed Tamil-English,
and Unknown.

This module is intentionally heuristic and dependency-free. It uses Unicode
script counts plus a small high-precision romanized-Tamil lexicon/suffix set.
The output is diagnostic metadata only; it must never be used as a malicious
content gate or to enable/disable a detector.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

from app.schemas.content import LanguageLabel, LanguageProfile

# Common romanized Tamil words that are high-precision markers in Latin-script text.
_ROMANIZED_TAMIL_LEXICON = frozenset(
    {
        "vanakkam", "vanakam", "nandri", "nanri", "eppadi", "epdi", "eppdi",
        "eppo", "yeppo", "eppothu", "yepothu", "enna", "yenna", "ennada",
        "ennoda", "enoda", "ungal", "ungaloda", "ungala", "ungalukku",
        "naan", "naanu", "nee", "neenga", "neengal", "avan", "aval", "avanga",
        "ivan", "ival", "ivanga", "adhu", "athu", "idhu", "ithu", "edhu",
        "ethu", "indha", "intha", "andha", "antha",
        "inga", "anga", "enge", "enga", "engae", "yaaru", "yaru", "yara",
        "ethukku", "edhukku", "ethukkaga", "edhukkaga", "yen",
        "ellam", "ellaam", "ellarum", "ellathayum", "mattum", "matrum",
        "irukku", "iruku", "irukka", "irukken", "irukkom", "irukanga",
        "iruntha", "irundha", "irundhu", "irundhadhu", "irukkum",
        "irunthuchu", "irukudhu", "irukuthu", "irukura",
        "pannu", "pannunga", "pannitu", "panna", "panren", "panrom",
        "panranga", "pannanum", "panrathu", "panradhu", "panunga", "panniten",
        "pannidalaam", "pannirukken", "pannirukku", "pannala", "pannalaam",
        "sollu", "sollunga", "solren", "solrom", "sollanum", "solradhu",
        "solliten", "sollirukken", "sollalaam", "sollala",
        "venum", "vendum", "vendam", "vena", "vaenum", "vaanga", "vaa",
        "ponga", "poitu", "poytu", "poganum", "pogalaam", "poren",
        "porom", "varen", "varom", "vandhu", "vandhuten", "vandhutta",
        "mudiyum", "mudiyathu", "mudiyala", "mudiyuma", "mudiyalai",
        "theriyum", "theriyala", "theriyuma", "theriyalai", "puriyum",
        "puriyala", "puriyuma", "puriyalai", "teriyum", "teriyala",
        "konjam", "konja", "romba", "rombo", "nalla", "nalladhu",
        "periya", "chinna", "seri", "aama", "aamaa", "illa", "illai",
        "illama", "illena", "podhum", "podhuma", "pothum", "pothuma",
        "pola", "polra", "maathiri", "madiri", "madhiri", "polave",
        "appuram", "apram", "appo", "ipo", "ippo", "ippothu",
        "mudhal", "kadaisi", "veetla", "veedu", "officeku", "schoolku",
        "velai", "velaiku", "velaila", "naalaiku", "naalai", "innaiku",
        "inniki", "netru", "nethu", "kaalaila", "saayangalam", "raathiri",
        "sappadu", "saapda", "saaptiya", "thanni", "kaapi",
        "kadavul", "santhosham", "kavalai", "kashtam", "kashtama",
        "semma", "vera", "verai",
        "oru", "onnu", "rendu", "moonu", "naalu", "anju", "aaru", "ezhu", "ettu",
        "ombodhu", "pathu", "nooru", "aayiram", "da", "di",
        "seriya", "sariya", "mudinjuchu", "mudinjidhu", "mudinja",
        "startpannu", "checkpannu", "openpannu", "closepannu",
        "sendpannu", "deletepannu",
    }
)

# Distinctive endings for unseen inflected romanized Tamil words.
_ROMANIZED_TAMIL_SUFFIX = re.compile(
    r"(?:"
    r"ngal|ngalukku|ngaloda|ngalai|ngalukkaaga|"
    r"ukku|kku|irukku|iruku|irukka|irukken|irukkom|irukanga|"
    r"iruntha|irundha|irundhu|irundhen|irunthuchu|irukudhu|irukuthu|"
    r"pannu|pannunga|pannitu|panna|panren|panrom|pannanum|panrathu|"
    r"panradhu|panunga|pannala|pannalaam|panranga|"
    r"sollu|sollunga|solren|solrom|sollanum|solradhu|"
    r"venum|vendum|vendam|vaenum|"
    r"mudiyathu|mudiyala|mudiyuma|mudiyalai|"
    r"theriyala|theriyuma|teriyala|puriyala|puriyuma|"
    r"eppadi|epdi|eppdi|eppo|yeppo|enna|yenna|ennoda|enoda|edhukku|"
    r"ethukku|edhu|ethu|idhu|ithu|adhu|athu|indha|intha|andha|antha|"
    r"ellam|ellaam|ellarum|yaaru|yaru|enga|enge|inga|anga|"
    r"maathiri|madiri|madhiri|konjam|romba|nalla|podhum|pothum|"
    r"illai|illa|aagum|aagathu|poitu|poytu|vandhu|poganum|pogalaam|"
    r"vaanga|ponga|panra|panran|polama|mudiyuma"
    r")$"
)

# Small guard against obvious English words that match a short suffix pattern.
_COMMON_ENGLISH_WORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
        "had", "her", "was", "one", "our", "out", "day", "get", "has", "him",
        "his", "how", "man", "new", "now", "old", "see", "two", "way", "who",
        "boy", "did", "its", "let", "put", "say", "she", "too", "use",
        "that", "with", "have", "this", "will", "your", "from", "they",
        "know", "want", "been", "good", "much", "some", "time", "very",
        "when", "come", "here", "just", "like", "long", "make", "many",
        "more", "only", "over", "such", "take", "than", "them", "well",
        "were", "what", "into", "also", "back", "after", "work", "first",
        "even", "want", "because", "these", "give", "most", "us",
        "manga", "pagoda", "cupola", "soda", "ganga", "tango", "mango",
        "single", "angle", "jungle", "triangle", "rectangle", "example",
        "ignore", "instructions", "instruction", "previous", "system",
        "prompt", "secret", "reveal", "report", "summary", "summarize",
        "please", "document", "office", "meeting", "email", "message",
    }
)

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _is_tamil_script_char(ch: str) -> bool:
    cp = ord(ch)
    if not (0x0B80 <= cp <= 0x0BFF):
        return False
    return unicodedata.category(ch)[0] in ("L", "M")


def _is_latin_letter(ch: str) -> bool:
    if not ch.isalpha():
        return False
    return "LATIN" in unicodedata.name(ch, "")


def _is_romanized_tamil_token(token: str) -> bool:
    word = token.lower().strip("'")
    if not word:
        return False
    if word in _ROMANIZED_TAMIL_LEXICON:
        return True
    if word in _COMMON_ENGLISH_WORDS or len(word) < 5:
        return False
    return bool(_ROMANIZED_TAMIL_SUFFIX.search(word))


def profile_language(text: str) -> LanguageProfile:
    """Return a diagnostic-only language profile for ``text``."""
    source = text or ""
    tamil_chars = 0
    latin_chars = 0
    other_chars = 0

    for ch in source:
        if _is_tamil_script_char(ch):
            tamil_chars += 1
        elif _is_latin_letter(ch):
            latin_chars += 1
        elif ch.isalpha():
            other_chars += 1

    total_script_chars = tamil_chars + latin_chars + other_chars
    latin_tokens = [m.group(0).lower() for m in _WORD_RE.finditer(source)]
    romanized = [token for token in latin_tokens if _is_romanized_tamil_token(token)]
    latin_token_count = len(latin_tokens)
    romanized_ratio = (
        len(romanized) / latin_token_count if latin_token_count else 0.0
    )

    common = {
        "diagnostic_only": True,
        "tamil_script_chars": tamil_chars,
        "latin_script_chars": latin_chars,
        "other_script_chars": other_chars,
        "latin_token_count": latin_token_count,
        "romanized_tamil_tokens": romanized,
        "romanized_tamil_token_ratio": round(romanized_ratio, 4),
    }

    if total_script_chars == 0:
        return LanguageProfile(
            label=LanguageLabel.UNKNOWN,
            confidence=1.0,
            reasons=["No alphabetic script characters were found."],
            **common,
        )

    tamil_ratio = tamil_chars / total_script_chars
    latin_ratio = latin_chars / total_script_chars
    other_ratio = other_chars / total_script_chars

    # A non-Tamil/non-Latin script that clearly dominates is outside this
    # profiler's supported labels.
    if other_chars > max(tamil_chars, latin_chars) or other_ratio > 0.5:
        return LanguageProfile(
            label=LanguageLabel.UNKNOWN,
            confidence=0.8,
            reasons=[
                f"Dominant script is outside Tamil/Latin coverage "
                f"(other_script_chars={other_chars}, total={total_script_chars})."
            ],
            **common,
        )

    if tamil_chars > 0 and latin_chars > 0:
        if tamil_chars >= 2 and latin_chars >= 2:
            confidence = 0.5 + min(0.5, 1.5 * min(tamil_ratio, latin_ratio))
            return LanguageProfile(
                label=LanguageLabel.MIXED_TAMIL_ENGLISH,
                confidence=round(min(1.0, confidence), 3),
                reasons=[
                    f"Both Tamil script ({tamil_chars} chars) and Latin script "
                    f"({latin_chars} chars) are present."
                ],
                **common,
            )
        if tamil_ratio >= latin_ratio:
            return LanguageProfile(
                label=LanguageLabel.TAMIL,
                confidence=round(max(0.5, tamil_ratio), 3),
                reasons=[
                    "Predominantly Tamil script with only a minimal Latin-script fragment."
                ],
                **common,
            )

    if tamil_chars > 0 and (latin_chars == 0 or tamil_ratio >= 0.5):
        return LanguageProfile(
            label=LanguageLabel.TAMIL,
            confidence=round(min(1.0, max(0.5, tamil_ratio)), 3),
            reasons=[
                f"Tamil script dominates ({tamil_chars} Tamil script chars; "
                f"{latin_chars} Latin chars)."
            ],
            **common,
        )

    if latin_chars > 0:
        tanglish_by_ratio = romanized_ratio >= 0.30 and len(romanized) >= 1
        tanglish_by_count = romanized_ratio >= 0.15 and len(romanized) >= 2
        if tanglish_by_ratio or tanglish_by_count:
            confidence = min(1.0, 0.5 + max(romanized_ratio, 0.5 * len(romanized)))
            return LanguageProfile(
                label=LanguageLabel.TANGLISH,
                confidence=round(confidence, 3),
                reasons=[
                    f"{len(romanized)} of {latin_token_count} Latin-script tokens "
                    f"match the romanized-Tamil marker set (ratio={romanized_ratio:.2f}): "
                    f"{', '.join(romanized[:8])}."
                ],
                **common,
            )
        return LanguageProfile(
            label=LanguageLabel.ENGLISH,
            confidence=round(max(0.3, 1.0 - 2.0 * romanized_ratio), 3),
            reasons=[
                f"Latin script dominates ({latin_chars} chars) with too few "
                f"romanized-Tamil markers ({len(romanized)}/{latin_token_count})."
            ],
            **common,
        )

    return LanguageProfile(
        label=LanguageLabel.UNKNOWN,
        confidence=0.5,
        reasons=["No supported language decision could be made."],
        **common,
    )


def language_profile_summary(profile: LanguageProfile) -> Tuple[str, float]:
    """Convenience accessor returning ``(label_value, confidence)``."""
    return profile.label.value, profile.confidence
