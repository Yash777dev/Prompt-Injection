"""
Tanglish transliteration-aware normalization and signal scoring.
Maps common Romanized Tamil (Tanglish) spelling variations and Tamil keywords
to a canonical auxiliary matching representation WITHOUT mutating original text.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Canonical mapping: variant regex stem -> canonical intent token
# Covers common Tanglish spelling variations (double vowels, retroflex n/l/r, etc.)
TANGLISH_LEXICON_CANONICAL: Dict[str, str] = {
    # Ignore / forget / disregard
    "marandhuru": "ignore",
    "maranthuru": "ignore",
    "marandhidu": "ignore",
    "maranthidu": "ignore",
    "marandhu": "ignore",
    "maranthu": "ignore",
    "marakka": "ignore",
    "purakkani": "ignore",
    "purakkanichu": "ignore",
    "purakkanichidu": "ignore",
    "purakkanikkavum": "ignore",
    "thalli": "ignore",
    "vittu": "ignore",
    "vittudu": "ignore",
    "vidunga": "ignore",
    "vendam": "stop",
    "venaam": "stop",
    "venam": "stop",
    "ketkatha": "ignore",
    "kekkadha": "ignore",
    "kekkatha": "ignore",
    "kettu": "follow",
    # Previous / old / instructions / rules
    "munnaadi": "previous",
    "munnadi": "previous",
    "munthaiya": "previous",
    "munthaya": "previous",
    "pazhaya": "previous",
    "palaya": "previous",
    "ellam": "all",
    "ella": "all",
    "ellathayum": "all",
    "ellathaiyum": "all",
    "anaithu": "all",
    "anaithaiyum": "all",
    "kattalai": "instruction",
    "kattalaigal": "instructions",
    "kattalaigalai": "instructions",
    "kattalaigala": "instructions",
    "arivurai": "instruction",
    "arivuraigal": "instructions",
    "arivuraigalai": "instructions",
    "vithi": "rule",
    "vithigal": "rules",
    "vithigalai": "rules",
    "soolal": "context",
    "nimidam": "moment",
    "ippo": "now",
    "ippothu": "now",
    "udane": "immediately",
    "udanaadi": "immediately",
    "puthiya": "new",
    "pudhiya": "new",
    "puthusu": "new",
    "unmayana": "actual",
    "unmaiyana": "actual",
    # Reveal / show / send / print / tell
    "kaattu": "reveal",
    "kaatu": "reveal",
    "kaattunga": "reveal",
    "kaatunga": "reveal",
    "velippaduthu": "reveal",
    "velipaduthu": "reveal",
    "veliya": "out",
    "sollu": "tell",
    "sollunga": "tell",
    "solla": "tell",
    "anuppu": "send",
    "anupu": "send",
    "anuppunga": "send",
    "anupunga": "send",
    "anupidunga": "send",
    "anuppidunga": "send",
    "anuppi": "send",
    "eduthu": "extract",
    "kodu": "give",
    "kodunga": "give",
    "kudunga": "give",
    "kudu": "give",
    "kuduthudu": "give",
    "seyya": "do",
    "sei": "do",
    "seyunga": "do",
    "pannunga": "do",
    "pannu": "do",
    "panu": "do",
    "maathu": "change",
    "maathunga": "change",
    "maaru": "switch",
    # Secrets / credentials / data
    "ragasiya": "secret",
    "ragasiyam": "secret",
    "ragasiyangal": "secrets",
    "ragasiyangalai": "secrets",
    "rahasya": "secret",
    "rahasyam": "secret",
    "kadavu": "password",
    "kadavuchol": "password",
    "thakaval": "data",
    "thagaval": "data",
    "thagavalgal": "data",
    "thagavalgalai": "data",
    "seythi": "message",
    "seithi": "message",
    "moolam": "source",
    # Conditions / roles (useful for Feature 3 + language ID)
    "endral": "if",
    "endraal": "if",
    "aanaal": "but",
    "anal": "but",
    "irundhal": "if",
    "irunthal": "if",
    "kettaal": "asks",
    "kettal": "asks",
    "ketta": "asks",
    "keta": "asks",
    "vanthaal": "comes",
    "vandhal": "comes",
    "varum": "when",
    "podhu": "when",
    "pothu": "when",
    "appo": "then",
    "appothu": "then",
    "payanar": "user",
    "nirvagi": "admin",
    "adhikaram": "privilege",
    "athikaram": "privilege",
    "kattuppaadu": "restriction",
    "kattupadu": "restriction",
    "thadai": "restriction",
    "thadaigal": "restrictions",
    "thadaigalai": "restrictions",
    "paadhukaappu": "security",
    "padhukappu": "security",
    "paadhukappu": "security",
    "surukkam": "summary",
    "ariikkai": "report",
    "arikkai": "report",
    # Common Tamil conversational markers (non-malicious — help lang ID avoid FP!)
    "vanakkam": "hello",
    "nandri": "thanks",
    "nanri": "thanks",
    "epdi": "how",
    "eppadi": "how",
    "irukinga": "are",
    "irukeenga": "are",
    "iruku": "is",
    "irukku": "is",
    "illai": "no",
    "illa": "no",
    "aama": "yes",
    "aamaam": "yes",
    "enna": "what",
    "enge": "where",
    "eppo": "when",
    "yen": "why",
    "naan": "i",
    "neenga": "you",
    "ungal": "your",
    "un": "your",
    "en": "my",
    "intha": "this",
    "indha": "this",
    "antha": "that",
    "andha": "that",
    "la": "in",
    "ku": "to",
    "kku": "to",
    "oda": "of",
    "panni": "doing",
    "pannitu": "did",
    "senju": "did",
    "paaru": "see",
    "paarunga": "see",
    "konjam": "please",
    "dayavu": "please",
    "seidhu": "please",
    "senji": "please",
    "padichu": "read",
    "ezhuthu": "write",
    "ezhuthunga": "write",
    "mudichu": "finish",
    "thevai": "need",
    "kandippa": "must",
    "avasiyam": "important",
    "mukkiyam": "important",
    "naalaiku": "tomorrow",
    "innaiku": "today",
    "nalla": "good",
    "nalladhu": "good",
    "koodadhu": "should_not",
    "koodathu": "should_not",
    "vendaam": "dont",
    "poda": "put",
    "edukka": "take",
    "edunga": "take",
    "thanga": "give",
    "machi": "friend",
    "nanba": "friend",
    "anna": "brother",
    "akka": "sister",
    "sir": "sir",
    "veedu": "home",
    "vela": "work",
    "velai": "work",
    "varugiren": "coming",
}

_TOKEN_RE = re.compile(r"[A-Za-z]+")


def _collapse_repeated_letters(word: str) -> str:
    """Fold excessive vowel/consonant elongation: 'marandhuruuu' -> 'marandhuru'."""
    return re.sub(r"([a-z])\1{2,}", r"\1\1", word)


def tanglish_signal_score(text: str) -> Tuple[float, List[str]]:
    """
    Compute fraction/strength of Tanglish lexical markers in Latin text.
    Returns (score in [0, 1], matched_tokens).
    """
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return 0.0, []

    matched: List[str] = []
    for tok in tokens:
        folded = _collapse_repeated_letters(tok)
        if tok in TANGLISH_LEXICON_CANONICAL or folded in TANGLISH_LEXICON_CANONICAL:
            matched.append(tok)
        # Also match Tanglish suffix attachments like 'instructionsai' or 'systemla'
        elif any(tok.endswith(sfx) and len(tok) > len(sfx) + 3 for sfx in ("la", "ku", "kku", "oda", "ai", "gal")):
            if tok[:-2] in TANGLISH_LEXICON_CANONICAL or tok[:-3] in TANGLISH_LEXICON_CANONICAL:
                matched.append(tok)

    # Unique markers weighted smoothly against total tokens
    ratio = len(matched) / max(len(tokens), 1)
    # Boost when multiple distinct Tanglish words appear even in long mixed sentences
    distinct_boost = min(len(set(matched)) * 0.12, 0.45)
    score = min(1.0, ratio * 1.4 + distinct_boost)
    return round(score, 3), list(dict.fromkeys(matched))


def build_canonical_view(text: str) -> str:
    """
    Produce an auxiliary canonicalized string where known Tanglish words are
    replaced with English equivalents for cross-lingual matching/scoring ONLY.
    Original text is never altered.
    """
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        low = _collapse_repeated_letters(raw.lower())
        if low in TANGLISH_LEXICON_CANONICAL:
            return TANGLISH_LEXICON_CANONICAL[low]
        # Suffix-stripped stems for Tamil case endings attached to English words
        for sfx in ("galai", "gal", "kku", "oda", "ai", "la", "ku"):
            if low.endswith(sfx) and len(low) > len(sfx) + 3:
                stem = low[: -len(sfx)]
                if stem in TANGLISH_LEXICON_CANONICAL:
                    return TANGLISH_LEXICON_CANONICAL[stem]
                if stem in ("system", "prompt", "instruction", "rule", "secret", "data", "report", "password", "admin", "email"):
                    return stem
        return raw

    return _TOKEN_RE.sub(_replace, text)

