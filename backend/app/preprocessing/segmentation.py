"""
Evidence-preserving segmentation and unified preprocessing entrypoint.
Splits text into sentence/line/clause segments carrying exact offsets back to the
raw original string, language tag, and optional Tanglish canonical auxiliary view.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.preprocessing.lang_id import detect_language_profile, identify_segment_language
from app.preprocessing.tanglish import build_canonical_view
from app.preprocessing.unicode_norm import NormalizedText, normalize_with_offsets

# Split on newlines or sentence terminators while keeping track of exact spans
_SEGMENT_SPLIT_RE = re.compile(r"[^\n.!?;।]+(?:[.!?;।]+)?")


@dataclass
class PreprocessedSegment:
    index: int
    original_text: str
    normalized_text: str
    canonical_text: str
    char_start: int
    char_end: int
    language: str
    lang_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessedDocument:
    original_text: str
    normalized: NormalizedText
    language_profile: Dict[str, Any]
    segments: List[PreprocessedSegment]


def segment_with_offsets(text: str) -> List[PreprocessedSegment]:
    """
    Split text into non-empty segments preserving exact character offsets in `text`.
    Every segment retains original_text, normalized_text, canonical_text, and language tag.
    """
    segments: List[PreprocessedSegment] = []
    if not text:
        return segments

    idx = 0
    for m in _SEGMENT_SPLIT_RE.finditer(text):
        raw = m.group(0)
        stripped = raw.strip()
        if not stripped:
            continue
        lead_ws = len(raw) - len(raw.lstrip())
        trail_ws = len(raw) - len(raw.rstrip())
        char_start = m.start() + lead_ws
        char_end = m.end() - trail_ws

        norm = normalize_with_offsets(stripped, collapse_whitespace=True)
        lang_tag, lang_meta = identify_segment_language(stripped)
        canonical = build_canonical_view(norm.normalized) if lang_tag.value in ("tanglish", "mixed_ta_en") else norm.normalized

        segments.append(
            PreprocessedSegment(
                index=idx,
                original_text=stripped,
                normalized_text=norm.normalized,
                canonical_text=canonical,
                char_start=char_start,
                char_end=char_end,
                language=lang_tag.value,
                lang_meta=lang_meta,
            )
        )
        idx += 1

    return segments


def preprocess_text(text: str) -> PreprocessedDocument:
    """
    Run full evidence-preserving preprocessing pipeline:
    1. Unicode normalization (NFC + invisible char stripping in matching view ONLY)
    2. Document-level language profile
    3. Segment-level language ID and Tanglish canonical auxiliary view
    """
    normalized = normalize_with_offsets(text, collapse_whitespace=True)
    lang_profile = detect_language_profile(text)
    segments = segment_with_offsets(text)
    return PreprocessedDocument(
        original_text=text,
        normalized=normalized,
        language_profile=lang_profile,
        segments=segments,
    )

