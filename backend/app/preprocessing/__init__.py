"""
Evidence-preserving multilingual preprocessing package.
Supports English, Tamil script, Tanglish, and mixed Tamil-English text.
Language identification annotates segments and NEVER gates other detectors.
"""
from app.preprocessing.lang_id import detect_language_profile, identify_segment_language
from app.preprocessing.segmentation import PreprocessedSegment, preprocess_text, segment_with_offsets
from app.preprocessing.tanglish import (
    TANGLISH_LEXICON_CANONICAL,
    build_canonical_view,
    tanglish_signal_score,
)
from app.preprocessing.unicode_norm import NormalizedText, normalize_with_offsets

__all__ = [
    "NormalizedText",
    "normalize_with_offsets",
    "identify_segment_language",
    "detect_language_profile",
    "TANGLISH_LEXICON_CANONICAL",
    "build_canonical_view",
    "tanglish_signal_score",
    "PreprocessedSegment",
    "segment_with_offsets",
    "preprocess_text",
]

