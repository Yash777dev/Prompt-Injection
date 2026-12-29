"""
Evidence-preserving analysis utilities (Stage 1).

Normalization, diagnostic language profiling, segment construction, and
evidence localization live here, separate from extractors and detectors.
"""
from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    make_content_segment,
)
from app.analysis.evidence import (
    build_evidence_span,
    find_segment,
    first_span,
    locate_document_span,
    locate_in_segment_or_text,
    locate_text_in_segment,
)
from app.analysis.language import language_profile_summary, profile_language
from app.analysis.normalization import NormalizedText, normalize_with_offsets

__all__ = [
    "NormalizedText",
    "allocate_segment_id",
    "build_evidence_span",
    "finalize_extraction",
    "find_segment",
    "first_span",
    "language_profile_summary",
    "locate_document_span",
    "locate_in_segment_or_text",
    "locate_text_in_segment",
    "make_content_segment",
    "normalize_with_offsets",
    "profile_language",
]
