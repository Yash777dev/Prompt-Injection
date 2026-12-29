"""
Helpers for creating evidence-preserving content segments and finalizing an
ExtractionResult with normalized text, offset maps, and language profiles.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence

from app.analysis.language import profile_language
from app.analysis.normalization import normalize_with_offsets
from app.schemas.content import (
    BoundingBox,
    ContentSegment,
    OcrToken,
    SegmentType,
    SourceLocation,
)
from app.schemas.models import ExtractionResult, ExtractionStatus


def allocate_segment_id(existing_segments: Sequence[ContentSegment]) -> str:
    """Return the next deterministic extraction-local segment identifier."""
    return f"seg-{len(existing_segments) + 1:04d}"


def make_content_segment(
    *,
    segment_type: SegmentType,
    text: str,
    provenance: str,
    segment_id: Optional[str] = None,
    is_visible: bool = True,
    source_location: Optional[SourceLocation] = None,
    document_start: Optional[int] = None,
    document_end: Optional[int] = None,
    hidden_reasons: Optional[List[str]] = None,
    bbox: Optional[BoundingBox] = None,
    confidence: Optional[float] = None,
    ocr_tokens: Optional[List[OcrToken]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ContentSegment:
    """Build a ContentSegment with normalization/offset mapping and language profile."""
    normalized = normalize_with_offsets(text)
    return ContentSegment(
        segment_id=segment_id or f"seg-{uuid.uuid4().hex[:12]}",
        segment_type=segment_type,
        text=text,
        normalized_text=normalized.text,
        normalization_map=normalized.offset_map,
        is_visible=is_visible,
        provenance=provenance,
        source_location=source_location,
        document_start=document_start,
        document_end=document_end,
        hidden_reasons=list(hidden_reasons or []),
        bbox=bbox,
        confidence=confidence,
        ocr_tokens=list(ocr_tokens or []),
        language_profile=profile_language(text),
        metadata=dict(metadata or {}),
    )


# Extraction methods that represent a completed text-extraction pass. Malformed
# or unavailable formats keep their legacy error methods and warning handling.
SUCCESSFUL_TEXT_EXTRACTION_METHODS = frozenset(
    {
        "txt_decode",
        "pdf_pymupdf",
        "docx_python_docx",
        "html_beautifulsoup",
        "html_fallback",
    }
)

NO_EXTRACTABLE_TEXT_WARNING = (
    "No extractable text was found in this document; its contents could not be verified."
)


def has_extractable_text(result: ExtractionResult) -> bool:
    """Return True when any extracted text or evidence segment is non-whitespace.

    Hidden-only HTML pages can have empty visible ``text`` while still carrying
    concealed segments, so segments are included in the check.
    """
    if (result.text or "").strip():
        return True
    return any((segment.text or "").strip() for segment in result.segments)


def set_extracted_or_no_text_status(result: ExtractionResult) -> ExtractionResult:
    """Set status for a successful extraction based on extracted content."""
    result.extraction_status = (
        ExtractionStatus.EXTRACTED
        if has_extractable_text(result)
        else ExtractionStatus.NO_TEXT
    )
    return result


# Extraction statuses that mean content was not verified as text-extracted.
UNVERIFIED_EXTRACTION_STATUSES = frozenset(
    {
        ExtractionStatus.FAILED,
        ExtractionStatus.ENCRYPTED,
        ExtractionStatus.UNAVAILABLE,
        ExtractionStatus.UNSUPPORTED,
    }
)


def flag_no_extractable_text(result: ExtractionResult) -> bool:
    """Fail closed on a successful text extraction that yielded no content.

    Adds a stable warning so single-document and multi-document responses do
    not present an empty extraction as a clean result. Returns True when the
    warning applies.
    """
    if result.method not in SUCCESSFUL_TEXT_EXTRACTION_METHODS:
        return False
    if has_extractable_text(result):
        return False
    if result.extraction_status == ExtractionStatus.EXTRACTED:
        result.extraction_status = ExtractionStatus.NO_TEXT
    if NO_EXTRACTABLE_TEXT_WARNING not in result.warnings:
        result.warnings.append(NO_EXTRACTABLE_TEXT_WARNING)
    return True


def finalize_extraction(
    result: ExtractionResult,
    segments: List[ContentSegment],
) -> ExtractionResult:
    """Attach segments and separately normalized analysis metadata to a result.

    Validates that every segment claiming a document span is an exact slice of
    the primary extracted text. This keeps original evidence offsets and the
    document-level analysis view from silently drifting apart.
    """
    seen_ids: set[str] = set()
    for segment in segments:
        if segment.segment_id in seen_ids:
            raise ValueError(f"Duplicate segment id: {segment.segment_id}")
        seen_ids.add(segment.segment_id)
        if segment.document_start is not None and segment.document_end is not None:
            actual = result.text[segment.document_start : segment.document_end]
            if actual != segment.text:
                raise ValueError(
                    f"Segment {segment.segment_id} document span does not match "
                    "the original extracted text"
                )

    normalized = normalize_with_offsets(result.text)
    result.segments = list(segments)
    result.normalized_text = normalized.text
    result.normalization_map = normalized.offset_map
    result.language_profile = profile_language(result.text)
    return result
