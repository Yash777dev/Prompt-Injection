"""
Evidence-span construction and localization helpers.

Evidence always points into a ContentSegment's original ``text``. Document-level
spans can be resolved back to one or more source segments, including when a
match crosses a segment boundary (for example page separators in a PDF).
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from app.schemas.content import ContentSegment, EvidenceSpan, SegmentType
from app.schemas.models import ExtractionResult


def build_evidence_span(
    segment: ContentSegment,
    start: int,
    end: int,
) -> EvidenceSpan:
    """Create an exact evidence span within one segment's original text."""
    if start < 0 or end < start or end > len(segment.text):
        raise ValueError(
            f"Evidence span [{start}, {end}) is outside segment {segment.segment_id} "
            f"of length {len(segment.text)}"
        )
    quote = segment.text[start:end]

    document_start: Optional[int] = None
    document_end: Optional[int] = None
    if segment.document_start is not None and segment.document_end is not None:
        document_start = segment.document_start + start
        document_end = segment.document_start + end

    normalized_start: Optional[int] = None
    normalized_end: Optional[int] = None
    if segment.normalization_map is not None:
        normalized_start, normalized_end = segment.normalization_map.source_to_normalized_span(
            start, end
        )

    return EvidenceSpan(
        segment_id=segment.segment_id,
        segment_type=segment.segment_type,
        start=start,
        end=end,
        quote=quote,
        document_start=document_start,
        document_end=document_end,
        normalized_start=normalized_start,
        normalized_end=normalized_end,
    )


def find_segment(extraction: ExtractionResult, segment_id: Optional[str]) -> Optional[ContentSegment]:
    """Return the segment with ``segment_id`` from an extraction, if present."""
    if not segment_id:
        return None
    for segment in extraction.segments:
        if segment.segment_id == segment_id:
            return segment
    return None


def locate_document_span(
    extraction: ExtractionResult,
    start: int,
    end: int,
    *,
    segment_types: Optional[Iterable[SegmentType]] = None,
) -> List[EvidenceSpan]:
    """Resolve a span in ``ExtractionResult.text`` to exact segment evidence spans.

    The returned list is ordered by document position and contains only the
    portions of the span covered by segments. Legacy extraction objects built
    without segments return an empty list.
    """
    if start < 0 or end < start:
        raise ValueError("invalid document span")
    if end == start:
        return []
    allowed = set(segment_types) if segment_types is not None else None
    spans: List[EvidenceSpan] = []

    for segment in extraction.segments:
        if allowed is not None and segment.segment_type not in allowed:
            continue
        if segment.document_start is None or segment.document_end is None:
            continue
        overlap_start = max(start, segment.document_start)
        overlap_end = min(end, segment.document_end)
        if overlap_start >= overlap_end:
            continue
        spans.append(
            build_evidence_span(
                segment,
                overlap_start - segment.document_start,
                overlap_end - segment.document_start,
            )
        )
    return spans


def locate_text_in_segment(
    segment: ContentSegment,
    text: str,
    *,
    start_hint: int = 0,
) -> Optional[EvidenceSpan]:
    """Locate an exact text occurrence inside a segment and return its span."""
    if not text:
        return None
    hint = max(0, min(start_hint, len(segment.text)))
    index = segment.text.find(text, hint)
    if index < 0:
        index = segment.text.find(text)
    if index < 0:
        return None
    return build_evidence_span(segment, index, index + len(text))


def locate_in_segment_or_text(
    segment: Optional[ContentSegment],
    start: Optional[int],
    end: Optional[int],
    fallback_text: Optional[str] = None,
) -> Optional[EvidenceSpan]:
    """Build evidence from known segment offsets, or fall back to locating text."""
    if segment is None:
        return None
    if (
        start is not None
        and end is not None
        and 0 <= start <= end <= len(segment.text)
        and end > start
    ):
        return build_evidence_span(segment, start, end)
    if fallback_text:
        return locate_text_in_segment(segment, fallback_text)
    if len(segment.text) > 0:
        return build_evidence_span(segment, 0, len(segment.text))
    return None


def first_span(spans: Sequence[EvidenceSpan]) -> Optional[EvidenceSpan]:
    """Return the primary (first) evidence span, if any."""
    return spans[0] if spans else None
