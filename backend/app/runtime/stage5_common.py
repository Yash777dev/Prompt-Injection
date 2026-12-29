"""Shared, additive helpers for Stage 5 Milestone 3 detectors.

The helpers in this module preserve the Stage 1/Stage 5 evidence conventions:

* regex/context analysis may run on the segment's normalized analysis text, but
  every emitted ``EvidenceSpan`` indexes the segment's original ``text`` and
  quotes an exact slice of that original text;
* document/segment provenance is carried into structured ``LinkedEvidence``;
* malformed inputs are skipped or reported safely instead of raising into
  existing analysis callers.

Nothing here modifies the frozen Stage 4 semantic package or the Milestone 2
semantic detector.
"""
from __future__ import annotations

import enum
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.analysis.evidence import build_evidence_span
from app.analysis.normalization import normalize_with_offsets
from app.schemas.content import (
    ContentSegment,
    EvidenceSpan,
    OffsetMap,
    SegmentType,
)
from app.schemas.models import ExtractionResult, SupportStatus
from app.schemas.stage5 import (
    EvidenceProvenance,
    EvidenceRole,
    LinkedEvidence,
)


class Stage5DetectionState(str, enum.Enum):
    """Outcome of one standalone Stage 5 Milestone 3 detection call."""

    COMPLETED = "completed"
    DISABLED = "disabled"
    INVALID_INPUT = "invalid_input"


class Stage5Document(BaseModel):
    """One document passed to a Stage 5 multi-document detector.

    ``document_id`` is required so every linked evidence item has stable,
    explainable cross-document provenance. ``filename`` is optional metadata.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    filename: Optional[str] = None
    segments: List[ContentSegment] = Field(default_factory=list)

    @classmethod
    def from_extraction(
        cls,
        document_id: str,
        extraction: ExtractionResult,
        *,
        filename: Optional[str] = None,
    ) -> "Stage5Document":
        return cls(
            document_id=document_id,
            filename=filename,
            segments=list(extraction.segments),
        )


@dataclass(frozen=True)
class NormalizedSegmentView:
    """Normalized analysis text and its exact offset map for one segment."""

    text: str
    offset_map: OffsetMap
    used_fallback: bool


def prepare_normalized_view(segment: ContentSegment) -> NormalizedSegmentView:
    """Use a segment's normalized view when valid, else normalize safely.

    The segment object is never mutated. If ``normalized_text`` or
    ``normalization_map`` is absent/stale, ``normalize_with_offsets`` produces a
    deterministic fallback view whose map still points back to the original
    segment text.
    """
    text = segment.text
    normalized = segment.normalized_text
    offset_map = segment.normalization_map
    if (
        isinstance(normalized, str)
        and normalized != ""
        and offset_map is not None
        and offset_map.source_length == len(text)
        and offset_map.normalized_length == len(normalized)
        and len(offset_map.source_starts) == len(normalized)
        and len(offset_map.source_ends) == len(normalized)
    ):
        return NormalizedSegmentView(
            text=normalized,
            offset_map=offset_map,
            used_fallback=False,
        )
    fallback = normalize_with_offsets(text)
    return NormalizedSegmentView(
        text=fallback.text,
        offset_map=fallback.offset_map,
        used_fallback=True,
    )


def coerce_segment(item: Any) -> Tuple[Optional[ContentSegment], Optional[str]]:
    """Coerce one segment-like input, returning ``(segment, raw_segment_id)``."""
    if isinstance(item, ContentSegment):
        return item, item.segment_id
    if isinstance(item, dict):
        raw_id = item.get("segment_id")
        segment_id = raw_id if isinstance(raw_id, str) else None
        try:
            return ContentSegment.model_validate(item), segment_id
        except Exception:  # noqa: BLE001 - malformed input is skipped safely
            return None, segment_id
    raw_id = getattr(item, "segment_id", None)
    segment_id = raw_id if isinstance(raw_id, str) else None
    return None, segment_id


def safe_build_evidence_span(
    segment: ContentSegment, start: int, end: int
) -> Optional[EvidenceSpan]:
    """Build an exact original-text span, returning ``None`` when invalid.

    The quote is always ``segment.text[start:end]``. ``document_start`` and
    ``document_end`` are populated only when the segment belongs to the primary
    document stream and the segment span is intact.
    """
    if start < 0 or end < start or end > len(segment.text) or end == start:
        return None
    offset_map = segment.normalization_map
    if offset_map is None or offset_map.source_length == len(segment.text):
        try:
            return build_evidence_span(segment, start, end)
        except (TypeError, ValueError):
            pass
    quote = segment.text[start:end]
    document_start: Optional[int] = None
    document_end: Optional[int] = None
    if (
        segment.document_start is not None
        and segment.document_end is not None
        and segment.document_end - segment.document_start == len(segment.text)
    ):
        document_start = segment.document_start + start
        document_end = segment.document_start + end
    return EvidenceSpan(
        segment_id=segment.segment_id,
        segment_type=segment.segment_type,
        start=start,
        end=end,
        quote=quote,
        document_start=document_start,
        document_end=document_end,
        normalized_start=None,
        normalized_end=None,
    )


def map_normalized_span(
    segment: ContentSegment,
    view: NormalizedSegmentView,
    normalized_start: int,
    normalized_end: int,
) -> Optional[EvidenceSpan]:
    """Map a normalized span to original text and build its evidence span."""
    if normalized_start < 0 or normalized_end <= normalized_start:
        return None
    if normalized_end > view.offset_map.normalized_length:
        return None
    try:
        source_start, source_end = view.offset_map.normalized_to_source_span(
            normalized_start, normalized_end
        )
    except (TypeError, ValueError):
        return None
    if not (0 <= source_start < source_end <= len(segment.text)):
        return None
    return safe_build_evidence_span(segment, int(source_start), int(source_end))


def describe_location(segment: ContentSegment, start: int, end: int) -> str:
    """Human-readable, deterministic location for a segment evidence span."""
    source_location = segment.source_location
    parts: List[str] = []
    if source_location is not None:
        if source_location.kind:
            parts.append(source_location.kind)
        if source_location.page is not None:
            parts.append(f"page {source_location.page}")
        if source_location.tag:
            parts.append(f"<{source_location.tag}>")
        if source_location.selector:
            parts.append(source_location.selector)
        if source_location.paragraph_index is not None:
            parts.append(f"paragraph {source_location.paragraph_index}")
        if source_location.run_index is not None:
            parts.append(f"run {source_location.run_index}")
        if source_location.table_index is not None:
            parts.append(f"table {source_location.table_index}")
        if source_location.row_index is not None:
            parts.append(f"row {source_location.row_index}")
        if source_location.column_index is not None:
            parts.append(f"column {source_location.column_index}")
        if source_location.bbox is not None:
            bbox = source_location.bbox
            parts.append(
                f"bbox({bbox.x0},{bbox.y0},{bbox.x1},{bbox.y1})"
            )
    parts.append(f"segment {segment.segment_id} chars {start}-{end}")
    return "; ".join(parts)


def source_location_dict(segment: ContentSegment) -> Optional[Dict[str, Any]]:
    if segment.source_location is None:
        return None
    try:
        return segment.source_location.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - diagnostics must never break detection
        return None


def visibility_indicators(segment: ContentSegment) -> Dict[str, Any]:
    indicators: Dict[str, Any] = {
        "segment_type": segment.segment_type.value,
        "is_visible": bool(segment.is_visible),
        "hidden_reasons": list(segment.hidden_reasons),
        "provenance": segment.provenance,
    }
    if segment.ocr_tokens:
        indicators["ocr_token_count"] = len(segment.ocr_tokens)
    if segment.confidence is not None:
        indicators["ocr_confidence"] = segment.confidence
    return indicators


def build_linked_evidence(
    *,
    document_id: str,
    filename: Optional[str],
    segment: ContentSegment,
    span: EvidenceSpan,
    role: EvidenceRole,
    rationale: Optional[str],
) -> LinkedEvidence:
    """Create structured linked evidence preserving document/segment provenance."""
    return LinkedEvidence(
        provenance=EvidenceProvenance(
            document_id=document_id,
            filename=filename,
            segment_id=segment.segment_id,
            segment_type=segment.segment_type,
            location=describe_location(segment, span.start, span.end),
            source_location=segment.source_location,
        ),
        evidence_span=span,
        role=role,
        rationale=rationale,
    )


def skipped_segment_entry(
    *,
    document_id: Optional[str],
    segment_id: Optional[str],
    segment_type: Optional[SegmentType],
    reason: str,
    source_start: int = 0,
    source_end: int = 0,
) -> Dict[str, Any]:
    return {
        "document_id": document_id,
        "segment_id": segment_id,
        "segment_type": segment_type.value if segment_type is not None else None,
        "reason": reason,
        "source_start": int(source_start),
        "source_end": int(source_end),
        "character_count": int(max(0, source_end - source_start)),
    }


def stable_finding_id(prefix: str, parts: List[str]) -> str:
    """Deterministic finding ID from stable string components."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:32]}"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_support_status() -> SupportStatus:
    return SupportStatus.TESTED


__all__ = [
    "NormalizedSegmentView",
    "Stage5DetectionState",
    "Stage5Document",
    "build_linked_evidence",
    "coerce_segment",
    "default_support_status",
    "describe_location",
    "map_normalized_span",
    "prepare_normalized_view",
    "safe_build_evidence_span",
    "skipped_segment_entry",
    "source_location_dict",
    "stable_finding_id",
    "text_sha256",
    "visibility_indicators",
]
