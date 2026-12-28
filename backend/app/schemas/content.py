"""
Evidence-preserving content schemas for Stage 1.

All offsets are Python Unicode code point offsets, start-inclusive and
end-exclusive. Normalized analysis text is always stored separately from the
original extracted text, with an offset map back to the original.
"""
from __future__ import annotations

import enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


# ─── Segment / provenance enums ───────────────────────────────────────────────

class SegmentType(str, enum.Enum):
    VISIBLE_TEXT = "visible_text"
    HIDDEN_HTML = "hidden_html"
    HTML_COMMENT = "html_comment"
    PDF_TEXT = "pdf_text"
    DOCX_TEXT = "docx_text"
    OCR_TEXT = "ocr_text"


class LanguageLabel(str, enum.Enum):
    ENGLISH = "english"
    TAMIL = "tamil"
    TANGLISH = "tanglish"
    MIXED_TAMIL_ENGLISH = "mixed_tamil_english"
    UNKNOWN = "unknown"


# ─── Geometry / source locations ──────────────────────────────────────────────

class BoundingBox(BaseModel):
    """Axis-aligned bounding box in source coordinates (PDF points or pixels)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def from_values(cls, values: Any) -> Optional["BoundingBox"]:
        """Build from a 4-item iterable; return None for malformed values."""
        try:
            x0, y0, x1, y1 = (float(v) for v in values)
        except (TypeError, ValueError):
            return None
        return cls(x0=x0, y0=y0, x1=x1, y1=y1)


class SourceLocation(BaseModel):
    """Format-specific source location for a segment.

    Only fields relevant to the segment's format are populated. ``details`` is
    reserved for small, JSON-serializable format-specific metadata.
    """

    kind: str
    page: Optional[int] = None
    bbox: Optional[BoundingBox] = None
    tag: Optional[str] = None
    selector: Optional[str] = None
    paragraph_index: Optional[int] = None
    run_index: Optional[int] = None
    table_index: Optional[int] = None
    row_index: Optional[int] = None
    column_index: Optional[int] = None
    cell_paragraph_index: Optional[int] = None
    details: Dict[str, Any] = Field(default_factory=dict)


# ─── Normalization offset map ──────────────────────────────────────────────────

class OffsetMap(BaseModel):
    """Character-level map from normalized analysis text to original text.

    For every normalized character ``i``:
      * ``source_starts[i]`` is the start offset of its source span.
      * ``source_ends[i]`` is the exclusive end offset of its source span.

    A normalized character can map to multiple source code points (for example
    an NFKC ligature expansion maps one normalized character to one source
    character, while a collapsed whitespace character maps to a whole run of
    whitespace). Multiple normalized characters can also map to the same source
    code point when NFKC expands one source code point into several.
    """

    source_length: int = Field(ge=0)
    normalized_length: int = Field(ge=0)
    source_starts: List[int] = Field(default_factory=list)
    source_ends: List[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_map(self) -> "OffsetMap":
        if self.normalized_length != len(self.source_starts) or self.normalized_length != len(
            self.source_ends
        ):
            raise ValueError("normalized_length must equal the offset-map array lengths")
        previous_start = -1
        previous_end = -1
        for start, end in zip(self.source_starts, self.source_ends):
            if start < 0 or end < 0 or start > end or end > self.source_length:
                raise ValueError("offset-map entries must be ordered within source_length")
            if start < previous_start or end < previous_end:
                raise ValueError("offset-map entries must be monotonic")
            previous_start = start
            previous_end = end
        return self

    def normalized_to_source_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalized [start, end) span back to an original-text span.

        Empty spans return an insertion point in the original text. For a
        non-empty span, the returned original span covers every source code
        point that contributed to the normalized characters in the span.
        """
        if start < 0 or end < start or end > self.normalized_length:
            raise ValueError("normalized span out of range")
        if start == end:
            if start < self.normalized_length:
                point = self.source_starts[start]
            else:
                point = self.source_length if self.source_starts else 0
            return point, point
        return self.source_starts[start], self.source_ends[end - 1]

    def source_to_normalized_span(self, start: int, end: int) -> tuple[int, int]:
        """Map an original [start, end) span to the overlapping normalized span.

        If the original span contributed no normalized characters (for example
        stripped leading/trailing whitespace), an empty insertion span is
        returned at the nearest normalized position.
        """
        if start < 0 or end < start or end > self.source_length:
            raise ValueError("source span out of range")
        if start == end:
            for i, source_end in enumerate(self.source_ends):
                if source_end > start:
                    return i, i
            return self.normalized_length, self.normalized_length

        first: Optional[int] = None
        last: Optional[int] = None
        for i, (source_start, source_end) in enumerate(
            zip(self.source_starts, self.source_ends)
        ):
            if source_end > start and source_start < end:
                if first is None:
                    first = i
                last = i + 1
        if first is None or last is None:
            for i, source_start in enumerate(self.source_starts):
                if source_start >= end:
                    return i, i
            return self.normalized_length, self.normalized_length
        return first, last


# ─── OCR tokens ────────────────────────────────────────────────────────────────

class OcrToken(BaseModel):
    """One OCR token, retained regardless of confidence."""

    text: str
    start: int = Field(ge=0)  # offset in the owning segment's original text
    end: int = Field(ge=0)
    confidence: Optional[float] = None  # raw Tesseract confidence (0-100; -1 preserved)
    bbox: Optional[BoundingBox] = None
    page_num: Optional[int] = None
    block_num: Optional[int] = None
    par_num: Optional[int] = None
    line_num: Optional[int] = None
    word_num: Optional[int] = None

    @model_validator(mode="after")
    def _validate_span(self) -> "OcrToken":
        if self.end < self.start:
            raise ValueError("OCR token end must be >= start")
        return self


# ─── Language profile ──────────────────────────────────────────────────────────

class LanguageProfile(BaseModel):
    """Diagnostic language profile.

    This is heuristic, experimental metadata. It is never a malicious-content
    gate and must not enable or disable any detector.
    """

    label: LanguageLabel = LanguageLabel.UNKNOWN
    diagnostic_only: bool = True
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    tamil_script_chars: int = 0
    latin_script_chars: int = 0
    other_script_chars: int = 0
    latin_token_count: int = 0
    romanized_tamil_tokens: List[str] = Field(default_factory=list)
    romanized_tamil_token_ratio: float = 0.0
    reasons: List[str] = Field(default_factory=list)
    limitations: str = (
        "Diagnostic-only heuristic profile based on Unicode scripts and a "
        "romanized-Tamil lexicon. It is experimental, is not a calibrated "
        "language identifier, and must never be used as a malicious-content gate."
    )


# ─── Content segment ───────────────────────────────────────────────────────────

class ContentSegment(BaseModel):
    """One evidence-preserving unit of extracted content.

    ``text`` is the exact original extracted text for this segment.
    ``normalized_text`` is a separate analysis-only view; ``normalization_map``
    maps spans in ``normalized_text`` back to spans in ``text``.
    """

    segment_id: str
    segment_type: SegmentType
    text: str
    normalized_text: str = ""
    normalization_map: Optional[OffsetMap] = None
    is_visible: bool = True
    provenance: str
    source_location: Optional[SourceLocation] = None
    document_start: Optional[int] = None
    document_end: Optional[int] = None
    hidden_reasons: List[str] = Field(default_factory=list)
    bbox: Optional[BoundingBox] = None
    confidence: Optional[float] = None
    ocr_tokens: List[OcrToken] = Field(default_factory=list)
    language_profile: Optional[LanguageProfile] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_document_span(self) -> "ContentSegment":
        if (self.document_start is None) != (self.document_end is None):
            raise ValueError("document_start and document_end must be set together")
        if self.document_start is not None:
            if self.document_start < 0 or self.document_end < self.document_start:
                raise ValueError("invalid document span")
            if self.document_end - self.document_start != len(self.text):
                raise ValueError("document span length must equal segment text length")
        for token in self.ocr_tokens:
            if token.end > len(self.text):
                raise ValueError("OCR token span exceeds segment text length")
        return self


# ─── Evidence spans ────────────────────────────────────────────────────────────

class EvidenceSpan(BaseModel):
    """Exact evidence location tied to one source segment.

    ``start`` and ``end`` are offsets into ``ContentSegment.text`` (the original
    extracted text, never the normalized view). ``document_start`` and
    ``document_end`` are available only for segments that are part of the
    primary ``ExtractionResult.text`` stream.
    """

    segment_id: str
    segment_type: SegmentType
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    quote: str
    document_start: Optional[int] = None
    document_end: Optional[int] = None
    normalized_start: Optional[int] = None
    normalized_end: Optional[int] = None

    @model_validator(mode="after")
    def _validate_span(self) -> "EvidenceSpan":
        if self.end < self.start:
            raise ValueError("evidence end must be >= start")
        if len(self.quote) != self.end - self.start:
            raise ValueError("quote length must equal the evidence span length")
        if (self.document_start is None) != (self.document_end is None):
            raise ValueError("document_start and document_end must be set together")
        if self.document_start is not None:
            if self.document_end - self.document_start != self.end - self.start:
                raise ValueError("document evidence span length mismatch")
        return self
