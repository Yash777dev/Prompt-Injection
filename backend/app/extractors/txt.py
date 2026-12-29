"""
Plain text extractor.
"""
from __future__ import annotations

from app.analysis.content import (
    finalize_extraction,
    make_content_segment,
    set_extracted_or_no_text_status,
)
from app.extractors.base import char_count, word_count
from app.schemas.content import SegmentType, SourceLocation
from app.schemas.models import ExtractionResult, ExtractionStatus


def extract_txt(content: bytes) -> ExtractionResult:
    """Extract text from raw TXT bytes using safe UTF-8 decoding with fallback."""
    try:
        text = content.decode("utf-8", errors="replace")
    except Exception as e:
        return ExtractionResult(
            method="txt_decode",
            text="",
            warnings=[f"Decode error: {e}"],
            provenance="txt",
            extraction_status=ExtractionStatus.FAILED,
        )

    result = ExtractionResult(
        method="txt_decode",
        text=text,
        word_count=word_count(text),
        char_count=char_count(text),
        provenance="txt",
        formatting_signals={"encoding": "utf-8"},
    )

    segments = []
    if text:
        segments.append(
            make_content_segment(
                segment_type=SegmentType.VISIBLE_TEXT,
                segment_id="seg-0001",
                text=text,
                provenance="txt_decode",
                is_visible=True,
                source_location=SourceLocation(kind="plain_text"),
                document_start=0,
                document_end=len(text),
            )
        )

    finalize_extraction(result, segments)
    return set_extracted_or_no_text_status(result)
