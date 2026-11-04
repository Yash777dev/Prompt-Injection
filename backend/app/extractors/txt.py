"""
Plain text extractor.
"""
from __future__ import annotations

from app.extractors.base import char_count, word_count
from app.schemas.models import ExtractionResult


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
        )

    return ExtractionResult(
        method="txt_decode",
        text=text,
        word_count=word_count(text),
        char_count=char_count(text),
        provenance="txt",
        formatting_signals={"encoding": "utf-8"},
    )
