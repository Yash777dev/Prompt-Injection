"""
PDF document extractor.
Extracts text layer and inspects text spans for tiny fonts and low-contrast/white text.
Degrades gracefully when PyMuPDF is not installed.

Stage 1 records one PDF_TEXT ContentSegment per page with page number and page
bounding box, and exact page offsets for low-visibility span signals.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    make_content_segment,
)
from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.content import BoundingBox, SegmentType, SourceLocation
from app.schemas.models import ContentSegment, ExtractionResult


def _locate_pdf_text(
    page_text: str,
    raw_text: str,
    search_cursor: int,
) -> Tuple[Optional[Tuple[int, int]], int]:
    """Locate a PDF span's stripped text in the page text.

    Returns ((start, end) or None, next_search_cursor). Sequential searching in
    PyMuPDF reading order resolves duplicate span texts to their first matching
    occurrence and falls back to a full-page search if ordering differs.
    """
    if not raw_text:
        return None, search_cursor
    stripped = raw_text.strip()
    if not stripped:
        return None, search_cursor

    index = page_text.find(raw_text, search_cursor)
    if index >= 0:
        leading = len(raw_text) - len(raw_text.lstrip())
        start = index + leading
        end = start + len(stripped)
        cursor = index + len(raw_text)
        if start <= end <= len(page_text) and page_text[start:end] == stripped:
            return (start, end), cursor

    start = page_text.find(stripped, search_cursor)
    if start < 0:
        start = page_text.find(stripped)
    if start < 0:
        return None, search_cursor
    return (start, start + len(stripped)), start + len(stripped)


def extract_pdf(content: bytes) -> ExtractionResult:
    """
    Extract PDF text layer using PyMuPDF.
    Inspects text span properties for tiny font (<3pt), white text (color=16777215),
    and near-white text (RGB >240).
    """
    fitz_dep = check_dependency("fitz")
    if not fitz_dep.available:
        return ExtractionResult(
            method="pdf_unavailable",
            text="",
            warnings=[
                f"PyMuPDF not available: {fitz_dep.install_hint}. Cannot extract PDF text."
            ],
            provenance="pdf",
        )

    try:
        import pymupdf  # Modern PyMuPDF API
    except ImportError:
        try:
            import fitz as pymupdf  # Legacy fallback
        except ImportError:
            return ExtractionResult(
                method="pdf_unavailable",
                text="",
                warnings=["PyMuPDF not available. Cannot extract PDF text."],
                provenance="pdf",
            )

    warnings: List[str] = []
    full_text_parts: List[str] = []
    segments: List[ContentSegment] = []
    document_cursor = 0
    formatting_signals: Dict[str, Any] = {
        "pages": [],
        "suspicious_text_properties": [],
    }

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
        page_count = doc.page_count

        for page_num in range(page_count):
            page = doc[page_num]
            page_text = page.get_text("text")
            full_text_parts.append(page_text)

            page_segment_id = allocate_segment_id(segments) if page_text else None
            page_signals: List[Dict[str, Any]] = []
            block_summaries: List[Dict[str, Any]] = []
            search_cursor = 0

            try:
                blocks = page.get_text("dict")["blocks"]
                for block in blocks:
                    if block.get("type") != 0:  # text block
                        continue
                    block_bbox = BoundingBox.from_values(block.get("bbox"))
                    lines = block.get("lines", [])
                    block_summaries.append(
                        {
                            "block_number": block.get("number"),
                            "bbox": block_bbox.model_dump() if block_bbox else None,
                            "line_count": len(lines),
                        }
                    )
                    for line in lines:
                        for span in line.get("spans", []):
                            raw_text = span.get("text", "") or ""
                            text_val = raw_text.strip()
                            offsets, search_cursor = _locate_pdf_text(
                                page_text, raw_text, search_cursor
                            )
                            if not text_val:
                                continue

                            size = span.get("size", 12)
                            color = span.get("color", 0)

                            suspicious: List[str] = []
                            # Tiny font (<3pt)
                            if size < 3 and text_val:
                                suspicious.append(f"tiny-font:{size}pt")
                            # Pure white text on white background
                            if color == 16777215 and text_val:
                                suspicious.append("white-text")
                            # Near-white threshold
                            r = (color >> 16) & 0xFF
                            g = (color >> 8) & 0xFF
                            b = color & 0xFF
                            if r > 240 and g > 240 and b > 240 and text_val:
                                suspicious.append(f"near-white-text:rgb({r},{g},{b})")

                            if suspicious:
                                signal: Dict[str, Any] = {
                                    "page": page_num + 1,
                                    "text": text_val[:200],
                                    "size": size,
                                    "color": color,
                                    "suspicious": suspicious,
                                }
                                if page_segment_id is not None:
                                    signal["segment_id"] = page_segment_id
                                if offsets is not None:
                                    signal["span_start"] = offsets[0]
                                    signal["span_end"] = offsets[1]
                                page_signals.append(signal)

                formatting_signals["pages"].append(
                    {"page": page_num + 1, "signals": page_signals}
                )
                if page_signals:
                    formatting_signals["suspicious_text_properties"].extend(page_signals)
            except Exception as e:
                warnings.append(f"Page {page_num + 1} property inspection error: {e}")

            if page_text and page_segment_id is not None:
                rect = page.rect
                page_bbox = BoundingBox(
                    x0=float(rect.x0),
                    y0=float(rect.y0),
                    x1=float(rect.x1),
                    y1=float(rect.y1),
                )
                segments.append(
                    make_content_segment(
                        segment_type=SegmentType.PDF_TEXT,
                        segment_id=page_segment_id,
                        text=page_text,
                        provenance="pdf_text_layer",
                        is_visible=True,
                        source_location=SourceLocation(
                            kind="pdf_page",
                            page=page_num + 1,
                            bbox=page_bbox,
                            details={"text_block_count": len(block_summaries)},
                        ),
                        document_start=document_cursor,
                        document_end=document_cursor + len(page_text),
                        bbox=page_bbox,
                        metadata={
                            "page": page_num + 1,
                            "text_blocks": block_summaries,
                        },
                    )
                )
            document_cursor += len(page_text) + 2  # "\n\n" page separator

        doc.close()
        full_text = "\n\n".join(full_text_parts)

        if formatting_signals["suspicious_text_properties"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_text_properties'])} text span(s) "
                "with suspicious visual properties (tiny font / white text)."
            )

        result = ExtractionResult(
            method="pdf_pymupdf",
            text=full_text,
            page_count=page_count,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            formatting_signals=formatting_signals,
            provenance="pdf_text_layer",
            warnings=warnings,
        )
        return finalize_extraction(result, segments)

    except Exception as e:
        return ExtractionResult(
            method="pdf_error",
            text="",
            warnings=[f"PDF extraction failed: {e}"],
            provenance="pdf",
        )
