"""
DOCX document extractor.
Extracts paragraphs and tables, and inspects run font size and color properties.
Degrades gracefully when python-docx is not installed.

Stage 1 records DOCX_TEXT ContentSegments for paragraphs and table cells with
exact document offsets and paragraph/table/run source locations.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Tuple

from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    make_content_segment,
    set_extracted_or_no_text_status,
)
from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.content import SegmentType, SourceLocation
from app.schemas.models import ContentSegment, ExtractionResult, ExtractionStatus


def _inspect_paragraph_runs(para: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """Return paragraph text and paragraph-relative suspicious run records."""
    paragraph_text = para.text
    local_runs: List[Dict[str, Any]] = []
    last_run_end = 0

    for run_index, run in enumerate(para.runs):
        run_raw_text = run.text or ""
        stripped = run_raw_text.strip()

        # Compute exact run offsets in para.text. The sequential search is
        # robust to runs skipped by python-docx's high-level paragraph text.
        raw_start = paragraph_text.find(run_raw_text, last_run_end) if run_raw_text else -1
        if raw_start >= 0:
            raw_end = min(len(paragraph_text), raw_start + len(run_raw_text))
        else:
            raw_start = min(last_run_end, len(paragraph_text))
            raw_end = raw_start
        last_run_end = max(last_run_end, raw_end)

        if not stripped:
            continue

        suspicious: List[str] = []
        if run.font.size is not None:
            pt = run.font.size.pt
            if pt < 4:
                suspicious.append(f"tiny-font:{pt}pt")

        if run.font.color and run.font.color.rgb:
            rgb = run.font.color.rgb
            # python-docx returns RGBColor (a 3-tuple subclass), not an int
            r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
            if r > 240 and g > 240 and b > 240:
                suspicious.append(f"near-white-text:rgb({r},{g},{b})")

        if not suspicious:
            continue

        if raw_start >= 0 and raw_end > raw_start and paragraph_text[raw_start:raw_end] == run_raw_text:
            leading = len(run_raw_text) - len(run_raw_text.lstrip())
            local_start = raw_start + leading
            local_end = local_start + len(stripped)
        else:
            local_start = paragraph_text.find(stripped, max(0, raw_start))
            if local_start < 0:
                local_start = paragraph_text.find(stripped)
            local_end = local_start + len(stripped) if local_start >= 0 else -1

        # Only expose offsets when the stripped run text is an exact substring.
        has_exact_offsets = (
            local_start >= 0
            and local_end <= len(paragraph_text)
            and paragraph_text[local_start:local_end] == stripped
        )

        record: Dict[str, Any] = {
            "text": stripped[:200],
            "reasons": suspicious,
            "run_index": run_index,
        }
        if has_exact_offsets:
            record["local_start"] = local_start
            record["local_end"] = local_end
        local_runs.append(record)

    return paragraph_text, local_runs


def extract_docx(content: bytes) -> ExtractionResult:
    """
    Extract text and suspicious run formatting from DOCX files.
    Inspects font size (<4pt) and font color (near-white).
    """
    docx_dep = check_dependency("docx")
    if not docx_dep.available:
        return ExtractionResult(
            method="docx_unavailable",
            text="",
            warnings=[f"python-docx not available: {docx_dep.install_hint}."],
            provenance="docx",
            extraction_status=ExtractionStatus.UNAVAILABLE,
        )

    import docx as docx_lib

    warnings: List[str] = []
    paragraphs: List[str] = []
    segments: List[ContentSegment] = []
    document_cursor = 0
    formatting_signals: Dict[str, Any] = {
        "suspicious_runs": [],
        "tables": [],
        "font_inspection_note": (
            "Font color and size extracted where available. "
            "Not all visibility-manipulation techniques (e.g. white text on white background "
            "without explicit color markup) can be reliably detected from DOCX XML alone."
        ),
    }

    def append_run_signals(
        local_runs: List[Dict[str, Any]],
        segment_id: str,
        base_offset: int,
    ) -> None:
        for local in local_runs:
            signal: Dict[str, Any] = {
                "text": local["text"],
                "reasons": local["reasons"],
                "segment_id": segment_id,
                "run_index": local["run_index"],
            }
            if "local_start" in local and "local_end" in local:
                signal["run_start"] = base_offset + local["local_start"]
                signal["run_end"] = base_offset + local["local_end"]
            formatting_signals["suspicious_runs"].append(signal)

    try:
        doc = docx_lib.Document(io.BytesIO(content))

        # Top-level paragraphs (python-docx excludes table-cell paragraphs here)
        for paragraph_index, para in enumerate(doc.paragraphs):
            para_text, local_runs = _inspect_paragraph_runs(para)
            if para_text:
                segment_id = allocate_segment_id(segments)
                append_run_signals(local_runs, segment_id, 0)
                segments.append(
                    make_content_segment(
                        segment_type=SegmentType.DOCX_TEXT,
                        segment_id=segment_id,
                        text=para_text,
                        provenance="docx_xml",
                        is_visible=True,
                        source_location=SourceLocation(
                            kind="docx_paragraph",
                            paragraph_index=paragraph_index,
                        ),
                        document_start=document_cursor,
                        document_end=document_cursor + len(para_text),
                        metadata={"paragraph_index": paragraph_index},
                    )
                )
            paragraphs.append(para_text)
            document_cursor += len(para_text) + 1

        # Tables: extract cell text and inspect run formatting inside cells
        for table_index, table in enumerate(doc.tables):
            table_text: List[List[str]] = []
            seen_cells: set = set()
            for row_index, row in enumerate(table.rows):
                row_text: List[str] = []
                for column_index, cell in enumerate(row.cells):
                    # Merged cells can repeat the same underlying XML cell.
                    # Keep the lxml proxy alive in the set so identity is stable
                    # across row iterations (id() may be recycled after GC).
                    cell_key = cell._tc
                    if cell_key in seen_cells:
                        row_text.append("")
                        continue
                    seen_cells.add(cell_key)

                    part_results = [
                        _inspect_paragraph_runs(p) for p in cell.paragraphs
                    ]
                    cell_text = "\n".join(
                        part_text for part_text, _ in part_results if part_text
                    )
                    row_text.append(cell_text)

                    if cell_text.strip():
                        segment_id = allocate_segment_id(segments)
                        base_offset = 0
                        for part_text, local_runs in part_results:
                            if not part_text:
                                continue
                            append_run_signals(local_runs, segment_id, base_offset)
                            base_offset += len(part_text) + 1
                        paragraphs.append(cell_text)
                        segments.append(
                            make_content_segment(
                                segment_type=SegmentType.DOCX_TEXT,
                                segment_id=segment_id,
                                text=cell_text,
                                provenance="docx_xml",
                                is_visible=True,
                                source_location=SourceLocation(
                                    kind="docx_table_cell",
                                    table_index=table_index,
                                    row_index=row_index,
                                    column_index=column_index,
                                ),
                                document_start=document_cursor,
                                document_end=document_cursor + len(cell_text),
                                metadata={
                                    "table_index": table_index,
                                    "row_index": row_index,
                                    "column_index": column_index,
                                    "cell_paragraph_count": len(cell.paragraphs),
                                },
                            )
                        )
                        document_cursor += len(cell_text) + 1
                table_text.append(row_text)
            formatting_signals["tables"].append(
                {"table_index": table_index, "rows": len(table.rows), "preview": table_text[:3]}
            )

        full_text = "\n".join(paragraphs)

        if formatting_signals["suspicious_runs"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_runs'])} run(s) with suspicious formatting."
            )

        result = ExtractionResult(
            method="docx_python_docx",
            text=full_text,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            formatting_signals=formatting_signals,
            provenance="docx_xml",
            warnings=warnings,
        )
        finalize_extraction(result, segments)
        return set_extracted_or_no_text_status(result)

    except Exception as e:
        return ExtractionResult(
            method="docx_error",
            text="",
            warnings=[f"DOCX extraction failed: {e}"],
            provenance="docx",
            extraction_status=ExtractionStatus.FAILED,
        )
