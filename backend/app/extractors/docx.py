"""
DOCX document extractor.
Extracts paragraphs and deduplicated table cells, and inspects run font size and
color properties across both paragraphs and tables.
Correctly handles python-docx RGBColor objects.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.models import AnalysisStatus, ExtractionResult


def _extract_rgb_tuple(color_obj: Any) -> Optional[Tuple[int, int, int]]:
    """Safely extract (r, g, b) integers from python-docx RGBColor or int values."""
    if color_obj is None:
        return None
    try:
        rgb = getattr(color_obj, "rgb", None)
        if rgb is None:
            return None
        # python-docx RGBColor is a 3-byte tuple subclass (r, g, b)
        if isinstance(rgb, (tuple, list, bytes, bytearray)) and len(rgb) >= 3:
            return int(rgb[0]), int(rgb[1]), int(rgb[2])
        if isinstance(rgb, int):
            return (rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF
        # Hex string fallback like 'FFFFFF'
        rgb_str = str(rgb).strip().lstrip("#")
        if len(rgb_str) == 6:
            return int(rgb_str[0:2], 16), int(rgb_str[2:4], 16), int(rgb_str[4:6], 16)
    except Exception:
        return None
    return None


def _inspect_run(run: Any, location: str) -> Optional[Dict[str, Any]]:
    """Inspect a single DOCX run for tiny font or near-white text."""
    run_text = (run.text or "").strip()
    if not run_text:
        return None

    suspicious: List[str] = []
    try:
        if run.font.size is not None:
            pt = run.font.size.pt
            if pt < 4:
                suspicious.append(f"tiny-font:{pt}pt")
    except Exception:
        pass

    rgb_tuple = _extract_rgb_tuple(run.font.color)
    if rgb_tuple is not None:
        r, g, b = rgb_tuple
        if r > 240 and g > 240 and b > 240:
            suspicious.append(f"near-white-text:rgb({r},{g},{b})")

    if suspicious:
        return {
            "text": run_text[:300],
            "reasons": suspicious,
            "location": location,
        }
    return None


def extract_docx(content: bytes) -> ExtractionResult:
    """
    Extract text and suspicious run formatting from DOCX files.
    Extracts both body paragraphs and tables (with merged-cell deduplication).
    Inspects font size (<4pt) and font color (near-white).
    """
    docx_dep = check_dependency("docx")
    if not docx_dep.available:
        return ExtractionResult(
            method="docx_unavailable",
            text="",
            analysis_status=AnalysisStatus.UNAVAILABLE,
            warnings=[f"python-docx not available: {docx_dep.install_hint}."],
            provenance="docx",
        )

    import docx as docx_lib

    warnings: List[str] = []
    text_parts: List[str] = []
    formatting_signals: Dict[str, Any] = {
        "suspicious_runs": [],
        "tables": [],
        "font_inspection_note": (
            "Font color and size extracted where available across paragraphs and table cells. "
            "Not all visibility-manipulation techniques (e.g. white text on white background "
            "without explicit color markup) can be reliably detected from DOCX XML alone."
        ),
    }

    try:
        doc = docx_lib.Document(io.BytesIO(content))

        for p_idx, para in enumerate(doc.paragraphs):
            if para.text:
                text_parts.append(para.text)
            for run in para.runs:
                sig = _inspect_run(run, location=f"paragraph:{p_idx + 1}")
                if sig:
                    formatting_signals["suspicious_runs"].append(sig)

        # Tables with merged-cell deduplication via underlying XML cell element (_tc)
        for t_idx, table in enumerate(doc.tables):
            seen_tcs: Set[int] = set()
            table_rows_preview: List[List[str]] = []
            unique_cell_texts: List[str] = []

            for r_idx, row in enumerate(table.rows):
                row_vals: List[str] = []
                for c_idx, cell in enumerate(row.cells):
                    tc_id = id(cell._tc)
                    if tc_id in seen_tcs:
                        continue
                    seen_tcs.add(tc_id)

                    cell_text = (cell.text or "").strip()
                    row_vals.append(cell_text)
                    if cell_text:
                        unique_cell_texts.append(cell_text)

                    # Inspect runs inside table cell paragraphs
                    for p_idx, para in enumerate(cell.paragraphs):
                        for run in para.runs:
                            sig = _inspect_run(
                                run,
                                location=f"table:{t_idx + 1}:row:{r_idx + 1}:col:{c_idx + 1}:p:{p_idx + 1}",
                            )
                            if sig:
                                formatting_signals["suspicious_runs"].append(sig)

                if row_vals:
                    table_rows_preview.append(row_vals)

            if unique_cell_texts:
                text_parts.append("\n".join(unique_cell_texts))

            formatting_signals["tables"].append(
                {
                    "table_index": t_idx,
                    "rows": len(table.rows),
                    "unique_cells": len(unique_cell_texts),
                    "preview": table_rows_preview[:3],
                }
            )

        full_text = "\n".join(text_parts)

        if formatting_signals["suspicious_runs"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_runs'])} run(s) with suspicious formatting."
            )

        return ExtractionResult(
            method="docx_python_docx",
            text=full_text,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            analysis_status=AnalysisStatus.OK,
            formatting_signals=formatting_signals,
            provenance="docx_xml",
            warnings=warnings,
        )

    except Exception as e:
        return ExtractionResult(
            method="docx_error",
            text="",
            analysis_status=AnalysisStatus.ERROR,
            warnings=[f"DOCX extraction failed: {e}"],
            provenance="docx",
        )
