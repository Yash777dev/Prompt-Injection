"""
DOCX document extractor.
Extracts paragraphs and tables, and inspects run font size and color properties.
Degrades gracefully when python-docx is not installed.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List

from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.models import ExtractionResult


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
        )

    import docx as docx_lib

    warnings: List[str] = []
    paragraphs: List[str] = []
    formatting_signals: Dict[str, Any] = {
        "suspicious_runs": [],
        "tables": [],
        "font_inspection_note": (
            "Font color and size extracted where available. "
            "Not all visibility-manipulation techniques (e.g. white text on white background "
            "without explicit color markup) can be reliably detected from DOCX XML alone."
        ),
    }

    try:
        doc = docx_lib.Document(io.BytesIO(content))

        def inspect_paragraph(para) -> str:
            """Inspect run-level formatting for one paragraph and return its text."""
            for run in para.runs:
                run_text = run.text.strip()
                if not run_text:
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

                if suspicious:
                    formatting_signals["suspicious_runs"].append(
                        {
                            "text": run_text[:200],
                            "reasons": suspicious,
                        }
                    )

            return para.text

        for para in doc.paragraphs:
            paragraphs.append(inspect_paragraph(para))

        # Tables: extract cell text and inspect run formatting inside cells
        for i, table in enumerate(doc.tables):
            table_text: List[List[str]] = []
            seen_cells: set = set()
            for row in table.rows:
                row_text: List[str] = []
                for cell in row.cells:
                    # Merged cells can repeat the same underlying XML cell.
                    # Keep the lxml proxy alive in the set so identity is stable
                    # across row iterations (id() may be recycled after GC).
                    cell_key = cell._tc
                    if cell_key in seen_cells:
                        row_text.append("")
                        continue
                    seen_cells.add(cell_key)

                    cell_parts = [inspect_paragraph(p) for p in cell.paragraphs]
                    cell_text = "\n".join(part for part in cell_parts if part)
                    row_text.append(cell_text)
                    if cell_text.strip():
                        paragraphs.append(cell_text)
                table_text.append(row_text)
            formatting_signals["tables"].append(
                {"table_index": i, "rows": len(table.rows), "preview": table_text[:3]}
            )

        full_text = "\n".join(paragraphs)

        if formatting_signals["suspicious_runs"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_runs'])} run(s) with suspicious formatting."
            )

        return ExtractionResult(
            method="docx_python_docx",
            text=full_text,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            formatting_signals=formatting_signals,
            provenance="docx_xml",
            warnings=warnings,
        )

    except Exception as e:
        return ExtractionResult(
            method="docx_error",
            text="",
            warnings=[f"DOCX extraction failed: {e}"],
            provenance="docx",
        )
