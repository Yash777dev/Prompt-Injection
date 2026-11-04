"""
PDF document extractor.
Extracts text layer and inspects text spans for tiny fonts and low-contrast/white text.
Degrades gracefully when PyMuPDF is not installed.
"""
from __future__ import annotations

from typing import Any, Dict, List

from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.models import ExtractionResult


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

            try:
                blocks = page.get_text("dict")["blocks"]
                page_signals: List[Dict[str, Any]] = []

                for block in blocks:
                    if block.get("type") == 0:  # text block
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                size = span.get("size", 12)
                                color = span.get("color", 0)
                                text_val = span.get("text", "").strip()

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

                                if suspicious and text_val:
                                    page_signals.append(
                                        {
                                            "page": page_num + 1,
                                            "text": text_val[:200],
                                            "size": size,
                                            "color": color,
                                            "suspicious": suspicious,
                                        }
                                    )

                formatting_signals["pages"].append(
                    {"page": page_num + 1, "signals": page_signals}
                )
                if page_signals:
                    formatting_signals["suspicious_text_properties"].extend(page_signals)
            except Exception as e:
                warnings.append(f"Page {page_num + 1} property inspection error: {e}")

        doc.close()
        full_text = "\n\n".join(full_text_parts)

        if formatting_signals["suspicious_text_properties"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_text_properties'])} text span(s) "
                "with suspicious visual properties (tiny font / white text)."
            )

        return ExtractionResult(
            method="pdf_pymupdf",
            text=full_text,
            page_count=page_count,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            formatting_signals=formatting_signals,
            provenance="pdf_text_layer",
            warnings=warnings,
        )

    except Exception as e:
        return ExtractionResult(
            method="pdf_error",
            text="",
            warnings=[f"PDF extraction failed: {e}"],
            provenance="pdf",
        )
