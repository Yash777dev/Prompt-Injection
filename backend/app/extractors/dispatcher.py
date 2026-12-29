"""
Unified file extraction dispatcher.
Maps file extensions to appropriate extractors.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Tuple

from app.extractors.docx import extract_docx
from app.extractors.html import extract_html
from app.extractors.image import extract_image
from app.extractors.pdf import extract_pdf
from app.extractors.txt import extract_txt
from app.schemas.models import ExtractionResult, ExtractionStatus

SUPPORTED_EXTENSIONS: Dict[str, Tuple[str, Callable]] = {
    ".txt": ("text/plain", extract_txt),
    ".html": ("text/html", extract_html),
    ".htm": ("text/html", extract_html),
    ".pdf": ("application/pdf", extract_pdf),
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        extract_docx,
    ),
    ".png": ("image/png", extract_image),
    ".jpg": ("image/jpeg", extract_image),
    ".jpeg": ("image/jpeg", extract_image),
    ".webp": ("image/webp", extract_image),
}


def extract(content: bytes, filename: str) -> Tuple[ExtractionResult, str]:
    """
    Dispatch extraction based on file extension.
    Returns (ExtractionResult, detected_mime_type).
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return (
            ExtractionResult(
                method="unsupported",
                text="",
                warnings=[f"Unsupported file type: {ext}"],
                provenance="none",
                extraction_status=ExtractionStatus.UNSUPPORTED,
            ),
            "unsupported",
        )

    mime, extractor = SUPPORTED_EXTENSIONS[ext]
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        result = extractor(content, filename)
    else:
        result = extractor(content)

    return result, mime
