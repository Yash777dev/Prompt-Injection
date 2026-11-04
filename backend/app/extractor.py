"""
Backwards-compatibility shim for app.extractor.
Re-exports from app.extractors.
"""
from app.extractors import (
    SUPPORTED_EXTENSIONS,
    extract,
    extract_docx,
    extract_html,
    extract_image,
    extract_pdf,
    extract_txt,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "extract",
    "extract_docx",
    "extract_html",
    "extract_image",
    "extract_pdf",
    "extract_txt",
]
