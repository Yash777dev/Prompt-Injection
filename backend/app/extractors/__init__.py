"""
Extractors module exports.
"""
from app.extractors.dispatcher import SUPPORTED_EXTENSIONS, extract
from app.extractors.docx import extract_docx
from app.extractors.html import extract_html
from app.extractors.image import extract_image
from app.extractors.pdf import extract_pdf
from app.extractors.txt import extract_txt

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "extract",
    "extract_docx",
    "extract_html",
    "extract_image",
    "extract_pdf",
    "extract_txt",
]
