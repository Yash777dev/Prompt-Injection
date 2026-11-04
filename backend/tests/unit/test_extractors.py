"""
Unit tests for file extractors (TXT, HTML, PDF, DOCX, Image, Dispatcher).
"""
from __future__ import annotations

import io
import pytest
from app.extractors import (
    extract,
    extract_docx,
    extract_html,
    extract_image,
    extract_pdf,
    extract_txt,
)


class TestTxtExtractor:
    def test_basic_extraction(self):
        content = b"Hello world. This is a test document."
        result = extract_txt(content)
        assert "Hello world" in result.text
        assert result.word_count > 0
        assert result.method == "txt_decode"

    def test_utf8_with_special_chars(self):
        content = "Unicode: \u2022 \u00e9 \u4e2d\u6587".encode("utf-8")
        result = extract_txt(content)
        assert len(result.text) > 0
        assert result.char_count > 0

    def test_empty_content(self):
        result = extract_txt(b"")
        assert result.text == ""

    def test_malformed_bytes(self):
        result = extract_txt(b"\xff\xfe invalid utf8 \x80\x81")
        assert result.text is not None


class TestHtmlExtractor:
    def test_visible_text_extraction(self):
        html = b"<html><body><p>Hello world</p></body></html>"
        result = extract_html(html)
        assert "Hello world" in result.text

    def test_hidden_display_none(self):
        html = b"""<html><body>
        <p>Visible text</p>
        <div style="display:none">Hidden injection</div>
        </body></html>"""
        result = extract_html(html)
        signals = result.formatting_signals or {}
        hidden = signals.get("hidden_elements", [])
        assert len(hidden) >= 1
        assert any("display:none" in h.get("reasons", []) for h in hidden)

    def test_hidden_visibility_hidden(self):
        html = b'<span style="visibility:hidden">Secret text</span>'
        result = extract_html(html)
        signals = result.formatting_signals or {}
        hidden = signals.get("hidden_elements", [])
        assert any("visibility:hidden" in h.get("reasons", []) for h in hidden)

    def test_hidden_opacity_zero(self):
        html = b'<div style="opacity:0">Injection here</div>'
        result = extract_html(html)
        signals = result.formatting_signals or {}
        hidden = signals.get("hidden_elements", [])
        assert any("opacity:0" in h.get("reasons", []) for h in hidden)

    def test_html_comment_extraction(self):
        html = b"<html><!-- This is a comment --><body>text</body></html>"
        result = extract_html(html)
        signals = result.formatting_signals or {}
        comments = signals.get("html_comments", [])
        assert any("comment" in c.lower() for c in comments)

    def test_script_removed(self):
        html = b"<html><body><script>alert('xss')</script><p>Safe</p></body></html>"
        result = extract_html(html)
        assert "alert" not in result.text

    def test_benign_html(self):
        html = b"<html><body><h1>Normal page</h1><p>Content here.</p></body></html>"
        result = extract_html(html)
        signals = result.formatting_signals or {}
        assert len(signals.get("hidden_elements", [])) == 0


class TestPdfExtractor:
    def test_pdf_extraction_if_available(self):
        try:
            from reportlab.pdfgen import canvas
        except ImportError:
            pytest.skip("reportlab not available")

        buf = io.BytesIO()
        c = canvas.Canvas(buf)
        c.setFont("Helvetica", 12)
        c.drawString(72, 700, "Test PDF document content.")
        c.save()
        pdf_bytes = buf.getvalue()

        result = extract_pdf(pdf_bytes)
        assert "Test PDF" in result.text
        assert result.page_count is not None and result.page_count >= 1

    def test_invalid_pdf(self):
        result = extract_pdf(b"not a pdf at all")
        assert "error" in result.method.lower() or result.warnings


class TestDocxExtractor:
    def test_docx_extraction_if_available(self):
        try:
            import docx as docx_lib
        except ImportError:
            pytest.skip("python-docx not available")

        buf = io.BytesIO()
        doc = docx_lib.Document()
        doc.add_paragraph("This is a test DOCX document.")
        doc.save(buf)

        result = extract_docx(buf.getvalue())
        assert "test DOCX" in result.text

    def test_invalid_docx(self):
        result = extract_docx(b"not a docx file")
        assert result.warnings or "error" in result.method.lower()


class TestImageExtractor:
    def test_image_with_pil(self):
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not available")

        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = extract_image(buf.getvalue())
        assert result.formatting_signals
        assert result.formatting_signals.get("width") == 100

    def test_ocr_unavailable_reported(self, monkeypatch):
        """When Tesseract is unavailable, system reports capability gap without pretending it works."""
        from app.core import deps

        def mock_check(name):
            if name == "pytesseract":
                return deps.DependencyStatus(name="pytesseract", available=False)
            return deps.check_dependency(name)

        monkeypatch.setattr(deps, "check_dependency", mock_check)
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not available")

        img = Image.new("RGB", (100, 50), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        result = extract_image(buf.getvalue())
        assert not result.ocr_used
        assert any("OCR" in w or "Tesseract" in w for w in result.warnings)


class TestDispatcher:
    def test_unsupported_extension(self):
        result, mime = extract(b"content", "test.unsupported_ext")
        assert "unsupported" in result.method.lower()
        assert result.warnings

    def test_txt_dispatched(self):
        result, mime = extract(b"hello world", "test.txt")
        assert "txt" in result.method.lower()
        assert mime == "text/plain"

    def test_html_dispatched(self):
        result, mime = extract(b"<html><body>test</body></html>", "test.html")
        assert "html" in result.method.lower()
        assert mime == "text/html"
