"""
Unit tests for upload security validation and temporary file controls.
"""
from __future__ import annotations

import pytest
from app.core.security import (
    SecurityValidationError,
    safe_temporary_file,
    sanitize_filename,
    validate_file_extension,
    validate_file_signature,
    validate_upload,
)


class TestSecurityValidation:
    def test_sanitize_filename_strips_traversal(self):
        assert sanitize_filename("../../../etc/passwd.txt") == "passwd.txt"
        assert sanitize_filename("..\\..\\windows\\system32\\cmd.exe.txt") == "cmd.exe.txt"
        assert sanitize_filename("normal_file.txt") == "normal_file.txt"

    def test_empty_filename_rejected(self):
        with pytest.raises(SecurityValidationError):
            sanitize_filename("")

    def test_validate_file_extension_allowlist(self):
        assert validate_file_extension("document.pdf") == ".pdf"
        assert validate_file_extension("page.html") == ".html"
        assert validate_file_extension("photo.PNG") == ".png"

        with pytest.raises(SecurityValidationError):
            validate_file_extension("malware.exe")

        with pytest.raises(SecurityValidationError):
            validate_file_extension("script.sh")

    def test_magic_signature_validation(self):
        # PNG signature
        valid_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        fake_png = b"Not a real PNG image"
        assert validate_file_signature(valid_png, ".png") is True
        assert validate_file_signature(fake_png, ".png") is False

        # PDF signature
        valid_pdf = b"%PDF-1.4\n%..."
        fake_pdf = b"Hello world text"
        assert validate_file_signature(valid_pdf, ".pdf") is True
        assert validate_file_signature(fake_pdf, ".pdf") is False

    def test_validate_upload_enforces_size(self):
        large_content = b"A" * 1000
        with pytest.raises(SecurityValidationError) as exc_info:
            validate_upload("file.txt", large_content, max_size_bytes=500)
        assert exc_info.value.status_code == 413

    def test_safe_temporary_file_cleans_up(self):
        temp_file_path = None
        with safe_temporary_file(b"test content", suffix=".txt") as p:
            temp_file_path = p
            assert p.exists()
            assert p.read_bytes() == b"test content"

        # Must be deleted after context exit
        assert not temp_file_path.exists()
