"""
Security controls and validation for file uploads and path operations.
Enforces size limits, extension allowlists, magic signature verification,
and safe temporary file management.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import uuid
from pathlib import Path
from typing import Generator, Optional, Tuple

from app.core.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_BYTES


class SecurityValidationError(ValueError):
    """Raised when file upload fails security checks."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


# Magic byte signatures for supported binary formats
MAGIC_SIGNATURES = {
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".pdf": [b"%PDF-"],
    ".docx": [b"PK\x03\x04"],  # ZIP container header
}


def sanitize_filename(filename: Optional[str]) -> str:
    """
    Extract a safe basename from user-supplied filename to prevent path traversal.
    Never trusts directory separators or relative segments.
    """
    if not filename or not filename.strip():
        raise SecurityValidationError("Filename cannot be empty.", status_code=400)

    # Use Path().name to strip any folder traversal, plus strip null bytes
    cleaned = Path(filename).name.replace("\x00", "")
    if not cleaned or cleaned in (".", ".."):
        raise SecurityValidationError("Invalid filename provided.", status_code=400)
    return cleaned


def validate_file_extension(filename: str) -> str:
    """Validate that the file extension is in the allowed whitelist."""
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if not suffix:
        raise SecurityValidationError(
            f"File '{safe_name}' has no extension. Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            status_code=400,
        )
    if suffix not in ALLOWED_EXTENSIONS:
        raise SecurityValidationError(
            f"Unsupported file extension '{suffix}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            status_code=400,
        )
    return suffix


def validate_file_signature(content: bytes, ext: str) -> bool:
    """
    Check if binary files match expected magic header signatures.
    Returns True if valid or if format doesn't have a strict magic requirement.
    """
    ext = ext.lower()
    if ext == ".webp":
        # WEBP starts with 'RIFF' and contains 'WEBP' at offset 8
        return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP"

    if ext in MAGIC_SIGNATURES:
        signatures = MAGIC_SIGNATURES[ext]
        return any(content.startswith(sig) for sig in signatures)

    # Plain text / HTML formats don't have binary magic bytes
    return True


def validate_upload(
    filename: Optional[str],
    content: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> Tuple[str, str]:
    """
    Run complete security validation on uploaded file:
    - filename sanitization
    - extension whitelist
    - size constraint check
    - magic signature verification
    Returns (safe_filename, extension).
    """
    safe_name = sanitize_filename(filename)
    ext = validate_file_extension(safe_name)

    if len(content) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise SecurityValidationError(
            f"File size exceeds maximum allowed limit of {max_mb} MB.",
            status_code=413,
        )

    if not validate_file_signature(content, ext):
        raise SecurityValidationError(
            f"File signature mismatch for extension '{ext}'. The file content does not match expected format headers.",
            status_code=400,
        )

    # Reject zero-byte uploads after signature checks so binary formats keep
    # their format-specific signature error while empty TXT/HTML files cannot
    # be reported as successfully extracted content.
    if len(content) == 0:
        raise SecurityValidationError(
            "File is empty. Upload a non-empty document for analysis.",
            status_code=400,
        )

    return safe_name, ext


@contextlib.contextmanager
def safe_temporary_file(
    content: bytes, suffix: str = ""
) -> Generator[Path, None, None]:
    """
    Context manager to safely create a randomized temporary file on disk
    and guarantee removal upon exit.
    """
    random_token = uuid.uuid4().hex
    temp_dir = Path(tempfile.gettempdir()) / "multimodal_gw_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"scan_{random_token}{suffix}"

    try:
        temp_path.write_bytes(content)
        yield temp_path
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
