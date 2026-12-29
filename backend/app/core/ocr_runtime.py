"""Shared Tesseract command configuration for OCR callers.

Windows installations commonly place ``tesseract.exe`` outside ``PATH``. The
command is resolved explicitly from the ``TESSERACT_CMD`` environment variable
or the default Windows installation path when it exists. Non-Windows platforms
keep pytesseract's normal ``tesseract`` lookup. The helper tolerates fake or
minimal pytesseract modules used by unit tests.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

TESSERACT_CMD_ENV = "TESSERACT_CMD"
DEFAULT_WINDOWS_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def resolve_tesseract_cmd() -> Optional[str]:
    """Return an explicit Tesseract executable path when configured/known."""
    configured = os.getenv(TESSERACT_CMD_ENV, "").strip()
    if configured:
        return configured
    if os.name == "nt":
        default_path = Path(DEFAULT_WINDOWS_TESSERACT_CMD)
        if default_path.is_file():
            return str(default_path)
    return None


def configure_tesseract(pytesseract_module: Any) -> Optional[str]:
    """Apply the resolved Tesseract command to a real pytesseract module.

    Returns the command currently configured on the module (or ``None`` when
    the module has no pytesseract submodule, as with lightweight test fakes).
    """
    nested = getattr(pytesseract_module, "pytesseract", None)
    if nested is None or not hasattr(nested, "tesseract_cmd"):
        return None

    command = resolve_tesseract_cmd()
    if command:
        nested.tesseract_cmd = command
    return getattr(nested, "tesseract_cmd", None)
