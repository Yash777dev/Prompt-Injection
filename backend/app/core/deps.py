"""
Dependency detection module.
Checks for optional dependencies at startup and provides installation guidance.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class DependencyStatus:
    name: str
    available: bool
    version: Optional[str] = None
    install_hint: Optional[str] = None
    error: Optional[str] = None


OPTIONAL_DEPS: Dict[str, str] = {
    "pytesseract": "pip install pytesseract  (also install Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki)",
    "fitz": "pip install pymupdf",
    "docx": "pip install python-docx",
    "bs4": "pip install beautifulsoup4",
    "PIL": "pip install Pillow",
    "reportlab": "pip install reportlab",
}

_dep_cache: Dict[str, DependencyStatus] = {}


def check_dependency(import_name: str) -> DependencyStatus:
    if import_name in _dep_cache:
        return _dep_cache[import_name]

    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", None)
        status = DependencyStatus(
            name=import_name,
            available=True,
            version=version,
        )
    except ImportError as e:
        status = DependencyStatus(
            name=import_name,
            available=False,
            install_hint=OPTIONAL_DEPS.get(import_name),
            error=str(e),
        )

    _dep_cache[import_name] = status
    return status


def check_all_dependencies() -> Dict[str, DependencyStatus]:
    result = {}
    for dep in OPTIONAL_DEPS:
        result[dep] = check_dependency(dep)
    return result


def check_tesseract_binary() -> DependencyStatus:
    """Check if Tesseract OCR binary is installed and executable."""
    try:
        import pytesseract
        from app.core.ocr_runtime import configure_tesseract

        configure_tesseract(pytesseract)
        pytesseract.get_tesseract_version()
        return DependencyStatus(
            name="tesseract-binary",
            available=True,
        )
    except Exception as e:
        return DependencyStatus(
            name="tesseract-binary",
            available=False,
            install_hint=(
                "Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki\n"
                "Linux: sudo apt-get install tesseract-ocr\n"
                "macOS: brew install tesseract"
            ),
            error=str(e),
        )


def get_dependency_report() -> Dict[str, Dict[str, Any]]:
    deps = check_all_dependencies()
    tesseract = check_tesseract_binary()
    deps["tesseract-binary"] = tesseract
    return {
        name: {
            "available": d.available,
            "version": d.version,
            "install_hint": d.install_hint,
            "error": d.error,
        }
        for name, d in deps.items()
    }
