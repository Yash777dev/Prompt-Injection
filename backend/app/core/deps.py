"""
Dependency detection module.
Checks for optional dependencies at startup and provides installation guidance.
"""
from __future__ import annotations

import importlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import MULTILINGUAL_MODEL_PATH, MULTILINGUAL_ONNX_PATH


@dataclass
class DependencyStatus:
    name: str
    available: bool
    version: Optional[str] = None
    install_hint: Optional[str] = None
    error: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


OPTIONAL_DEPS: Dict[str, str] = {
    "pytesseract": "pip install pytesseract  (also install Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki)",
    "fitz": "pip install pymupdf",
    "docx": "pip install python-docx",
    "bs4": "pip install beautifulsoup4",
    "PIL": "pip install Pillow",
    "reportlab": "pip install reportlab",
    "onnxruntime": "pip install onnxruntime",
    "sklearn": "pip install scikit-learn",
}

_dep_cache: Dict[str, DependencyStatus] = {}


def clear_dep_cache() -> None:
    """Clear cached dependency checks (useful in tests)."""
    _dep_cache.clear()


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


def get_tesseract_executable() -> Optional[str]:
    """Locate the Tesseract OCR executable on PATH."""
    return shutil.which("tesseract")


def get_tesseract_languages(executable: Optional[str] = None) -> List[str]:
    """Return available Tesseract traineddata language codes."""
    exe = executable or get_tesseract_executable()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [exe, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        langs: List[str] = []
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped or stripped.lower().startswith("list of available languages"):
                continue
            langs.append(stripped)
        return sorted(set(langs))
    except Exception:
        return []


def check_tesseract_binary() -> DependencyStatus:
    """Check if Tesseract OCR binary is installed, executable, and which languages exist."""
    exe = get_tesseract_executable()
    if not exe:
        return DependencyStatus(
            name="tesseract-binary",
            available=False,
            install_hint=(
                "Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki "
                "(select Tamil + English language data)\n"
                "Linux: sudo apt-get install tesseract-ocr tesseract-ocr-tam\n"
                "macOS: brew install tesseract tesseract-lang"
            ),
            error="Tesseract executable not found on PATH.",
            details={"executable": None, "languages": []},
        )

    langs = get_tesseract_languages(exe)
    version: Optional[str] = None
    try:
        proc = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            version = proc.stdout.splitlines()[0].strip()
    except Exception:
        pass

    return DependencyStatus(
        name="tesseract-binary",
        available=True,
        version=version,
        details={"executable": exe, "languages": langs},
    )


def check_multilingual_models() -> DependencyStatus:
    """Check availability of local multilingual semantic classifier artifacts."""
    tfidf_path = Path(MULTILINGUAL_MODEL_PATH)
    onnx_path = Path(MULTILINGUAL_ONNX_PATH)
    available_artifacts: List[str] = []
    if tfidf_path.exists():
        available_artifacts.append(f"tfidf:{tfidf_path.name}")
    if onnx_path.exists():
        available_artifacts.append(f"onnx:{onnx_path.name}")

    return DependencyStatus(
        name="multilingual-semantic-model",
        available=bool(available_artifacts),
        version=",".join(available_artifacts) if available_artifacts else None,
        install_hint="Run backend/scripts/train_semantic_classifier.py to build local model artifact.",
        error=None if available_artifacts else "No trained semantic classifier artifact found locally.",
        details={
            "tfidf_model_exists": tfidf_path.exists(),
            "tfidf_model_path": str(tfidf_path),
            "onnx_model_exists": onnx_path.exists(),
            "onnx_model_path": str(onnx_path),
        },
    )


def get_dependency_report() -> Dict[str, Dict[str, Any]]:
    deps = check_all_dependencies()
    tesseract = check_tesseract_binary()
    deps["tesseract-binary"] = tesseract

    langs = (tesseract.details or {}).get("languages", []) if tesseract.available else []
    deps["tesseract-lang-eng"] = DependencyStatus(
        name="tesseract-lang-eng",
        available="eng" in langs,
        install_hint="Install English traineddata (eng.traineddata).",
        error=None if "eng" in langs else "English traineddata ('eng') unavailable.",
    )
    deps["tesseract-lang-tam"] = DependencyStatus(
        name="tesseract-lang-tam",
        available="tam" in langs,
        install_hint="Install Tamil traineddata (tam.traineddata / tesseract-ocr-tam).",
        error=None if "tam" in langs else "Tamil traineddata ('tam') unavailable.",
    )
    deps["multilingual-semantic-model"] = check_multilingual_models()

    return {
        name: {
            "available": d.available,
            "version": d.version,
            "install_hint": d.install_hint,
            "error": d.error,
            "details": d.details,
        }
        for name, d in deps.items()
    }
