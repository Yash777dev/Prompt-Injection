"""
Application Configuration and Settings.
Loads settings from environment variables with sensible defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Set

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
WORKSPACE_ROOT = BASE_DIR.parent
DATA_DIR = WORKSPACE_ROOT / "data"
CORPUS_DIR = DATA_DIR / "test_corpus"
RESEARCH_DATA_DIR = DATA_DIR / "research_datasets"
MODELS_DIR = Path(os.getenv("GATEWAY_MODELS_DIR", str(DATA_DIR / "models")))
DB_PATH = Path(os.getenv("GATEWAY_DB_PATH", str(DATA_DIR / "gateway.db")))

# Multilingual Semantic Classifier Configuration
MULTILINGUAL_BACKEND = os.getenv("MULTILINGUAL_BACKEND", "auto")  # auto | onnx | tfidf | disabled
MULTILINGUAL_MODEL_PATH = os.getenv(
    "MULTILINGUAL_MODEL_PATH",
    str(MODELS_DIR / "multilingual_classifier.joblib"),
)
MULTILINGUAL_ONNX_PATH = os.getenv(
    "MULTILINGUAL_ONNX_PATH",
    str(MODELS_DIR / "multilingual_encoder.onnx"),
)
MULTILINGUAL_THRESHOLD = float(os.getenv("MULTILINGUAL_THRESHOLD", "0.55"))

# OCR Configuration
OCR_DEFAULT_LANGUAGES = os.getenv("OCR_DEFAULT_LANGUAGES", "tam+eng")
OCR_REQUIRE_TAMIL = os.getenv("OCR_REQUIRE_TAMIL", "true").lower() in ("1", "true", "yes")

# Cross-Document Collection Limits
MAX_COLLECTION_FILES = int(os.getenv("MAX_COLLECTION_FILES", "20"))

# Application Metadata
APP_TITLE = os.getenv("APP_TITLE", "Multimodal Security Gateway")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
APP_DESCRIPTION = (
    "Research prototype for detecting and mitigating hidden prompt injection attacks in LLM agents. "
    "All risk scores are heuristic estimates, not calibrated probabilities. "
    "This is NOT a production security system."
)

# Server & CORS
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
CORS_ORIGINS: List[str] = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173,http://127.0.0.1:5174,http://localhost:3000",
    ).split(",")
    if origin.strip()
]

# File Upload Limits & Controls
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_FILE_SIZE_BYTES", str(10 * 1024 * 1024)))  # 10MB default
ALLOWED_EXTENSIONS: Set[str] = {
    ".txt",
    ".html",
    ".htm",
    ".pdf",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}

# Detection Risk Thresholds
RISK_CRITICAL_THRESHOLD = float(os.getenv("RISK_CRITICAL_THRESHOLD", "0.80"))
RISK_HIGH_THRESHOLD = float(os.getenv("RISK_HIGH_THRESHOLD", "0.60"))
RISK_MEDIUM_THRESHOLD = float(os.getenv("RISK_MEDIUM_THRESHOLD", "0.35"))
RISK_LOW_THRESHOLD = float(os.getenv("RISK_LOW_THRESHOLD", "0.10"))

# Ensure essential directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_DIR.mkdir(parents=True, exist_ok=True)
RESEARCH_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
