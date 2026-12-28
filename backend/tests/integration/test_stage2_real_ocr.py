"""
Optional real-Tesseract integration test for Stage 2 OCR evaluation.

Skipped unless pytesseract, the Tesseract binary, and both ``tam`` and ``eng``
traineddata are available (for example with the isolated Stage 0 dependency and
``tessdata_best`` directories on PYTHONPATH / TESSDATA_PREFIX). No detector is
run and no prompt-injection metrics are computed.
"""
from __future__ import annotations

import pytest

from app.extractors.image import OCR_REQUIRED_LANGUAGES
from app.ocr_evaluation.dataset import DEFAULT_MANIFEST_PATH
from app.ocr_evaluation.runner import evaluate_dataset

pytestmark = pytest.mark.integration


def _require_real_ocr():
    pytesseract = pytest.importorskip("pytesseract")
    try:
        pytesseract.get_tesseract_version()
        available = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # pragma: no cover - environment dependent skip
        pytest.skip(f"Tesseract runtime unavailable: {exc}")
    missing = [lang for lang in OCR_REQUIRED_LANGUAGES if lang not in available]
    if missing:
        pytest.skip(
            "Required Tesseract traineddata unavailable: " + ", ".join(missing)
        )
    return pytesseract


def test_real_tesseract_evaluation_on_controlled_dataset():
    _require_real_ocr()
    report = evaluate_dataset(DEFAULT_MANIFEST_PATH)

    summary = report["summary"]
    assert summary["total_cases"] == 16
    assert summary["ocr_status_counts"]["used"] == 16
    assert summary["ocr_status_counts"]["failed"] == 0
    assert summary["ocr_status_counts"]["language_unavailable"] == 0
    assert summary["ocr_status_counts"]["no_text_detected"] == 0
    assert summary["availability_by_language"]["tam"]["available_runs"] == 16
    assert summary["availability_by_language"]["eng"]["available_runs"] == 16

    retention = summary["evidence_retention"]
    assert retention["all_ocr_cases_evidence_complete"] is True
    assert retention["total_ocr_tokens"] > 0
    assert retention["tokens_with_confidence"] == retention["total_ocr_tokens"]
    assert retention["tokens_with_bbox"] == retention["total_ocr_tokens"]
    assert retention["tokens_with_valid_offsets"] == retention["total_ocr_tokens"]

    clean = summary["by_quality"]["clean"]
    degraded = summary["by_quality"]["degraded"]
    assert clean["cer_micro"] <= degraded["cer_micro"]
    assert clean["wer_micro"] <= degraded["wer_micro"]
    assert clean["suspicious_snippet_recall"] >= degraded["suspicious_snippet_recall"]

    serialized = str(report["summary"]).lower()
    assert "precision" not in serialized
    assert "false_positive" not in serialized
