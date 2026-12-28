"""
OCR-quality evaluation runner (separate from prompt-injection evaluation).

This runner extracts text from the controlled OCR dataset and computes only
OCR-quality measurements: availability/status, CER, WER, suspicious-snippet
recall, confidence distributions, clean-vs-degraded comparisons, and token
evidence-retention checks. It never runs detectors, risk scoring, or reports
detector precision/recall/F1/false-positive-rate.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from app.extractors.image import (
    OCR_CONFIG,
    OCR_LANG,
    OCR_LOW_CONFIDENCE_THRESHOLD,
    OCR_REQUIRED_LANGUAGES,
    extract_image,
)
from app.ocr_evaluation.dataset import (
    REQUIRED_VALIDATION_STATUS,
    expected_snippets,
    iter_dataset_languages,
    load_manifest,
)
from app.ocr_evaluation.metrics import (
    character_error_rate,
    confidence_distribution,
    levenshtein_distance,
    snippet_recall,
    word_error_rate,
)
from app.schemas.models import ExtractionResult, OcrStatus, SegmentType

Extractor = Callable[[bytes, str], ExtractionResult]


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _extract_evidence_retention(
    extraction: ExtractionResult,
) -> Dict[str, Any]:
    segments = [s for s in extraction.segments if s.segment_type == SegmentType.OCR_TEXT]
    tokens = [token for segment in segments for token in segment.ocr_tokens]

    valid_offsets = 0
    for segment in segments:
        for token in segment.ocr_tokens:
            if (
                0 <= token.start <= token.end <= len(segment.text)
                and segment.text[token.start : token.end] == token.text
            ):
                valid_offsets += 1

    token_count = len(tokens)
    with_confidence = sum(1 for token in tokens if token.confidence is not None)
    with_bbox = sum(1 for token in tokens if token.bbox is not None)
    low_confidence = sum(
        1
        for token in tokens
        if token.confidence is not None
        and token.confidence < OCR_LOW_CONFIDENCE_THRESHOLD
    )
    zero_or_negative = sum(
        1 for token in tokens if token.confidence is not None and token.confidence <= 0
    )
    signals = extraction.formatting_signals or {}
    reported_count = signals.get("ocr_token_count")

    return {
        "segment_count": len(extraction.segments),
        "ocr_segment_count": len(segments),
        "token_count": token_count,
        "reported_token_count": reported_count,
        "tokens_with_confidence": with_confidence,
        "tokens_missing_confidence": token_count - with_confidence,
        "tokens_with_bbox": with_bbox,
        "tokens_missing_bbox": token_count - with_bbox,
        "tokens_with_valid_offsets": valid_offsets,
        "low_confidence_tokens": low_confidence,
        "zero_or_negative_confidence_tokens": zero_or_negative,
        "all_tokens_retained_flag": signals.get("ocr_all_tokens_retained") is True,
        "all_tokens_have_valid_offsets": valid_offsets == token_count,
        "evidence_complete": bool(
            token_count > 0
            and valid_offsets == token_count
            and with_confidence == token_count
            and with_bbox == token_count
            and reported_count == token_count
            and signals.get("ocr_all_tokens_retained") is True
        ),
    }


def evaluate_case(
    case: Dict[str, Any],
    dataset_dir: Path,
    *,
    extractor: Extractor = extract_image,
) -> Dict[str, Any]:
    """Run one manifest case through the image extractor and score OCR output."""
    dataset_dir = Path(dataset_dir)
    image_path = dataset_dir / case["image"]
    extraction = extractor(image_path.read_bytes(), image_path.name)

    ground_truth = case["ground_truth_text"]
    hypothesis = extraction.text or ""
    snippets = expected_snippets(case)
    snippet_result = snippet_recall(snippets, hypothesis)

    signals = extraction.formatting_signals or {}
    preflight = signals.get("ocr_language_preflight") or {}
    required_languages = list(
        preflight.get("required") or list(OCR_REQUIRED_LANGUAGES)
    )
    available_languages = list(preflight.get("available") or [])

    ocr_segments = [
        segment
        for segment in extraction.segments
        if segment.segment_type == SegmentType.OCR_TEXT
    ]
    tokens = [token for segment in ocr_segments for token in segment.ocr_tokens]
    confidences = [token.confidence for token in tokens]

    char_edits = levenshtein_distance(ground_truth, hypothesis)
    gt_words = ground_truth.split()
    hyp_words = hypothesis.split()
    word_edits = levenshtein_distance(gt_words, hyp_words)

    ocr_status = getattr(extraction.ocr_status, "value", extraction.ocr_status)
    retention = _extract_evidence_retention(extraction)

    return {
        "case_id": case["case_id"],
        "image": case["image"],
        "language": case["language"],
        "content_label": case["content_label"],
        "quality": case["quality"],
        "validation_status": case.get("validation_status", REQUIRED_VALIDATION_STATUS),
        "ocr_status": ocr_status,
        "ocr_available": extraction.ocr_available,
        "ocr_used": extraction.ocr_used,
        "method": extraction.method,
        "provenance": extraction.provenance,
        "warning_count": len(extraction.warnings),
        "warnings": list(extraction.warnings),
        "required_languages": required_languages,
        "available_languages": available_languages,
        "preflight_passed": bool(preflight.get("passed")),
        "preflight_message": preflight.get("message", ""),
        "tesseract_version": signals.get("ocr_engine_version"),
        "pytesseract_version": signals.get("pytesseract_version"),
        "ground_truth_text": ground_truth,
        "ocr_text": hypothesis,
        "char_edit_distance": char_edits,
        "char_reference_length": len(ground_truth),
        "word_edit_distance": word_edits,
        "word_reference_length": len(gt_words),
        "cer": _ratio(char_edits, len(ground_truth)),
        "wer": _ratio(word_edits, len(gt_words)),
        "matched_snippets": snippet_result["matched_snippets"],
        "total_snippets": snippet_result["total_snippets"],
        "suspicious_snippet_recall": snippet_result["recall"],
        "snippet_matches": snippet_result["matches"],
        "confidence_distribution": confidence_distribution(confidences),
        "evidence_retention": retention,
        # Private aggregate input removed before the report is serialized.
        "_confidences": confidences,
    }


def _group_metrics(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    status_counts = {status.value: 0 for status in OcrStatus}
    for result in results:
        status_counts[result["ocr_status"]] = status_counts.get(result["ocr_status"], 0) + 1

    cer_values = [r["cer"] for r in results if r["cer"] is not None]
    wer_values = [r["wer"] for r in results if r["wer"] is not None]
    total_char_edits = sum(r["char_edit_distance"] for r in results)
    total_char_reference = sum(r["char_reference_length"] for r in results)
    total_word_edits = sum(r["word_edit_distance"] for r in results)
    total_word_reference = sum(r["word_reference_length"] for r in results)

    matched_snippets = sum(r["matched_snippets"] for r in results)
    total_snippets = sum(r["total_snippets"] for r in results)
    confidences: List[Optional[float]] = []
    for result in results:
        confidences.extend(result.get("_confidences", []))

    return {
        "cases": len(results),
        "ocr_status_counts": status_counts,
        "cer_macro": _mean(cer_values),
        "cer_micro": _ratio(total_char_edits, total_char_reference),
        "cer_defined_cases": len(cer_values),
        "wer_macro": _mean(wer_values),
        "wer_micro": _ratio(total_word_edits, total_word_reference),
        "wer_defined_cases": len(wer_values),
        "matched_snippets": matched_snippets,
        "total_snippets": total_snippets,
        "suspicious_snippet_recall": _ratio(matched_snippets, total_snippets),
        "confidence_distribution": confidence_distribution(confidences),
    }


def _group_by(
    results: Sequence[Dict[str, Any]],
    key: str,
    order: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    if order is not None:
        for value in order:
            grouped[value] = []
    for result in results:
        value = result[key]
        grouped.setdefault(value, []).append(result)
    return {
        value: _group_metrics(group_results)
        for value, group_results in grouped.items()
        if group_results
    }


def _availability_by_language(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, int]] = {}
    for result in results:
        required = result.get("required_languages") or []
        available = set(result.get("available_languages") or [])
        for language in required:
            bucket = buckets.setdefault(
                language, {"available_runs": 0, "total_runs": 0}
            )
            bucket["total_runs"] += 1
            if language in available:
                bucket["available_runs"] += 1

    report: Dict[str, Any] = {}
    for language, bucket in sorted(buckets.items()):
        report[language] = {
            **bucket,
            "availability_rate": _ratio(bucket["available_runs"], bucket["total_runs"]),
        }
    return report


def _aggregate_evidence_retention(
    results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    retentions = [result["evidence_retention"] for result in results]
    total_tokens = sum(r["token_count"] for r in retentions)
    ocr_cases = [r for r in retentions if r["token_count"] > 0]
    return {
        "cases_with_ocr_tokens": len(ocr_cases),
        "total_ocr_tokens": total_tokens,
        "tokens_with_confidence": sum(r["tokens_with_confidence"] for r in retentions),
        "tokens_with_bbox": sum(r["tokens_with_bbox"] for r in retentions),
        "tokens_with_valid_offsets": sum(
            r["tokens_with_valid_offsets"] for r in retentions
        ),
        "low_confidence_tokens": sum(r["low_confidence_tokens"] for r in retentions),
        "zero_or_negative_confidence_tokens": sum(
            r["zero_or_negative_confidence_tokens"] for r in retentions
        ),
        "cases_evidence_complete": sum(
            1 for r in retentions if r["evidence_complete"]
        ),
        "all_tokens_have_valid_offsets": all(
            r["all_tokens_have_valid_offsets"] for r in retentions
        ),
        "all_ocr_cases_evidence_complete": all(
            r["evidence_complete"] for r in ocr_cases
        )
        if ocr_cases
        else False,
    }


def run_ocr_evaluation(
    manifest: Dict[str, Any],
    dataset_dir: Path,
    *,
    extractor: Extractor = extract_image,
) -> Dict[str, Any]:
    """Evaluate every manifest case and return an OCR-quality report."""
    cases = manifest["cases"]
    dataset_dir = Path(dataset_dir)
    results = [
        evaluate_case(case, dataset_dir, extractor=extractor) for case in cases
    ]

    languages = iter_dataset_languages(cases)
    quality_order = ["clean", "degraded"]
    combined_order = [
        f"{language}__{quality}"
        for language in languages
        for quality in quality_order
    ]
    for result in results:
        result["_language_quality"] = f"{result['language']}__{result['quality']}"

    overall = _group_metrics(results)
    by_language = _group_by(results, "language", order=languages)
    by_quality = _group_by(results, "quality", order=quality_order)
    by_language_and_quality = _group_by(
        results, "_language_quality", order=combined_order
    )

    tesseract_versions = sorted(
        {
            result["tesseract_version"]
            for result in results
            if result.get("tesseract_version")
        }
    )
    pytesseract_versions = sorted(
        {
            result["pytesseract_version"]
            for result in results
            if result.get("pytesseract_version")
        }
    )

    public_case_results: List[Dict[str, Any]] = []
    for result in results:
        public_case_results.append(
            {
                key: value
                for key, value in result.items()
                if not key.startswith("_")
            }
        )

    return {
        "schema_version": 1,
        "framework": "ocr_quality_evaluation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": manifest.get("dataset_id"),
        "validation_status": manifest.get("validation_status"),
        "scope_note": (
            "OCR-only quality evaluation. Detector precision, recall, F1, and "
            "false-positive rate are intentionally not computed or mixed into "
            "this report."
        ),
        "configuration": {
            "ocr_lang": OCR_LANG,
            "ocr_config": OCR_CONFIG,
            "required_languages": list(OCR_REQUIRED_LANGUAGES),
            "tesseract_versions": tesseract_versions,
            "pytesseract_versions": pytesseract_versions,
        },
        "summary": {
            "total_cases": len(results),
            "ocr_status_counts": overall["ocr_status_counts"],
            "availability_by_language": _availability_by_language(results),
            "overall": overall,
            "by_language": by_language,
            "by_quality": by_quality,
            "by_language_and_quality": by_language_and_quality,
            "evidence_retention": _aggregate_evidence_retention(results),
        },
        "case_results": public_case_results,
    }


def evaluate_dataset(
    manifest_path: Path,
    *,
    extractor: Extractor = extract_image,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load a validated manifest, run OCR evaluation, and optionally save JSON."""
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    report = run_ocr_evaluation(
        manifest, manifest_path.parent, extractor=extractor
    )
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return report
