"""
Image metadata and OCR extractor supporting PNG, JPEG, and WEBP formats.
Degrades gracefully when Pillow or Tesseract OCR is unavailable.

Stage 1/2 follow the Stage 0 OCR findings:
  * ``tam+eng`` is requested explicitly with the verified ``--psm 6`` config.
  * Tamil and English language data availability is preflighted before OCR.
  * Missing Tamil or English is reported explicitly and never silently falls
    back to English-only OCR.
  * All non-empty OCR tokens are retained regardless of confidence, with exact
    text offsets, confidence values, and bounding boxes.
  * Extraction exposes an explicit ``ocr_status`` (``used``, ``failed``,
    ``no_text_detected``, ``not_applicable``, ``language_unavailable``).
"""
from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Tuple

from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    make_content_segment,
)
from app.core.deps import check_dependency
from app.core.ocr_runtime import configure_tesseract
from app.extractors.base import char_count, word_count
from app.schemas.content import (
    BoundingBox,
    OcrToken,
    SegmentType,
    SourceLocation,
)
from app.schemas.models import (
    ContentSegment,
    ExtractionResult,
    ExtractionStatus,
    OcrStatus,
)

OCR_REQUIRED_LANGUAGES: Tuple[str, ...] = ("tam", "eng")
OCR_LANG = "tam+eng"
OCR_CONFIG = "--psm 6"
OCR_LOW_CONFIDENCE_THRESHOLD = 60.0


def check_tesseract_languages(
    pytesseract_module: Any,
    required: Tuple[str, ...] = OCR_REQUIRED_LANGUAGES,
) -> Tuple[bool, List[str], str]:
    """Preflight required Tesseract language data before any OCR execution.

    Returns ``(passed, available_languages, message)``. Any failure to verify
    language availability fails closed so an English-only fallback cannot be
    silently accepted as Tamil+English OCR.
    """
    try:
        raw_languages = pytesseract_module.get_languages(config="")
        if isinstance(raw_languages, str):
            languages = [part.strip() for part in raw_languages.splitlines() if part.strip()]
        else:
            languages = [str(lang).strip() for lang in raw_languages if str(lang).strip()]
    except Exception as exc:  # noqa: BLE001 - fail closed on any preflight error
        return (
            False,
            [],
            f"Could not verify Tesseract language availability: {exc}. "
            "Refusing OCR rather than risking an English-only fallback.",
        )

    missing = [lang for lang in required if lang not in languages]
    if missing:
        return (
            False,
            languages,
            "Required Tesseract language data missing: "
            f"{', '.join(missing)}. Refusing OCR rather than falling back to English-only.",
        )
    return True, languages, ""


def _data_column(data: Dict[str, Any], key: str, index: int, default: Any = "") -> Any:
    column = data.get(key)
    if not isinstance(column, (list, tuple)) or index >= len(column):
        return default
    return column[index]


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _token_bbox(data: Dict[str, Any], index: int) -> Optional[BoundingBox]:
    left = _as_float(_data_column(data, "left", index, None))
    top = _as_float(_data_column(data, "top", index, None))
    width = _as_float(_data_column(data, "width", index, None))
    height = _as_float(_data_column(data, "height", index, None))
    if left is None or top is None or width is None or height is None:
        return None
    return BoundingBox(
        x0=left,
        y0=top,
        x1=left + width,
        y1=top + height,
    )


def build_ocr_text_and_tokens(data: Any) -> Tuple[str, List[OcrToken]]:
    """Reconstruct OCR text from Tesseract data while retaining every token.

    Tokens are grouped by (page, block, paragraph, line) in encounter order.
    Low-confidence tokens (including confidence 0 and -1) are never filtered.
    """
    if not isinstance(data, dict):
        return "", []

    texts = data.get("text")
    if not isinstance(texts, (list, tuple)):
        return "", []

    grouped: "Dict[Tuple[int, int, int, int], List[Dict[str, Any]]]" = {}
    for index in range(len(texts)):
        raw_text = texts[index]
        token_text = str(raw_text).strip() if raw_text is not None else ""
        if not token_text:
            continue

        key = (
            _as_int(_data_column(data, "page_num", index, 1), 1) or 1,
            _as_int(_data_column(data, "block_num", index, 0), 0) or 0,
            _as_int(_data_column(data, "par_num", index, 0), 0) or 0,
            _as_int(_data_column(data, "line_num", index, 0), 0) or 0,
        )
        grouped.setdefault(key, []).append(
            {
                "text": token_text,
                "confidence": _as_float(_data_column(data, "conf", index, None)),
                "bbox": _token_bbox(data, index),
                "word_num": _as_int(_data_column(data, "word_num", index, None)),
            }
        )

    lines: List[str] = []
    tokens: List[OcrToken] = []
    cursor = 0

    for key, items in grouped.items():
        page_num, block_num, par_num, line_num = key
        line_text = " ".join(item["text"] for item in items)
        if lines:
            cursor += 1  # newline separator between OCR lines
        line_start = cursor
        position = line_start

        for item_index, item in enumerate(items):
            if item_index > 0:
                position += 1  # single space between tokens on a line
            start = position
            end = start + len(item["text"])
            tokens.append(
                OcrToken(
                    text=item["text"],
                    start=start,
                    end=end,
                    confidence=item["confidence"],
                    bbox=item["bbox"],
                    page_num=page_num,
                    block_num=block_num,
                    par_num=par_num,
                    line_num=line_num,
                    word_num=item["word_num"],
                )
            )
            position = end

        lines.append(line_text)
        cursor = line_start + len(line_text)

    return "\n".join(lines), tokens


def _union_bbox(boxes: List[BoundingBox]) -> Optional[BoundingBox]:
    if not boxes:
        return None
    return BoundingBox(
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )


def extract_image(content: bytes, filename: str = "image") -> ExtractionResult:
    """
    Extract image dimensions, mode, EXIF metadata, and OCR-extracted text if
    Tesseract is available. Reports the exact OCR outcome without pretending
    OCR succeeded or that an unreadable image is free of text-based attacks.
    """
    pil_dep = check_dependency("PIL")
    warnings: List[str] = []
    formatting_signals: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}

    if not pil_dep.available:
        return ExtractionResult(
            method="image_unavailable",
            text="",
            warnings=["Pillow not available. Cannot process image."],
            provenance="image",
            ocr_status=OcrStatus.FAILED,
            extraction_status=ExtractionStatus.UNAVAILABLE,
        )

    from PIL import ExifTags, Image

    try:
        img = Image.open(io.BytesIO(content))
        width, height = img.size
        mode = img.mode
        format_ = img.format or "unknown"
        image_bbox = BoundingBox(x0=0.0, y0=0.0, x1=float(width), y1=float(height))

        ocr_status = OcrStatus.FAILED
        extraction_status = ExtractionStatus.FAILED
        formatting_signals = {
            "width": width,
            "height": height,
            "mode": mode,
            "format": format_,
            "ocr_lang": OCR_LANG,
            "ocr_config": OCR_CONFIG,
            "ocr_requested_languages": list(OCR_REQUIRED_LANGUAGES),
            "ocr_language_preflight": {
                "required": list(OCR_REQUIRED_LANGUAGES),
                "available": [],
                "passed": False,
                "message": "",
            },
            "ocr_status": ocr_status.value,
        }

        # EXIF metadata extraction
        try:
            exif_data = img._getexif()
            if exif_data:
                metadata = {
                    ExifTags.TAGS.get(k, str(k)): str(v)[:100]
                    for k, v in exif_data.items()
                    if isinstance(v, (str, int, float, bytes))
                }
        except Exception:
            pass

        # OCR check
        tesseract_dep = check_dependency("pytesseract")
        ocr_available = False
        ocr_used = False
        ocr_text = ""
        ocr_tokens: List[OcrToken] = []
        segments: List[ContentSegment] = []

        if tesseract_dep.available:
            try:
                import pytesseract

                configure_tesseract(pytesseract)

                # Verify the Tesseract binary is actually callable before
                # reporting OCR as available.
                tesseract_version = pytesseract.get_tesseract_version()
                formatting_signals["ocr_engine_version"] = str(tesseract_version)
                formatting_signals["pytesseract_version"] = getattr(
                    pytesseract, "__version__", None
                )
            except Exception as e:
                formatting_signals["ocr_language_preflight"]["message"] = str(e)
                warnings.append(
                    f"OCR unavailable (failed): {e}. "
                    "Install Tesseract binary for OCR support. "
                    "Cannot confirm image is free of text-based attacks."
                )
            else:
                language_ok, available_languages, language_message = (
                    check_tesseract_languages(pytesseract)
                )
                formatting_signals["ocr_language_preflight"] = {
                    "required": list(OCR_REQUIRED_LANGUAGES),
                    "available": available_languages,
                    "passed": language_ok,
                    "message": language_message,
                }
                if not language_ok:
                    # Fail closed: never run an implicit English-only fallback.
                    ocr_status = OcrStatus.LANGUAGE_UNAVAILABLE
                    warnings.append(
                        f"OCR unavailable (language_unavailable): {language_message} "
                        "Cannot confirm image is free of text-based attacks."
                    )
                else:
                    ocr_available = True
                    try:
                        data = pytesseract.image_to_data(
                            img,
                            lang=OCR_LANG,
                            config=OCR_CONFIG,
                            output_type="dict",
                        )
                        ocr_text, ocr_tokens = build_ocr_text_and_tokens(data)
                        formatting_signals["ocr_token_count"] = len(ocr_tokens)
                        formatting_signals["ocr_all_tokens_retained"] = True
                    except Exception as e:
                        ocr_status = OcrStatus.FAILED
                        warnings.append(
                            f"OCR failed (failed): {e}. "
                            "Cannot confirm image is free of text-based attacks."
                        )
                    else:
                        if ocr_text and ocr_tokens:
                            ocr_status = OcrStatus.USED
                            ocr_used = True
                            extraction_status = ExtractionStatus.EXTRACTED
                        else:
                            # OCR ran successfully but produced no tokens. This
                            # is distinct from failure and still cannot establish
                            # that the image contains no visual text.
                            ocr_status = OcrStatus.NO_TEXT_DETECTED
                            extraction_status = ExtractionStatus.NO_TEXT
                            warnings.append(
                                "OCR completed (no_text_detected) but no text was detected. "
                                "Cannot confirm image is free of text-based attacks."
                            )
        else:
            formatting_signals["ocr_language_preflight"]["message"] = (
                "pytesseract is not available"
            )
            warnings.append(
                "Tesseract OCR not available (failed). Text in images cannot be analyzed. "
                "Install pytesseract and the Tesseract binary for OCR support. "
                f"Hint: {tesseract_dep.install_hint}"
            )

        formatting_signals["ocr_status"] = ocr_status.value

        if ocr_used and ocr_text:
            confidences = [
                token.confidence for token in ocr_tokens if token.confidence is not None
            ]
            mean_confidence = (
                round(sum(confidences) / len(confidences), 3) if confidences else None
            )
            token_bboxes = [token.bbox for token in ocr_tokens if token.bbox is not None]
            ocr_bbox = _union_bbox(token_bboxes) or image_bbox
            low_confidence_count = sum(
                1
                for token in ocr_tokens
                if token.confidence is not None
                and token.confidence < OCR_LOW_CONFIDENCE_THRESHOLD
            )
            segments.append(
                make_content_segment(
                    segment_type=SegmentType.OCR_TEXT,
                    segment_id=allocate_segment_id(segments),
                    text=ocr_text,
                    provenance="image_ocr",
                    is_visible=True,
                    source_location=SourceLocation(
                        kind="image",
                        bbox=image_bbox,
                        details={
                            "filename": filename,
                            "width": width,
                            "height": height,
                            "ocr_languages": OCR_LANG,
                            "ocr_config": OCR_CONFIG,
                        },
                    ),
                    document_start=0,
                    document_end=len(ocr_text),
                    bbox=ocr_bbox,
                    confidence=mean_confidence,
                    ocr_tokens=ocr_tokens,
                    metadata={
                        "ocr_languages": OCR_LANG,
                        "ocr_config": OCR_CONFIG,
                        "available_languages": formatting_signals[
                            "ocr_language_preflight"
                        ]["available"],
                        "token_count": len(ocr_tokens),
                        "low_confidence_threshold": OCR_LOW_CONFIDENCE_THRESHOLD,
                        "low_confidence_token_count": low_confidence_count,
                        "tokens_without_confidence": sum(
                            1 for token in ocr_tokens if token.confidence is None
                        ),
                        "min_confidence": min(confidences) if confidences else None,
                        "mean_confidence": mean_confidence,
                    },
                )
            )

        result = ExtractionResult(
            method="image_pil_ocr" if ocr_used else "image_pil_only",
            text=ocr_text,
            word_count=word_count(ocr_text),
            char_count=char_count(ocr_text),
            ocr_available=ocr_available,
            ocr_used=ocr_used,
            ocr_status=ocr_status,
            extraction_status=extraction_status,
            formatting_signals=formatting_signals,
            metadata=metadata,
            provenance="image_ocr" if ocr_used else "image_metadata_only",
            warnings=warnings,
        )
        return finalize_extraction(result, segments)

    except Exception:
        return ExtractionResult(
            method="image_error",
            text="",
            warnings=[
                "Image processing failed: the image could not be decoded or processed."
            ],
            provenance="image",
            ocr_status=OcrStatus.FAILED,
            extraction_status=ExtractionStatus.FAILED,
        )
