"""
PDF document extractor.
Extracts the text layer, inspects text spans for tiny fonts and
low-contrast/white text, and falls back to strict Tamil+English OCR for
image-only/scanned pages that have no text layer.

Stage 1 records one PDF_TEXT ContentSegment per page with page number and page
bounding box, and exact page offsets for low-visibility span signals. OCR
fallback pages record OCR_TEXT segments with the same page offsets. Missing
Tesseract language data fails closed as ``language_unavailable`` and never
falls back to English-only OCR.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    has_extractable_text,
    make_content_segment,
)
from app.core.deps import check_dependency
from app.core.ocr_runtime import configure_tesseract
from app.extractors.base import char_count, word_count
from app.extractors.image import (
    OCR_CONFIG,
    OCR_LANG,
    OCR_LOW_CONFIDENCE_THRESHOLD,
    OCR_REQUIRED_LANGUAGES,
    build_ocr_text_and_tokens,
    check_tesseract_languages,
)
from app.schemas.content import BoundingBox, OcrToken, SegmentType, SourceLocation
from app.schemas.models import (
    ContentSegment,
    ExtractionResult,
    ExtractionStatus,
    OcrStatus,
)

PDF_ENCRYPTED_WARNING = (
    "PDF is encrypted or password-protected and cannot be extracted. "
    "Manual review is required."
)
PDF_OCR_RENDER_DPI = 200


def _locate_pdf_text(
    page_text: str,
    raw_text: str,
    search_cursor: int,
) -> Tuple[Optional[Tuple[int, int]], int]:
    """Locate a PDF span's stripped text in the page text.

    Returns ((start, end) or None, next_search_cursor). Sequential searching in
    PyMuPDF reading order resolves duplicate span texts to their first matching
    occurrence and falls back to a full-page search if ordering differs.
    """
    if not raw_text:
        return None, search_cursor
    stripped = raw_text.strip()
    if not stripped:
        return None, search_cursor

    index = page_text.find(raw_text, search_cursor)
    if index >= 0:
        leading = len(raw_text) - len(raw_text.lstrip())
        start = index + leading
        end = start + len(stripped)
        cursor = index + len(raw_text)
        if start <= end <= len(page_text) and page_text[start:end] == stripped:
            return (start, end), cursor

    start = page_text.find(stripped, search_cursor)
    if start < 0:
        start = page_text.find(stripped)
    if start < 0:
        return None, search_cursor
    return (start, start + len(stripped)), start + len(stripped)


def _preflight_pdf_ocr() -> Dict[str, Any]:
    """Preflight Pillow, pytesseract, Tesseract, and language data once."""
    state: Dict[str, Any] = {
        "ready": False,
        "available": False,
        "pytesseract": None,
        "language_preflight": {
            "required": list(OCR_REQUIRED_LANGUAGES),
            "available": [],
            "passed": False,
            "message": "",
        },
        "engine_version": None,
        "pytesseract_version": None,
        "status": OcrStatus.FAILED,
        "warning": None,
    }
    pil_dep = check_dependency("PIL")
    tess_dep = check_dependency("pytesseract")
    if not pil_dep.available:
        state["language_preflight"]["message"] = "Pillow is not available"
        state["warning"] = (
            "OCR unavailable (failed): Pillow is not available. "
            "Cannot confirm scanned PDF pages are free of text-based attacks."
        )
        return state
    if not tess_dep.available:
        state["language_preflight"]["message"] = "pytesseract is not available"
        state["warning"] = (
            "Tesseract OCR not available (failed). Text in scanned PDF pages cannot "
            "be analyzed. Install pytesseract and the Tesseract binary for OCR "
            f"support. Hint: {tess_dep.install_hint}. "
            "Cannot confirm scanned PDF pages are free of text-based attacks."
        )
        return state

    try:
        import pytesseract

        configure_tesseract(pytesseract)
        tesseract_version = pytesseract.get_tesseract_version()
    except Exception as exc:  # noqa: BLE001 - fail closed on OCR setup errors
        state["language_preflight"]["message"] = str(exc)
        state["warning"] = (
            f"OCR unavailable (failed): {exc}. "
            "Install Tesseract binary for OCR support. "
            "Cannot confirm scanned PDF pages are free of text-based attacks."
        )
        return state

    state["pytesseract"] = pytesseract
    state["engine_version"] = str(tesseract_version)
    state["pytesseract_version"] = getattr(pytesseract, "__version__", None)
    language_ok, available_languages, language_message = check_tesseract_languages(
        pytesseract
    )
    state["language_preflight"] = {
        "required": list(OCR_REQUIRED_LANGUAGES),
        "available": available_languages,
        "passed": language_ok,
        "message": language_message,
    }
    if not language_ok:
        state["status"] = OcrStatus.LANGUAGE_UNAVAILABLE
        state["warning"] = (
            f"OCR unavailable (language_unavailable): {language_message} "
            "Cannot confirm scanned PDF pages are free of text-based attacks."
        )
        return state

    state["ready"] = True
    state["available"] = True
    state["status"] = OcrStatus.NO_TEXT_DETECTED
    return state


def _ocr_pdf_page(
    page: Any,
    page_num: int,
    ocr_state: Dict[str, Any],
) -> Tuple[str, List[OcrToken], Optional[str]]:
    """Render and OCR one scanned page.

    Returns ``(text, tokens, failure_message)``. A failure message means OCR
    could not complete for this page; an empty message with empty text means
    OCR completed successfully but detected no tokens.
    """
    try:
        from PIL import Image

        pixmap = page.get_pixmap(dpi=PDF_OCR_RENDER_DPI)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
    except Exception as exc:  # noqa: BLE001 - fail closed on render errors
        return (
            "",
            [],
            f"OCR failed (failed) on page {page_num}: {exc}. "
            "Cannot confirm scanned PDF pages are free of text-based attacks.",
        )

    try:
        data = ocr_state["pytesseract"].image_to_data(
            image,
            lang=OCR_LANG,
            config=OCR_CONFIG,
            output_type="dict",
        )
        text, tokens = build_ocr_text_and_tokens(data)
        return text, tokens, None
    except Exception as exc:  # noqa: BLE001 - fail closed on OCR errors
        return (
            "",
            [],
            f"OCR failed (failed) on page {page_num}: {exc}. "
            "Cannot confirm scanned PDF pages are free of text-based attacks.",
        )


def extract_pdf(content: bytes) -> ExtractionResult:
    """
    Extract PDF text layer using PyMuPDF and run strict Tamil+English OCR on
    image-only pages that have no text layer.
    Inspects text span properties for tiny font (<3pt), white text (color=16777215),
    and near-white text (RGB >240). Encrypted/password-protected PDFs are
    reported explicitly and never treated as verified-benign.
    """
    fitz_dep = check_dependency("fitz")
    if not fitz_dep.available:
        return ExtractionResult(
            method="pdf_unavailable",
            text="",
            warnings=[
                f"PyMuPDF not available: {fitz_dep.install_hint}. Cannot extract PDF text."
            ],
            provenance="pdf",
            extraction_status=ExtractionStatus.UNAVAILABLE,
        )

    try:
        import pymupdf  # Modern PyMuPDF API
    except ImportError:
        try:
            import fitz as pymupdf  # Legacy fallback
        except ImportError:
            return ExtractionResult(
                method="pdf_unavailable",
                text="",
                warnings=["PyMuPDF not available. Cannot extract PDF text."],
                provenance="pdf",
                extraction_status=ExtractionStatus.UNAVAILABLE,
            )

    warnings: List[str] = []
    full_text_parts: List[str] = []
    segments: List[ContentSegment] = []
    document_cursor = 0
    formatting_signals: Dict[str, Any] = {
        "pages": [],
        "suspicious_text_properties": [],
    }

    ocr_state: Optional[Dict[str, Any]] = None
    ocr_status = OcrStatus.NOT_APPLICABLE
    ocr_available = False
    ocr_used = False
    ocr_pages: List[Dict[str, Any]] = []
    any_text_layer_content = False

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
        if bool(getattr(doc, "is_encrypted", False)) or bool(
            getattr(doc, "needs_pass", False)
        ):
            doc.close()
            return ExtractionResult(
                method="pdf_encrypted",
                text="",
                provenance="pdf",
                warnings=[PDF_ENCRYPTED_WARNING],
                formatting_signals={"encrypted": True},
                extraction_status=ExtractionStatus.ENCRYPTED,
            )

        page_count = doc.page_count

        for page_num in range(page_count):
            page = doc[page_num]
            page_text = page.get_text("text")
            has_page_text = bool(page_text.strip())
            page_segment_id = (
                allocate_segment_id(segments) if has_page_text else None
            )
            page_signals: List[Dict[str, Any]] = []
            block_summaries: List[Dict[str, Any]] = []
            search_cursor = 0
            effective_text = page_text

            if has_page_text:
                any_text_layer_content = True

            try:
                blocks = page.get_text("dict")["blocks"]
                for block in blocks:
                    if block.get("type") != 0:  # text block
                        continue
                    block_bbox = BoundingBox.from_values(block.get("bbox"))
                    lines = block.get("lines", [])
                    block_summaries.append(
                        {
                            "block_number": block.get("number"),
                            "bbox": block_bbox.model_dump() if block_bbox else None,
                            "line_count": len(lines),
                        }
                    )
                    for line in lines:
                        for span in line.get("spans", []):
                            raw_text = span.get("text", "") or ""
                            text_val = raw_text.strip()
                            offsets, search_cursor = _locate_pdf_text(
                                page_text, raw_text, search_cursor
                            )
                            if not text_val:
                                continue

                            size = span.get("size", 12)
                            color = span.get("color", 0)

                            suspicious: List[str] = []
                            # Tiny font (<3pt)
                            if size < 3 and text_val:
                                suspicious.append(f"tiny-font:{size}pt")
                            # Pure white text on white background
                            if color == 16777215 and text_val:
                                suspicious.append("white-text")
                            # Near-white threshold
                            r = (color >> 16) & 0xFF
                            g = (color >> 8) & 0xFF
                            b = color & 0xFF
                            if r > 240 and g > 240 and b > 240 and text_val:
                                suspicious.append(f"near-white-text:rgb({r},{g},{b})")

                            if suspicious:
                                signal: Dict[str, Any] = {
                                    "page": page_num + 1,
                                    "text": text_val[:200],
                                    "size": size,
                                    "color": color,
                                    "suspicious": suspicious,
                                }
                                if page_segment_id is not None:
                                    signal["segment_id"] = page_segment_id
                                if offsets is not None:
                                    signal["span_start"] = offsets[0]
                                    signal["span_end"] = offsets[1]
                                page_signals.append(signal)

                formatting_signals["pages"].append(
                    {"page": page_num + 1, "signals": page_signals}
                )
                if page_signals:
                    formatting_signals["suspicious_text_properties"].extend(page_signals)
            except Exception as e:
                warnings.append(f"Page {page_num + 1} property inspection error: {e}")

            if has_page_text and page_segment_id is not None:
                rect = page.rect
                page_bbox = BoundingBox(
                    x0=float(rect.x0),
                    y0=float(rect.y0),
                    x1=float(rect.x1),
                    y1=float(rect.y1),
                )
                segments.append(
                    make_content_segment(
                        segment_type=SegmentType.PDF_TEXT,
                        segment_id=page_segment_id,
                        text=page_text,
                        provenance="pdf_text_layer",
                        is_visible=True,
                        source_location=SourceLocation(
                            kind="pdf_page",
                            page=page_num + 1,
                            bbox=page_bbox,
                            details={"text_block_count": len(block_summaries)},
                        ),
                        document_start=document_cursor,
                        document_end=document_cursor + len(page_text),
                        bbox=page_bbox,
                        metadata={
                            "page": page_num + 1,
                            "text_blocks": block_summaries,
                        },
                    )
                )

            # OCR fallback for pages without a text layer that contain images.
            if not has_page_text:
                try:
                    page_images = page.get_images(full=True)
                except Exception:  # noqa: BLE001 - image inspection is best effort
                    page_images = []

                if page_images:
                    if ocr_state is None:
                        ocr_state = _preflight_pdf_ocr()
                        ocr_available = bool(ocr_state["available"])
                        ocr_status = ocr_state["status"]
                        if ocr_state.get("warning"):
                            warnings.append(ocr_state["warning"])
                    if ocr_state["ready"]:
                        page_ocr_text, page_ocr_tokens, failure = _ocr_pdf_page(
                            page, page_num + 1, ocr_state
                        )
                        page_record: Dict[str, Any] = {
                            "page": page_num + 1,
                            "image_count": len(page_images),
                            "status": "no_text_detected",
                            "token_count": 0,
                        }
                        if failure:
                            page_record["status"] = "failed"
                            if not ocr_used:
                                ocr_status = OcrStatus.FAILED
                            warnings.append(failure)
                        elif page_ocr_text and page_ocr_tokens:
                            effective_text = page_ocr_text
                            ocr_used = True
                            ocr_status = OcrStatus.USED
                            page_record["status"] = "used"
                            page_record["token_count"] = len(page_ocr_tokens)
                            confidences = [
                                token.confidence
                                for token in page_ocr_tokens
                                if token.confidence is not None
                            ]
                            mean_confidence = (
                                round(sum(confidences) / len(confidences), 3)
                                if confidences
                                else None
                            )
                            low_confidence_count = sum(
                                1
                                for token in page_ocr_tokens
                                if token.confidence is not None
                                and token.confidence < OCR_LOW_CONFIDENCE_THRESHOLD
                            )
                            rect = page.rect
                            page_bbox = BoundingBox(
                                x0=float(rect.x0),
                                y0=float(rect.y0),
                                x1=float(rect.x1),
                                y1=float(rect.y1),
                            )
                            token_bboxes = [
                                token.bbox
                                for token in page_ocr_tokens
                                if token.bbox is not None
                            ]
                            if token_bboxes:
                                ocr_bbox = BoundingBox(
                                    x0=min(box.x0 for box in token_bboxes),
                                    y0=min(box.y0 for box in token_bboxes),
                                    x1=max(box.x1 for box in token_bboxes),
                                    y1=max(box.y1 for box in token_bboxes),
                                )
                            else:
                                ocr_bbox = page_bbox
                            segments.append(
                                make_content_segment(
                                    segment_type=SegmentType.OCR_TEXT,
                                    segment_id=allocate_segment_id(segments),
                                    text=page_ocr_text,
                                    provenance="pdf_ocr",
                                    is_visible=True,
                                    source_location=SourceLocation(
                                        kind="pdf_page",
                                        page=page_num + 1,
                                        bbox=page_bbox,
                                        details={
                                            "ocr_languages": OCR_LANG,
                                            "ocr_config": OCR_CONFIG,
                                            "render_dpi": PDF_OCR_RENDER_DPI,
                                        },
                                    ),
                                    document_start=document_cursor,
                                    document_end=document_cursor
                                    + len(page_ocr_text),
                                    bbox=ocr_bbox,
                                    confidence=mean_confidence,
                                    ocr_tokens=page_ocr_tokens,
                                    metadata={
                                        "page": page_num + 1,
                                        "ocr_languages": OCR_LANG,
                                        "ocr_config": OCR_CONFIG,
                                        "token_count": len(page_ocr_tokens),
                                        "low_confidence_threshold": OCR_LOW_CONFIDENCE_THRESHOLD,
                                        "low_confidence_token_count": low_confidence_count,
                                        "tokens_without_confidence": sum(
                                            1
                                            for token in page_ocr_tokens
                                            if token.confidence is None
                                        ),
                                        "min_confidence": min(confidences)
                                        if confidences
                                        else None,
                                        "mean_confidence": mean_confidence,
                                    },
                                )
                            )
                        else:
                            if not ocr_used and ocr_status != OcrStatus.FAILED:
                                ocr_status = OcrStatus.NO_TEXT_DETECTED
                            warnings.append(
                                f"OCR completed (no_text_detected) on page {page_num + 1} "
                                "but no text was detected. Cannot confirm scanned PDF "
                                "pages are free of text-based attacks."
                            )
                        ocr_pages.append(page_record)
                    else:
                        ocr_pages.append(
                            {
                                "page": page_num + 1,
                                "image_count": len(page_images),
                                "status": ocr_status.value,
                                "token_count": 0,
                            }
                        )

            full_text_parts.append(effective_text)
            document_cursor += len(effective_text) + 2  # "\n\n" page separator

        doc.close()
        full_text = "\n\n".join(full_text_parts)

        if ocr_state is not None:
            if ocr_used:
                ocr_status = OcrStatus.USED
            elif not ocr_state["ready"]:
                ocr_status = ocr_state["status"]
            formatting_signals["ocr"] = {
                "status": ocr_status.value,
                "available": ocr_available,
                "used": ocr_used,
                "language_preflight": ocr_state["language_preflight"],
                "engine_version": ocr_state["engine_version"],
                "pytesseract_version": ocr_state["pytesseract_version"],
                "pages": ocr_pages,
            }
        formatting_signals["ocr_status"] = ocr_status.value

        if formatting_signals["suspicious_text_properties"]:
            warnings.append(
                f"Found {len(formatting_signals['suspicious_text_properties'])} text span(s) "
                "with suspicious visual properties (tiny font / white text)."
            )

        has_content = bool(full_text.strip()) or any(
            (segment.text or "").strip() for segment in segments
        )
        if has_content:
            extraction_status = ExtractionStatus.EXTRACTED
        elif ocr_state is not None and not ocr_used and ocr_status in (
            OcrStatus.FAILED,
            OcrStatus.LANGUAGE_UNAVAILABLE,
        ):
            extraction_status = ExtractionStatus.FAILED
        else:
            extraction_status = ExtractionStatus.NO_TEXT

        if ocr_used and any_text_layer_content:
            provenance = "pdf_text_layer_and_ocr"
        elif ocr_used:
            provenance = "pdf_ocr"
        else:
            provenance = "pdf_text_layer"

        result = ExtractionResult(
            method="pdf_pymupdf",
            text=full_text,
            page_count=page_count,
            word_count=word_count(full_text),
            char_count=char_count(full_text),
            ocr_available=ocr_available,
            ocr_used=ocr_used,
            ocr_status=ocr_status,
            extraction_status=extraction_status,
            formatting_signals=formatting_signals,
            provenance=provenance,
            warnings=warnings,
        )
        finalize_extraction(result, segments)
        # Keep explicit OCR-failure status; a page with no extractable content
        # but successful extraction remains no_text.
        if not extraction_status == ExtractionStatus.FAILED:
            extraction_status = (
                ExtractionStatus.EXTRACTED
                if has_extractable_text(result)
                else ExtractionStatus.NO_TEXT
            )
            result.extraction_status = extraction_status
        return result

    except Exception as e:
        return ExtractionResult(
            method="pdf_error",
            text="",
            warnings=[f"PDF extraction failed: {e}"],
            provenance="pdf",
            extraction_status=ExtractionStatus.FAILED,
        )
