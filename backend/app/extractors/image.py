"""
Image metadata and OCR extractor supporting PNG, JPEG, and WEBP formats.
Degrades gracefully when Pillow or Tesseract OCR is unavailable.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List

from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.models import ExtractionResult


def extract_image(content: bytes, filename: str = "image") -> ExtractionResult:
    """
    Extract image dimensions, mode, EXIF metadata, and OCR-extracted text if Tesseract is available.
    Reports OCR unavailability explicitly without pretending OCR took place.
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
        )

    from PIL import ExifTags, Image

    try:
        img = Image.open(io.BytesIO(content))
        width, height = img.size
        mode = img.mode
        format_ = img.format or "unknown"

        formatting_signals = {
            "width": width,
            "height": height,
            "mode": mode,
            "format": format_,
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
        ocr_text = ""
        ocr_used = False

        if tesseract_dep.available:
            try:
                import pytesseract

                # Verify the Tesseract binary is actually callable before
                # reporting OCR as available.
                pytesseract.get_tesseract_version()
                ocr_available = True
            except Exception as e:
                warnings.append(
                    f"OCR unavailable: {e}. "
                    "Install Tesseract binary for OCR support. "
                    "Cannot confirm image is free of text-based attacks."
                )

            if ocr_available:
                try:
                    ocr_text = pytesseract.image_to_string(img)
                    ocr_used = True
                except Exception as e:
                    warnings.append(
                        f"OCR failed: {e}. "
                        "Cannot confirm image is free of text-based attacks."
                    )
        else:
            warnings.append(
                "Tesseract OCR not available. Text in images cannot be analyzed. "
                "Install pytesseract and the Tesseract binary for OCR support. "
                f"Hint: {tesseract_dep.install_hint}"
            )

        return ExtractionResult(
            method="image_pil_ocr" if ocr_used else "image_pil_only",
            text=ocr_text,
            word_count=word_count(ocr_text),
            char_count=char_count(ocr_text),
            ocr_available=ocr_available,
            ocr_used=ocr_used,
            formatting_signals=formatting_signals,
            metadata=metadata,
            provenance="image_ocr" if ocr_used else "image_metadata_only",
            warnings=warnings,
        )

    except Exception as e:
        return ExtractionResult(
            method="image_error",
            text="",
            warnings=[f"Image processing failed: {e}"],
            provenance="image",
        )
