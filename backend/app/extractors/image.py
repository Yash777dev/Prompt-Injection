"""
Image metadata and multilingual OCR extractor supporting PNG, JPEG, and WEBP formats.
Supports Tesseract tam+eng OCR with confidence preservation, image preprocessing,
explicit degraded/unavailable reporting, and zero silent fallback when required languages
are missing.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import OCR_DEFAULT_LANGUAGES, OCR_REQUIRE_TAMIL
from app.core.deps import check_dependency, get_tesseract_executable, get_tesseract_languages
from app.extractors.base import char_count, word_count
from app.schemas.models import AnalysisStatus, ExtractionResult


def _parse_lang_spec(lang_spec: str) -> List[str]:
    return [part.strip() for part in lang_spec.split("+") if part.strip()]


def preprocess_image_for_ocr(img: Any) -> Tuple[Any, List[str]]:
    """
    Lightweight PIL-only preprocessing to improve OCR accuracy on low-contrast or small text.
    Never modifies the original image bytes.
    """
    from PIL import Image, ImageOps

    steps: List[str] = []
    processed = img.convert("RGB") if img.mode not in ("RGB", "L") else img.copy()

    # Convert to grayscale + autocontrast for better faint/low-contrast text recall
    gray = ImageOps.grayscale(processed)
    steps.append("grayscale")
    contrasted = ImageOps.autocontrast(gray, cutoff=1)
    steps.append("autocontrast")

    # Upscale small images so Tesseract gets sufficient glyph resolution
    w, h = contrasted.size
    if w < 800 or h < 200:
        scale = 2
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        contrasted = contrasted.resize((w * scale, h * scale), resampling)
        steps.append(f"upscale_{scale}x")

    return contrasted, steps


def _run_tesseract_with_confidence(
    pytesseract_mod: Any,
    img: Any,
    lang_spec: str,
) -> Tuple[str, Optional[float], List[Dict[str, Any]]]:
    """
    Run Tesseract image_to_data to extract text plus per-word confidence scores
    and line-level provenance segments.
    """
    data = pytesseract_mod.image_to_data(
        img,
        lang=lang_spec,
        output_type=pytesseract_mod.Output.DICT,
    )
    n = len(data.get("text", []))
    words: List[str] = []
    confidences: List[float] = []
    lines: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}

    for i in range(n):
        token = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if not token:
            continue
        words.append(token)
        if conf >= 0:
            confidences.append(conf)
        key = (
            int(data.get("block_num", [0] * n)[i]),
            int(data.get("par_num", [0] * n)[i]),
            int(data.get("line_num", [0] * n)[i]),
        )
        lines.setdefault(key, []).append({"text": token, "conf": conf if conf >= 0 else None})

    segments: List[Dict[str, Any]] = []
    for idx, (_key, tokens) in enumerate(lines.items()):
        line_text = " ".join(t["text"] for t in tokens)
        valid = [t["conf"] for t in tokens if t["conf"] is not None]
        avg_line_conf = round(sum(valid) / len(valid), 2) if valid else None
        segments.append(
            {
                "segment_index": idx,
                "text": line_text,
                "confidence": avg_line_conf,
                "word_count": len(tokens),
            }
        )

    full_text = "\n".join(s["text"] for s in segments) if segments else ""
    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else None
    return full_text, avg_conf, segments


def extract_image(
    content: bytes,
    filename: str = "image",
    ocr_languages: Optional[str] = None,
    require_tamil: Optional[bool] = None,
) -> ExtractionResult:
    """
    Extract image dimensions, mode, EXIF metadata, and multilingual OCR text (tam+eng).
    Explicitly reports:
    - analysis_status = UNAVAILABLE when OCR cannot run (never pretends image is safe)
    - analysis_status = DEGRADED when requested language traineddata (e.g., tam) is missing
    - analysis_status = OK when requested OCR languages ran successfully
    Does NOT silently fall back to English-only OCR when Tamil is requested.
    """
    requested_spec = ocr_languages or OCR_DEFAULT_LANGUAGES
    requested_langs = _parse_lang_spec(requested_spec)
    must_have_tamil = OCR_REQUIRE_TAMIL if require_tamil is None else require_tamil

    pil_dep = check_dependency("PIL")
    warnings: List[str] = []
    formatting_signals: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}

    if not pil_dep.available:
        return ExtractionResult(
            method="image_unavailable",
            text="",
            analysis_status=AnalysisStatus.UNAVAILABLE,
            ocr_available=False,
            ocr_used=False,
            ocr_languages_requested=requested_langs,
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

        # Real OCR availability check: both pytesseract AND executable binary
        tesseract_dep = check_dependency("pytesseract")
        tesseract_exe = get_tesseract_executable()
        ocr_available = bool(tesseract_dep.available and tesseract_exe)
        installed_langs = get_tesseract_languages(tesseract_exe) if tesseract_exe else []

        ocr_text = ""
        ocr_used = False
        ocr_confidence: Optional[float] = None
        ocr_segments: List[Dict[str, Any]] = []
        used_langs: List[str] = []
        analysis_status = AnalysisStatus.UNAVAILABLE

        if not tesseract_dep.available:
            warnings.append(
                "Tesseract OCR (pytesseract package) not available. Image text cannot be analyzed. "
                "Cannot assume image is safe."
            )
        elif not tesseract_exe:
            warnings.append(
                "Tesseract OCR executable not found on PATH. Image text cannot be analyzed. "
                "Cannot assume image is safe."
            )
        else:
            # Verify requested languages explicitly (never silently drop Tamil)
            missing_langs = [lang for lang in requested_langs if installed_langs and lang not in installed_langs]
            if not installed_langs:
                warnings.append(
                    "Could not enumerate Tesseract traineddata languages. "
                    f"Requested: {'+'.join(requested_langs)}."
                )

            if "tam" in missing_langs and must_have_tamil:
                warnings.append(
                    "Tamil OCR traineddata ('tam') is missing. Refusing silent English-only fallback; "
                    "Tamil/multilingual text in this image cannot be reliably analyzed."
                )
                analysis_status = AnalysisStatus.DEGRADED if "eng" in installed_langs else AnalysisStatus.UNAVAILABLE
                if "eng" in installed_langs:
                    # Report explicitly degraded partial English-only inspection
                    try:
                        import pytesseract

                        preprocessed, pre_steps = preprocess_image_for_ocr(img)
                        formatting_signals["ocr_preprocessing"] = pre_steps
                        ocr_text, ocr_confidence, ocr_segments = _run_tesseract_with_confidence(
                            pytesseract, preprocessed, "eng"
                        )
                        ocr_used = True
                        used_langs = ["eng"]
                        warnings.append(
                            "DEGRADED OCR: Ran English-only ('eng') because 'tam' is missing. "
                            "Do not treat missing Tamil findings as safe."
                        )
                    except Exception as e:
                        ocr_used = False
                        analysis_status = AnalysisStatus.UNAVAILABLE
                        warnings.append(f"OCR execution failed: {e}. Cannot confirm image safety.")
            elif missing_langs:
                warnings.append(
                    f"Missing requested Tesseract language data: {', '.join(missing_langs)}. "
                    f"Installed: {', '.join(installed_langs)}."
                )
                analysis_status = AnalysisStatus.UNAVAILABLE
            else:
                # All requested languages available (or list-langs unsupported — let Tesseract verify)
                try:
                    import pytesseract

                    pytesseract.get_tesseract_version()
                    preprocessed, pre_steps = preprocess_image_for_ocr(img)
                    formatting_signals["ocr_preprocessing"] = pre_steps
                    ocr_text, ocr_confidence, ocr_segments = _run_tesseract_with_confidence(
                        pytesseract, preprocessed, "+".join(requested_langs)
                    )
                    ocr_used = True
                    used_langs = list(requested_langs)
                    analysis_status = AnalysisStatus.OK
                    if ocr_confidence is not None and ocr_confidence < 50.0 and ocr_text.strip():
                        analysis_status = AnalysisStatus.DEGRADED
                        warnings.append(
                            f"Low OCR confidence ({ocr_confidence}%). Text extraction may be incomplete or noisy."
                        )
                except Exception as e:
                    ocr_used = False
                    analysis_status = AnalysisStatus.UNAVAILABLE
                    warnings.append(
                        f"OCR execution failed for {'+'.join(requested_langs)}: {e}. "
                        "Cannot confirm image is free of text-based attacks."
                    )

        method = (
            "image_pil_ocr"
            if ocr_used and analysis_status == AnalysisStatus.OK
            else "image_pil_ocr_degraded"
            if ocr_used
            else "image_pil_ocr_unavailable"
        )

        return ExtractionResult(
            method=method,
            text=ocr_text,
            word_count=word_count(ocr_text),
            char_count=char_count(ocr_text),
            ocr_available=ocr_available,
            ocr_used=ocr_used,
            analysis_status=analysis_status,
            ocr_languages_requested=requested_langs,
            ocr_languages_used=used_langs,
            ocr_confidence=ocr_confidence,
            ocr_segments=ocr_segments,
            formatting_signals=formatting_signals,
            metadata=metadata,
            provenance="image_ocr" if ocr_used else "image_metadata_only",
            warnings=warnings,
        )

    except Exception as e:
        return ExtractionResult(
            method="image_error",
            text="",
            analysis_status=AnalysisStatus.ERROR,
            ocr_languages_requested=requested_langs,
            warnings=[f"Image processing failed: {e}"],
            provenance="image",
        )
