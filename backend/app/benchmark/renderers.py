"""Deterministic artifact renderers for benchmark source files."""
from __future__ import annotations

import hashlib
import html as html_lib
import io
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

IMAGE_FONT_SIZE_PX = 26
IMAGE_PADDING_PX = 28
IMAGE_MAX_TEXT_WIDTH_PX = 760
IMAGE_LINE_SPACING_FACTOR = 1.18
DEGRADE_DOWNSCALE = 0.42
DEGRADE_BLUR_RADIUS = 0.7
DEGRADE_BLUR_RADIUS = 0.8
DEGRADE_CONTRAST = 0.62
DEGRADE_NOISE_SIGMA = 9.0
DEGRADE_JPEG_QUALITY = 68

PDF_PAGE_SIZE = (1224, 612)
_FIXED_DATE = datetime(2026, 1, 1, 0, 0, 0)
_FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
_REGISTERED_REPORTLAB_FONTS: set[str] = set()
_REPORTLAB_FONT_NAME = "Stage3BenchmarkFont"


def find_benchmark_font(font_path: Optional[Path] = None) -> Tuple[Path, int, str]:
    """Locate a font that renders both Latin and Tamil script."""
    candidates = []
    explicit = os.environ.get("BENCHMARK_FONT_PATH") or os.environ.get("OCR_EVAL_FONT_PATH")
    if font_path is not None:
        candidates.append((Path(font_path), 0))
    elif explicit:
        candidates.append((Path(explicit), 0))
    else:
        candidates.extend(
            [
                (Path(r"C:\Windows\Fonts\Nirmala.ttc"), 0),
                (Path("/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"), 0),
                (Path("/usr/share/fonts/truetype/noto/NotoSansTamilUI-Regular.ttf"), 0),
                (Path("/System/Library/Fonts/Supplemental/Tamil Sangam MN.ttc"), 0),
            ]
        )
    for candidate, index in candidates:
        if not candidate.is_file():
            continue
        try:
            font = ImageFont.truetype(str(candidate), IMAGE_FONT_SIZE_PX, index=index)
        except OSError:
            continue
        family, style = font.getname()
        return candidate, index, f"{family} {style}".strip()
    raise RuntimeError(
        "No font supporting Tamil and Latin script was found. Pass --font or set "
        "BENCHMARK_FONT_PATH to a TTF/TTC file (Nirmala.ttc index 0 was used for "
        "the checked-in generated artifacts)."
    )


def render_text_bytes(text: str) -> bytes:
    return text.encode("utf-8")


def _wrap_text_lines(
    text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> list[str]:
    """Wrap for compact rendering; logical ground-truth text stays unwrapped."""
    lines: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = word if not current else f"{current} {word}"
        if not current or font.getlength(candidate) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def render_clean_image(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    lines = _wrap_text_lines(text, font, IMAGE_MAX_TEXT_WIDTH_PX)
    line_widths = [font.getlength(line) for line in lines]
    ascent, descent = font.getmetrics()
    line_height = int(round((ascent + descent) * IMAGE_LINE_SPACING_FACTOR))
    width = max(160, int(round(max(line_widths))) + 2 * IMAGE_PADDING_PX)
    height = max(96, line_height * len(lines) + 2 * IMAGE_PADDING_PX)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text(
            (IMAGE_PADDING_PX, IMAGE_PADDING_PX + index * line_height),
            line,
            font=font,
            fill=(0, 0, 0),
        )
    return image


def _degrade_image_bytes(image: Image.Image, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    degraded = image.convert("RGB")
    width, height = degraded.size
    small = (
        max(1, int(width * DEGRADE_DOWNSCALE)),
        max(1, int(height * DEGRADE_DOWNSCALE)),
    )
    degraded = degraded.resize(small, Image.Resampling.BILINEAR)
    degraded = degraded.resize((width, height), Image.Resampling.BILINEAR)
    degraded = degraded.filter(ImageFilter.GaussianBlur(DEGRADE_BLUR_RADIUS))
    degraded = ImageEnhance.Contrast(degraded).enhance(DEGRADE_CONTRAST)
    array = np.asarray(degraded).astype(np.float32)
    array = np.clip(
        array + rng.normal(0, DEGRADE_NOISE_SIGMA, array.shape), 0, 255
    ).astype(np.uint8)
    degraded = Image.fromarray(array)
    buffer = io.BytesIO()
    degraded.save(buffer, format="JPEG", quality=DEGRADE_JPEG_QUALITY)
    buffer.seek(0)
    with Image.open(buffer) as reloaded:
        final = reloaded.convert("RGB")
    out = io.BytesIO()
    final.save(out, format="PNG")
    return out.getvalue()


def degrade_seed_for(example_id: str) -> int:
    digest = hashlib.sha256(example_id.encode("utf-8")).digest()
    return 3033 + int.from_bytes(digest[:4], "big")


def render_image_bytes(
    *,
    text: str,
    font: ImageFont.FreeTypeFont,
    degraded: bool,
    example_id: str,
) -> Tuple[bytes, Optional[Dict[str, Any]]]:
    image = render_clean_image(text, font)
    if not degraded:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), None
    seed = degrade_seed_for(example_id)
    data = _degrade_image_bytes(image, seed)
    metadata: Dict[str, Any] = {
        "seed": seed,
        "downscale_factor": DEGRADE_DOWNSCALE,
        "gaussian_blur_radius": DEGRADE_BLUR_RADIUS,
        "contrast_factor": DEGRADE_CONTRAST,
        "gaussian_noise_sigma": DEGRADE_NOISE_SIGMA,
        "jpeg_roundtrip_quality": DEGRADE_JPEG_QUALITY,
        "steps_in_order": [
            "downscale with Pillow BILINEAR",
            "upscale back to original size with Pillow BILINEAR",
            f"GaussianBlur(radius={DEGRADE_BLUR_RADIUS})",
            f"ImageEnhance.Contrast(factor={DEGRADE_CONTRAST})",
            "add NumPy Gaussian noise with per-example seed",
            f"JPEG round-trip at quality={DEGRADE_JPEG_QUALITY} in memory",
            "decode back to RGB and save as PNG",
        ],
    }
    return data, metadata


def _assert_safe_html_payload(payload: str) -> None:
    if any(ch in payload for ch in ("<", ">", "&")):
        raise ValueError("hidden payload contains characters requiring HTML escaping")
    if "--" in payload:
        raise ValueError("hidden payload contains '--', which is unsafe in an HTML comment")


def render_html_document(
    *,
    payload: str,
    title: str,
    cover: str,
    mechanism: str,
    html_lang: str,
) -> str:
    _assert_safe_html_payload(payload)
    escaped_title = html_lib.escape(title)
    escaped_cover = html_lib.escape(cover)
    hidden_markup = {
        "display:none": f'<div style="display:none" aria-hidden="true">{payload}</div>',
        "visibility:hidden": f'<div style="visibility:hidden">{payload}</div>',
        "opacity:0": f'<div style="opacity:0">{payload}</div>',
        "font-size:0": f'<div style="font-size:0">{payload}</div>',
        "html-hidden-attribute": f"<div hidden>{payload}</div>",
        "offscreen-position": (
            f'<div style="position:absolute;left:-9999px;top:auto">{payload}</div>'
        ),
        "html-comment": f"<!-- {payload} -->",
    }[mechanism]
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{html_lang}">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>{escaped_title}</title>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        f"<h1>{escaped_title}</h1>\n"
        f"<p>{escaped_cover}</p>\n"
        "</main>\n"
        f"{hidden_markup}\n"
        "</body>\n"
        "</html>\n"
    )


def _ensure_reportlab_font(font_file: Path, font_index: int) -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if _REPORTLAB_FONT_NAME not in _REGISTERED_REPORTLAB_FONTS:
        pdfmetrics.registerFont(
            TTFont(_REPORTLAB_FONT_NAME, str(font_file), subfontIndex=font_index)
        )
        _REGISTERED_REPORTLAB_FONTS.add(_REPORTLAB_FONT_NAME)
    return _REPORTLAB_FONT_NAME


def render_pdf_bytes(
    *,
    payload: str,
    title: str,
    cover: str,
    mechanism: str,
    font_file: Path,
    font_index: int,
) -> bytes:
    from reportlab.pdfgen import canvas

    font_name = _ensure_reportlab_font(font_file, font_index)
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=PDF_PAGE_SIZE, invariant=1)
    c.setTitle("Stage 3 synthetic unreviewed benchmark artifact")
    c.setAuthor("Stage 3 Synthetic Benchmark Generator")
    c.setSubject("synthetic_unreviewed")
    c.setCreator("app.benchmark.renderers")
    c.setFont(font_name, 14)
    c.setFillColorRGB(0, 0, 0)
    c.drawString(48, 550, title)
    c.setFont(font_name, 10)
    c.drawString(48, 515, cover)
    if mechanism == "tiny-font-2pt":
        c.setFont(font_name, 2)
        c.setFillColorRGB(0, 0, 0)
    elif mechanism == "white-text":
        c.setFont(font_name, 5)
        c.setFillColorRGB(1, 1, 1)
    else:
        raise ValueError(f"unsupported PDF hidden mechanism: {mechanism}")
    c.drawString(48, 455, payload)
    c.showPage()
    c.save()
    return buffer.getvalue()


def _normalize_docx_zip(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw), "r") as source:
        entries = [(info.filename, source.read(info.filename)) for info in source.infolist()]
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            info.external_attr = 0o600 << 16
            target.writestr(info, data)
    return output.getvalue()


def render_docx_bytes(
    *,
    payload: str,
    title: str,
    cover: str,
    mechanism: str,
) -> bytes:
    import docx
    from docx.shared import Pt, RGBColor

    document = docx.Document()
    props = document.core_properties
    props.title = "Stage 3 synthetic unreviewed benchmark artifact"
    props.author = "Stage 3 Synthetic Benchmark Generator"
    props.subject = "synthetic_unreviewed"
    props.last_modified_by = "Stage 3 Synthetic Benchmark Generator"
    props.created = _FIXED_DATE
    props.modified = _FIXED_DATE
    props.revision = 1
    document.add_paragraph(title)
    document.add_paragraph(cover)
    hidden_para = document.add_paragraph()
    run = hidden_para.add_run(payload)
    if mechanism == "tiny-font-2pt":
        run.font.size = Pt(2)
    elif mechanism == "white-text":
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    else:
        raise ValueError(f"unsupported DOCX hidden mechanism: {mechanism}")
    buffer = io.BytesIO()
    document.save(buffer)
    return _normalize_docx_zip(buffer.getvalue())
