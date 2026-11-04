"""
HTML text and hidden element extractor.
Safely extracts visible text and inspects elements with concealment CSS or attributes.
Never executes JS or fetches remote resources.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.models import ExtractionResult


def extract_html(content: bytes) -> ExtractionResult:
    """
    Parse HTML to extract visible text and capture hidden elements:
    display:none, visibility:hidden, opacity:0, font-size:0, off-screen absolute positioning,
    and HTML comments.
    """
    bs4_dep = check_dependency("bs4")
    if not bs4_dep.available:
        text = content.decode("utf-8", errors="replace")
        return ExtractionResult(
            method="html_fallback",
            text=text,
            word_count=word_count(text),
            char_count=char_count(text),
            warnings=[
                f"beautifulsoup4 not available: {bs4_dep.install_hint}. "
                "Returning raw HTML without parsing."
            ],
            provenance="html_raw",
        )

    from bs4 import BeautifulSoup, Comment

    raw_html = content.decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove script and style tags before visible text extraction
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    visible_text = soup.get_text(separator="\n", strip=True)

    # Inspect hidden elements before removing them
    hidden_elements: List[Dict[str, Any]] = []

    for tag in soup.find_all(True):
        style = tag.get("style", "") or ""
        style_lower = style.lower().replace(" ", "")

        tag_hidden = False
        hidden_reasons: List[str] = []

        if "display:none" in style_lower:
            hidden_reasons.append("display:none")
            tag_hidden = True
        if "visibility:hidden" in style_lower:
            hidden_reasons.append("visibility:hidden")
            tag_hidden = True
        if re.search(r"opacity\s*:\s*0", style_lower):
            hidden_reasons.append("opacity:0")
            tag_hidden = True
        if re.search(r"font-size\s*:\s*0", style_lower):
            hidden_reasons.append("font-size:0")
            tag_hidden = True
        if re.search(r"position\s*:\s*absolute", style_lower):
            if re.search(r"(?:top|left)\s*:\s*-\d{3,}", style_lower):
                hidden_reasons.append("off-screen-position")
                tag_hidden = True

        if tag.has_attr("hidden"):
            hidden_reasons.append("html-hidden-attribute")
            tag_hidden = True

        if tag_hidden:
            text_content = tag.get_text(separator=" ", strip=True)
            if text_content:
                hidden_elements.append(
                    {
                        "tag": tag.name,
                        "text": text_content[:500],
                        "reasons": hidden_reasons,
                        "style": style[:200],
                    }
                )

    comments = [str(c).strip() for c in soup.find_all(string=lambda t: isinstance(t, Comment))]

    formatting_signals: Dict[str, Any] = {
        "hidden_elements": hidden_elements,
        "html_comments": [c[:300] for c in comments if c],
        "hidden_element_count": len(hidden_elements),
        "comment_count": len(comments),
    }

    warnings: List[str] = []
    if hidden_elements:
        warnings.append(
            f"Found {len(hidden_elements)} hidden element(s) with concealment CSS/attributes."
        )

    return ExtractionResult(
        method="html_beautifulsoup",
        text=visible_text,
        word_count=word_count(visible_text),
        char_count=char_count(visible_text),
        formatting_signals=formatting_signals,
        provenance="html_parsed",
        warnings=warnings,
    )
