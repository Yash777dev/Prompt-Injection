"""
HTML text and hidden element extractor.
Safely extracts visible text and inspects elements with concealment CSS or attributes.
Never executes JS or fetches remote resources.

Stage 1 additionally records every hidden element and HTML comment as a
ContentSegment with its full original text and source location, while keeping
``ExtractionResult.text`` as visible text for backwards compatibility.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app.analysis.content import (
    allocate_segment_id,
    finalize_extraction,
    make_content_segment,
    set_extracted_or_no_text_status,
)
from app.core.deps import check_dependency
from app.extractors.base import char_count, word_count
from app.schemas.content import SegmentType, SourceLocation
from app.schemas.models import ContentSegment, ExtractionResult


def _tag_selector(tag: Any) -> str:
    """Build a simple structural selector for an element (no external CSS)."""
    parts: List[str] = []
    current = tag
    while current is not None and getattr(current, "name", None):
        name = current.name
        tag_id = current.get("id") if hasattr(current, "get") else None
        if tag_id:
            parts.append(f"{name}#{tag_id}")
            break
        parent = getattr(current, "parent", None)
        if parent is None or not getattr(parent, "name", None):
            parts.append(name)
            break
        siblings = [
            child
            for child in getattr(parent, "children", [])
            if getattr(child, "name", None) == name
        ]
        index = next((i for i, sibling in enumerate(siblings) if sibling is current), 0)
        parts.append(f"{name}:nth-of-type({index + 1})")
        current = parent
    return " > ".join(reversed(parts)) if parts else "html"


def extract_html(content: bytes) -> ExtractionResult:
    """
    Parse HTML to extract visible text and capture hidden elements:
    display:none, visibility:hidden, opacity:0, font-size:0, off-screen absolute positioning,
    and HTML comments.
    """
    bs4_dep = check_dependency("bs4")
    if not bs4_dep.available:
        text = content.decode("utf-8", errors="replace")
        result = ExtractionResult(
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
        segments: List[ContentSegment] = []
        if text:
            segments.append(
                make_content_segment(
                    segment_type=SegmentType.VISIBLE_TEXT,
                    segment_id=allocate_segment_id(segments),
                    text=text,
                    provenance="html_raw",
                    is_visible=True,
                    source_location=SourceLocation(kind="html_raw"),
                    document_start=0,
                    document_end=len(text),
                )
            )
        finalize_extraction(result, segments)
        return set_extracted_or_no_text_status(result)

    from bs4 import BeautifulSoup, Comment

    raw_html = content.decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove script and style tags before visible text extraction
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Inspect hidden elements before removing them
    hidden_records: List[Dict[str, Any]] = []
    hidden_tags: List[Any] = []
    hidden_tag_ids: set = set()

    for tag in list(soup.find_all(True)):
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

        if not tag_hidden:
            continue

        # Skip descendants of an already-detected hidden element to avoid
        # duplicate hidden-element signals/findings for nested markup.
        if any(id(parent) in hidden_tag_ids for parent in tag.parents):
            continue

        text_content = tag.get_text(separator=" ", strip=True)
        if text_content:
            hidden_records.append(
                {
                    "tag": tag.name,
                    "text": text_content,
                    "reasons": hidden_reasons,
                    "style": style,
                    "selector": _tag_selector(tag),
                }
            )
            hidden_tags.append(tag)
            hidden_tag_ids.add(id(tag))

    comment_records: List[Dict[str, Any]] = []
    raw_comment_count = 0
    for comment_node in soup.find_all(string=lambda t: isinstance(t, Comment)):
        raw_comment = str(comment_node)
        stripped_comment = raw_comment.strip()
        raw_comment_count += 1
        if not stripped_comment:
            continue
        parent = getattr(comment_node, "parent", None)
        selector = _tag_selector(parent) if parent is not None and getattr(parent, "name", None) else "document"
        comment_records.append(
            {
                "text": raw_comment,
                "stripped": stripped_comment,
                "selector": selector,
            }
        )

    # Remove hidden elements so visible text does not duplicate concealed content.
    # Hidden content remains analyzed through segments and formatting signals.
    for tag in hidden_tags:
        tag.decompose()

    visible_text = soup.get_text(separator="\n", strip=True)

    # Build segments. The visible segment comes first and exactly matches
    # ExtractionResult.text; hidden and comment segments preserve full content
    # that legacy formatting_signals intentionally truncate for preview.
    segments: List[ContentSegment] = []
    if visible_text:
        segments.append(
            make_content_segment(
                segment_type=SegmentType.VISIBLE_TEXT,
                segment_id=allocate_segment_id(segments),
                text=visible_text,
                provenance="html_visible_text",
                is_visible=True,
                source_location=SourceLocation(kind="html_document"),
                document_start=0,
                document_end=len(visible_text),
            )
        )

    hidden_elements: List[Dict[str, Any]] = []
    for record in hidden_records:
        segment = make_content_segment(
            segment_type=SegmentType.HIDDEN_HTML,
            segment_id=allocate_segment_id(segments),
            text=record["text"],
            provenance="html_hidden_element",
            is_visible=False,
            source_location=SourceLocation(
                kind="html_element",
                tag=record["tag"],
                selector=record["selector"],
                details={"style": record["style"][:200]},
            ),
            hidden_reasons=record["reasons"],
            metadata={
                "tag": record["tag"],
                "reasons": list(record["reasons"]),
                "style": record["style"][:200],
            },
        )
        segments.append(segment)
        hidden_elements.append(
            {
                "tag": record["tag"],
                "text": record["text"][:500],
                "reasons": record["reasons"],
                "style": record["style"][:200],
                "segment_id": segment.segment_id,
            }
        )

    for record in comment_records:
        segment = make_content_segment(
            segment_type=SegmentType.HTML_COMMENT,
            segment_id=allocate_segment_id(segments),
            text=record["text"],
            provenance="html_comment",
            is_visible=False,
            source_location=SourceLocation(
                kind="html_comment",
                selector=record["selector"],
            ),
            hidden_reasons=["html-comment"],
            metadata={"stripped_preview": record["stripped"][:300]},
        )
        segments.append(segment)

    formatting_signals: Dict[str, Any] = {
        "hidden_elements": hidden_elements,
        "html_comments": [record["stripped"][:300] for record in comment_records],
        "hidden_element_count": len(hidden_elements),
        "comment_count": raw_comment_count,
    }

    warnings: List[str] = []
    if hidden_elements:
        warnings.append(
            f"Found {len(hidden_elements)} hidden element(s) with concealment CSS/attributes."
        )

    result = ExtractionResult(
        method="html_beautifulsoup",
        text=visible_text,
        word_count=word_count(visible_text),
        char_count=char_count(visible_text),
        formatting_signals=formatting_signals,
        provenance="html_parsed",
        warnings=warnings,
    )
    finalize_extraction(result, segments)
    return set_extracted_or_no_text_status(result)
