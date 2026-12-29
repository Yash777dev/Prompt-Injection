"""
Normalized analysis-text construction with exact offset mapping.

Normalization is intentionally small and transparent:
  * Unicode NFKC is applied per source code point.
  * CRLF and lone CR line endings become LF.
  * Runs of whitespace collapse to one ASCII space; leading/trailing whitespace
    is dropped from the normalized view.

The original text is never modified. Every normalized character records the
source span it came from so normalized matches can be mapped back to original
evidence offsets.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from app.schemas.content import OffsetMap


@dataclass(frozen=True)
class NormalizedText:
    text: str
    offset_map: OffsetMap


def normalize_with_offsets(source: str) -> NormalizedText:
    """Return normalized analysis text plus a normalized-to-source offset map."""
    output_chars: list[str] = []
    source_starts: list[int] = []
    source_ends: list[int] = []

    pending_ws_start: int | None = None
    pending_ws_end: int | None = None

    def emit_pending_whitespace() -> None:
        nonlocal pending_ws_start, pending_ws_end
        if pending_ws_start is not None and output_chars:
            output_chars.append(" ")
            source_starts.append(pending_ws_start)
            source_ends.append(pending_ws_end if pending_ws_end is not None else pending_ws_start + 1)
        pending_ws_start = None
        pending_ws_end = None

    i = 0
    length = len(source)
    while i < length:
        ch = source[i]

        # Treat CRLF as a single whitespace unit spanning both source code points.
        if ch == "\r":
            unit_end = i + 2 if i + 1 < length and source[i + 1] == "\n" else i + 1
            if pending_ws_start is None:
                pending_ws_start = i
            pending_ws_end = unit_end
            i = unit_end
            continue

        if ch == "\n":
            if pending_ws_start is None:
                pending_ws_start = i
            pending_ws_end = i + 1
            i += 1
            continue

        chunk = unicodedata.normalize("NFKC", ch)
        for normalized_char in chunk:
            if normalized_char.isspace():
                if pending_ws_start is None:
                    pending_ws_start = i
                pending_ws_end = i + 1
                continue

            emit_pending_whitespace()
            output_chars.append(normalized_char)
            source_starts.append(i)
            source_ends.append(i + 1)
        i += 1

    normalized_text = "".join(output_chars)
    offset_map = OffsetMap(
        source_length=length,
        normalized_length=len(normalized_text),
        source_starts=source_starts,
        source_ends=source_ends,
    )
    return NormalizedText(text=normalized_text, offset_map=offset_map)
