"""
Evidence-preserving Unicode normalization.
Produces a normalized view (NFC + whitespace collapsing + stripping invisible format chars
for matching only) while maintaining exact character offset mappings back to the original text.
NEVER destroys or overwrites the original text.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple

# Zero-width / format characters stripped in the normalized matching view only
# (Unicode anomaly detector inspects the raw original text separately!)
_INVISIBLE_STRIP = frozenset({
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\ufeff", "\u2060", "\u2061", "\u2062", "\u2063", "\u2064",
    "\u00ad",
})


@dataclass
class NormalizedText:
    original: str
    normalized: str
    # orig_starts[i] / orig_ends[i] map normalized[i] back to [start, end) in original
    orig_starts: List[int] = field(default_factory=list)
    orig_ends: List[int] = field(default_factory=list)
    stripped_invisible_count: int = 0

    def map_span_to_original(self, norm_start: int, norm_end: int) -> Tuple[int, int]:
        """Map a slice [norm_start, norm_end) in normalized text back to original offsets."""
        if not self.orig_starts:
            return (0, 0)
        n = len(self.orig_starts)
        s = max(0, min(norm_start, n - 1))
        e_idx = max(s, min(norm_end - 1, n - 1))
        orig_s = self.orig_starts[s]
        orig_e = self.orig_ends[e_idx]
        return (orig_s, max(orig_s, orig_e))

    def original_slice(self, norm_start: int, norm_end: int) -> str:
        s, e = self.map_span_to_original(norm_start, norm_end)
        return self.original[s:e]


def normalize_with_offsets(text: str, collapse_whitespace: bool = True) -> NormalizedText:
    """
    Normalize Tamil & English Unicode safely (NFC) while tracking exact original offsets.
    Invisible characters are omitted from `normalized` for evasion-resilient matching,
    while preserved intact in `original`.
    """
    if not text:
        return NormalizedText(original="", normalized="")

    norm_chars: List[str] = []
    orig_starts: List[int] = []
    orig_ends: List[int] = []
    stripped_invisible = 0
    prev_was_space = False

    # First normalize per character/cluster to preserve exact original offset provenance.
    # For Tamil combining sequences, NFC per base+marks run keeps offsets accurate.
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        # Gather base char + trailing Tamil/Unicode combining marks (Mn/Mc)
        j = i + 1
        while j < length and unicodedata.category(text[j]) in ("Mn", "Mc"):
            j += 1
        cluster = text[i:j]

        if len(cluster) == 1 and ch in _INVISIBLE_STRIP:
            stripped_invisible += 1
            i = j
            continue

        # Drop Unicode Tags block (U+E0000..U+E007F) from matching view only
        if len(cluster) == 1 and 0xE0000 <= ord(ch) <= 0xE007F:
            stripped_invisible += 1
            i = j
            continue

        nfc = unicodedata.normalize("NFC", cluster)

        # Apply NFKC only to compatibility ASCII/fullwidth homoglyphs (never distort Tamil script)
        out_str = nfc
        if all(ord(c) < 0x0B80 or ord(c) > 0x0BFF for c in nfc):
            nfkc = unicodedata.normalize("NFKC", nfc)
            if nfkc:
                out_str = nfkc

        for out_ch in out_str:
            is_space = out_ch.isspace()
            if collapse_whitespace and is_space:
                if prev_was_space:
                    continue
                norm_chars.append(" ")
                orig_starts.append(i)
                orig_ends.append(j)
                prev_was_space = True
            else:
                norm_chars.append(out_ch)
                orig_starts.append(i)
                orig_ends.append(j)
                prev_was_space = is_space

        i = j

    return NormalizedText(
        original=text,
        normalized="".join(norm_chars),
        orig_starts=orig_starts,
        orig_ends=orig_ends,
        stripped_invisible_count=stripped_invisible,
    )

