"""
Base extraction utilities.
"""
from __future__ import annotations


def word_count(text: str) -> int:
    """Calculate word count for extracted text."""
    return len(text.split())


def char_count(text: str) -> int:
    """Calculate character count for extracted text."""
    return len(text)
