"""
Backwards-compatibility shim for app.sanitizer.
Re-exports from app.services.sanitizer.
"""
from app.services.sanitizer import (
    REDACTION_PLACEHOLDER,
    build_sanitization_proposal,
    compute_text_diff,
)

__all__ = [
    "REDACTION_PLACEHOLDER",
    "build_sanitization_proposal",
    "compute_text_diff",
]
