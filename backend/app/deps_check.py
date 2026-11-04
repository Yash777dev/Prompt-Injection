"""
Backwards-compatibility shim for app.deps_check.
Re-exports from app.core.deps.
"""
from app.core.deps import (
    DependencyStatus,
    OPTIONAL_DEPS,
    check_all_dependencies,
    check_dependency,
    check_tesseract_binary,
    get_dependency_report,
)

__all__ = [
    "DependencyStatus",
    "OPTIONAL_DEPS",
    "check_all_dependencies",
    "check_dependency",
    "check_tesseract_binary",
    "get_dependency_report",
]
