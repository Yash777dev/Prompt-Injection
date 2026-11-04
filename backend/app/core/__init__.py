"""
Core configuration, dependencies, and security module.
"""
from app.core.config import (
    ALLOWED_EXTENSIONS,
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    CORPUS_DIR,
    CORS_ORIGINS,
    DATA_DIR,
    DB_PATH,
    HOST,
    MAX_FILE_SIZE_BYTES,
    PORT,
    RISK_CRITICAL_THRESHOLD,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)
from app.core.deps import check_dependency, get_dependency_report
from app.core.security import (
    SecurityValidationError,
    safe_temporary_file,
    sanitize_filename,
    validate_file_extension,
    validate_file_signature,
    validate_upload,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "APP_DESCRIPTION",
    "APP_TITLE",
    "APP_VERSION",
    "CORPUS_DIR",
    "CORS_ORIGINS",
    "DATA_DIR",
    "DB_PATH",
    "HOST",
    "MAX_FILE_SIZE_BYTES",
    "PORT",
    "RISK_CRITICAL_THRESHOLD",
    "RISK_HIGH_THRESHOLD",
    "RISK_LOW_THRESHOLD",
    "RISK_MEDIUM_THRESHOLD",
    "check_dependency",
    "get_dependency_report",
    "SecurityValidationError",
    "safe_temporary_file",
    "sanitize_filename",
    "validate_file_extension",
    "validate_file_signature",
    "validate_upload",
]
