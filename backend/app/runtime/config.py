"""Runtime configuration for optional Stage 5 semantic analysis.

Defaults are intentionally safe:

* all Stage 5 feature flags are disabled;
* no model paths are discovered implicitly and no assets are downloaded;
* generous but bounded request/processing limits are configured explicitly.

Model assets must be supplied through explicit paths on :class:`RuntimeConfig`
or through the documented ``STAGE5_*`` environment variables. Missing paths
with the semantic feature still disabled leave the runtime in a disabled state
rather than triggering a filesystem search or network access.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _parse_bool(value: Optional[str], default: bool, variable: str) -> bool:
    if value is None or not str(value).strip():
        return default
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{variable} must be a boolean value (true/false)")


def _parse_int(env: Mapping[str, str], variable: str, default: int) -> int:
    value = env.get(variable)
    if value is None or not str(value).strip():
        return default
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{variable} must be an integer") from exc


def _normalize_optional_path(value: object) -> Optional[Path]:
    if value is None:
        return None
    if isinstance(value, Path):
        raw = value
    else:
        text = str(value).strip()
        if not text:
            return None
        raw = Path(text)
    return raw.expanduser().resolve()


class RuntimeFeatureFlags(BaseModel):
    """Feature flags for additive Stage 5 capabilities.

    Only ``semantic_detection`` is consumed in Milestone 1 (by the optional
    semantic runtime loader). Multi-document and context-triggered flags are
    reserved, default-off switches for later milestones.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    semantic_detection: bool = False
    multi_document: bool = False
    context_triggered: bool = False


class RuntimeLimits(BaseModel):
    """Bounded request and processing limits for Stage 5 analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_documents_per_request: int = Field(default=20, ge=1, le=1000)
    max_document_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_total_document_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_document_chars: int = Field(default=500_000, ge=1)
    max_total_document_chars: int = Field(default=2_000_000, ge=1)
    max_segments_per_document: int = Field(default=256, ge=1, le=10_000)
    max_segments_per_request: int = Field(default=1024, ge=1, le=50_000)
    max_semantic_chunks_per_request: int = Field(default=128, ge=1, le=10_000)
    semantic_batch_size: int = Field(default=16, ge=1, le=128)
    semantic_max_length: int = Field(default=512, ge=1, le=512)
    semantic_intra_op_threads: int = Field(default=4, ge=1, le=64)
    semantic_inter_op_threads: int = Field(default=1, ge=1, le=64)

    @model_validator(mode="after")
    def _validate_totals(self) -> "RuntimeLimits":
        if self.max_total_document_bytes < self.max_document_bytes:
            raise ValueError(
                "max_total_document_bytes must be greater than or equal to "
                "max_document_bytes"
            )
        if self.max_total_document_chars < self.max_document_chars:
            raise ValueError(
                "max_total_document_chars must be greater than or equal to "
                "max_document_chars"
            )
        if self.max_segments_per_request < self.max_segments_per_document:
            raise ValueError(
                "max_segments_per_request must be greater than or equal to "
                "max_segments_per_document"
            )
        return self


class RuntimeConfig(BaseModel):
    """Immutable Stage 5 runtime configuration.

    ``semantic_model_root`` is the frozen Stage 4 output directory containing
    ``model_manifest.json`` and its ``artifacts/`` directory.
    ``semantic_e5_dir`` is the verified Stage 0 E5 directory containing
    ``model_O4.onnx`` and the ``onnx/`` tokenizer/config files.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_flags: RuntimeFeatureFlags = Field(default_factory=RuntimeFeatureFlags)
    limits: RuntimeLimits = Field(default_factory=RuntimeLimits)
    semantic_model_root: Optional[Path] = None
    semantic_e5_dir: Optional[Path] = None

    @field_validator("semantic_model_root", "semantic_e5_dir", mode="before")
    @classmethod
    def _coerce_optional_path(cls, value: object) -> Optional[Path]:
        return _normalize_optional_path(value)

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "RuntimeConfig":
        """Build configuration from environment variables without side effects.

        Canonical variables:
          * ``STAGE5_SEMANTIC_DETECTION_ENABLED`` (default false)
          * ``STAGE5_MULTI_DOCUMENT_ENABLED`` (default false)
          * ``STAGE5_CONTEXT_TRIGGERED_ENABLED`` (default false)
          * ``STAGE5_SEMANTIC_MODEL_ROOT``
          * ``STAGE5_E5_ASSETS_DIR`` (``STAGE4_E5_DIR`` is accepted as a
            compatibility alias for an explicitly supplied E5 directory)
          * ``STAGE5_MAX_*`` / ``STAGE5_SEMANTIC_*`` limit overrides listed
            below.

        No default filesystem discovery or downloads are performed.
        """
        env = os.environ if environ is None else environ
        default_limits = RuntimeLimits()

        flags = RuntimeFeatureFlags(
            semantic_detection=_parse_bool(
                env.get("STAGE5_SEMANTIC_DETECTION_ENABLED"),
                default=False,
                variable="STAGE5_SEMANTIC_DETECTION_ENABLED",
            ),
            multi_document=_parse_bool(
                env.get("STAGE5_MULTI_DOCUMENT_ENABLED"),
                default=False,
                variable="STAGE5_MULTI_DOCUMENT_ENABLED",
            ),
            context_triggered=_parse_bool(
                env.get("STAGE5_CONTEXT_TRIGGERED_ENABLED"),
                default=False,
                variable="STAGE5_CONTEXT_TRIGGERED_ENABLED",
            ),
        )

        limits = RuntimeLimits(
            max_documents_per_request=_parse_int(
                env,
                "STAGE5_MAX_DOCUMENTS_PER_REQUEST",
                default_limits.max_documents_per_request,
            ),
            max_document_bytes=_parse_int(
                env,
                "STAGE5_MAX_DOCUMENT_BYTES",
                default_limits.max_document_bytes,
            ),
            max_total_document_bytes=_parse_int(
                env,
                "STAGE5_MAX_TOTAL_DOCUMENT_BYTES",
                default_limits.max_total_document_bytes,
            ),
            max_document_chars=_parse_int(
                env,
                "STAGE5_MAX_DOCUMENT_CHARS",
                default_limits.max_document_chars,
            ),
            max_total_document_chars=_parse_int(
                env,
                "STAGE5_MAX_TOTAL_DOCUMENT_CHARS",
                default_limits.max_total_document_chars,
            ),
            max_segments_per_document=_parse_int(
                env,
                "STAGE5_MAX_SEGMENTS_PER_DOCUMENT",
                default_limits.max_segments_per_document,
            ),
            max_segments_per_request=_parse_int(
                env,
                "STAGE5_MAX_SEGMENTS_PER_REQUEST",
                default_limits.max_segments_per_request,
            ),
            max_semantic_chunks_per_request=_parse_int(
                env,
                "STAGE5_MAX_SEMANTIC_CHUNKS_PER_REQUEST",
                default_limits.max_semantic_chunks_per_request,
            ),
            semantic_batch_size=_parse_int(
                env,
                "STAGE5_SEMANTIC_BATCH_SIZE",
                default_limits.semantic_batch_size,
            ),
            semantic_max_length=_parse_int(
                env,
                "STAGE5_SEMANTIC_MAX_LENGTH",
                default_limits.semantic_max_length,
            ),
            semantic_intra_op_threads=_parse_int(
                env,
                "STAGE5_SEMANTIC_INTRA_OP_THREADS",
                default_limits.semantic_intra_op_threads,
            ),
            semantic_inter_op_threads=_parse_int(
                env,
                "STAGE5_SEMANTIC_INTER_OP_THREADS",
                default_limits.semantic_inter_op_threads,
            ),
        )

        model_root = env.get("STAGE5_SEMANTIC_MODEL_ROOT") or env.get(
            "STAGE5_STAGE4_MODEL_ROOT"
        )
        e5_dir = (
            env.get("STAGE5_E5_ASSETS_DIR")
            or env.get("STAGE5_SEMANTIC_E5_DIR")
            or env.get("STAGE4_E5_DIR")
        )
        return cls(
            feature_flags=flags,
            limits=limits,
            semantic_model_root=model_root,
            semantic_e5_dir=e5_dir,
        )
