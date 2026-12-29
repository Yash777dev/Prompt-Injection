"""
Reserved interface for future E5-O4 semantic detection (Stage 1).

This module defines configuration, input, and detector contracts only. It does
not import ONNX Runtime/tokenizers, load a model, download artifacts, or run
inference. ``E5O4SemanticDetector.detect`` deliberately raises
``NotImplementedError`` so no caller can mistake this interface for a working
semantic classifier.

Stage 0 artifact policy is carried in the configuration defaults:
  * primary candidate: ``model_O4.onnx``
  * fp32 fallback: ``model.onnx``
  * quantized artifact remains conditional, never the default
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from pydantic import BaseModel, Field

from app.schemas.content import LanguageProfile
from app.schemas.models import ExtractionResult, Finding

E5_O4_MODEL_ID = "intfloat/multilingual-e5-small"
E5_O4_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_O4_PRIMARY_ARTIFACT = "model_O4.onnx"
E5_O4_FALLBACK_ARTIFACT = "model.onnx"
E5_O4_CONDITIONAL_ARTIFACT = "model_qint8_avx512_vnni.onnx"
E5_O4_TOKENIZER_FILE = "onnx/tokenizer.json"


class E5O4SemanticConfig(BaseModel):
    """Configuration for the future E5-O4 semantic detector."""

    model_id: str = E5_O4_MODEL_ID
    model_revision: str = E5_O4_MODEL_REVISION
    artifact_filename: str = E5_O4_PRIMARY_ARTIFACT
    fallback_artifact_filename: str = E5_O4_FALLBACK_ARTIFACT
    conditional_artifact_filename: str = E5_O4_CONDITIONAL_ARTIFACT
    tokenizer_filename: str = E5_O4_TOKENIZER_FILE
    max_length: int = Field(default=512, ge=1, le=512)
    # Prefix policy is intentionally unset: the query/passage prefix choice is
    # reserved for later training-only cross-validation, not fixed in Stage 1.
    query_prefix: Optional[str] = None
    passage_prefix: Optional[str] = None
    batch_size: int = Field(default=8, ge=1)


class SemanticInputSegment(BaseModel):
    """One segment prepared for a future semantic model call."""

    segment_id: str
    segment_type: str
    text: str
    normalized_text: str
    language_profile: Optional[LanguageProfile] = None


class SemanticDetector(ABC):
    """Common contract for future semantic detectors."""

    detector_name: str = "semantic_detector"

    @abstractmethod
    def is_available(self) -> bool:
        """Whether a concrete, hash-verified model implementation is ready."""

    @abstractmethod
    def detect(self, extraction: ExtractionResult) -> List[Finding]:
        """Return findings for an extraction."""


class E5O4SemanticDetector(SemanticDetector):
    """Reserved E5-O4 interface; inference is intentionally not implemented."""

    detector_name = "e5_o4_semantic_detector"

    def __init__(self, config: Optional[E5O4SemanticConfig] = None) -> None:
        self.config = config or E5O4SemanticConfig()

    def is_available(self) -> bool:
        """Stage 1 has no semantic inference implementation."""
        return False

    def build_inputs(self, extraction: ExtractionResult) -> List[SemanticInputSegment]:
        """Prepare segment inputs without loading or running a model.

        This pure data-shaping helper keeps normalized analysis text separate
        from original evidence text and carries diagnostic language profiles.
        """
        return [
            SemanticInputSegment(
                segment_id=segment.segment_id,
                segment_type=segment.segment_type.value,
                text=segment.text,
                normalized_text=segment.normalized_text,
                language_profile=segment.language_profile,
            )
            for segment in extraction.segments
        ]

    def detect(self, extraction: ExtractionResult) -> List[Finding]:
        raise NotImplementedError(
            "E5-O4 semantic inference is not implemented in Stage 1. "
            "This interface is reserved for a separately authorized stage."
        )
