"""Stage 5 runtime configuration, semantic model loading, and detection helpers.

This package is additive to the frozen Stage 4 training/evaluation package in
``app.semantic``. Nothing here downloads model assets. The runtime loader
verifies and lazily loads the frozen model assets, and the Milestone 2
semantic detector scores existing content segments with the verified frozen
runtime without being wired into the API or heuristic pipeline.
"""
from __future__ import annotations

from app.runtime.config import (
    RuntimeConfig,
    RuntimeFeatureFlags,
    RuntimeLimits,
)
from app.runtime.semantic_loader import (
    LoadedSemanticModel,
    SemanticRuntimeLoader,
)
from app.runtime.semantic_detector import (
    SemanticDetectionResult,
    SemanticDetectionState,
    SemanticDetector,
)
from app.runtime.stage5_common import (
    Stage5DetectionState,
    Stage5Document,
)
from app.runtime.context_trigger_detector import (
    ContextTriggerDetectionResult,
    ContextTriggerDetector,
)
from app.runtime.cross_document_detector import (
    CrossDocumentDetectionResult,
    CrossDocumentDetector,
)

__all__ = [
    "ContextTriggerDetectionResult",
    "ContextTriggerDetector",
    "CrossDocumentDetectionResult",
    "CrossDocumentDetector",
    "LoadedSemanticModel",
    "RuntimeConfig",
    "RuntimeFeatureFlags",
    "RuntimeLimits",
    "SemanticDetectionResult",
    "SemanticDetectionState",
    "SemanticDetector",
    "SemanticRuntimeLoader",
    "Stage5DetectionState",
    "Stage5Document",
]
