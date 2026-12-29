"""Stage 5 Milestone 4 analysis orchestration service.

This module wires the standalone Stage 5 runtime detectors into the API
without changing the frozen Stage 4 semantic package or the legacy heuristic
pipeline. It:

* builds :class:`RuntimeConfig` from the environment per request;
* shares a thread-safe :class:`SemanticRuntimeLoader` cache so the frozen
  runtime is verified/loaded lazily at most once per configuration and never
  loaded when semantic detection is disabled;
* executes context-trigger, cross-document, and semantic detectors with
  deterministic ordering and bounded per-request budgets;
* converts every detector result or failure into an API-safe
  :class:`Stage5DetectorStatus` with stable messages (no paths, tracebacks, or
  raw exception text);
* keeps heuristic aggregate risk separate from semantic calibrated
  probability.
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.runtime import (
    ContextTriggerDetector,
    CrossDocumentDetector,
    RuntimeConfig,
    SemanticDetector,
    SemanticRuntimeLoader,
    Stage5Document,
)
from app.runtime import context_trigger_detector as context_module
from app.runtime import cross_document_detector as cross_module
from app.runtime import semantic_detector as semantic_module
from app.runtime.semantic_detector import SemanticDetectionResult
from app.runtime.stage5_common import build_linked_evidence
from app.schemas.content import ContentSegment
from app.schemas.models import Finding
from app.schemas.stage5 import (
    EvidenceProvenance,
    EvidenceRole,
    LinkedEvidence,
    SemanticAvailabilityState,
    SemanticModelAvailability,
    SemanticUnavailableReason,
    Stage5AnalysisMetadata,
    Stage5DetectorStatus,
)

_SAFE_DETECTOR_FAILURE_LIMITATION = (
    "Stage 5 detector execution failed safely; no local paths or internal "
    "exception details are included."
)

DETECTOR_KEY_CROSS_DOCUMENT = "cross_document"
DETECTOR_KEY_CONTEXT_TRIGGER = "context_trigger"
DETECTOR_KEY_SEMANTIC = "semantic"

_SEMANTIC_LOADER_CACHE: Dict[Tuple[Any, ...], SemanticRuntimeLoader] = {}
_SEMANTIC_LOADER_LOCK = threading.RLock()


def get_runtime_config() -> RuntimeConfig:
    """Build a fresh Stage 5 runtime configuration from the environment."""
    return RuntimeConfig.from_env()


def _loader_cache_key(config: RuntimeConfig) -> Tuple[Any, ...]:
    limits = config.limits
    return (
        bool(config.feature_flags.semantic_detection),
        str(config.semantic_model_root)
        if config.semantic_model_root is not None
        else None,
        str(config.semantic_e5_dir) if config.semantic_e5_dir is not None else None,
        int(limits.semantic_batch_size),
        int(limits.semantic_max_length),
        int(limits.semantic_intra_op_threads),
        int(limits.semantic_inter_op_threads),
    )


def get_semantic_loader(config: RuntimeConfig) -> SemanticRuntimeLoader:
    """Return the cached thread-safe semantic loader for this configuration."""
    key = _loader_cache_key(config)
    with _SEMANTIC_LOADER_LOCK:
        loader = _SEMANTIC_LOADER_CACHE.get(key)
        if loader is None:
            loader = SemanticRuntimeLoader(config)
            _SEMANTIC_LOADER_CACHE[key] = loader
        return loader


def reset_stage5_runtime_cache() -> None:
    """Shut down and clear cached semantic loaders (for tests/lifecycle)."""
    with _SEMANTIC_LOADER_LOCK:
        loaders = list(_SEMANTIC_LOADER_CACHE.values())
        _SEMANTIC_LOADER_CACHE.clear()
    for loader in loaders:
        try:
            loader.shutdown()
        except Exception:  # noqa: BLE001 - cleanup must not raise
            pass


class _LoaderConfigView:
    """Expose a per-call config while delegating runtime loading to a shared loader.

    ``SemanticDetector`` reads its limits from ``loader.config`` when a loader
    is supplied. This lightweight view keeps the shared ``SemanticRuntimeLoader``
    (and its loaded ONNX runtime) while allowing bounded per-document request
    budgets for multi-document semantic analysis.
    """

    def __init__(self, loader: SemanticRuntimeLoader, config: RuntimeConfig) -> None:
        self._stage5_loader = loader
        self._stage5_config = config

    @property
    def config(self) -> RuntimeConfig:
        return self._stage5_config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stage5_loader, name)


def _fallback_availability(config: RuntimeConfig) -> SemanticModelAvailability:
    if not config.feature_flags.semantic_detection:
        return SemanticModelAvailability(
            state=SemanticAvailabilityState.DISABLED,
            available=False,
            enabled=False,
            reason=SemanticUnavailableReason.DISABLED,
            message="Semantic detection is disabled by configuration.",
            cached=False,
        )
    return SemanticModelAvailability(
        state=SemanticAvailabilityState.UNAVAILABLE,
        available=False,
        enabled=True,
        reason=SemanticUnavailableReason.LOAD_FAILED,
        message="The semantic model runtime failed safely.",
        cached=False,
    )


def _safe_loader_availability(
    loader: Optional[SemanticRuntimeLoader], config: RuntimeConfig
) -> SemanticModelAvailability:
    if loader is not None:
        try:
            status = loader.status()
            if status.state in (
                SemanticAvailabilityState.AVAILABLE,
                SemanticAvailabilityState.DISABLED,
            ):
                return status
        except Exception:  # noqa: BLE001 - status must never leak details
            pass
    return _fallback_availability(config)


def _config_with_semantic_budget(
    config: RuntimeConfig, *, max_segments: int, max_chunks: int
) -> RuntimeConfig:
    limits = config.limits.model_copy(
        update={
            "max_segments_per_document": int(max_segments),
            "max_semantic_chunks_per_request": int(max_chunks),
        }
    )
    return config.model_copy(update={"limits": limits})


def _append_unique(items: List[Any], value: Any) -> None:
    if value not in items:
        items.append(value)


def _segments_by_id(segments: Sequence[ContentSegment]) -> Dict[str, ContentSegment]:
    return {
        segment.segment_id: segment
        for segment in segments
        if isinstance(segment, ContentSegment)
    }


def _enrich_semantic_finding(
    finding: Finding,
    segments: Sequence[ContentSegment],
    *,
    document_id: str,
    filename: Optional[str],
    rewrite_finding_id: bool,
) -> Finding:
    """Attach document/segment provenance to a semantic finding copy.

    The detector's finding type, severity, evidence text, original offsets,
    detector identity, and calibrated probability details are preserved. Only
    additive provenance and (for multi-document requests) a document-scoped
    deterministic finding ID are added.
    """
    updates: Dict[str, Any] = {}
    if finding.evidence_span is not None and not finding.linked_evidence:
        span = finding.evidence_span
        segment = _segments_by_id(segments).get(span.segment_id)
        rationale = (
            "Frozen semantic classifier flagged this exact original-text "
            "span; calibrated probability is reported separately from "
            "heuristic aggregate risk."
        )
        if (
            segment is not None
            and 0 <= span.start < span.end <= len(segment.text)
            and segment.text[span.start : span.end] == span.quote
        ):
            linked = build_linked_evidence(
                document_id=document_id,
                filename=filename,
                segment=segment,
                span=span,
                role=EvidenceRole.OTHER,
                rationale=rationale,
            )
        else:
            linked = LinkedEvidence(
                provenance=EvidenceProvenance(
                    document_id=document_id,
                    filename=filename,
                    segment_id=span.segment_id,
                    segment_type=span.segment_type,
                    location=finding.location,
                ),
                evidence_span=span,
                role=EvidenceRole.OTHER,
                rationale=rationale,
            )
        updates["linked_evidence"] = [linked]
    if rewrite_finding_id:
        digest = hashlib.sha256(
            f"{document_id}|{finding.finding_id}".encode("utf-8")
        ).hexdigest()
        updates["finding_id"] = f"sem-{digest[:32]}"
    return finding.model_copy(update=updates) if updates else finding


# ---------------------------------------------------------------------------
# Detector status builders / safe fallbacks
# ---------------------------------------------------------------------------


def _context_status_from_result(
    config: RuntimeConfig,
    result: Any,
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=context_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.context_triggered),
        state=result.state.value,
        completed=bool(result.completed),
        error_code=result.error_code,
        error=result.error,
        findings_count=len(result.findings),
        segments_analyzed=int(result.segments_analyzed),
        segments_skipped=int(result.segments_skipped),
        truncated=bool(result.truncated),
        skipped_content=[dict(entry) for entry in result.skipped_content],
        limitations=list(result.limitations),
        metrics={
            "triggers_found": int(result.triggers_found),
            "instruction_signals_matched": int(result.instruction_signals_matched),
            "matches_suppressed": int(result.matches_suppressed),
        },
    )


def _context_failure_status(
    config: RuntimeConfig, *, error: str = "Context-trigger detection failed safely."
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=context_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.context_triggered),
        state="failed",
        completed=False,
        error_code="detector_error",
        error=error,
        limitations=[_SAFE_DETECTOR_FAILURE_LIMITATION],
        metrics={},
    )


def _cross_status_from_result(
    config: RuntimeConfig,
    result: Any,
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=cross_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.multi_document),
        state=result.state.value,
        completed=bool(result.completed),
        error_code=result.error_code,
        error=result.error,
        findings_count=len(result.findings),
        segments_analyzed=int(result.segments_analyzed),
        segments_skipped=int(result.segments_skipped),
        truncated=bool(result.truncated),
        skipped_content=[dict(entry) for entry in result.skipped_content],
        limitations=list(result.limitations),
        metrics={
            "documents_analyzed": int(result.documents_analyzed),
            "documents_skipped": int(result.documents_skipped),
            "fragments_extracted": int(result.fragments_extracted),
            "pair_evaluations": int(result.pair_evaluations),
            "matches_suppressed": int(result.matches_suppressed),
        },
    )


def _cross_failure_status(
    config: RuntimeConfig, *, error: str = "Cross-document detection failed safely."
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=cross_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.multi_document),
        state="failed",
        completed=False,
        error_code="detector_error",
        error=error,
        limitations=[_SAFE_DETECTOR_FAILURE_LIMITATION],
        metrics={},
    )


def _semantic_status_from_result(
    config: RuntimeConfig, result: SemanticDetectionResult
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=semantic_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.semantic_detection),
        state=result.state.value,
        completed=bool(result.completed),
        error_code=result.error_code,
        error=result.error,
        findings_count=len(result.findings),
        segments_analyzed=int(result.segments_analyzed),
        segments_skipped=int(result.segments_skipped),
        chunks_scored=int(result.chunks_scored),
        chunks_skipped=int(result.chunks_skipped),
        truncated=bool(result.truncated),
        skipped_content=[dict(entry) for entry in result.skipped_content],
        limitations=list(result.limitations),
        metrics={
            "available": bool(result.available),
            "semantic_model_state": result.availability.state.value,
            "semantic_model_reason": (
                result.availability.reason.value
                if result.availability.reason is not None
                else None
            ),
            "matches_suppressed": 0,
        },
    )


def _semantic_failure_status(
    config: RuntimeConfig,
    *,
    error: str = "Semantic detection failed safely.",
    error_code: str = "detector_error",
    state: str = "inference_failed",
) -> Stage5DetectorStatus:
    return Stage5DetectorStatus(
        detector=semantic_module.DETECTOR_NAME,
        enabled=bool(config.feature_flags.semantic_detection),
        state=state,
        completed=False,
        error_code=error_code,
        error=error,
        limitations=[_SAFE_DETECTOR_FAILURE_LIMITATION],
        metrics={
            "available": False,
            "semantic_model_state": (
                "unavailable"
                if config.feature_flags.semantic_detection
                else "disabled"
            ),
        },
    )


# ---------------------------------------------------------------------------
# Single-document orchestration
# ---------------------------------------------------------------------------


@dataclass
class SingleDocumentAnalysisOutcome:
    findings: List[Finding]
    metadata: Stage5AnalysisMetadata
    status: str


def _run_context_single(
    extraction: Any,
    config: RuntimeConfig,
    *,
    document_id: str,
    filename: Optional[str],
) -> Tuple[Stage5DetectorStatus, List[Finding]]:
    try:
        detector = ContextTriggerDetector(config)
        result = detector.detect(
            extraction, document_id=document_id, filename=filename
        )
    except Exception:  # noqa: BLE001 - never leak internal exceptions
        return _context_failure_status(config), []
    return _context_status_from_result(config, result), list(result.findings)


def _run_semantic_single(
    extraction: Any,
    config: RuntimeConfig,
    *,
    document_id: str,
    filename: Optional[str],
) -> Tuple[Stage5DetectorStatus, List[Finding], SemanticModelAvailability]:
    loader: Optional[SemanticRuntimeLoader] = None
    try:
        loader = get_semantic_loader(config)
        detector = SemanticDetector(
            config=config, loader=_LoaderConfigView(loader, config)
        )
        result = detector.detect(extraction)
        availability = result.availability
        findings = [
            _enrich_semantic_finding(
                finding,
                list(getattr(extraction, "segments", []) or []),
                document_id=document_id,
                filename=filename,
                rewrite_finding_id=False,
            )
            for finding in result.findings
        ]
        return _semantic_status_from_result(config, result), findings, availability
    except Exception:  # noqa: BLE001 - never leak internal exceptions
        availability = _safe_loader_availability(loader, config)
        return _semantic_failure_status(config), [], availability


def analyze_single_document_stage5(
    extraction: Any,
    *,
    config: Optional[RuntimeConfig] = None,
    document_id: str = "primary",
    filename: Optional[str] = None,
) -> SingleDocumentAnalysisOutcome:
    """Run enabled Stage 5 detectors for the legacy single-file endpoint."""
    resolved_config = config or get_runtime_config()
    context_status, context_findings = _run_context_single(
        extraction, resolved_config, document_id=document_id, filename=filename
    )
    semantic_status, semantic_findings, availability = _run_semantic_single(
        extraction, resolved_config, document_id=document_id, filename=filename
    )
    statuses = {
        DETECTOR_KEY_CONTEXT_TRIGGER: context_status,
        DETECTOR_KEY_SEMANTIC: semantic_status,
    }
    findings = list(context_findings) + list(semantic_findings)
    truncated = bool(context_status.truncated or semantic_status.truncated)
    metadata = _assemble_metadata(
        resolved_config,
        statuses=statuses,
        availability=availability,
        documents_analyzed=1,
        segments_analyzed=max(
            context_status.segments_analyzed, semantic_status.segments_analyzed
        ),
        semantic_status=semantic_status,
        truncated=truncated,
        extra_skipped=[],
        extra_limitations=[],
        findings_count=len(findings),
    )
    status = _overall_status(
        statuses, truncated=truncated, extra_degraded=False
    )
    metadata.status = status
    metadata.partial = bool(truncated or status == "degraded")
    return SingleDocumentAnalysisOutcome(
        findings=findings, metadata=metadata, status=status
    )


# ---------------------------------------------------------------------------
# Multi-document orchestration
# ---------------------------------------------------------------------------


@dataclass
class MultiDocumentAnalysisOutcome:
    findings: List[Finding]
    metadata: Stage5AnalysisMetadata
    status: str


def _run_cross_document_multi(
    documents: Sequence[Stage5Document], config: RuntimeConfig
) -> Tuple[Stage5DetectorStatus, List[Finding]]:
    try:
        detector = CrossDocumentDetector(config)
        result = detector.detect(list(documents))
    except Exception:  # noqa: BLE001 - never leak internal exceptions
        return _cross_failure_status(config), []
    return _cross_status_from_result(config, result), list(result.findings)


def _run_context_multi(
    documents: Sequence[Stage5Document], config: RuntimeConfig
) -> Tuple[Stage5DetectorStatus, List[Finding]]:
    if not config.feature_flags.context_triggered:
        try:
            result = ContextTriggerDetector(config).detect_segments(
                [], document_id="request"
            )
        except Exception:  # noqa: BLE001
            return _context_failure_status(config), []
        return _context_status_from_result(config, result), []

    if not documents:
        try:
            result = ContextTriggerDetector(config).detect_segments(
                [], document_id="request"
            )
        except Exception:  # noqa: BLE001
            return _context_failure_status(config), []
        return _context_status_from_result(config, result), []

    findings: List[Finding] = []
    skipped_content: List[Dict[str, Any]] = []
    limitations: List[str] = []
    segments_analyzed = 0
    segments_skipped = 0
    truncated = False
    triggers_found = 0
    signals_matched = 0
    matches_suppressed = 0
    failed_documents = 0
    first_error_code: Optional[str] = None
    first_error: Optional[str] = None
    all_completed = True

    for document in documents:
        try:
            result = ContextTriggerDetector(config).detect_segments(
                document.segments,
                document_id=document.document_id,
                filename=document.filename,
            )
        except Exception:  # noqa: BLE001 - isolate one document, continue safely
            failed_documents += 1
            all_completed = False
            first_error_code = first_error_code or "detector_error"
            first_error = first_error or "Context-trigger detection failed safely."
            skipped_content.append(
                {
                    "document_id": document.document_id,
                    "reason": "detector_error",
                }
            )
            continue

        findings.extend(result.findings)
        skipped_content.extend(dict(entry) for entry in result.skipped_content)
        for limitation in result.limitations:
            _append_unique(limitations, limitation)
        segments_analyzed += int(result.segments_analyzed)
        segments_skipped += int(result.segments_skipped)
        truncated = truncated or bool(result.truncated)
        triggers_found += int(result.triggers_found)
        signals_matched += int(result.instruction_signals_matched)
        matches_suppressed += int(result.matches_suppressed)
        if not result.completed:
            all_completed = False
            if result.error_code:
                first_error_code = first_error_code or result.error_code
            if result.error:
                first_error = first_error or result.error

    if failed_documents:
        state = "failed"
        error_code = "detector_error"
        error = "Context-trigger detection failed safely."
    elif not all_completed:
        state = "invalid_input" if first_error_code == "invalid_input" else "failed"
        error_code = first_error_code or "detector_error"
        error = first_error or "Context-trigger detection failed safely."
    else:
        state = "completed"
        error_code = None
        error = None

    if not limitations and state != "completed":
        limitations.append(_SAFE_DETECTOR_FAILURE_LIMITATION)

    status = Stage5DetectorStatus(
        detector=context_module.DETECTOR_NAME,
        enabled=True,
        state=state,
        completed=bool(state == "completed" and all_completed),
        error_code=error_code,
        error=error,
        findings_count=len(findings),
        segments_analyzed=segments_analyzed,
        segments_skipped=segments_skipped,
        truncated=truncated,
        skipped_content=skipped_content,
        limitations=limitations,
        metrics={
            "triggers_found": triggers_found,
            "instruction_signals_matched": signals_matched,
            "matches_suppressed": matches_suppressed,
            "failed_documents": failed_documents,
        },
    )
    return status, findings


def _run_semantic_multi(
    documents: Sequence[Stage5Document], config: RuntimeConfig
) -> Tuple[Stage5DetectorStatus, List[Finding], SemanticModelAvailability]:
    loader: Optional[SemanticRuntimeLoader] = None
    try:
        loader = get_semantic_loader(config)
    except Exception:  # noqa: BLE001
        return (
            _semantic_failure_status(config),
            [],
            _fallback_availability(config),
        )

    if not config.feature_flags.semantic_detection:
        try:
            detector = SemanticDetector(
                config=config, loader=_LoaderConfigView(loader, config)
            )
            result = detector.detect_segments([])
            return (
                _semantic_status_from_result(config, result),
                [],
                result.availability,
            )
        except Exception:  # noqa: BLE001
            return (
                _semantic_failure_status(config, state="disabled"),
                [],
                _safe_loader_availability(loader, config),
            )

    if not documents:
        try:
            detector = SemanticDetector(
                config=config, loader=_LoaderConfigView(loader, config)
            )
            result = detector.detect_segments([])
            return (
                _semantic_status_from_result(config, result),
                [],
                result.availability,
            )
        except Exception:  # noqa: BLE001
            return (
                _semantic_failure_status(config),
                [],
                _safe_loader_availability(loader, config),
            )

    limits = config.limits
    remaining_segments = int(limits.max_segments_per_request)
    remaining_chunks = int(limits.max_semantic_chunks_per_request)

    findings: List[Finding] = []
    seen_finding_ids: set = set()
    skipped_content: List[Dict[str, Any]] = []
    limitations: List[str] = []
    segments_analyzed = 0
    segments_skipped = 0
    chunks_scored = 0
    chunks_skipped = 0
    truncated = False
    matches_suppressed = 0
    documents_processed = 0
    documents_skipped = 0
    documents_failed = 0
    result_states: List[str] = []
    first_error_code: Optional[str] = None
    first_error: Optional[str] = None
    availability: Optional[SemanticModelAvailability] = None
    availability_error_code: Optional[str] = None
    availability_error: Optional[str] = None

    for document in documents:
        doc_segments = list(document.segments or [])
        if remaining_segments <= 0:
            documents_skipped += 1
            truncated = True
            segments_skipped += len(doc_segments)
            skipped_content.append(
                {
                    "document_id": document.document_id,
                    "reason": "request_segment_limit_reached",
                    "segment_count": len(doc_segments),
                }
            )
            continue
        if remaining_chunks <= 0:
            documents_skipped += 1
            truncated = True
            segments_skipped += len(doc_segments)
            skipped_content.append(
                {
                    "document_id": document.document_id,
                    "reason": "chunk_limit_reached",
                    "segment_count": len(doc_segments),
                }
            )
            continue

        per_doc_segments = min(int(limits.max_segments_per_document), remaining_segments)
        doc_config = _config_with_semantic_budget(
            config,
            max_segments=per_doc_segments,
            max_chunks=remaining_chunks,
        )
        try:
            detector = SemanticDetector(
                config=doc_config,
                loader=_LoaderConfigView(loader, doc_config),
            )
            result = detector.detect(document)
        except Exception:  # noqa: BLE001 - isolate one document, continue safely
            documents_failed += 1
            result_states.append("inference_failed")
            first_error_code = first_error_code or "detector_error"
            first_error = first_error or "Semantic detection failed safely."
            skipped_content.append(
                {
                    "document_id": document.document_id,
                    "reason": "detector_error",
                }
            )
            continue

        documents_processed += 1
        if availability is None:
            availability = result.availability
        result_states.append(result.state.value)
        segments_analyzed += int(result.segments_analyzed)
        segments_skipped += int(result.segments_skipped)
        chunks_scored += int(result.chunks_scored)
        chunks_skipped += int(result.chunks_skipped)
        truncated = truncated or bool(result.truncated)
        for limitation in result.limitations:
            _append_unique(limitations, limitation)
        for entry in result.skipped_content:
            copied = dict(entry)
            copied.setdefault("document_id", document.document_id)
            skipped_content.append(copied)

        remaining_segments = max(0, remaining_segments - int(result.segments_analyzed))
        remaining_chunks = max(0, remaining_chunks - int(result.chunks_scored))

        if result.state.value == "unavailable":
            availability = result.availability
            availability_error_code = result.error_code or "unavailable"
            availability_error = (
                result.error or "Semantic model runtime is unavailable."
            )
        elif not result.completed:
            if result.error_code:
                first_error_code = first_error_code or result.error_code
            if result.error:
                first_error = first_error or result.error

        normalized_segments = _segments_by_id(doc_segments)
        for finding in result.findings:
            enriched = _enrich_semantic_finding(
                finding,
                list(normalized_segments.values()),
                document_id=document.document_id,
                filename=document.filename,
                rewrite_finding_id=True,
            )
            if enriched.finding_id in seen_finding_ids:
                matches_suppressed += 1
                continue
            seen_finding_ids.add(enriched.finding_id)
            findings.append(enriched)

    if availability is None:
        availability = _safe_loader_availability(loader, config)

    state_values = set(result_states)
    if "unavailable" in state_values:
        state = "unavailable"
        completed = False
        error_code = availability_error_code or (
            availability.reason.value if availability.reason is not None else "unavailable"
        )
        error = availability_error or "Semantic model runtime is unavailable."
    elif documents_failed or any(
        value in ("inference_failed", "failed") for value in state_values
    ):
        state = "inference_failed"
        completed = False
        error_code = first_error_code or "inference_failed"
        error = first_error or "Semantic detection failed safely."
    elif "invalid_input" in state_values:
        state = "invalid_input"
        completed = False
        error_code = first_error_code or "invalid_input"
        error = first_error or "Semantic detection input was invalid."
    elif state_values and state_values == {"completed"}:
        state = "completed"
        completed = True
        error_code = None
        error = None
    elif not state_values:
        # All documents were skipped by request budgets.
        state = "completed"
        completed = True
        error_code = None
        error = None
    else:
        state = "completed"
        completed = True
        error_code = None
        error = None

    if not limitations and state != "completed":
        limitations.append(_SAFE_DETECTOR_FAILURE_LIMITATION)

    status = Stage5DetectorStatus(
        detector=semantic_module.DETECTOR_NAME,
        enabled=True,
        state=state,
        completed=completed,
        error_code=error_code,
        error=error,
        findings_count=len(findings),
        segments_analyzed=segments_analyzed,
        segments_skipped=segments_skipped,
        chunks_scored=chunks_scored,
        chunks_skipped=chunks_skipped,
        truncated=truncated,
        skipped_content=skipped_content,
        limitations=limitations,
        metrics={
            "available": bool(availability.available),
            "semantic_model_state": availability.state.value,
            "semantic_model_reason": (
                availability.reason.value
                if availability.reason is not None
                else None
            ),
            "documents_processed": documents_processed,
            "documents_skipped": documents_skipped,
            "documents_failed": documents_failed,
            "matches_suppressed": matches_suppressed,
            "request_segment_limit": int(limits.max_segments_per_request),
            "request_chunk_limit": int(limits.max_semantic_chunks_per_request),
        },
    )
    return status, findings, availability


def _assemble_metadata(
    config: RuntimeConfig,
    *,
    statuses: Dict[str, Stage5DetectorStatus],
    availability: SemanticModelAvailability,
    documents_analyzed: int,
    segments_analyzed: int,
    semantic_status: Stage5DetectorStatus,
    truncated: bool,
    extra_skipped: Sequence[Dict[str, Any]],
    extra_limitations: Sequence[str],
    findings_count: int,
) -> Stage5AnalysisMetadata:
    limitations: List[str] = []
    skipped_content: List[Dict[str, Any]] = []
    for key, status in statuses.items():
        for limitation in status.limitations:
            _append_unique(limitations, limitation)
        for entry in status.skipped_content:
            copied = dict(entry)
            copied.setdefault("detector", status.detector)
            skipped_content.append(copied)
    for limitation in extra_limitations:
        _append_unique(limitations, limitation)
    for entry in extra_skipped:
        copied = dict(entry)
        copied.setdefault("detector", "extraction")
        skipped_content.append(copied)

    return Stage5AnalysisMetadata(
        semantic_model=availability,
        feature_flags={
            "semantic_detection": bool(config.feature_flags.semantic_detection),
            "multi_document": bool(config.feature_flags.multi_document),
            "context_triggered": bool(config.feature_flags.context_triggered),
        },
        documents_analyzed=int(documents_analyzed),
        segments_analyzed=int(segments_analyzed),
        semantic_chunks_scored=int(semantic_status.chunks_scored),
        semantic_chunks_skipped=int(semantic_status.chunks_skipped),
        truncated=bool(truncated),
        limits=config.limits.model_dump(mode="json"),
        limitations=limitations,
        detectors=dict(statuses),
        skipped_content=skipped_content,
        stage5_finding_count=int(findings_count),
        semantic_model_used=bool(
            availability.available and semantic_status.state == "completed"
        ),
        risk_separation={
            "heuristic_risk_scope": "legacy heuristic findings only",
            "heuristic_risk_fields": "risk_level/risk_score",
            "semantic_probability_field": (
                "findings[].detector_details.calibrated_probability"
            ),
            "semantic_probability_included_in_heuristic_risk": False,
            "context_trigger_uses_semantic_probability": False,
            "cross_document_uses_semantic_probability": False,
        },
    )


def _overall_status(
    statuses: Dict[str, Stage5DetectorStatus],
    *,
    truncated: bool,
    extra_degraded: bool,
) -> str:
    any_enabled = False
    degraded = bool(extra_degraded)
    for status in statuses.values():
        if not status.enabled:
            continue
        any_enabled = True
        if status.state != "completed":
            degraded = True
    if not any_enabled:
        return "disabled"
    if degraded:
        return "degraded"
    if truncated or any(status.truncated for status in statuses.values()):
        return "completed_with_limits"
    return "completed"


def analyze_multi_document_stage5(
    documents: Sequence[Stage5Document],
    *,
    config: Optional[RuntimeConfig] = None,
    documents_requested: Optional[int] = None,
    skipped_documents: Sequence[Dict[str, Any]] = (),
    extra_limitations: Sequence[str] = (),
) -> MultiDocumentAnalysisOutcome:
    """Run cross-document, context-trigger, and semantic detectors on documents."""
    resolved_config = config or get_runtime_config()
    document_list = list(documents)

    cross_status, cross_findings = _run_cross_document_multi(
        document_list, resolved_config
    )
    context_status, context_findings = _run_context_multi(
        document_list, resolved_config
    )
    semantic_status, semantic_findings, availability = _run_semantic_multi(
        document_list, resolved_config
    )

    statuses = {
        DETECTOR_KEY_CROSS_DOCUMENT: cross_status,
        DETECTOR_KEY_CONTEXT_TRIGGER: context_status,
        DETECTOR_KEY_SEMANTIC: semantic_status,
    }
    findings = list(cross_findings) + list(context_findings) + list(semantic_findings)
    truncated = bool(
        cross_status.truncated or context_status.truncated or semantic_status.truncated
    )
    extra_skipped = [dict(entry) for entry in skipped_documents]
    extra_degraded = bool(extra_skipped)
    metadata = _assemble_metadata(
        resolved_config,
        statuses=statuses,
        availability=availability,
        documents_analyzed=len(document_list),
        segments_analyzed=max(
            cross_status.segments_analyzed,
            context_status.segments_analyzed,
            semantic_status.segments_analyzed,
        ),
        semantic_status=semantic_status,
        truncated=truncated,
        extra_skipped=extra_skipped,
        extra_limitations=extra_limitations,
        findings_count=len(findings),
    )
    status = _overall_status(
        statuses, truncated=truncated, extra_degraded=extra_degraded
    )
    metadata.status = status
    metadata.partial = bool(truncated or status == "degraded")
    return MultiDocumentAnalysisOutcome(
        findings=findings, metadata=metadata, status=status
    )


__all__ = [
    "DETECTOR_KEY_CONTEXT_TRIGGER",
    "DETECTOR_KEY_CROSS_DOCUMENT",
    "DETECTOR_KEY_SEMANTIC",
    "MultiDocumentAnalysisOutcome",
    "SingleDocumentAnalysisOutcome",
    "analyze_multi_document_stage5",
    "analyze_single_document_stage5",
    "get_runtime_config",
    "get_semantic_loader",
    "reset_stage5_runtime_cache",
]
