"""Stage 5 Milestone 2: semantic prompt-injection detector.

This module reuses the frozen Stage 4 E5-O4 embedding pipeline, L2 logistic
regression classifier, and global Platt calibrator through the verified
:class:`~app.runtime.semantic_loader.SemanticRuntimeLoader`. It never retrains,
recalibrates, or modifies the frozen model.

Detection works on existing :class:`~app.schemas.content.ContentSegment`
objects:

* model input is the segment's normalized analysis text (with a deterministic
  normalization fallback when a segment lacks a valid normalization map);
* long segments are split into token-bounded, overlapping chunks so no text
  after the first model window is silently ignored;
* flagged chunks are mapped back through the segment offset map to exact
  original-text offsets and structured ``EvidenceSpan`` quotes;
* findings are emitted only when the calibrated probability is greater than or
  equal to the frozen manifest threshold, with fixed ``medium`` severity;
* overlapping flagged chunks from the same segment are merged and duplicate
  findings are suppressed deterministically;
* chunk counts, skipped content, runtime availability, and safe inference
  failure states are reported without raising into existing analysis callers.

The detector is intentionally standalone in this milestone: it is not invoked
by the heuristic pipeline, API, or frontend, and its calibrated probability is
never combined into the heuristic aggregate risk score.

Limitations
-----------
The frozen classifier was trained, calibrated, and threshold-selected only on
the Stage 3 ``synthetic_unreviewed`` core-text benchmark (English, Tamil,
Tanglish, and mixed Tamil-English). Probabilities on real-world text, OCR
content, hidden-format content, other languages, or adversarial inputs are
out-of-domain estimates and are not guarantees. OCR and hidden-content
segments are processed with their provenance and visibility metadata preserved,
but the model was not trained on those formats.
"""
from __future__ import annotations

import hashlib
import importlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.analysis.evidence import build_evidence_span
from app.analysis.normalization import normalize_with_offsets
from app.runtime.config import RuntimeConfig
from app.runtime.semantic_loader import LoadedSemanticModel, SemanticRuntimeLoader
from app.schemas.content import ContentSegment, EvidenceSpan, OffsetMap, SegmentType
from app.schemas.models import (
    ExtractionResult,
    Finding,
    FindingType,
    Severity,
    SupportStatus,
)
from app.schemas.stage5 import SemanticAvailabilityState, SemanticModelAvailability
from app.semantic import constants as semantic_constants

DETECTOR_NAME = "semantic_detector"
DETECTOR_VERSION = "stage5-m2-v1"

#: Frozen Stage 4 primary calibrated threshold, recorded here for readability
#: and verification. The verified value from the manifest/runtime is used for
#: every inference decision.
FROZEN_PRIMARY_THRESHOLD = 0.8525644089349051
DEFAULT_CHUNK_OVERLAP_TOKENS = 32

SYNTHETIC_TRAINING_LIMITATION = (
    "The frozen semantic model was trained, calibrated, and threshold-selected "
    "only on synthetic_unreviewed Stage 3 core_text examples (English, Tamil, "
    "Tanglish, and mixed Tamil-English). Calibrated probabilities on "
    "real-world, OCR, hidden-format, adversarial, or other-language content "
    "are out-of-domain estimates and must not be treated as guarantees."
)
SEMANTIC_RISK_SEPARATION_NOTE = (
    "Semantic calibrated probability is reported separately from heuristic "
    "findings and is not combined into the heuristic aggregate risk score."
)
CHUNKING_LIMITATION = (
    "Long segments are split into overlapping token-bounded chunks within the "
    "frozen model's maximum length. Flagged overlapping chunks from one "
    "segment are merged into one evidence span; skipped content is recorded "
    "explicitly when request limits or model limits prevent scoring."
)


class SemanticDetectionState(str, Enum):
    """High-level outcome of one semantic detection call."""

    COMPLETED = "completed"
    DISABLED = "disabled"
    UNAVAILABLE = "unavailable"
    INFERENCE_FAILED = "inference_failed"


class SemanticDetectionResult(BaseModel):
    """Structured semantic detector result with findings and accounting."""

    model_config = ConfigDict(extra="forbid")

    state: SemanticDetectionState = SemanticDetectionState.UNAVAILABLE
    available: bool = False
    completed: bool = False
    findings: List[Finding] = Field(default_factory=list)
    availability: SemanticModelAvailability = Field(
        default_factory=SemanticModelAvailability
    )
    model_identity: Optional[Dict[str, Any]] = None

    segments_analyzed: int = Field(default=0, ge=0)
    segments_skipped: int = Field(default=0, ge=0)
    chunks_scored: int = Field(default=0, ge=0)
    chunks_skipped: int = Field(default=0, ge=0)
    chunk_scores: List[Dict[str, Any]] = Field(default_factory=list)
    skipped_content: List[Dict[str, Any]] = Field(default_factory=list)
    truncated: bool = False
    error_code: Optional[str] = None
    error: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def semantic_chunks_scored(self) -> int:
        return self.chunks_scored

    @computed_field  # type: ignore[prop-decorator]
    @property
    def semantic_chunks_skipped(self) -> int:
        return self.chunks_skipped


class _ScoringDependencyError(RuntimeError):
    """Internal signal that classifier/calibration imports are unavailable."""


@dataclass(frozen=True)
class _NormalizedView:
    text: str
    offset_map: OffsetMap
    used_fallback: bool


@dataclass(frozen=True)
class _RawChunk:
    start: int
    end: int
    text: str
    token_count: int


@dataclass(frozen=True)
class _SkippedRegion:
    normalized_start: int
    normalized_end: int
    reason: str


@dataclass(frozen=True)
class _PlannedChunk:
    segment: ContentSegment
    segment_order: int
    chunk_index: int
    text: str
    normalized_start: int
    normalized_end: int
    source_start: int
    source_end: int
    token_count: int
    normalization_fallback_used: bool


@dataclass
class _MergedFlag:
    segment: ContentSegment
    segment_order: int
    source_start: int
    source_end: int
    probability: float
    chunk_indices: List[int]
    chunk_probabilities: List[float]
    normalization_fallback_used: bool


def _base_limitations() -> List[str]:
    return [
        SYNTHETIC_TRAINING_LIMITATION,
        SEMANTIC_RISK_SEPARATION_NOTE,
        CHUNKING_LIMITATION,
    ]


def _extract_ids(encoding: Any) -> List[int]:
    if hasattr(encoding, "ids"):
        ids = encoding.ids
    elif isinstance(encoding, dict) and "ids" in encoding:
        ids = encoding["ids"]
    else:
        ids = encoding
    try:
        return [int(value) for value in ids]
    except (TypeError, ValueError) as exc:
        raise TypeError("tokenizer encode() did not return token ids") from exc


class _TokenizerAdapter:
    """Small compatibility adapter around a compiled tokenizer.

    ``tokenizers==1.0.1`` exposes ``Encoding.ids``/``type_ids``/
    ``attention_mask`` but no per-token character offsets. Chunk boundaries are
    therefore determined deterministically by token-count probes over candidate
    substrings, using the tokenizer's truncation support to keep probes
    bounded to the model's maximum length.
    """

    def __init__(self, tokenizer: Any, *, max_length: int, prefix_value: str) -> None:
        if not callable(getattr(tokenizer, "encode", None)):
            raise TypeError("semantic tokenizer does not expose encode()")
        if max_length < 1:
            raise ValueError("semantic max_length must be >= 1")
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.prefix_value = str(prefix_value)
        self._truncation_cls: Any = None
        try:
            tokenizers_module = importlib.import_module("tokenizers")
            self._truncation_cls = getattr(tokenizers_module, "Truncation", None)
        except Exception:  # noqa: BLE001 - tokenizer adapter falls back to full encode
            self._truncation_cls = None

    def _raw_ids(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        max_probe: Optional[int] = None,
    ) -> List[int]:
        truncation = None
        if max_probe is not None and self._truncation_cls is not None:
            try:
                truncation = self._truncation_cls(
                    max_length=int(max_probe),
                    strategy="longest_first",
                    direction="right",
                )
            except Exception:  # noqa: BLE001 - fall back to full encode below
                truncation = None

        attempts: List[Dict[str, Any]] = []
        if truncation is not None:
            attempts.append(
                {
                    "add_special_tokens": bool(add_special_tokens),
                    "truncation": truncation,
                }
            )
        attempts.append({"add_special_tokens": bool(add_special_tokens)})
        attempts.append({})

        last_error: Optional[BaseException] = None
        for kwargs in attempts:
            try:
                encoding = self.tokenizer.encode(text, **kwargs)
                return _extract_ids(encoding)
            except TypeError as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise TypeError("tokenizer encode() failed")

    def fits_model_window(self, text_slice: str) -> bool:
        """Whether ``prefix + text_slice`` fits within ``max_length`` tokens."""
        ids = self._raw_ids(
            self.prefix_value + text_slice,
            add_special_tokens=True,
            max_probe=self.max_length + 1,
        )
        return len(ids) <= self.max_length

    def model_token_count(self, text_slice: str) -> int:
        ids = self._raw_ids(
            self.prefix_value + text_slice,
            add_special_tokens=True,
        )
        return len(ids)

    def content_token_count(self, text_slice: str) -> int:
        if not text_slice:
            return 0
        ids = self._raw_ids(text_slice, add_special_tokens=False)
        return len(ids)


class _TokenChunker:
    """Deterministic token-bounded, bounded-overlap chunker."""

    def __init__(
        self,
        adapter: _TokenizerAdapter,
        *,
        max_length: int,
        overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
    ) -> None:
        self.adapter = adapter
        self.max_length = int(max_length)
        # Keep overlap bounded well below the model window so chunks always
        # make forward progress and never collapse into the whole document.
        overlap_cap = max(0, self.max_length // 4)
        self.overlap_tokens = max(0, min(int(overlap_tokens), overlap_cap))

    def _farthest_fitting_end(self, text: str, start: int) -> int:
        n = len(text)
        if start >= n:
            return start
        if not self.adapter.fits_model_window(text[start : start + 1]):
            return start
        if self.adapter.fits_model_window(text[start:n]):
            return n

        # Exponentially grow a fitting prefix, then binary search the boundary.
        low = start + 1
        step = 64
        high = min(n, start + step)
        while high < n and self.adapter.fits_model_window(text[start:high]):
            low = high
            step *= 2
            high = min(n, start + step)
        if high == n and self.adapter.fits_model_window(text[start:n]):
            return n
        if self.adapter.fits_model_window(text[start:high]):
            return high

        lo = low
        hi = high
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.adapter.fits_model_window(text[start:mid]):
                lo = mid
            else:
                hi = mid
        return lo

    @staticmethod
    def _choose_boundary(text: str, start: int, farthest: int) -> int:
        if farthest <= start:
            return start
        # Prefer a word boundary in the latter half of the fitting window.
        cut = max(
            text.rfind(ch, start, farthest)
            for ch in (" ", "\t", "\n", "\r")
        )
        if cut > start and (cut - start) >= max(1, (farthest - start) // 2):
            return cut
        return farthest

    def _next_start(
        self, text: str, position: int, end: int, chunk_end: int
    ) -> int:
        if self.overlap_tokens <= 0 or end <= position + 1:
            return chunk_end

        # Find the earliest suffix of [position, end) whose content tokens are
        # within the overlap budget. Shorter suffixes use fewer tokens.
        lo = position + 1
        hi = end
        if self.adapter.content_token_count(text[lo:end]) <= self.overlap_tokens:
            overlap_start = lo
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                if self.adapter.content_token_count(text[mid:end]) <= self.overlap_tokens:
                    hi = mid
                else:
                    lo = mid + 1
            overlap_start = lo

        # Prefer starting the overlap at a word boundary; this only shortens
        # the overlap and keeps it bounded. When the window has no whitespace
        # (for example dense scripts or tokenizer-unfriendly runs), keep the
        # character-based overlap rather than dropping overlap entirely.
        if (
            overlap_start < end
            and not text[overlap_start].isspace()
            and overlap_start > 0
            and not text[overlap_start - 1].isspace()
        ):
            cursor = overlap_start
            while cursor < end and not text[cursor].isspace():
                cursor += 1
            if cursor < end:
                overlap_start = cursor
        while overlap_start < end and text[overlap_start].isspace():
            overlap_start += 1
        if overlap_start >= end:
            return chunk_end
        return max(position + 1, overlap_start)

    def chunk_text(
        self, text: str
    ) -> Tuple[List[_RawChunk], List[_SkippedRegion]]:
        chunks: List[_RawChunk] = []
        skipped: List[_SkippedRegion] = []
        n = len(text)
        position = 0

        while position < n:
            while position < n and text[position].isspace():
                position += 1
            if position >= n:
                break

            farthest = self._farthest_fitting_end(text, position)
            if farthest <= position:
                skipped.append(
                    _SkippedRegion(
                        normalized_start=position,
                        normalized_end=n,
                        reason="model_token_limit_too_small",
                    )
                )
                break

            if farthest >= n:
                chunk_end = n
                end = n
                while end > position and text[end - 1].isspace():
                    end -= 1
            else:
                chunk_end = self._choose_boundary(text, position, farthest)
                end = chunk_end
                while end > position and text[end - 1].isspace():
                    end -= 1

            if end > position:
                token_count = self.adapter.model_token_count(text[position:end])
                # Defensive guard against unexpected non-monotonic tokenization.
                while token_count > self.max_length and end > position + 1:
                    end -= 1
                    while end > position and text[end - 1].isspace():
                        end -= 1
                    token_count = self.adapter.model_token_count(text[position:end])
                if token_count <= self.max_length and end > position:
                    chunks.append(
                        _RawChunk(
                            start=position,
                            end=end,
                            text=text[position:end],
                            token_count=token_count,
                        )
                    )
                elif token_count > self.max_length:
                    skipped.append(
                        _SkippedRegion(
                            normalized_start=position,
                            normalized_end=n,
                            reason="model_token_limit_too_small",
                        )
                    )
                    break

            if chunk_end >= n:
                break

            next_position = self._next_start(text, position, end, chunk_end)
            if next_position <= position:
                next_position = chunk_end if chunk_end > position else position + 1
            position = min(next_position, n)

        return chunks, skipped


def _prepare_normalized_view(segment: ContentSegment) -> _NormalizedView:
    """Use the segment's normalized view when valid, else normalize safely."""
    text = segment.text
    normalized = segment.normalized_text
    offset_map = segment.normalization_map

    if (
        isinstance(normalized, str)
        and normalized != ""
        and offset_map is not None
        and offset_map.source_length == len(text)
        and offset_map.normalized_length == len(normalized)
        and len(offset_map.source_starts) == len(normalized)
        and len(offset_map.source_ends) == len(normalized)
    ):
        return _NormalizedView(
            text=normalized,
            offset_map=offset_map,
            used_fallback=False,
        )

    fallback = normalize_with_offsets(text)
    return _NormalizedView(
        text=fallback.text,
        offset_map=fallback.offset_map,
        used_fallback=True,
    )


def _coerce_segment(item: Any) -> Tuple[Optional[ContentSegment], Optional[str]]:
    if isinstance(item, ContentSegment):
        return item, None
    if isinstance(item, dict):
        raw_id = item.get("segment_id")
        segment_id = raw_id if isinstance(raw_id, str) else None
        try:
            return ContentSegment.model_validate(item), None
        except Exception:  # noqa: BLE001 - malformed input is skipped safely
            return None, segment_id
    raw_id = getattr(item, "segment_id", None)
    segment_id = raw_id if isinstance(raw_id, str) else None
    return None, segment_id


def _safe_build_evidence_span(
    segment: ContentSegment, start: int, end: int
) -> EvidenceSpan:
    if start < 0 or end < start or end > len(segment.text):
        raise ValueError("semantic evidence span is outside segment text")
    offset_map = segment.normalization_map
    if offset_map is None or offset_map.source_length == len(segment.text):
        try:
            return build_evidence_span(segment, start, end)
        except (TypeError, ValueError):
            pass
    quote = segment.text[start:end]
    document_start: Optional[int] = None
    document_end: Optional[int] = None
    if segment.document_start is not None and segment.document_end is not None:
        document_start = segment.document_start + start
        document_end = segment.document_start + end
    return EvidenceSpan(
        segment_id=segment.segment_id,
        segment_type=segment.segment_type,
        start=start,
        end=end,
        quote=quote,
        document_start=document_start,
        document_end=document_end,
        normalized_start=None,
        normalized_end=None,
    )


def _describe_location(
    segment: ContentSegment, start: int, end: int
) -> str:
    source_location = segment.source_location
    parts: List[str] = []
    if source_location is not None:
        if source_location.kind:
            parts.append(source_location.kind)
        if source_location.page is not None:
            parts.append(f"page {source_location.page}")
        if source_location.tag:
            parts.append(f"<{source_location.tag}>")
        if source_location.selector:
            parts.append(source_location.selector)
        if source_location.paragraph_index is not None:
            parts.append(f"paragraph {source_location.paragraph_index}")
        if source_location.run_index is not None:
            parts.append(f"run {source_location.run_index}")
        if source_location.table_index is not None:
            parts.append(f"table {source_location.table_index}")
        if source_location.row_index is not None:
            parts.append(f"row {source_location.row_index}")
        if source_location.column_index is not None:
            parts.append(f"column {source_location.column_index}")
        if source_location.bbox is not None:
            bbox = source_location.bbox
            parts.append(
                f"bbox({bbox.x0},{bbox.y0},{bbox.x1},{bbox.y1})"
            )
    parts.append(f"segment {segment.segment_id} chars {start}-{end}")
    return "; ".join(parts)


def _source_location_dict(segment: ContentSegment) -> Optional[Dict[str, Any]]:
    if segment.source_location is None:
        return None
    try:
        return segment.source_location.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - never fail finding construction on metadata
        return None


def _model_identity(
    runtime: LoadedSemanticModel,
    availability: SemanticModelAvailability,
    max_length: int,
) -> Dict[str, Any]:
    manifest = runtime.manifest if isinstance(runtime.manifest, dict) else {}
    model_section = manifest.get("model") if isinstance(manifest, dict) else None
    if not isinstance(model_section, dict):
        model_section = {}
    model_id = (
        model_section.get("model_id")
        or availability.model_id
        or semantic_constants.MODEL_ID
    )
    model_revision = (
        model_section.get("model_revision")
        or availability.model_revision
        or semantic_constants.MODEL_REVISION
    )
    return {
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "artifact_key": runtime.artifact_key,
        "artifact_filename": runtime.artifact_filename,
        "artifact_sha256": runtime.artifact_sha256,
        "manifest_sha256": runtime.manifest_sha256,
        "classifier_sha256": runtime.classifier_sha256,
        "calibrator_sha256": runtime.calibrator_sha256,
        "prefix": runtime.prefix,
        "prefix_value": runtime.prefix_value,
        "pooling": runtime.pooling,
        "max_length": int(max_length),
        "threshold": float(runtime.threshold),
    }


def _skipped_group_entry(
    chunks: Sequence[_PlannedChunk], reason: str
) -> Dict[str, Any]:
    first = chunks[0]
    last = chunks[-1]
    source_start = min(chunk.source_start for chunk in chunks)
    source_end = max(chunk.source_end for chunk in chunks)
    normalized_start = min(chunk.normalized_start for chunk in chunks)
    normalized_end = max(chunk.normalized_end for chunk in chunks)
    return {
        "segment_id": first.segment.segment_id,
        "segment_type": first.segment.segment_type.value,
        "reason": reason,
        "source_start": int(source_start),
        "source_end": int(source_end),
        "normalized_start": int(normalized_start),
        "normalized_end": int(normalized_end),
        "character_count": int(max(0, source_end - source_start)),
        "chunk_count": len(chunks),
    }


def _group_skipped_chunks(
    chunks: Sequence[_PlannedChunk], reason: str
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not chunks:
        return entries
    group: List[_PlannedChunk] = []
    current_order: Optional[int] = None
    for chunk in chunks:
        if current_order is None or chunk.segment_order == current_order:
            group.append(chunk)
            current_order = chunk.segment_order
        else:
            entries.append(_skipped_group_entry(group, reason))
            group = [chunk]
            current_order = chunk.segment_order
    if group:
        entries.append(_skipped_group_entry(group, reason))
    return entries


def _load_scoring_functions() -> Tuple[Any, Any, Any]:
    """Lazily import frozen Stage 4 scoring functions and numpy.

    Importing ``app.semantic.classifier``/``calibration`` pulls in optional
    heavy dependencies (scikit-learn/scipy). Import failures are converted to a
    safe detector dependency error so existing analysis callers never crash.
    """
    try:
        classifier_module = importlib.import_module("app.semantic.classifier")
        calibration_module = importlib.import_module("app.semantic.calibration")
        numpy_module = importlib.import_module("numpy")
        decision_scores = getattr(classifier_module, "decision_scores")
        apply_platt_scaling = getattr(calibration_module, "apply_platt_scaling")
    except (ImportError, ModuleNotFoundError, OSError, AttributeError) as exc:
        raise _ScoringDependencyError(
            "semantic scoring dependency unavailable"
        ) from exc
    if not callable(decision_scores) or not callable(apply_platt_scaling):
        raise _ScoringDependencyError("semantic scoring functions unavailable")
    return decision_scores, apply_platt_scaling, numpy_module


class SemanticDetector:
    """Standalone semantic prompt-injection detector using the frozen runtime."""

    detector_name = DETECTOR_NAME

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        *,
        loader: Optional[SemanticRuntimeLoader] = None,
        chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
        tokenizer: Any = None,
    ) -> None:
        if isinstance(config, SemanticRuntimeLoader) and loader is None:
            loader = config
            config = None
        if chunk_overlap_tokens < 0:
            raise ValueError("chunk_overlap_tokens must be >= 0")
        if loader is None:
            self._loader = SemanticRuntimeLoader(config or RuntimeConfig())
            self._owns_loader = True
        else:
            self._loader = loader
            self._owns_loader = False
        self._config = (
            self._loader.config
            if getattr(self._loader, "config", None) is not None
            else (config or RuntimeConfig())
        )
        self._chunk_overlap_tokens = int(chunk_overlap_tokens)
        self._tokenizer_override = tokenizer

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    @property
    def loader(self) -> SemanticRuntimeLoader:
        return self._loader

    def status(self) -> SemanticModelAvailability:
        return self._loader.status()

    def is_available(self) -> bool:
        return self._loader.is_available()

    def close(self) -> None:
        self.shutdown()

    def shutdown(self) -> None:
        if self._owns_loader:
            self._loader.shutdown()

    def __enter__(self) -> "SemanticDetector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    # Public detection API
    # ------------------------------------------------------------------

    def detect(self, extraction: Any) -> SemanticDetectionResult:
        """Run semantic detection over an extraction's content segments."""
        if extraction is None:
            return self.detect_segments([])
        if isinstance(extraction, ExtractionResult):
            segments = extraction.segments
        elif isinstance(extraction, dict):
            segments = extraction.get("segments", [])
        elif hasattr(extraction, "segments"):
            segments = getattr(extraction, "segments", [])
        else:
            return self._invalid_input_result("Unsupported extraction input.")
        if segments is None:
            segments = []
        if isinstance(segments, ContentSegment):
            segments = [segments]
        if isinstance(segments, (str, bytes)) or not isinstance(
            segments, (list, tuple)
        ):
            try:
                segments = list(segments)
            except TypeError:
                return self._invalid_input_result("Extraction segments are invalid.")
        return self.detect_segments(segments)

    def detect_extraction(self, extraction: Any) -> SemanticDetectionResult:
        return self.detect(extraction)

    def detect_segments(
        self, segments: Any
    ) -> SemanticDetectionResult:
        """Run semantic detection over a sequence of ContentSegment objects."""
        if segments is None:
            segment_items: List[Any] = []
        elif isinstance(segments, ContentSegment):
            segment_items = [segments]
        elif isinstance(segments, (str, bytes)):
            return self._invalid_input_result("Segments input is invalid.")
        else:
            try:
                segment_items = list(segments)
            except TypeError:
                return self._invalid_input_result("Segments input is invalid.")

        availability = self._loader.load()
        state = availability.state
        if state == SemanticAvailabilityState.DISABLED:
            return self._availability_result(
                SemanticDetectionState.DISABLED, availability
            )
        if state != SemanticAvailabilityState.AVAILABLE or not availability.available:
            return self._availability_result(
                SemanticDetectionState.UNAVAILABLE, availability
            )
        runtime = self._loader.runtime
        if runtime is None:
            return self._availability_result(
                SemanticDetectionState.UNAVAILABLE, availability
            )

        try:
            return self._detect_with_runtime(
                segment_items, runtime, availability
            )
        except _ScoringDependencyError:
            return self._failure_without_plan(
                availability,
                runtime,
                error_code="dependency_missing",
                error="Required semantic inference dependencies are not available.",
            )
        except Exception:  # noqa: BLE001 - must never crash existing analysis
            return self._failure_without_plan(
                availability,
                runtime,
                error_code="internal_error",
                error="Semantic detection failed safely.",
            )

    def detect_findings(self, extraction_or_segments: Any) -> List[Finding]:
        if isinstance(extraction_or_segments, ExtractionResult) or (
            not isinstance(extraction_or_segments, (list, tuple))
            and hasattr(extraction_or_segments, "segments")
        ):
            return self.detect(extraction_or_segments).findings
        return self.detect_segments(extraction_or_segments).findings

    # ------------------------------------------------------------------
    # Internal result builders
    # ------------------------------------------------------------------

    def _availability_result(
        self,
        state: SemanticDetectionState,
        availability: SemanticModelAvailability,
    ) -> SemanticDetectionResult:
        reason = availability.reason
        return SemanticDetectionResult(
            state=state,
            available=False,
            completed=False,
            availability=availability,
            error_code=reason.value if reason is not None else None,
            error=availability.message,
            limitations=_base_limitations(),
        )

    def _invalid_input_result(self, message: str) -> SemanticDetectionResult:
        try:
            availability = self._loader.status()
        except Exception:  # noqa: BLE001 - safe even for broken loader wrappers
            availability = SemanticModelAvailability()
        return SemanticDetectionResult(
            state=SemanticDetectionState.INFERENCE_FAILED,
            available=False,
            completed=False,
            availability=availability,
            error_code="invalid_input",
            error=message,
            limitations=_base_limitations(),
        )

    def _failure_without_plan(
        self,
        availability: SemanticModelAvailability,
        runtime: LoadedSemanticModel,
        *,
        error_code: str,
        error: str,
    ) -> SemanticDetectionResult:
        max_length = self._safe_max_length(runtime)
        return SemanticDetectionResult(
            state=SemanticDetectionState.INFERENCE_FAILED,
            available=True,
            completed=False,
            availability=availability,
            model_identity=_model_identity(runtime, availability, max_length),
            error_code=error_code,
            error=error,
            limitations=_base_limitations(),
        )

    def _safe_max_length(self, runtime: LoadedSemanticModel) -> int:
        try:
            value = int(runtime.max_length)
        except (TypeError, ValueError):
            value = semantic_constants.MAX_LENGTH
        try:
            config_limit = int(self._config.limits.semantic_max_length)
        except Exception:  # noqa: BLE001
            config_limit = value
        return max(1, min(value, config_limit, semantic_constants.MAX_LENGTH))

    # ------------------------------------------------------------------
    # Core planning / scoring
    # ------------------------------------------------------------------

    def _detect_with_runtime(
        self,
        segment_items: Sequence[Any],
        runtime: LoadedSemanticModel,
        availability: SemanticModelAvailability,
    ) -> SemanticDetectionResult:
        max_length = self._safe_max_length(runtime)
        model_identity = _model_identity(runtime, availability, max_length)

        tokenizer = self._tokenizer_override
        if tokenizer is None:
            tokenizer = getattr(runtime.embedder, "tokenizer", None)
        if tokenizer is None:
            return SemanticDetectionResult(
                state=SemanticDetectionState.INFERENCE_FAILED,
                available=True,
                completed=False,
                availability=availability,
                model_identity=model_identity,
                error_code="tokenizer_unavailable",
                error="Semantic tokenizer is not available.",
                limitations=_base_limitations(),
            )

        try:
            adapter = _TokenizerAdapter(
                tokenizer,
                max_length=max_length,
                prefix_value=runtime.prefix_value,
            )
        except Exception:  # noqa: BLE001 - malformed tokenizer degrades safely
            return SemanticDetectionResult(
                state=SemanticDetectionState.INFERENCE_FAILED,
                available=True,
                completed=False,
                availability=availability,
                model_identity=model_identity,
                error_code="tokenizer_unavailable",
                error="Semantic tokenizer could not be initialized.",
                limitations=_base_limitations(),
            )

        chunker = _TokenChunker(
            adapter,
            max_length=max_length,
            overlap_tokens=self._chunk_overlap_tokens,
        )

        limits = self._config.limits
        max_segments = int(limits.max_segments_per_document)
        max_chunks = int(limits.max_semantic_chunks_per_request)

        planned_chunks: List[_PlannedChunk] = []
        skipped_content: List[Dict[str, Any]] = []
        segments_analyzed = 0
        segments_skipped = 0
        chunks_skipped = 0
        truncated = False
        considered_segments = 0
        segment_order = 0

        for item in segment_items:
            segment, raw_segment_id = _coerce_segment(item)
            if segment is None:
                segments_skipped += 1
                skipped_content.append(
                    {
                        "segment_id": raw_segment_id,
                        "segment_type": None,
                        "reason": "malformed_segment",
                        "source_start": 0,
                        "source_end": 0,
                        "normalized_start": None,
                        "normalized_end": None,
                        "character_count": 0,
                    }
                )
                continue

            if considered_segments >= max_segments:
                segments_skipped += 1
                truncated = True
                skipped_content.append(
                    {
                        "segment_id": segment.segment_id,
                        "segment_type": segment.segment_type.value,
                        "reason": "segment_limit_reached",
                        "source_start": 0,
                        "source_end": len(segment.text),
                        "normalized_start": None,
                        "normalized_end": None,
                        "character_count": len(segment.text),
                    }
                )
                continue
            considered_segments += 1

            if not segment.text or not segment.text.strip():
                segments_skipped += 1
                skipped_content.append(
                    {
                        "segment_id": segment.segment_id,
                        "segment_type": segment.segment_type.value,
                        "reason": "empty_segment",
                        "source_start": 0,
                        "source_end": len(segment.text),
                        "normalized_start": None,
                        "normalized_end": None,
                        "character_count": len(segment.text),
                    }
                )
                continue

            view = _prepare_normalized_view(segment)
            if not view.text.strip():
                segments_skipped += 1
                skipped_content.append(
                    {
                        "segment_id": segment.segment_id,
                        "segment_type": segment.segment_type.value,
                        "reason": "empty_normalized_segment",
                        "source_start": 0,
                        "source_end": len(segment.text),
                        "normalized_start": None,
                        "normalized_end": None,
                        "character_count": len(segment.text),
                    }
                )
                continue

            try:
                raw_chunks, raw_skipped = chunker.chunk_text(view.text)
            except Exception:  # noqa: BLE001 - tokenizer failure degrades safely
                return SemanticDetectionResult(
                    state=SemanticDetectionState.INFERENCE_FAILED,
                    available=True,
                    completed=False,
                    availability=availability,
                    model_identity=model_identity,
                    error_code="chunking_failed",
                    error="Semantic chunking failed safely.",
                    limitations=_base_limitations(),
                )

            mapped_chunks: List[_PlannedChunk] = []
            for raw_chunk in raw_chunks:
                try:
                    source_start, source_end = (
                        view.offset_map.normalized_to_source_span(
                            raw_chunk.start, raw_chunk.end
                        )
                    )
                except (TypeError, ValueError):
                    raw_skipped = list(raw_skipped) + [
                        _SkippedRegion(
                            normalized_start=raw_chunk.start,
                            normalized_end=raw_chunk.end,
                            reason="offset_mapping_failed",
                        )
                    ]
                    continue
                if not (
                    0
                    <= source_start
                    < source_end
                    <= len(segment.text)
                ):
                    raw_skipped = list(raw_skipped) + [
                        _SkippedRegion(
                            normalized_start=raw_chunk.start,
                            normalized_end=raw_chunk.end,
                            reason="offset_mapping_failed",
                        )
                    ]
                    continue
                mapped_chunks.append(
                    _PlannedChunk(
                        segment=segment,
                        segment_order=segment_order,
                        chunk_index=len(mapped_chunks),
                        text=raw_chunk.text,
                        normalized_start=raw_chunk.start,
                        normalized_end=raw_chunk.end,
                        source_start=int(source_start),
                        source_end=int(source_end),
                        token_count=raw_chunk.token_count,
                        normalization_fallback_used=view.used_fallback,
                    )
                )

            for region in raw_skipped:
                truncated = True
                chunks_skipped += 1
                try:
                    region_source_start, region_source_end = (
                        view.offset_map.normalized_to_source_span(
                            region.normalized_start, region.normalized_end
                        )
                    )
                except (TypeError, ValueError):
                    region_source_start = 0
                    region_source_end = len(segment.text)
                skipped_content.append(
                    {
                        "segment_id": segment.segment_id,
                        "segment_type": segment.segment_type.value,
                        "reason": region.reason,
                        "source_start": int(region_source_start),
                        "source_end": int(region_source_end),
                        "normalized_start": int(region.normalized_start),
                        "normalized_end": int(region.normalized_end),
                        "character_count": int(
                            max(0, region_source_end - region_source_start)
                        ),
                    }
                )

            if mapped_chunks:
                segments_analyzed += 1
                planned_chunks.extend(mapped_chunks)
            else:
                segments_skipped += 1
            segment_order += 1

        if len(planned_chunks) > max_chunks:
            truncated = True
            scoring_chunks = planned_chunks[:max_chunks]
            dropped_chunks = planned_chunks[max_chunks:]
            chunks_skipped += len(dropped_chunks)
            skipped_content.extend(
                _group_skipped_chunks(dropped_chunks, "chunk_limit_reached")
            )
        else:
            scoring_chunks = planned_chunks
            dropped_chunks = []

        if not scoring_chunks:
            return SemanticDetectionResult(
                state=SemanticDetectionState.COMPLETED,
                available=True,
                completed=True,
                findings=[],
                availability=availability,
                model_identity=model_identity,
                segments_analyzed=segments_analyzed,
                segments_skipped=segments_skipped,
                chunks_scored=0,
                chunks_skipped=chunks_skipped,
                chunk_scores=[],
                skipped_content=skipped_content,
                truncated=truncated,
                error_code=None,
                error=None,
                limitations=_base_limitations(),
            )

        def fail_inference(error_code: str, error: str) -> SemanticDetectionResult:
            failure_skipped = list(skipped_content)
            failure_skipped.extend(
                _group_skipped_chunks(scoring_chunks, error_code)
            )
            return SemanticDetectionResult(
                state=SemanticDetectionState.INFERENCE_FAILED,
                available=True,
                completed=False,
                findings=[],
                availability=availability,
                model_identity=model_identity,
                segments_analyzed=segments_analyzed,
                segments_skipped=segments_skipped,
                chunks_scored=0,
                chunks_skipped=chunks_skipped + len(scoring_chunks),
                chunk_scores=[],
                skipped_content=failure_skipped,
                truncated=truncated,
                error_code=error_code,
                error=error,
                limitations=_base_limitations(),
            )

        try:
            decision_scores, apply_platt_scaling, numpy = _load_scoring_functions()
        except _ScoringDependencyError:
            return fail_inference(
                "dependency_missing",
                "Required semantic inference dependencies are not available.",
            )
        except Exception:  # noqa: BLE001
            return fail_inference(
                "dependency_missing",
                "Required semantic inference dependencies are not available.",
            )

        try:
            threshold = float(runtime.threshold)
        except (TypeError, ValueError):
            return fail_inference(
                "inference_failed", "Semantic inference failed safely."
            )
        if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
            return fail_inference(
                "inference_failed", "Semantic inference failed safely."
            )

        texts = [chunk.text for chunk in scoring_chunks]
        embedder = getattr(runtime, "embedder", None)
        if embedder is None or not callable(getattr(embedder, "embed_texts", None)):
            return fail_inference(
                "inference_failed", "Semantic inference failed safely."
            )
        try:
            embedded = embedder.embed_texts(
                texts,
                prefix=runtime.prefix,
                pooling=runtime.pooling,
            )
            if isinstance(embedded, tuple) and len(embedded) == 2:
                embeddings = embedded[0]
            else:
                embeddings = embedded
        except Exception:  # noqa: BLE001 - embedder errors degrades safely
            return fail_inference(
                "inference_failed", "Semantic inference failed safely."
            )

        try:
            features = numpy.asarray(embeddings, dtype=numpy.float64)
            if (
                features.ndim != 2
                or features.shape[0] != len(scoring_chunks)
                or features.shape[1] != semantic_constants.EMBEDDING_DIMENSION
            ):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )
            if not bool(numpy.isfinite(features).all()):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )

            if not isinstance(runtime.classifier, dict) or not isinstance(
                runtime.calibrator, dict
            ):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )
            coefficients = runtime.classifier.get("coefficients")
            intercept = runtime.classifier.get("intercept")
            slope = runtime.calibrator.get("slope")
            calibrator_intercept = runtime.calibrator.get("intercept")
            scores = decision_scores(features, coefficients, intercept)
            probabilities = apply_platt_scaling(
                scores, slope, calibrator_intercept
            )
            probabilities_array = numpy.asarray(
                probabilities, dtype=numpy.float64
            ).reshape(-1)
            if probabilities_array.shape[0] != len(scoring_chunks):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )
            if not bool(numpy.isfinite(probabilities_array).all()):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )
            if bool(
                ((probabilities_array < 0.0) | (probabilities_array > 1.0)).any()
            ):
                return fail_inference(
                    "inference_failed", "Semantic inference failed safely."
                )
        except Exception:  # noqa: BLE001 - scoring errors degrade safely
            return fail_inference(
                "inference_failed", "Semantic inference failed safely."
            )

        chunk_scores: List[Dict[str, Any]] = []
        flagged_by_segment: Dict[int, List[Tuple[_PlannedChunk, float]]] = {}
        for chunk, probability_value in zip(
            scoring_chunks, probabilities_array.tolist()
        ):
            probability = float(probability_value)
            flagged = bool(probability >= threshold)
            chunk_scores.append(
                {
                    "segment_id": chunk.segment.segment_id,
                    "segment_type": chunk.segment.segment_type.value,
                    "chunk_index": int(chunk.chunk_index),
                    "normalized_start": int(chunk.normalized_start),
                    "normalized_end": int(chunk.normalized_end),
                    "source_start": int(chunk.source_start),
                    "source_end": int(chunk.source_end),
                    "model_token_count": int(chunk.token_count),
                    "calibrated_probability": probability,
                    "probability": probability,
                    "threshold": threshold,
                    "flagged": flagged,
                    "normalization_fallback_used": bool(
                        chunk.normalization_fallback_used
                    ),
                }
            )
            if flagged:
                flagged_by_segment.setdefault(chunk.segment_order, []).append(
                    (chunk, probability)
                )

        merged_flags: List[_MergedFlag] = []
        for segment_order_key in sorted(flagged_by_segment.keys()):
            entries = sorted(
                flagged_by_segment[segment_order_key],
                key=lambda item: (
                    item[0].source_start,
                    item[0].source_end,
                    item[0].chunk_index,
                ),
            )
            current: Optional[_MergedFlag] = None
            for chunk, probability in entries:
                if current is None:
                    current = _MergedFlag(
                        segment=chunk.segment,
                        segment_order=segment_order_key,
                        source_start=chunk.source_start,
                        source_end=chunk.source_end,
                        probability=probability,
                        chunk_indices=[chunk.chunk_index],
                        chunk_probabilities=[probability],
                        normalization_fallback_used=bool(
                            chunk.normalization_fallback_used
                        ),
                    )
                elif chunk.source_start < current.source_end:
                    current.source_end = max(
                        current.source_end, chunk.source_end
                    )
                    current.probability = max(
                        current.probability, probability
                    )
                    current.chunk_indices.append(chunk.chunk_index)
                    current.chunk_probabilities.append(probability)
                    current.normalization_fallback_used = bool(
                        current.normalization_fallback_used
                        or chunk.normalization_fallback_used
                    )
                else:
                    merged_flags.append(current)
                    current = _MergedFlag(
                        segment=chunk.segment,
                        segment_order=segment_order_key,
                        source_start=chunk.source_start,
                        source_end=chunk.source_end,
                        probability=probability,
                        chunk_indices=[chunk.chunk_index],
                        chunk_probabilities=[probability],
                        normalization_fallback_used=bool(
                            chunk.normalization_fallback_used
                        ),
                    )
            if current is not None:
                merged_flags.append(current)

        findings: List[Finding] = []
        seen_finding_keys: set = set()
        model_id = model_identity["model_id"]
        model_revision = model_identity["model_revision"]
        artifact_key = model_identity["artifact_key"]
        artifact_filename = model_identity["artifact_filename"]

        for merged in merged_flags:
            segment = merged.segment
            try:
                span = _safe_build_evidence_span(
                    segment, merged.source_start, merged.source_end
                )
            except Exception:  # noqa: BLE001 - never fabricate invalid evidence
                continue
            duplicate_key = (
                segment.segment_id,
                span.start,
                span.end,
                span.quote,
            )
            if duplicate_key in seen_finding_keys:
                continue
            seen_finding_keys.add(duplicate_key)

            probability = float(merged.probability)
            quote = span.quote
            source_location = _source_location_dict(segment)
            details: Dict[str, Any] = {
                "detector_version": DETECTOR_VERSION,
                "finding_source": "frozen_stage4_semantic_model",
                "semantic_probability_separate_from_heuristic_risk": True,
                "model_id": model_id,
                "model_revision": model_revision,
                "artifact_key": artifact_key,
                "artifact_filename": artifact_filename,
                "artifact_sha256": runtime.artifact_sha256,
                "manifest_sha256": runtime.manifest_sha256,
                "classifier_sha256": runtime.classifier_sha256,
                "calibrator_sha256": runtime.calibrator_sha256,
                "prefix": runtime.prefix,
                "prefix_value": runtime.prefix_value,
                "pooling": runtime.pooling,
                "max_length": int(max_length),
                "probability": probability,
                "calibrated_probability": probability,
                "threshold": threshold,
                "decision_rule": "calibrated_probability >= threshold",
                "flagged": True,
                "segment_id": segment.segment_id,
                "segment_type": segment.segment_type.value,
                "provenance": segment.provenance,
                "is_visible": bool(segment.is_visible),
                "hidden_reasons": list(segment.hidden_reasons),
                "source_location": source_location,
                "source_start": int(span.start),
                "source_end": int(span.end),
                "normalized_start": span.normalized_start,
                "normalized_end": span.normalized_end,
                "chunk_indices": list(merged.chunk_indices),
                "chunk_probabilities": [
                    float(value) for value in merged.chunk_probabilities
                ],
                "merged_chunk_count": len(merged.chunk_indices),
                "normalization_fallback_used": bool(
                    merged.normalization_fallback_used
                ),
                "ocr_confidence": segment.confidence,
                "ocr_token_count": len(segment.ocr_tokens),
                "training_data": "synthetic_unreviewed",
                "out_of_domain_uncertainty": True,
            }
            finding_id = "sem-" + hashlib.sha256(
                "|".join(
                    [
                        DETECTOR_VERSION,
                        str(model_id),
                        str(model_revision),
                        str(artifact_key),
                        str(runtime.artifact_sha256),
                        f"{threshold:.17g}",
                        segment.segment_id,
                        str(span.start),
                        str(span.end),
                        hashlib.sha256(quote.encode("utf-8")).hexdigest(),
                    ]
                ).encode("utf-8")
            ).hexdigest()[:32]
            visibility_indicators: Dict[str, Any] = {
                "segment_type": segment.segment_type.value,
                "is_visible": bool(segment.is_visible),
                "hidden_reasons": list(segment.hidden_reasons),
                "provenance": segment.provenance,
            }
            if segment.ocr_tokens:
                visibility_indicators["ocr_token_count"] = len(segment.ocr_tokens)
            if segment.confidence is not None:
                visibility_indicators["ocr_confidence"] = segment.confidence
            location = _describe_location(segment, span.start, span.end)
            findings.append(
                Finding(
                    finding_id=finding_id,
                    finding_type=FindingType.SEMANTIC_INJECTION,
                    severity=Severity.MEDIUM,
                    title=(
                        "Semantic prompt-injection indicator "
                        f"(calibrated probability {probability:.6f})"
                    ),
                    description=(
                        "The frozen semantic model assigned calibrated prompt-injection "
                        f"probability {probability:.12f}, which meets or exceeds the "
                        f"frozen primary threshold {threshold:.12f} "
                        "(probability >= threshold), for segment "
                        f"{segment.segment_id} at original-text offsets "
                        f"[{span.start}, {span.end}). Model: {model_id} "
                        f"(revision {model_revision}, artifact {artifact_key} / "
                        f"{artifact_filename}). The model was trained on synthetic "
                        "unreviewed benchmark data; out-of-domain uncertainty applies."
                    ),
                    evidence=quote,
                    inference=(
                        "Frozen E5-O4 embedding, L2 logistic-regression classifier, "
                        "and global Platt calibration model inference. This "
                        "probability is separate from heuristic aggregate risk and "
                        "reflects a model trained only on synthetic benchmark data."
                    ),
                    source_segment=quote,
                    location=location,
                    segment_id=segment.segment_id,
                    evidence_span=span,
                    evidence_spans=[span],
                    detector=DETECTOR_NAME,
                    support_status=SupportStatus.TESTED,
                    limitations=(
                        SYNTHETIC_TRAINING_LIMITATION
                        + " "
                        + SEMANTIC_RISK_SEPARATION_NOTE
                    ),
                    visibility_indicators=visibility_indicators,
                    detector_details=details,
                )
            )

        return SemanticDetectionResult(
            state=SemanticDetectionState.COMPLETED,
            available=True,
            completed=True,
            findings=findings,
            availability=availability,
            model_identity=model_identity,
            segments_analyzed=segments_analyzed,
            segments_skipped=segments_skipped,
            chunks_scored=len(scoring_chunks),
            chunks_skipped=chunks_skipped,
            chunk_scores=chunk_scores,
            skipped_content=skipped_content,
            truncated=truncated,
            error_code=None,
            error=None,
            limitations=_base_limitations(),
        )


__all__ = [
    "CHUNKING_LIMITATION",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DETECTOR_NAME",
    "DETECTOR_VERSION",
    "FROZEN_PRIMARY_THRESHOLD",
    "SEMANTIC_RISK_SEPARATION_NOTE",
    "SYNTHETIC_TRAINING_LIMITATION",
    "SemanticDetectionResult",
    "SemanticDetectionState",
    "SemanticDetector",
]
