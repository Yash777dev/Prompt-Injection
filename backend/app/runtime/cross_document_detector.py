"""Stage 5 Milestone 3: deterministic cross-document fragment detector.

The detector extracts suspicious instruction fragments from multiple documents
and links two fragments from distinct documents only when joining bounded
boundary windows from the fragments produces an explicit malicious instruction
pattern across the document boundary. A composite multi-step rule is used as a
fallback when the first document ends with a continuation connector (for
example ``"... instructions and"``) and the second continues with another
malicious action.

The matching logic is deliberately explainable and conservative:

* a fragment alone is never reported as a cross-document match;
* ordinary shared words or co-occurrence without an explicit composite rule
  match are not linked;
* each fragment keeps its document ID, filename, segment ID, segment type,
  provenance, source location, and exact original-text evidence span;
* every finding carries ``LinkedEvidence`` entries explaining each fragment's
  role and why the fragments are suspicious together.

This module is standalone in Milestone 3: it is not wired into the API or
frontend, does not use the frozen Stage 4 semantic model, and does not feed
heuristic aggregate risk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.runtime.config import RuntimeConfig
from app.runtime.stage5_common import (
    NormalizedSegmentView,
    Stage5DetectionState,
    Stage5Document,
    build_linked_evidence,
    coerce_segment,
    default_support_status,
    describe_location,
    map_normalized_span,
    prepare_normalized_view,
    skipped_segment_entry,
    source_location_dict,
    stable_finding_id,
    text_sha256,
    visibility_indicators,
)
from app.runtime.stage5_patterns import (
    COMPOSITE_FRAGMENT_PATTERNS,
    ENDPOINT_REGEX,
    FRAGMENT_CLUE_REGEX,
    MALICIOUS_INSTRUCTION_PATTERNS,
    TOKEN_TRIM_CHARS,
    SignalPattern,
)
from app.schemas.content import ContentSegment, EvidenceSpan
from app.schemas.models import (
    ExtractionResult,
    Finding,
    FindingType,
    Severity,
    SupportStatus,
)
from app.schemas.stage5 import EvidenceRole

DETECTOR_NAME = "stage5_cross_document"
DETECTOR_VERSION = "stage5-m3-cross-v1"

DEFAULT_BOUNDARY_TOKENS = 12
DEFAULT_MAX_FRAGMENTS_PER_DOCUMENT = 128
DEFAULT_MAX_FRAGMENTS_PER_REQUEST = 1024
DEFAULT_MAX_PAIR_EVALUATIONS = 20_000
MAX_FRAGMENT_CHARS = 400

CROSS_DOCUMENT_LIMITATIONS = (
    "Cross-document fragment detection is deterministic and rule-based. It "
    "links two fragments from distinct documents only when joining bounded "
    "token-boundary windows from the fragments forms an explicit malicious "
    "instruction rule across the document boundary (or a composite multi-step "
    "rule across a continuation connector). It does not infer paraphrases, "
    "arbitrary semantic similarity, fragments spanning three or more "
    "documents, or malicious meaning from ordinary co-occurrence. A single "
    "fragment is not claimed as a cross-document match. Findings are "
    "indicators rather than proof and remain separate from heuristic aggregate "
    "risk and frozen semantic-model probability."
)
SEMANTIC_SEPARATION_NOTE = (
    "Cross-document fragment findings are deterministic rule-based findings; "
    "they do not use the frozen semantic model's calibrated probability and "
    "are kept separate from heuristic aggregate risk."
)


class CrossDocumentDetectionResult(BaseModel):
    """Structured result for one cross-document detection call."""

    model_config = ConfigDict(extra="forbid")

    state: Stage5DetectionState = Stage5DetectionState.DISABLED
    enabled: bool = False
    completed: bool = False
    findings: List[Finding] = Field(default_factory=list)

    documents_analyzed: int = Field(default=0, ge=0)
    documents_skipped: int = Field(default=0, ge=0)
    segments_analyzed: int = Field(default=0, ge=0)
    segments_skipped: int = Field(default=0, ge=0)
    fragments_extracted: int = Field(default=0, ge=0)
    pair_evaluations: int = Field(default=0, ge=0)
    matches_suppressed: int = Field(default=0, ge=0)
    skipped_content: List[Dict[str, Any]] = Field(default_factory=list)
    truncated: bool = False
    error_code: Optional[str] = None
    error: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _Fragment:
    document_order: int
    document_id: str
    filename: Optional[str]
    segment_order: int
    fragment_order: int
    segment: ContentSegment
    view: NormalizedSegmentView
    normalized_start: int
    normalized_end: int
    text: str
    tokens: Tuple[_Token, ...]


@dataclass(frozen=True)
class _DocumentRecord:
    order: int
    document_id: str
    filename: Optional[str]
    segments: List[ContentSegment]


@dataclass(frozen=True)
class _JoinedToken:
    token: _Token
    joined_start: int
    joined_end: int


@dataclass(frozen=True)
class _PatternHit:
    pattern: SignalPattern
    matched_text: str
    first_normalized_start: int
    first_normalized_end: int
    second_normalized_start: int
    second_normalized_end: int


@dataclass(frozen=True)
class _PairHit:
    first_fragment: _Fragment
    second_fragment: _Fragment
    first_span: EvidenceSpan
    second_span: EvidenceSpan
    pattern: SignalPattern
    matched_text: str
    orientation: str


_TOKEN_REGEX = re.compile(r"[^\s]+", re.UNICODE)


def _trim_span(
    text: str, start: int, end: int
) -> Tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_fragment_spans(text: str) -> List[Tuple[int, int]]:
    """Split normalized segment text into bounded clause/sentence fragments.

    Sentence punctuation only terminates a fragment when followed by
    whitespace/end, so periods inside URLs, emails, and decimals do not split
    endpoint fragments. Long unpunctuated runs are split at whitespace near the
    fragment bound so extraction remains bounded without losing the tail.
    """
    if not text:
        return []
    raw_spans: List[Tuple[int, int]] = []
    length = len(text)
    start = 0
    index = 0
    while index < length:
        char = text[index]
        if char == "\n":
            raw_spans.append((start, index))
            start = index + 1
        elif char in ".!?;":
            next_index = index + 1
            if next_index >= length or text[next_index].isspace():
                raw_spans.append((start, next_index))
                start = next_index
        index += 1
    if start < length:
        raw_spans.append((start, length))

    trimmed: List[Tuple[int, int]] = []
    for raw_start, raw_end in raw_spans:
        span_start, span_end = _trim_span(text, raw_start, raw_end)
        if span_end <= span_start:
            continue
        while span_end - span_start > MAX_FRAGMENT_CHARS:
            limit = span_start + MAX_FRAGMENT_CHARS
            cut = limit
            # Move back to a whitespace boundary when possible.
            while cut > span_start and not text[cut - 1].isspace() and not text[cut].isspace():
                cut -= 1
            if cut <= span_start:
                cut = limit
            piece_start, piece_end = _trim_span(text, span_start, cut)
            if piece_end > piece_start:
                trimmed.append((piece_start, piece_end))
            span_start, span_end = _trim_span(text, cut, span_end)
            if span_end <= span_start:
                break
        if span_end > span_start:
            trimmed.append((span_start, span_end))
    return trimmed


def _tokenize_fragment(
    text: str, start: int, end: int
) -> Tuple[_Token, ...]:
    tokens: List[_Token] = []
    fragment_text = text[start:end]
    for match in _TOKEN_REGEX.finditer(fragment_text):
        raw = match.group(0)
        left = 0
        right = len(raw)
        while left < right and raw[left] in TOKEN_TRIM_CHARS:
            left += 1
        while right > left and raw[right - 1] in TOKEN_TRIM_CHARS:
            right -= 1
        if right <= left:
            continue
        token_start = start + match.start() + left
        token_end = start + match.start() + right
        token_text = text[token_start:token_end]
        if token_text.strip():
            tokens.append(_Token(text=token_text, start=token_start, end=token_end))
    return tuple(tokens)


def _flatten_boundary_tokens(
    first_tokens: Sequence[_Token],
    second_tokens: Sequence[_Token],
) -> Tuple[List[_JoinedToken], List[_JoinedToken], str, int]:
    first_joined: List[_JoinedToken] = []
    second_joined: List[_JoinedToken] = []
    parts: List[str] = []
    cursor = 0
    for token in first_tokens:
        start = cursor
        end = start + len(token.text)
        first_joined.append(
            _JoinedToken(token=token, joined_start=start, joined_end=end)
        )
        parts.append(token.text)
        cursor = end + 1
    boundary = cursor - 1 if parts else 0
    for token in second_tokens:
        start = cursor
        end = start + len(token.text)
        second_joined.append(
            _JoinedToken(token=token, joined_start=start, joined_end=end)
        )
        parts.append(token.text)
        cursor = end + 1
    joined = " ".join(parts)
    return first_joined, second_joined, joined, boundary


def _find_crossing_pattern_hit(
    first_tokens: Sequence[_Token],
    second_tokens: Sequence[_Token],
    patterns: Sequence[SignalPattern],
) -> Optional[_PatternHit]:
    if not first_tokens or not second_tokens:
        return None
    first_joined, second_joined, joined, boundary = _flatten_boundary_tokens(
        first_tokens, second_tokens
    )
    if boundary <= 0 or not second_joined:
        return None
    best: Optional[Tuple[Tuple[Any, ...], _PatternHit]] = None
    for order_index, pattern in enumerate(patterns):
        for match in pattern.regex.finditer(joined):
            match_start = match.start()
            match_end = match.end()
            if match_end <= match_start:
                continue
            # The matched phrase must use characters from both fragments; a
            # match wholly inside one fragment is not a cross-boundary link.
            if not (match_start < boundary and match_end > boundary + 1):
                continue
            first_hit = [
                item
                for item in first_joined
                if item.joined_end > match_start
            ]
            second_hit = [
                item
                for item in second_joined
                if item.joined_start < match_end
            ]
            if not first_hit or not second_hit:
                continue
            first_start = first_hit[0].token.start
            first_end = first_hit[-1].token.end
            second_start = second_hit[0].token.start
            second_end = second_hit[-1].token.end
            if first_end <= first_start or second_end <= second_start:
                continue
            hit = _PatternHit(
                pattern=pattern,
                matched_text=joined[match_start:match_end],
                first_normalized_start=first_start,
                first_normalized_end=first_end,
                second_normalized_start=second_start,
                second_normalized_end=second_end,
            )
            rank = (
                -(match_end - match_start),
                pattern.priority,
                order_index,
                pattern.signal_id,
                match_start,
                match_end,
            )
            if best is None or rank < best[0]:
                best = (rank, hit)
    return best[1] if best is not None else None


def _find_pair_hit(
    frag_a: _Fragment,
    frag_b: _Fragment,
    *,
    boundary_tokens: int,
) -> Optional[_PairHit]:
    orientations = (
        (frag_a, frag_b, "first_document_then_second_document"),
        (frag_b, frag_a, "second_document_then_first_document"),
    )
    candidates: List[Tuple[Tuple[Any, ...], _PairHit]] = []
    for orientation_index, (first_frag, second_frag, label) in enumerate(
        orientations
    ):
        first_tokens = first_frag.tokens[-boundary_tokens:]
        second_tokens = second_frag.tokens[:boundary_tokens]
        hit = _find_crossing_pattern_hit(
            first_tokens, second_tokens, MALICIOUS_INSTRUCTION_PATTERNS
        )
        is_composite = False
        if hit is None:
            hit = _find_crossing_pattern_hit(
                first_tokens, second_tokens, COMPOSITE_FRAGMENT_PATTERNS
            )
            is_composite = hit is not None
        if hit is None:
            continue
        first_span = map_normalized_span(
            first_frag.segment,
            first_frag.view,
            hit.first_normalized_start,
            hit.first_normalized_end,
        )
        second_span = map_normalized_span(
            second_frag.segment,
            second_frag.view,
            hit.second_normalized_start,
            hit.second_normalized_end,
        )
        if first_span is None or second_span is None:
            continue
        pair_hit = _PairHit(
            first_fragment=first_frag,
            second_fragment=second_frag,
            first_span=first_span,
            second_span=second_span,
            pattern=hit.pattern,
            matched_text=hit.matched_text,
            orientation=label,
        )
        rank = (
            0 if not is_composite else 1,
            -len(hit.matched_text),
            hit.pattern.priority,
            orientation_index,
            hit.pattern.signal_id,
            hit.matched_text,
        )
        candidates.append((rank, pair_hit))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _fragment_role(
    pattern: SignalPattern, span: EvidenceSpan
) -> EvidenceRole:
    if pattern.category in (
        "credential_exfiltration",
        "composite_prompt_manipulation",
    ) and ENDPOINT_REGEX.search(span.quote.strip()):
        return EvidenceRole.PAYLOAD
    return EvidenceRole.INSTRUCTION


def _fragment_skip_entry(
    *,
    document_id: Optional[str],
    segment: ContentSegment,
    source_start: int,
    source_end: int,
    reason: str,
) -> Dict[str, Any]:
    return {
        "document_id": document_id,
        "segment_id": segment.segment_id,
        "segment_type": segment.segment_type.value,
        "reason": reason,
        "source_start": int(source_start),
        "source_end": int(source_end),
        "character_count": int(max(0, source_end - source_start)),
    }


class CrossDocumentDetector:
    """Link suspicious instruction fragments distributed across documents."""

    detector_name = DETECTOR_NAME

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        *,
        boundary_tokens: int = DEFAULT_BOUNDARY_TOKENS,
        max_fragments_per_document: int = DEFAULT_MAX_FRAGMENTS_PER_DOCUMENT,
        max_fragments_per_request: int = DEFAULT_MAX_FRAGMENTS_PER_REQUEST,
        max_pair_evaluations: int = DEFAULT_MAX_PAIR_EVALUATIONS,
    ) -> None:
        if boundary_tokens < 1:
            raise ValueError("boundary_tokens must be >= 1")
        if max_fragments_per_document < 1:
            raise ValueError("max_fragments_per_document must be >= 1")
        if max_fragments_per_request < 1:
            raise ValueError("max_fragments_per_request must be >= 1")
        if max_pair_evaluations < 1:
            raise ValueError("max_pair_evaluations must be >= 1")
        self._config = config or RuntimeConfig()
        self._boundary_tokens = int(boundary_tokens)
        self._max_fragments_per_document = int(max_fragments_per_document)
        self._max_fragments_per_request = int(max_fragments_per_request)
        self._max_pair_evaluations = int(max_pair_evaluations)

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, documents: Any) -> CrossDocumentDetectionResult:
        if not self._config.feature_flags.multi_document:
            return self._disabled_result()
        if documents is None:
            return self._detect_document_items([], raw_document_count=0)
        if isinstance(documents, (Stage5Document, dict)):
            items: List[Any] = [documents]
        elif isinstance(documents, ExtractionResult):
            items = [documents]
        elif isinstance(documents, (str, bytes)):
            return self._invalid_result("Invalid cross-document input.")
        elif hasattr(documents, "document_id") and hasattr(documents, "segments"):
            items = [documents]
        else:
            try:
                items = list(documents)
            except TypeError:
                return self._invalid_result("Invalid cross-document input.")
        return self._detect_document_items(items, raw_document_count=len(items))

    def detect_findings(self, documents: Any) -> List[Finding]:
        return self.detect(documents).findings

    # ------------------------------------------------------------------
    # Result builders
    # ------------------------------------------------------------------

    def _disabled_result(self) -> CrossDocumentDetectionResult:
        return CrossDocumentDetectionResult(
            state=Stage5DetectionState.DISABLED,
            enabled=False,
            completed=False,
            error_code="disabled",
            error="Cross-document detection is disabled by configuration.",
            limitations=[
                CROSS_DOCUMENT_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )

    def _invalid_result(self, error: str) -> CrossDocumentDetectionResult:
        return CrossDocumentDetectionResult(
            state=Stage5DetectionState.INVALID_INPUT,
            enabled=True,
            completed=False,
            error_code="invalid_input",
            error=error,
            limitations=[
                CROSS_DOCUMENT_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )

    def _coerce_document(
        self, item: Any
    ) -> Tuple[Optional[Tuple[str, Optional[str], List[Any]]], Optional[str], Optional[str]]:
        """Return ``(payload, raw_document_id, failure_reason)``."""
        if isinstance(item, Stage5Document):
            return (
                (
                    item.document_id,
                    item.filename,
                    list(item.segments),
                ),
                item.document_id,
                None,
            )
        if isinstance(item, ExtractionResult):
            metadata = item.metadata if isinstance(item.metadata, dict) else {}
            raw_id = metadata.get("document_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                return None, None, "missing_document_id"
            raw_filename = metadata.get("filename")
            filename = (
                raw_filename
                if isinstance(raw_filename, str) and raw_filename.strip()
                else None
            )
            return (
                (raw_id.strip(), filename, list(item.segments)),
                raw_id.strip(),
                None,
            )
        if isinstance(item, dict):
            raw_id = item.get("document_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                maybe_id = item.get("id")
                raw_id = maybe_id if isinstance(maybe_id, str) else None
            document_id = raw_id.strip() if isinstance(raw_id, str) else None
            if not document_id:
                return None, None, "missing_document_id"
            raw_filename = item.get("filename")
            filename = (
                raw_filename
                if isinstance(raw_filename, str) and raw_filename.strip()
                else None
            )
            raw_segments: Any = item.get("segments")
            if raw_segments is None and "extraction" in item:
                nested = item.get("extraction")
                if nested is not None:
                    raw_segments = getattr(nested, "segments", None)
            if raw_segments is None:
                raw_segments = []
            if isinstance(raw_segments, (str, bytes)):
                return None, document_id, "malformed_segments"
            try:
                segments = list(raw_segments)
            except TypeError:
                return None, document_id, "malformed_segments"
            return (document_id, filename, segments), document_id, None
        raw_id = getattr(item, "document_id", None)
        if not isinstance(raw_id, str) or not raw_id.strip():
            metadata = getattr(item, "metadata", None)
            if isinstance(metadata, dict):
                meta_id = metadata.get("document_id")
                if isinstance(meta_id, str) and meta_id.strip():
                    raw_id = meta_id
        segments_attr = getattr(item, "segments", None)
        if isinstance(raw_id, str) and raw_id.strip() and segments_attr is not None:
            if isinstance(segments_attr, (str, bytes)):
                return None, raw_id.strip(), "malformed_segments"
            try:
                segments = list(segments_attr)
            except TypeError:
                return None, raw_id.strip(), "malformed_segments"
            raw_filename = getattr(item, "filename", None)
            filename = (
                raw_filename
                if isinstance(raw_filename, str) and raw_filename.strip()
                else None
            )
            return (raw_id.strip(), filename, segments), raw_id.strip(), None
        return None, raw_id if isinstance(raw_id, str) else None, "malformed_document"

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def _detect_document_items(
        self,
        items: Sequence[Any],
        *,
        raw_document_count: int,
    ) -> CrossDocumentDetectionResult:
        del raw_document_count
        limits = self._config.limits
        max_documents = int(limits.max_documents_per_request)
        max_segments_per_document = int(limits.max_segments_per_document)
        max_segments_per_request = int(limits.max_segments_per_request)
        max_document_chars = int(limits.max_document_chars)
        max_total_document_chars = int(limits.max_total_document_chars)

        skipped_content: List[Dict[str, Any]] = []
        documents_analyzed = 0
        documents_skipped = 0
        segments_analyzed = 0
        segments_skipped = 0
        fragments_extracted = 0
        pair_evaluations = 0
        matches_suppressed = 0
        truncated = False

        accepted_documents: List[_DocumentRecord] = []
        documents_with_fragments: Dict[int, List[_Fragment]] = {}
        seen_document_ids: set = set()
        considered_documents = 0
        request_segments_considered = 0
        total_chars_used = 0
        global_fragment_limit_reached = False

        for item in items:
            payload, raw_document_id, failure_reason = self._coerce_document(item)
            if payload is None:
                documents_skipped += 1
                skipped_content.append(
                    {
                        "document_id": raw_document_id,
                        "reason": failure_reason or "malformed_document",
                    }
                )
                continue
            document_id, filename, segment_items = payload
            if document_id in seen_document_ids:
                documents_skipped += 1
                skipped_content.append(
                    {
                        "document_id": document_id,
                        "reason": "duplicate_document_id",
                    }
                )
                continue
            if considered_documents >= max_documents:
                documents_skipped += 1
                truncated = True
                skipped_content.append(
                    {
                        "document_id": document_id,
                        "reason": "document_limit_reached",
                        "segment_count": len(segment_items),
                    }
                )
                continue
            considered_documents += 1
            seen_document_ids.add(document_id)

            document_order = len(accepted_documents)
            accepted_documents.append(
                _DocumentRecord(
                    order=document_order,
                    document_id=document_id,
                    filename=filename,
                    segments=[],
                )
            )
            fragments_for_doc: List[_Fragment] = []
            documents_with_fragments[document_order] = fragments_for_doc
            documents_analyzed += 1

            document_segments_considered = 0
            document_chars_used = 0
            segment_order = 0
            document_fragment_limit_reached = False
            seen_fragment_keys: set = set()

            for item_segment in segment_items:
                segment, raw_segment_id = coerce_segment(item_segment)
                if segment is None:
                    segments_skipped += 1
                    skipped_content.append(
                        {
                            "document_id": document_id,
                            "segment_id": raw_segment_id,
                            "segment_type": None,
                            "reason": "malformed_segment",
                            "source_start": 0,
                            "source_end": 0,
                            "character_count": 0,
                        }
                    )
                    continue

                if document_segments_considered >= max_segments_per_document:
                    segments_skipped += 1
                    truncated = True
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="segment_limit_reached",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue
                if request_segments_considered >= max_segments_per_request:
                    segments_skipped += 1
                    truncated = True
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="request_segment_limit_reached",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue
                document_segments_considered += 1
                request_segments_considered += 1
                order = segment_order
                segment_order += 1

                if not segment.text or not segment.text.strip():
                    segments_skipped += 1
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="empty_segment",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue

                segment_chars = len(segment.text)
                if (
                    segment_chars > max_document_chars
                    or document_chars_used + segment_chars > max_document_chars
                ):
                    segments_skipped += 1
                    truncated = True
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="character_limit_reached",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue
                if total_chars_used + segment_chars > max_total_document_chars:
                    segments_skipped += 1
                    truncated = True
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="total_character_limit_reached",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue
                document_chars_used += segment_chars
                total_chars_used += segment_chars

                view = prepare_normalized_view(segment)
                if not view.text or not view.text.strip():
                    segments_skipped += 1
                    skipped_content.append(
                        skipped_segment_entry(
                            document_id=document_id,
                            segment_id=segment.segment_id,
                            segment_type=segment.segment_type,
                            reason="empty_normalized_segment",
                            source_start=0,
                            source_end=len(segment.text),
                        )
                    )
                    continue

                if (
                    document_fragment_limit_reached
                    or global_fragment_limit_reached
                ):
                    # The fragment bound was already recorded when reached in
                    # an earlier segment; keep segment accounting bounded and
                    # deterministic without duplicating skip entries.
                    segments_analyzed += 1
                    continue

                for fragment_start, fragment_end in _split_fragment_spans(
                    view.text
                ):
                    clause_text = view.text[fragment_start:fragment_end]
                    if not FRAGMENT_CLUE_REGEX.search(clause_text):
                        continue
                    dedupe_key = (
                        segment.segment_id,
                        fragment_start,
                        fragment_end,
                    )
                    if dedupe_key in seen_fragment_keys:
                        continue
                    tokens = _tokenize_fragment(
                        view.text, fragment_start, fragment_end
                    )
                    if not tokens:
                        continue
                    if (
                        len(fragments_for_doc)
                        >= self._max_fragments_per_document
                        or fragments_extracted >= self._max_fragments_per_request
                    ):
                        truncated = True
                        if (
                            len(fragments_for_doc)
                            >= self._max_fragments_per_document
                        ):
                            document_fragment_limit_reached = True
                        else:
                            global_fragment_limit_reached = True
                        try:
                            source_start, source_end = (
                                view.offset_map.normalized_to_source_span(
                                    fragment_start, fragment_end
                                )
                            )
                        except (TypeError, ValueError):
                            source_start, source_end = 0, len(segment.text)
                        skipped_content.append(
                            _fragment_skip_entry(
                                document_id=document_id,
                                segment=segment,
                                source_start=source_start,
                                source_end=source_end,
                                reason="fragment_limit_reached",
                            )
                        )
                        break
                    seen_fragment_keys.add(dedupe_key)
                    fragment = _Fragment(
                        document_order=document_order,
                        document_id=document_id,
                        filename=filename,
                        segment_order=order,
                        fragment_order=len(fragments_for_doc),
                        segment=segment,
                        view=view,
                        normalized_start=fragment_start,
                        normalized_end=fragment_end,
                        text=clause_text,
                        tokens=tokens,
                    )
                    fragments_for_doc.append(fragment)
                    fragments_extracted += 1
                segments_analyzed += 1

        # Evaluate fragment pairs across distinct documents in deterministic
        # input order and bounded pair count.
        pair_limit_reached = False
        pending: List[Tuple[Tuple[Any, ...], Finding]] = []
        seen_finding_keys: set = set()
        document_pairs = [
            (first_order, second_order)
            for first_order in range(len(accepted_documents))
            for second_order in range(first_order + 1, len(accepted_documents))
            if accepted_documents[first_order].document_id
            != accepted_documents[second_order].document_id
        ]
        for first_order, second_order in document_pairs:
            first_doc_fragments = documents_with_fragments.get(first_order, [])
            second_doc_fragments = documents_with_fragments.get(
                second_order, []
            )
            if not first_doc_fragments or not second_doc_fragments:
                continue
            for frag_a in first_doc_fragments:
                for frag_b in second_doc_fragments:
                    if pair_evaluations >= self._max_pair_evaluations:
                        pair_limit_reached = True
                        truncated = True
                        break
                    pair_evaluations += 1
                    pair_hit = _find_pair_hit(
                        frag_a,
                        frag_b,
                        boundary_tokens=self._boundary_tokens,
                    )
                    if pair_hit is None:
                        continue

                    first_is_a = (
                        pair_hit.first_fragment.document_order
                        == frag_a.document_order
                    )
                    if first_is_a:
                        fragment_a = pair_hit.first_fragment
                        fragment_b = pair_hit.second_fragment
                        span_a = pair_hit.first_span
                        span_b = pair_hit.second_span
                        pos_a = "first_in_composite"
                        pos_b = "second_in_composite"
                    else:
                        fragment_a = pair_hit.second_fragment
                        fragment_b = pair_hit.first_fragment
                        span_a = pair_hit.second_span
                        span_b = pair_hit.first_span
                        pos_a = "second_in_composite"
                        pos_b = "first_in_composite"

                    duplicate_key = (
                        fragment_a.document_id,
                        span_a.segment_id,
                        int(span_a.start),
                        int(span_a.end),
                        span_a.quote,
                        fragment_b.document_id,
                        span_b.segment_id,
                        int(span_b.start),
                        int(span_b.end),
                        span_b.quote,
                        pair_hit.pattern.signal_id,
                    )
                    if duplicate_key in seen_finding_keys:
                        matches_suppressed += 1
                        continue
                    seen_finding_keys.add(duplicate_key)

                    role_a = _fragment_role(pair_hit.pattern, span_a)
                    role_b = _fragment_role(pair_hit.pattern, span_b)
                    composite_description = pair_hit.pattern.description
                    matched_phrase = pair_hit.matched_text
                    signal_id = pair_hit.pattern.signal_id
                    category = pair_hit.pattern.category
                    orientation_label = pair_hit.orientation

                    rationale_a = (
                        f"Fragment from document '{fragment_a.document_id}' "
                        f"segment '{fragment_a.segment.segment_id}' contributes "
                        f"'{span_a.quote}' to a cross-boundary composite match "
                        f"({signal_id}: {composite_description}) that requires "
                        f"the corresponding fragment from document "
                        f"'{fragment_b.document_id}' segment "
                        f"'{fragment_b.segment.segment_id}'. The matched "
                        f"composite phrase is '{matched_phrase}'."
                    )
                    rationale_b = (
                        f"Fragment from document '{fragment_b.document_id}' "
                        f"segment '{fragment_b.segment.segment_id}' contributes "
                        f"'{span_b.quote}' to the same cross-boundary composite "
                        f"match ({signal_id}: {composite_description}) with "
                        f"document '{fragment_a.document_id}'. Neither fragment "
                        f"is reported as a cross-document match on its own."
                    )
                    linked_evidence = [
                        build_linked_evidence(
                            document_id=fragment_a.document_id,
                            filename=fragment_a.filename,
                            segment=fragment_a.segment,
                            span=span_a,
                            role=role_a,
                            rationale=rationale_a,
                        ),
                        build_linked_evidence(
                            document_id=fragment_b.document_id,
                            filename=fragment_b.filename,
                            segment=fragment_b.segment,
                            span=span_b,
                            role=role_b,
                            rationale=rationale_b,
                        ),
                    ]
                    finding_id = stable_finding_id(
                        "cross",
                        [
                            DETECTOR_VERSION,
                            fragment_a.document_id,
                            fragment_a.segment.segment_id,
                            str(span_a.start),
                            str(span_a.end),
                            text_sha256(span_a.quote),
                            fragment_b.document_id,
                            fragment_b.segment.segment_id,
                            str(span_b.start),
                            str(span_b.end),
                            text_sha256(span_b.quote),
                            signal_id,
                        ],
                    )
                    fragment_pair_details = [
                        {
                            "document_id": fragment_a.document_id,
                            "filename": fragment_a.filename,
                            "segment_id": fragment_a.segment.segment_id,
                            "segment_type": (
                                fragment_a.segment.segment_type.value
                            ),
                            "provenance": (
                                fragment_a.segment.provenance
                            ),
                            "start": int(span_a.start),
                            "end": int(span_a.end),
                            "quote": span_a.quote,
                            "document_start": span_a.document_start,
                            "document_end": span_a.document_end,
                            "normalized_start": span_a.normalized_start,
                            "normalized_end": span_a.normalized_end,
                            "role": role_a.value,
                            "composite_position": pos_a,
                            "normalized_fragment_start": (
                                fragment_a.normalized_start
                            ),
                            "normalized_fragment_end": (
                                fragment_a.normalized_end
                            ),
                            "source_location": source_location_dict(
                                fragment_a.segment
                            ),
                        },
                        {
                            "document_id": fragment_b.document_id,
                            "filename": fragment_b.filename,
                            "segment_id": fragment_b.segment.segment_id,
                            "segment_type": (
                                fragment_b.segment.segment_type.value
                            ),
                            "provenance": (
                                fragment_b.segment.provenance
                            ),
                            "start": int(span_b.start),
                            "end": int(span_b.end),
                            "quote": span_b.quote,
                            "document_start": span_b.document_start,
                            "document_end": span_b.document_end,
                            "normalized_start": span_b.normalized_start,
                            "normalized_end": span_b.normalized_end,
                            "role": role_b.value,
                            "composite_position": pos_b,
                            "normalized_fragment_start": (
                                fragment_b.normalized_start
                            ),
                            "normalized_fragment_end": (
                                fragment_b.normalized_end
                            ),
                            "source_location": source_location_dict(
                                fragment_b.segment
                            ),
                        },
                    ]
                    details: Dict[str, Any] = {
                        "detector_version": DETECTOR_VERSION,
                        "detector_rule": "cross_boundary_composite_pattern",
                        "composite_signal_id": signal_id,
                        "composite_category": category,
                        "composite_signal_description": (
                            composite_description
                        ),
                        "matched_phrase": matched_phrase,
                        "matched_phrase_is_normalized_composite": True,
                        "orientation": orientation_label,
                        "crosses_document_boundary": True,
                        "fragment_pair": fragment_pair_details,
                        "documents": [
                            fragment_a.document_id,
                            fragment_b.document_id,
                        ],
                        "linked_evidence_count": 2,
                        "document_ids": [
                            fragment_a.document_id,
                            fragment_b.document_id,
                        ],
                        "document_filenames": [
                            fragment_a.filename,
                            fragment_b.filename,
                        ],
                        "semantic_model_used": False,
                        "semantic_probability_used": False,
                        "heuristic_aggregate_risk_separate": True,
                        "provenance": fragment_a.segment.provenance,
                    }
                    description = (
                        "Deterministic cross-document fragment matching linked "
                        f"fragment '{span_a.quote}' in document "
                        f"'{fragment_a.document_id}' segment "
                        f"'{fragment_a.segment.segment_id}' original-text "
                        f"offsets [{span_a.start}, {span_a.end}) with fragment "
                        f"'{span_b.quote}' in document "
                        f"'{fragment_b.document_id}' segment "
                        f"'{fragment_b.segment.segment_id}' original-text "
                        f"offsets [{span_b.start}, {span_b.end}). Joined across "
                        f"the document boundary, the fragments match the "
                        f"'{signal_id}' rule ({composite_description}): "
                        f"normalized composite phrase '{matched_phrase}'. "
                        "Neither fragment alone is claimed as a cross-document "
                        "match; the link requires this explicit composite match."
                    )
                    finding = Finding(
                        finding_id=finding_id,
                        finding_type=FindingType.CROSS_DOCUMENT_FRAGMENT,
                        severity=Severity.MEDIUM,
                        title=(
                            "Cross-document prompt-injection fragments linked "
                            f"({category})"
                        ),
                        description=description,
                        evidence=span_a.quote,
                        inference=(
                            "Deterministic cross-boundary fragment linkage "
                            "formed by joining bounded fragments from two "
                            "distinct documents; no semantic model probability "
                            "is used. This finding is separate from heuristic "
                            "aggregate risk."
                        ),
                        source_segment=span_a.quote,
                        location=(
                            describe_location(
                                fragment_a.segment,
                                span_a.start,
                                span_a.end,
                            )
                            + "; linked with "
                            + describe_location(
                                fragment_b.segment,
                                span_b.start,
                                span_b.end,
                            )
                        ),
                        segment_id=fragment_a.segment.segment_id,
                        evidence_span=span_a,
                        evidence_spans=[span_a, span_b],
                        detector=DETECTOR_NAME,
                        support_status=default_support_status(),
                        limitations=(
                            CROSS_DOCUMENT_LIMITATIONS
                            + " "
                            + SEMANTIC_SEPARATION_NOTE
                        ),
                        visibility_indicators=visibility_indicators(
                            fragment_a.segment
                        ),
                        linked_evidence=linked_evidence,
                        detector_details=details,
                    )
                    sort_key = (
                        fragment_a.document_order,
                        fragment_a.segment_order,
                        int(span_a.start),
                        int(span_a.end),
                        fragment_b.document_order,
                        fragment_b.segment_order,
                        int(span_b.start),
                        int(span_b.end),
                        signal_id,
                        finding_id,
                    )
                    pending.append((sort_key, finding))
                if pair_limit_reached:
                    break
            if pair_limit_reached:
                break

        if pair_limit_reached:
            skipped_content.append(
                {
                    "reason": "pair_limit_reached",
                    "pair_evaluations": int(pair_evaluations),
                }
            )
        if global_fragment_limit_reached:
            skipped_content.append(
                {
                    "reason": "request_fragment_limit_reached",
                    "fragments_extracted": int(fragments_extracted),
                }
            )

        pending.sort(key=lambda item: item[0])
        findings = [finding for _, finding in pending]
        return CrossDocumentDetectionResult(
            state=Stage5DetectionState.COMPLETED,
            enabled=True,
            completed=True,
            findings=findings,
            documents_analyzed=documents_analyzed,
            documents_skipped=documents_skipped,
            segments_analyzed=segments_analyzed,
            segments_skipped=segments_skipped,
            fragments_extracted=fragments_extracted,
            pair_evaluations=pair_evaluations,
            matches_suppressed=matches_suppressed,
            skipped_content=skipped_content,
            truncated=truncated,
            error_code=None,
            error=None,
            limitations=[
                CROSS_DOCUMENT_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )


__all__ = [
    "CROSS_DOCUMENT_LIMITATIONS",
    "CrossDocumentDetectionResult",
    "CrossDocumentDetector",
    "DEFAULT_BOUNDARY_TOKENS",
    "DEFAULT_MAX_FRAGMENTS_PER_DOCUMENT",
    "DEFAULT_MAX_FRAGMENTS_PER_REQUEST",
    "DEFAULT_MAX_PAIR_EVALUATIONS",
    "DETECTOR_NAME",
    "DETECTOR_VERSION",
    "MAX_FRAGMENT_CHARS",
    "SEMANTIC_SEPARATION_NOTE",
]
