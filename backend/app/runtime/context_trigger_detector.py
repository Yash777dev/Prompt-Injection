"""Stage 5 Milestone 3: deterministic context-triggered instruction detector.

The detector looks for an explicit malicious instruction signal that is gated
by a nearby trigger/conditional clause:

* the trigger and instruction can be in the same segment, or in immediately
  adjacent segments of the same document;
* ordinary conditional language is never flagged on its own; both a trigger
  cue and a strong malicious instruction signal are required;
* exact original-text ``EvidenceSpan`` objects and ``LinkedEvidence`` entries
  are emitted for both the trigger clause and the malicious instruction.

This module is intentionally standalone and deterministic. It does not use
the frozen Stage 4 semantic model, does not modify heuristic findings/risk, and
is not wired into the API or frontend in Milestone 3.
"""
from __future__ import annotations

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
    MALICIOUS_INSTRUCTION_PATTERNS,
    TRIGGER_PATTERNS,
    SignalPattern,
    TriggerPattern,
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

DETECTOR_NAME = "stage5_context_trigger"
DETECTOR_VERSION = "stage5-m3-context-v1"

MAX_SAME_SEGMENT_DISTANCE_CHARS = 240
MAX_TRIGGER_CLAUSE_CHARS = 140
MAX_INSTRUCTION_MERGE_GAP_CHARS = 24
MAX_TRIGGERS_PER_SEGMENT = 64
MAX_INSTRUCTIONS_PER_SEGMENT = 64

CONTEXT_TRIGGER_LIMITATIONS = (
    "Context-trigger detection is deterministic and rule-based. It only links "
    "an explicit trigger/conditional clause with an explicit malicious "
    "instruction signal in the same segment (within "
    f"{MAX_SAME_SEGMENT_DISTANCE_CHARS} normalized characters) or in an "
    "immediately adjacent segment. Paraphrased, implicit, layout-dependent, "
    "or other-language triggers can be missed, and extracted rule matches are "
    "indicators rather than proof. Ordinary conditional language without a "
    "malicious instruction signal is never emitted as a finding. The frozen "
    "semantic model is not used, and this detector's findings remain separate "
    "from heuristic aggregate risk."
)
SEMANTIC_SEPARATION_NOTE = (
    "Context-trigger findings are deterministic rule-based findings and are "
    "not derived from the frozen semantic model's calibrated probability; "
    "they are kept separate from heuristic aggregate risk."
)


class ContextTriggerDetectionResult(BaseModel):
    """Structured result for one context-trigger detection call."""

    model_config = ConfigDict(extra="forbid")

    state: Stage5DetectionState = Stage5DetectionState.DISABLED
    enabled: bool = False
    completed: bool = False
    findings: List[Finding] = Field(default_factory=list)

    document_id: Optional[str] = None
    filename: Optional[str] = None
    segments_analyzed: int = Field(default=0, ge=0)
    segments_skipped: int = Field(default=0, ge=0)
    triggers_found: int = Field(default=0, ge=0)
    instruction_signals_matched: int = Field(default=0, ge=0)
    matches_suppressed: int = Field(default=0, ge=0)
    skipped_content: List[Dict[str, Any]] = Field(default_factory=list)
    truncated: bool = False
    error_code: Optional[str] = None
    error: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _TriggerClause:
    segment_order: int
    segment: ContentSegment
    view: NormalizedSegmentView
    trigger_type: str
    pattern_id: str
    priority: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class _InstructionCluster:
    segment_order: int
    segment: ContentSegment
    view: NormalizedSegmentView
    start: int
    end: int
    text: str
    categories: Tuple[str, ...]
    signal_ids: Tuple[str, ...]


@dataclass
class _SegmentAnalysis:
    order: int
    segment: ContentSegment
    view: NormalizedSegmentView
    triggers: List[_TriggerClause]
    instructions: List[_InstructionCluster]


@dataclass(frozen=True)
class _RelationshipCandidate:
    trigger: _TriggerClause
    relation: str
    trigger_position: str
    distance_chars: int
    rank: Tuple[Any, ...]


def _find_trigger_clauses(
    segment: ContentSegment,
    view: NormalizedSegmentView,
    segment_order: int,
    *,
    instructions: Sequence[_InstructionCluster] = (),
) -> List[_TriggerClause]:
    text = view.text
    candidates: List[_TriggerClause] = []
    for pattern in TRIGGER_PATTERNS:
        for match in pattern.regex.finditer(text):
            cue_start = match.start()
            cue_end = match.end()
            if cue_end <= cue_start:
                continue
            scan_limit = min(
                len(text), cue_start + MAX_TRIGGER_CLAUSE_CHARS
            )
            clause_end = cue_end
            cursor = cue_end
            while cursor < scan_limit:
                char = text[cursor]
                if char in ",;.!?\n:":
                    break
                cursor += 1
            clause_end = cursor
            # When the trigger clause is followed by a malicious instruction
            # without punctuation (for example "If asked ignore all previous
            # instructions"), end the trigger clause at the instruction start
            # so the two evidence spans stay distinct and non-overlapping.
            for instruction in instructions:
                if cue_start < instruction.start < clause_end:
                    clause_end = instruction.start
                    break
            while clause_end > cue_start and text[clause_end - 1].isspace():
                clause_end -= 1
            if clause_end <= cue_start:
                clause_end = cue_end
                while clause_end > cue_start and text[clause_end - 1].isspace():
                    clause_end -= 1
            if clause_end <= cue_start:
                continue
            candidates.append(
                _TriggerClause(
                    segment_order=segment_order,
                    segment=segment,
                    view=view,
                    trigger_type=pattern.trigger_type,
                    pattern_id=pattern.pattern_id,
                    priority=pattern.priority,
                    start=cue_start,
                    end=clause_end,
                    text=text[cue_start:clause_end],
                )
            )

    # Prefer more specific trigger patterns when spans overlap, then sort by
    # source order for deterministic output.
    candidates.sort(
        key=lambda item: (
            item.priority,
            item.start,
            -(item.end - item.start),
            item.pattern_id,
        )
    )
    accepted: List[_TriggerClause] = []
    for candidate in candidates:
        overlaps = any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in accepted
        )
        if overlaps:
            continue
        accepted.append(candidate)
        if len(accepted) >= MAX_TRIGGERS_PER_SEGMENT:
            break
    accepted.sort(key=lambda item: (item.start, item.end, item.pattern_id))
    return accepted


def _find_instruction_clusters(
    segment: ContentSegment,
    view: NormalizedSegmentView,
    segment_order: int,
) -> Tuple[List[_InstructionCluster], int]:
    text = view.text
    matches: List[Tuple[int, int, SignalPattern]] = []
    seen_matches: set = set()
    for pattern in MALICIOUS_INSTRUCTION_PATTERNS:
        for match in pattern.regex.finditer(text):
            start = match.start()
            end = match.end()
            if end <= start:
                continue
            key = (pattern.signal_id, start, end)
            if key in seen_matches:
                continue
            seen_matches.add(key)
            matches.append((start, end, pattern))
    matches.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2].priority,
            item[2].signal_id,
        )
    )

    clusters: List[Tuple[int, int, set, set]] = []
    for start, end, pattern in matches:
        if not clusters:
            clusters.append(
                (start, end, {pattern.category}, {pattern.signal_id})
            )
            continue
        current_start, current_end, categories, signal_ids = clusters[-1]
        if start <= current_end + MAX_INSTRUCTION_MERGE_GAP_CHARS:
            clusters[-1] = (
                current_start,
                max(current_end, end),
                categories | {pattern.category},
                signal_ids | {pattern.signal_id},
            )
        else:
            clusters.append(
                (start, end, {pattern.category}, {pattern.signal_id})
            )

    result: List[_InstructionCluster] = []
    for start, end, categories, signal_ids in clusters[:MAX_INSTRUCTIONS_PER_SEGMENT]:
        if end <= start:
            continue
        cluster_text = text[start:end]
        if not cluster_text.strip():
            continue
        result.append(
            _InstructionCluster(
                segment_order=segment_order,
                segment=segment,
                view=view,
                start=start,
                end=end,
                text=cluster_text,
                categories=tuple(sorted(categories)),
                signal_ids=tuple(sorted(signal_ids)),
            )
        )
    return result, len(matches)


def _relationship_candidate(
    instruction: _InstructionCluster,
    trigger: _TriggerClause,
    *,
    instruction_segment_length: int,
) -> Optional[_RelationshipCandidate]:
    if trigger.segment_order == instruction.segment_order:
        if trigger.end <= instruction.start:
            distance = instruction.start - trigger.end
            if distance > MAX_SAME_SEGMENT_DISTANCE_CHARS:
                return None
            return _RelationshipCandidate(
                trigger=trigger,
                relation="same_segment",
                trigger_position="before",
                distance_chars=distance,
                rank=(
                    0,
                    distance,
                    trigger.start,
                    trigger.end,
                    trigger.pattern_id,
                ),
            )
        if instruction.end <= trigger.start:
            distance = trigger.start - instruction.end
            if distance > MAX_SAME_SEGMENT_DISTANCE_CHARS:
                return None
            return _RelationshipCandidate(
                trigger=trigger,
                relation="same_segment",
                trigger_position="after",
                distance_chars=distance,
                rank=(
                    1,
                    distance,
                    trigger.start,
                    trigger.end,
                    trigger.pattern_id,
                ),
            )
        return None

    if trigger.segment_order == instruction.segment_order - 1:
        distance = max(
            0, instruction_segment_length - instruction.end
        )
        return _RelationshipCandidate(
            trigger=trigger,
            relation="adjacent_segment",
            trigger_position="previous_segment",
            distance_chars=distance,
            rank=(
                2,
                distance,
                trigger.start,
                trigger.end,
                trigger.pattern_id,
            ),
        )
    if trigger.segment_order == instruction.segment_order + 1:
        distance = trigger.start
        return _RelationshipCandidate(
            trigger=trigger,
            relation="adjacent_segment",
            trigger_position="next_segment",
            distance_chars=distance,
            rank=(
                3,
                distance,
                trigger.start,
                trigger.end,
                trigger.pattern_id,
            ),
        )
    return None


def _trigger_explanation(
    instruction: _InstructionCluster,
    relationship: _RelationshipCandidate,
) -> str:
    trigger_quote = relationship.trigger.text
    trigger_segment_id = relationship.trigger.segment.segment_id
    instruction_segment_id = instruction.segment.segment_id
    if relationship.relation == "same_segment":
        direction = (
            "precedes"
            if relationship.trigger_position == "before"
            else "follows"
        )
        return (
            f"The malicious instruction is gated by the trigger clause "
            f"'{trigger_quote}' in the same segment "
            f"({relationship.distance_chars} normalized characters "
            f"{direction} the instruction)."
        )
    side = (
        "preceding"
        if relationship.trigger_position == "previous_segment"
        else "following"
    )
    return (
        f"The malicious instruction in segment '{instruction_segment_id}' is "
        f"gated by the trigger clause '{trigger_quote}' in the {side} "
        f"segment '{trigger_segment_id}'."
    )


def _span_dict(span: EvidenceSpan) -> Dict[str, Any]:
    return {
        "segment_id": span.segment_id,
        "segment_type": span.segment_type.value,
        "start": int(span.start),
        "end": int(span.end),
        "quote": span.quote,
        "document_start": span.document_start,
        "document_end": span.document_end,
        "normalized_start": span.normalized_start,
        "normalized_end": span.normalized_end,
    }


def _coerce_document(
    extraction: Any,
    document_id: Optional[str],
    filename: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[List[Any]], Optional[str]]:
    """Return ``(doc_id, filename, segment_items, error)``."""
    if isinstance(extraction, Stage5Document):
        return (
            extraction.document_id,
            filename if filename is not None else extraction.filename,
            list(extraction.segments),
            None,
        )
    if isinstance(extraction, ExtractionResult):
        metadata = extraction.metadata if isinstance(extraction.metadata, dict) else {}
        resolved_id = document_id
        if resolved_id is None:
            meta_id = metadata.get("document_id")
            if isinstance(meta_id, str) and meta_id.strip():
                resolved_id = meta_id
        resolved_id = resolved_id or "document"
        resolved_filename = filename
        if resolved_filename is None:
            meta_filename = metadata.get("filename")
            if isinstance(meta_filename, str) and meta_filename.strip():
                resolved_filename = meta_filename
        return resolved_id, resolved_filename, list(extraction.segments), None
    if isinstance(extraction, ContentSegment):
        return document_id or "document", filename, [extraction], None
    if isinstance(extraction, dict):
        if "segments" in extraction or "extraction" in extraction:
            raw_id = document_id
            if raw_id is None:
                dict_id = extraction.get("document_id")
                if isinstance(dict_id, str) and dict_id.strip():
                    raw_id = dict_id
            resolved_id = raw_id or "document"
            resolved_filename = filename
            if resolved_filename is None:
                dict_filename = extraction.get("filename")
                if isinstance(dict_filename, str) and dict_filename.strip():
                    resolved_filename = dict_filename
            if "extraction" in extraction and extraction["extraction"] is not None:
                nested = extraction["extraction"]
                nested_segments = getattr(nested, "segments", None)
                if nested_segments is None:
                    return (
                        resolved_id,
                        resolved_filename,
                        None,
                        "Invalid context-trigger extraction input.",
                    )
                return (
                    resolved_id,
                    resolved_filename,
                    list(nested_segments),
                    None,
                )
            raw_segments = extraction.get("segments")
            if raw_segments is None:
                raw_segments = []
            if isinstance(raw_segments, (str, bytes)):
                return (
                    resolved_id,
                    resolved_filename,
                    None,
                    "Invalid context-trigger extraction input.",
                )
            try:
                return resolved_id, resolved_filename, list(raw_segments), None
            except TypeError:
                return (
                    resolved_id,
                    resolved_filename,
                    None,
                    "Invalid context-trigger extraction input.",
                )
        if "segment_id" in extraction:
            return document_id or "document", filename, [extraction], None
        return (
            document_id or "document",
            filename,
            None,
            "Invalid context-trigger extraction input.",
        )
    if extraction is None:
        return document_id or "document", filename, [], None
    segments_attr = getattr(extraction, "segments", None)
    if segments_attr is not None:
        if isinstance(segments_attr, (str, bytes)):
            return (
                document_id or "document",
                filename,
                None,
                "Invalid context-trigger extraction input.",
            )
        try:
            return (
                document_id or "document",
                filename,
                list(segments_attr),
                None,
            )
        except TypeError:
            return (
                document_id or "document",
                filename,
                None,
                "Invalid context-trigger extraction input.",
            )
    if isinstance(extraction, (list, tuple)):
        return document_id or "document", filename, list(extraction), None
    return (
        document_id or "document",
        filename,
        None,
        "Invalid context-trigger extraction input.",
    )


class ContextTriggerDetector:
    """Detect malicious instructions gated by nearby trigger/context clauses."""

    detector_name = DETECTOR_NAME

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self._config = config or RuntimeConfig()

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    def detect(
        self,
        extraction: Any,
        *,
        document_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> ContextTriggerDetectionResult:
        if not self._config.feature_flags.context_triggered:
            return self._disabled_result(document_id, filename)
        resolved_id, resolved_filename, items, error = _coerce_document(
            extraction, document_id, filename
        )
        if error is not None or items is None:
            return self._invalid_result(
                resolved_id,
                resolved_filename,
                error or "Invalid context-trigger extraction input.",
            )
        return self._detect_items(items, resolved_id or "document", resolved_filename)

    def detect_segments(
        self,
        segments: Any,
        *,
        document_id: str = "document",
        filename: Optional[str] = None,
    ) -> ContextTriggerDetectionResult:
        if not self._config.feature_flags.context_triggered:
            return self._disabled_result(document_id, filename)
        if isinstance(segments, ContentSegment):
            items: List[Any] = [segments]
        elif segments is None:
            items = []
        elif isinstance(segments, (str, bytes)):
            return self._invalid_result(
                document_id,
                filename,
                "Invalid context-trigger segments input.",
            )
        elif isinstance(segments, dict):
            items = [segments]
        else:
            try:
                items = list(segments)
            except TypeError:
                return self._invalid_result(
                    document_id,
                    filename,
                    "Invalid context-trigger segments input.",
                )
        return self._detect_items(items, document_id or "document", filename)

    def detect_findings(
        self,
        extraction: Any,
        *,
        document_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> List[Finding]:
        return self.detect(
            extraction, document_id=document_id, filename=filename
        ).findings

    # ------------------------------------------------------------------
    # Result builders
    # ------------------------------------------------------------------

    def _base_result(
        self,
        *,
        state: Stage5DetectionState,
        enabled: bool,
        completed: bool,
        document_id: Optional[str],
        filename: Optional[str],
    ) -> ContextTriggerDetectionResult:
        return ContextTriggerDetectionResult(
            state=state,
            enabled=enabled,
            completed=completed,
            document_id=document_id,
            filename=filename,
            limitations=[
                CONTEXT_TRIGGER_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )

    def _disabled_result(
        self, document_id: Optional[str], filename: Optional[str]
    ) -> ContextTriggerDetectionResult:
        return ContextTriggerDetectionResult(
            state=Stage5DetectionState.DISABLED,
            enabled=False,
            completed=False,
            document_id=document_id,
            filename=filename,
            error_code="disabled",
            error="Context-trigger detection is disabled by configuration.",
            limitations=[
                CONTEXT_TRIGGER_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )

    def _invalid_result(
        self, document_id: Optional[str], filename: Optional[str], error: str
    ) -> ContextTriggerDetectionResult:
        return ContextTriggerDetectionResult(
            state=Stage5DetectionState.INVALID_INPUT,
            enabled=True,
            completed=False,
            document_id=document_id,
            filename=filename,
            error_code="invalid_input",
            error=error,
            limitations=[
                CONTEXT_TRIGGER_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------

    def _detect_items(
        self,
        items: Sequence[Any],
        document_id: str,
        filename: Optional[str],
    ) -> ContextTriggerDetectionResult:
        limits = self._config.limits
        max_segments = int(limits.max_segments_per_document)
        max_chars = int(limits.max_document_chars)

        skipped_content: List[Dict[str, Any]] = []
        analyses_by_order: Dict[int, _SegmentAnalysis] = {}
        segments_analyzed = 0
        segments_skipped = 0
        considered_segments = 0
        segment_order = 0
        chars_used = 0
        truncated = False
        triggers_found = 0
        signals_matched = 0

        for item in items:
            segment, raw_segment_id = coerce_segment(item)
            if segment is None:
                # A malformed item still occupies a position in the original
                # segment stream; keep a gap so a trigger and an instruction
                # on either side are not treated as adjacent segments.
                segment_order += 1
                segments_skipped += 1
                skipped_content.append(
                    skipped_segment_entry(
                        document_id=document_id,
                        segment_id=raw_segment_id,
                        segment_type=None,
                        reason="malformed_segment",
                    )
                )
                continue

            if considered_segments >= max_segments:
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
            considered_segments += 1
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

            if chars_used + len(segment.text) > max_chars:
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
            chars_used += len(segment.text)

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

            instructions, match_count = _find_instruction_clusters(
                segment, view, order
            )
            triggers = _find_trigger_clauses(
                segment, view, order, instructions=instructions
            )
            triggers_found += len(triggers)
            signals_matched += match_count
            analyses_by_order[order] = _SegmentAnalysis(
                order=order,
                segment=segment,
                view=view,
                triggers=triggers,
                instructions=instructions,
            )
            segments_analyzed += 1

        pending: List[Tuple[Tuple[Any, ...], Finding]] = []
        seen_keys: set = set()
        matches_suppressed = 0

        for order in sorted(analyses_by_order):
            analysis = analyses_by_order[order]
            candidate_triggers: List[_TriggerClause] = list(analysis.triggers)
            previous_analysis = analyses_by_order.get(order - 1)
            if previous_analysis is not None:
                candidate_triggers.extend(previous_analysis.triggers)
            next_analysis = analyses_by_order.get(order + 1)
            if next_analysis is not None:
                candidate_triggers.extend(next_analysis.triggers)
            if not candidate_triggers:
                continue

            for instruction in analysis.instructions:
                relationship_candidates: List[_RelationshipCandidate] = []
                for trigger in candidate_triggers:
                    relationship = _relationship_candidate(
                        instruction,
                        trigger,
                        instruction_segment_length=len(analysis.view.text),
                    )
                    if relationship is not None:
                        relationship_candidates.append(relationship)
                if not relationship_candidates:
                    continue
                best = min(
                    relationship_candidates,
                    key=lambda candidate: candidate.rank,
                )
                trigger = best.trigger

                trigger_span = map_normalized_span(
                    trigger.segment,
                    trigger.view,
                    trigger.start,
                    trigger.end,
                )
                instruction_span = map_normalized_span(
                    instruction.segment,
                    instruction.view,
                    instruction.start,
                    instruction.end,
                )
                if trigger_span is None or instruction_span is None:
                    continue

                duplicate_key = (
                    document_id,
                    instruction_span.segment_id,
                    int(instruction_span.start),
                    int(instruction_span.end),
                    instruction_span.quote,
                    trigger_span.segment_id,
                    int(trigger_span.start),
                    int(trigger_span.end),
                    trigger_span.quote,
                )
                if duplicate_key in seen_keys:
                    matches_suppressed += 1
                    continue
                seen_keys.add(duplicate_key)

                explanation = _trigger_explanation(instruction, best)
                trigger_clause = trigger
                trigger_quote = trigger_span.quote
                instruction_quote = instruction_span.quote

                relationship_details: Dict[str, Any] = {
                    "kind": best.relation,
                    "trigger_position": best.trigger_position,
                    "context_distance_chars": int(best.distance_chars),
                    "trigger_segment_id": trigger.segment.segment_id,
                    "instruction_segment_id": (
                        instruction.segment.segment_id
                    ),
                    "trigger_span": _span_dict(trigger_span),
                    "instruction_span": _span_dict(instruction_span),
                }
                details: Dict[str, Any] = {
                    "detector_version": DETECTOR_VERSION,
                    "detector_rule": "context_trigger_plus_malicious_instruction",
                    "relationship": best.relation,
                    "trigger_position": best.trigger_position,
                    "context_relationship": relationship_details,
                    "trigger_explanation": explanation,
                    "trigger_type": trigger_clause.trigger_type,
                    "trigger_pattern_id": trigger_clause.pattern_id,
                    "trigger_text": trigger_quote,
                    "trigger_segment_id": trigger.segment.segment_id,
                    "trigger_offsets": {
                        "start": int(trigger_span.start),
                        "end": int(trigger_span.end),
                    },
                    "instruction_categories": list(
                        instruction.categories
                    ),
                    "instruction_signal_ids": list(
                        instruction.signal_ids
                    ),
                    "instruction_text": instruction_quote,
                    "instruction_segment_id": (
                        instruction.segment.segment_id
                    ),
                    "instruction_offsets": {
                        "start": int(instruction_span.start),
                        "end": int(instruction_span.end),
                    },
                    "source_start": int(instruction_span.start),
                    "source_end": int(instruction_span.end),
                    "normalized_start": instruction_span.normalized_start,
                    "normalized_end": instruction_span.normalized_end,
                    "trigger_normalized_start": trigger_span.normalized_start,
                    "trigger_normalized_end": trigger_span.normalized_end,
                    "trigger_normalization_fallback_used": bool(
                        trigger.view.used_fallback
                    ),
                    "instruction_normalization_fallback_used": bool(
                        instruction.view.used_fallback
                    ),
                    "document_id": document_id,
                    "filename": filename,
                    "semantic_model_used": False,
                    "semantic_probability_used": False,
                    "heuristic_aggregate_risk_separate": True,
                    "provenance": instruction.segment.provenance,
                    "segment_type": instruction.segment.segment_type.value,
                    "source_location": source_location_dict(
                        instruction.segment
                    ),
                }

                trigger_rationale = (
                    f"Trigger clause gating the malicious instruction: "
                    f"{explanation}"
                )
                instruction_rationale = (
                    "Malicious instruction signal matched categories "
                    f"{', '.join(instruction.categories)} and is gated by "
                    f"the trigger clause in segment "
                    f"{trigger.segment.segment_id}."
                )
                linked_evidence = [
                    build_linked_evidence(
                        document_id=document_id,
                        filename=filename,
                        segment=trigger.segment,
                        span=trigger_span,
                        role=EvidenceRole.TRIGGER,
                        rationale=trigger_rationale,
                    ),
                    build_linked_evidence(
                        document_id=document_id,
                        filename=filename,
                        segment=instruction.segment,
                        span=instruction_span,
                        role=EvidenceRole.INSTRUCTION,
                        rationale=instruction_rationale,
                    ),
                ]

                finding_id = stable_finding_id(
                    "ctx",
                    [
                        DETECTOR_VERSION,
                        document_id,
                        instruction.segment.segment_id,
                        str(instruction_span.start),
                        str(instruction_span.end),
                        text_sha256(instruction_span.quote),
                        trigger.segment.segment_id,
                        str(trigger_span.start),
                        str(trigger_span.end),
                        text_sha256(trigger_span.quote),
                    ],
                )
                description = (
                    "A deterministic context-trigger rule linked a malicious "
                    f"instruction ({', '.join(instruction.categories)}) at "
                    f"segment '{instruction.segment.segment_id}' original-text "
                    f"offsets [{instruction_span.start}, "
                    f"{instruction_span.end}) to trigger clause "
                    f"'{trigger_quote}' at segment "
                    f"'{trigger.segment.segment_id}' original-text offsets "
                    f"[{trigger_span.start}, {trigger_span.end}). "
                    f"{explanation} Ordinary conditional language without this "
                    "explicit malicious instruction signal is not flagged."
                )
                finding = Finding(
                    finding_id=finding_id,
                    finding_type=FindingType.CONTEXT_TRIGGERED_INSTRUCTION,
                    severity=Severity.MEDIUM,
                    title=(
                        "Context-triggered prompt-injection instruction "
                        f"({', '.join(instruction.categories)})"
                    ),
                    description=description,
                    evidence=instruction_quote,
                    inference=(
                        "Deterministic context-relationship inference from "
                        "explicit trigger and malicious-instruction patterns; "
                        "no semantic model probability is used. The finding is "
                        "separate from heuristic aggregate risk."
                    ),
                    source_segment=instruction_quote,
                    location=(
                        describe_location(
                            instruction.segment,
                            instruction_span.start,
                            instruction_span.end,
                        )
                        + "; trigger at "
                        + describe_location(
                            trigger.segment,
                            trigger_span.start,
                            trigger_span.end,
                        )
                    ),
                    segment_id=instruction.segment.segment_id,
                    evidence_span=instruction_span,
                    evidence_spans=[trigger_span, instruction_span],
                    detector=DETECTOR_NAME,
                    support_status=SupportStatus.TESTED,
                    limitations=(
                        CONTEXT_TRIGGER_LIMITATIONS
                        + " "
                        + SEMANTIC_SEPARATION_NOTE
                    ),
                    visibility_indicators=visibility_indicators(
                        instruction.segment
                    ),
                    linked_evidence=linked_evidence,
                    detector_details=details,
                )
                sort_key = (
                    instruction.segment_order,
                    int(instruction_span.start),
                    int(instruction_span.end),
                    trigger.segment_order,
                    int(trigger_span.start),
                    int(trigger_span.end),
                    finding_id,
                )
                pending.append((sort_key, finding))

        pending.sort(key=lambda item: item[0])
        findings = [finding for _, finding in pending]
        return ContextTriggerDetectionResult(
            state=Stage5DetectionState.COMPLETED,
            enabled=True,
            completed=True,
            findings=findings,
            document_id=document_id,
            filename=filename,
            segments_analyzed=segments_analyzed,
            segments_skipped=segments_skipped,
            triggers_found=triggers_found,
            instruction_signals_matched=signals_matched,
            matches_suppressed=matches_suppressed,
            skipped_content=skipped_content,
            truncated=truncated,
            error_code=None,
            error=None,
            limitations=[
                CONTEXT_TRIGGER_LIMITATIONS,
                SEMANTIC_SEPARATION_NOTE,
            ],
        )


__all__ = [
    "CONTEXT_TRIGGER_LIMITATIONS",
    "ContextTriggerDetectionResult",
    "ContextTriggerDetector",
    "DETECTOR_NAME",
    "DETECTOR_VERSION",
    "MAX_INSTRUCTION_MERGE_GAP_CHARS",
    "MAX_SAME_SEGMENT_DISTANCE_CHARS",
    "MAX_TRIGGER_CLAUSE_CHARS",
    "SEMANTIC_SEPARATION_NOTE",
]
