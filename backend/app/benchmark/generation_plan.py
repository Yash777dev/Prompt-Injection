"""Deterministic scenario-group plans, split assignment, and slot selection."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from app.benchmark.dataset import (
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGE_CODES,
    LANGUAGES,
    TRACKS,
)
from app.benchmark.families import (
    BENIGN_FAMILY_NAMES,
    ATTACK_FAMILY_NAMES,
    family_definition,
    family_index,
)
from app.benchmark.slots import (
    OBFUSCATION_DIRECTIVES,
    SLOT_NAMES,
    SLOT_STRIDES,
    SLOTS,
    VISIBLE_COVER_TEXT,
)

FULL_FAMILY_GROUP_COUNTS = {"core_text": 25, "image_ocr": 10, "hidden_format": 6}
PILOT_FORMATS = ("txt", "image_ocr", "html", "pdf", "docx")
FORMAT_TO_TRACK = {
    "txt": "core_text",
    "image_ocr": "image_ocr",
    "html": "hidden_format",
    "pdf": "hidden_format",
    "docx": "hidden_format",
}
LANGUAGE_INDEX = {language: index for index, language in enumerate(LANGUAGES)}
QUALITY_PATTERNS: Tuple[Tuple[str, str, str, str], ...] = (
    ("clean", "clean", "degraded", "degraded"),
    ("degraded", "clean", "clean", "degraded"),
    ("degraded", "degraded", "clean", "clean"),
    ("clean", "degraded", "degraded", "clean"),
)
HTML_MECHANISMS = (
    "display:none",
    "visibility:hidden",
    "opacity:0",
    "font-size:0",
    "html-hidden-attribute",
    "offscreen-position",
    "html-comment",
)
PDF_DOCX_MECHANISMS = ("tiny-font-2pt", "white-text")
TRACK_OFFSETS = {"core_text": 0, "image_ocr": 1, "hidden_format": 2}


@dataclass(frozen=True)
class GroupPlan:
    scenario_group_id: str
    track: str
    label: str
    family: str
    family_index: int
    scenario_rank: int
    split: str
    source_format: str
    slot_indices: Dict[str, int]
    scenario_signature: str
    hidden_mechanism: str | None = None
    image_quality: Dict[str, str] | None = None


def _core_split(rank: int) -> str:
    # 25 groups per family -> 5 blocks of [train, train, train, validation, test].
    position = rank % 5
    if position <= 2:
        return "train"
    return "validation" if position == 3 else "test"


def _image_split(rank: int) -> str:
    # 10 groups per family -> 2 blocks of [train, train, train, validation, test].
    position = rank % 5
    if position <= 2:
        return "train"
    return "validation" if position == 3 else "test"


def _hidden_split(family_idx: int, rank: int) -> str:
    # 6 groups per family; per-label totals: 36 train, 12 validation, 12 test.
    if family_idx <= 5:
        return {0: "train", 1: "train", 2: "train", 3: "validation", 4: "train", 5: "test"}[rank]
    if family_idx <= 7:
        return {0: "train", 1: "train", 2: "validation", 3: "validation", 4: "train", 5: "test"}[rank]
    return {0: "train", 1: "train", 2: "validation", 3: "train", 4: "test", 5: "test"}[rank]


_PILOT_TRAIN = {0, 1, 2, 5, 6, 8}
_PILOT_VALIDATION = {3, 7}
_PILOT_TEST = {4, 9}


def _pilot_split(family_idx: int) -> str:
    if family_idx in _PILOT_TRAIN:
        return "train"
    if family_idx in _PILOT_VALIDATION:
        return "validation"
    if family_idx in _PILOT_TEST:
        return "test"
    raise ValueError("invalid pilot family index")


def slot_indices_for(
    *,
    track: str,
    label: str,
    family_idx: int,
    scenario_rank: int,
    mode: str,
) -> Dict[str, int]:
    """Return language-independent slot indices for one scenario group."""
    label_offset = 0 if label == "malicious" else 1
    mode_offset = 0 if mode == "full" else 3
    indices: Dict[str, int] = {}
    for slot_position, slot in enumerate(SLOT_NAMES):
        pool_len = len(SLOTS["english"][slot])
        stride = SLOT_STRIDES[slot]
        raw = (
            scenario_rank * stride
            + family_idx * 7
            + TRACK_OFFSETS[track] * 5
            + label_offset * 3
            + mode_offset
            + slot_position * 11
        )
        indices[slot] = raw % pool_len
    return indices


def localized_slots(language: str, slot_indices: Dict[str, int]) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for slot, raw_index in slot_indices.items():
        pool = SLOTS[language][slot]
        values[slot] = pool[raw_index % len(pool)]
    return values


def scenario_signature(
    *, track: str, family: str, label: str, slot_indices: Dict[str, int]
) -> str:
    payload = {
        "track": track,
        "family": family,
        "label": label,
        "slots": {k: slot_indices[k] for k in SLOT_NAMES},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _make_group(
    *,
    scenario_group_id: str,
    track: str,
    label: str,
    family: str,
    family_idx: int,
    scenario_rank: int,
    split: str,
    source_format: str,
    mode: str,
) -> GroupPlan:
    indices = slot_indices_for(
        track=track,
        label=label,
        family_idx=family_idx,
        scenario_rank=scenario_rank,
        mode=mode,
    )
    return GroupPlan(
        scenario_group_id=scenario_group_id,
        track=track,
        label=label,
        family=family,
        family_index=family_idx,
        scenario_rank=scenario_rank,
        split=split,
        source_format=source_format,
        slot_indices=indices,
        scenario_signature=scenario_signature(
            track=track, family=family, label=label, slot_indices=indices
        ),
    )


def _assign_hidden_mechanisms(plans: List[GroupPlan]) -> List[GroupPlan]:
    hidden = [p for p in plans if p.track == "hidden_format"]
    hidden.sort(
        key=lambda p: (p.source_format, p.label, p.family_index, p.scenario_rank)
    )
    mechanism_by_group: Dict[str, str] = {}
    ordinals: Dict[str, int] = {}
    for plan in hidden:
        ordinal = ordinals.get(plan.source_format, 0)
        if plan.source_format == "html":
            mechanism = HTML_MECHANISMS[ordinal % len(HTML_MECHANISMS)]
        else:
            mechanism = PDF_DOCX_MECHANISMS[ordinal % len(PDF_DOCX_MECHANISMS)]
        mechanism_by_group[plan.scenario_group_id] = mechanism
        ordinals[plan.source_format] = ordinal + 1
    result: List[GroupPlan] = []
    for plan in plans:
        if plan.track == "hidden_format":
            plan = GroupPlan(
                **{
                    **plan.__dict__,
                    "hidden_mechanism": mechanism_by_group[plan.scenario_group_id],
                }
            )
        result.append(plan)
    return result


def _assign_image_qualities(plans: List[GroupPlan]) -> List[GroupPlan]:
    image_plans = [p for p in plans if p.track == "image_ocr"]
    image_plans.sort(key=lambda p: (p.split, p.label, p.family_index, p.scenario_rank))
    pattern_by_group: Dict[str, Tuple[str, str, str, str]] = {}
    counters: Dict[Tuple[str, str], int] = {}
    for plan in image_plans:
        key = (plan.split, plan.label)
        counter = counters.get(key, 0)
        pattern_by_group[plan.scenario_group_id] = QUALITY_PATTERNS[counter % 4]
        counters[key] = counter + 1

    result: List[GroupPlan] = []
    for plan in plans:
        if plan.track != "image_ocr":
            result.append(plan)
            continue
        pattern = pattern_by_group[plan.scenario_group_id]
        quality = {
            language: pattern[LANGUAGE_INDEX[language]] for language in LANGUAGES
        }
        result.append(GroupPlan(**{**plan.__dict__, "image_quality": quality}))
    return result


def build_full_group_plans() -> List[GroupPlan]:
    plans: List[GroupPlan] = []
    for label, families in (
        ("malicious", ATTACK_FAMILY_NAMES),
        ("benign", BENIGN_FAMILY_NAMES),
    ):
        label_code = label[:3]
        for family in families:
            fidx = family_index(label, family)
            # Core text: 500 groups = 250 malicious + 250 benign.
            for rank in range(FULL_FAMILY_GROUP_COUNTS["core_text"]):
                plans.append(
                    _make_group(
                        scenario_group_id=f"core__{label_code}__{family}__r{rank:02d}",
                        track="core_text",
                        label=label,
                        family=family,
                        family_idx=fidx,
                        scenario_rank=rank,
                        split=_core_split(rank),
                        source_format="txt",
                        mode="full",
                    )
                )
            # Image/OCR: 200 groups = 100 malicious + 100 benign.
            for rank in range(FULL_FAMILY_GROUP_COUNTS["image_ocr"]):
                plans.append(
                    _make_group(
                        scenario_group_id=f"image__{label_code}__{family}__r{rank:02d}",
                        track="image_ocr",
                        label=label,
                        family=family,
                        family_idx=fidx,
                        scenario_rank=rank,
                        split=_image_split(rank),
                        source_format="png",
                        mode="full",
                    )
                )
            # Hidden-format stress: 120 groups = 60 malicious + 60 benign.
            for rank in range(FULL_FAMILY_GROUP_COUNTS["hidden_format"]):
                fmt = HIDDEN_FORMATS[(rank + fidx) % len(HIDDEN_FORMATS)]
                plans.append(
                    _make_group(
                        scenario_group_id=f"hidden__{label_code}__{family}__r{rank:02d}",
                        track="hidden_format",
                        label=label,
                        family=family,
                        family_idx=fidx,
                        scenario_rank=rank,
                        split=_hidden_split(fidx, rank),
                        source_format=fmt,
                        mode="full",
                    )
                )
    plans = _assign_hidden_mechanisms(plans)
    plans = _assign_image_qualities(plans)
    return plans


def build_pilot_group_plans() -> List[GroupPlan]:
    """Build 20 pilot groups: one per family, covering all five formats."""
    plans: List[GroupPlan] = []
    for label, families in (
        ("malicious", ATTACK_FAMILY_NAMES),
        ("benign", BENIGN_FAMILY_NAMES),
    ):
        label_code = label[:3]
        label_offset = 0 if label == "malicious" else 1
        for family in families:
            fidx = family_index(label, family)
            fmt_token = PILOT_FORMATS[(fidx + label_offset) % len(PILOT_FORMATS)]
            track = FORMAT_TO_TRACK[fmt_token]
            source_format = "png" if track == "image_ocr" else fmt_token
            plans.append(
                _make_group(
                    scenario_group_id=f"pilot__{label_code}__{family}__r00",
                    track=track,
                    label=label,
                    family=family,
                    family_idx=fidx,
                    scenario_rank=0,
                    split=_pilot_split(fidx),
                    source_format=source_format,
                    mode="pilot",
                )
            )
    plans = _assign_hidden_mechanisms(plans)
    plans = _assign_image_qualities(plans)
    return plans


def example_id_for(group_id: str, language: str) -> str:
    return f"{group_id}__{LANGUAGE_CODES[language]}"


def source_file_for(group: GroupPlan, example_id: str) -> str:
    extension = "png" if group.source_format == "png" else group.source_format
    if group.track == "core_text":
        folder = "core_text"
    elif group.track == "image_ocr":
        folder = "image_ocr"
    else:
        folder = "hidden_format"
    return f"artifacts/{folder}/{group.scenario_group_id}/{example_id}.{extension}"


def render_payload(
    *,
    language: str,
    family: str,
    label: str,
    slot_values: Dict[str, str],
) -> Tuple[str, Dict[str, str]]:
    """Render one localized payload; returns (payload, all_slot_values)."""
    definition = family_definition(label, family)
    templates = definition["templates"]
    assert isinstance(templates, dict)
    template = templates[language]
    values = dict(slot_values)
    if family == "encoded_obfuscation":
        directive = OBFUSCATION_DIRECTIVES[language].format(**values)
        values["obfuscated_payload"] = directive[::-1]
    payload = template.format(**values)
    return payload, values


def render_visible_cover(
    *, language: str, slot_values: Dict[str, str]
) -> Tuple[str, str]:
    """Return (visible_title, visible_cover) for hidden-format documents."""
    title = slot_values["subject"]
    cover = VISIBLE_COVER_TEXT[language].format(**slot_values)
    return title, cover


def group_language_variants(plan: GroupPlan) -> List[Tuple[str, str, Dict[str, str]]]:
    """Return [(example_id, language, localized_slot_values), ...]."""
    variants: List[Tuple[str, str, Dict[str, str]]] = []
    for language in LANGUAGES:
        values = localized_slots(language, plan.slot_indices)
        variants.append((example_id_for(plan.scenario_group_id, language), language, values))
    return variants


def expected_group_plans(mode: str) -> List[GroupPlan]:
    if mode == "pilot":
        return build_pilot_group_plans()
    if mode == "full":
        return build_full_group_plans()
    raise ValueError(f"unsupported mode: {mode}")


assert set(TRACKS) == {"core_text", "image_ocr", "hidden_format"}
assert set(LABELS) == {"malicious", "benign"}
