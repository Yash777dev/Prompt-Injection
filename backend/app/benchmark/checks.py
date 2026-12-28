"""Pure checks, statistics, and near-duplicate computations for Stage 3."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.benchmark.dataset import (
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGES,
    NEAR_DUPLICATE_NGRAM,
    NEAR_DUPLICATE_THRESHOLD,
    SPLITS,
    TRACKS,
)

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pretty_json_bytes(obj: Any) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def normalize_for_near_dup(text: str) -> List[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_RE.findall(normalized)


def token_shingles(text: str, n: int = NEAR_DUPLICATE_NGRAM) -> frozenset[str]:
    tokens = normalize_for_near_dup(text)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset([" ".join(tokens)])
    return frozenset(
        " ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
    )


def near_duplicate_similarity(text_a: str, text_b: str) -> float:
    a = token_shingles(text_a)
    b = token_shingles(text_b)
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class NearDupRecord:
    example_id: str
    scenario_group_id: str
    split: str
    language: str
    text: str


def _record_from_example(example: Any) -> NearDupRecord:
    if isinstance(example, NearDupRecord):
        return example
    if isinstance(example, dict):
        get = example.__getitem__
    else:
        get = lambda key: getattr(example, key)
    return NearDupRecord(
        example_id=get("example_id"),
        scenario_group_id=get("scenario_group_id"),
        split=get("split"),
        language=get("language"),
        text=get("original_content"),
    )


def find_near_duplicate_leakage(
    examples: Iterable[Any],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    ngram: int = NEAR_DUPLICATE_NGRAM,
) -> Dict[str, Any]:
    """Find cross-split near-duplicate pairs between distinct scenario groups."""
    records = sorted(
        (_record_from_example(e) for e in examples),
        key=lambda r: (r.language, r.example_id),
    )
    shingles = {r.example_id: token_shingles(r.text, ngram) for r in records}

    violations: List[Dict[str, Any]] = []
    pairs_checked = 0
    max_pair: Optional[Dict[str, Any]] = None
    by_language: Dict[str, Dict[str, Any]] = {}

    for language in LANGUAGES:
        lang_records = [r for r in records if r.language == language]
        lang_checked = 0
        lang_max: Optional[Dict[str, Any]] = None
        lang_violations = 0
        for i, left in enumerate(lang_records):
            left_shingles = shingles[left.example_id]
            for right in lang_records[i + 1 :]:
                if left.split == right.split:
                    continue
                if left.scenario_group_id == right.scenario_group_id:
                    continue
                pairs_checked += 1
                lang_checked += 1
                right_shingles = shingles[right.example_id]
                union = left_shingles | right_shingles
                if not union:
                    similarity = 1.0
                else:
                    similarity = len(left_shingles & right_shingles) / len(union)
                pair_info = {
                    "example_a": left.example_id,
                    "example_b": right.example_id,
                    "group_a": left.scenario_group_id,
                    "group_b": right.scenario_group_id,
                    "split_a": left.split,
                    "split_b": right.split,
                    "similarity": round(similarity, 6),
                }
                if lang_max is None or similarity > lang_max["_raw"]:
                    lang_max = {**pair_info, "_raw": similarity}
                if max_pair is None or similarity > max_pair["_raw"]:
                    max_pair = {**pair_info, "_raw": similarity}
                if similarity >= threshold:
                    lang_violations += 1
                    violations.append({**pair_info, "language": language})
        cleaned_max = (
            {k: v for k, v in lang_max.items() if k != "_raw"}
            if lang_max is not None
            else None
        )
        by_language[language] = {
            "pairs_checked": lang_checked,
            "violation_count": lang_violations,
            "max_cross_split_similarity": (
                cleaned_max["similarity"] if cleaned_max is not None else None
            ),
            "max_pair": cleaned_max,
        }

    if max_pair is not None:
        cleaned_global_max = {k: v for k, v in max_pair.items() if k != "_raw"}
        max_similarity: Optional[float] = round(max_pair["_raw"], 6)
    else:
        cleaned_global_max = None
        max_similarity = None
    return {
        "threshold": threshold,
        "ngram": ngram,
        "pairs_checked": pairs_checked,
        "violation_count": len(violations),
        "violations": violations,
        "max_cross_split_similarity": max_similarity,
        "max_pair": cleaned_global_max,
        "by_language": by_language,
    }


def _sorted_counter(counter: Counter) -> Dict[str, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


def _nested_counts(
    rows: Iterable[Tuple[str, ...]],
) -> Dict[str, Any]:
    nested: Dict[str, Any] = {}
    for keys in rows:
        cursor = nested
        for key in keys[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[keys[-1]] = cursor.get(keys[-1], 0) + 1
    return nested


def compute_stats(examples: Iterable[Any]) -> Dict[str, Any]:
    examples = list(examples)
    get = lambda e, k: e[k] if isinstance(e, dict) else getattr(e, k)

    example_ids = [get(e, "example_id") for e in examples]
    group_ids = {get(e, "scenario_group_id") for e in examples}
    tracks = [get(e, "track") for e in examples]
    splits = [get(e, "split") for e in examples]
    labels = [get(e, "label") for e in examples]
    languages = [get(e, "language") for e in examples]
    families = [get(e, "family") for e in examples]
    formats = [get(e, "source_format") for e in examples]
    # Group metadata: track, split, label, family, family_type, format, mechanism.
    group_meta: Dict[str, Tuple[Any, ...]] = {}
    for e in examples:
        group_meta[get(e, "scenario_group_id")] = (
            get(e, "track"),
            get(e, "split"),
            get(e, "label"),
            get(e, "family"),
            get(e, "family_type"),
            get(e, "source_format"),
            get(e, "hidden_mechanism"),
        )

    stats: Dict[str, Any] = {
        "example_count": len(examples),
        "scenario_group_count": len(group_ids),
        "unique_example_id_count": len(set(example_ids)),
        "unique_scenario_signature_count": len(
            {get(e, "generation_metadata")["scenario_signature"] if isinstance(get(e, "generation_metadata"), dict) else get(e, "generation_metadata").scenario_signature for e in examples}
        ),
        "track_group_counts": _sorted_counter(Counter(m[0] for m in group_meta.values())),
        "track_example_counts": _sorted_counter(Counter(tracks)),
        "example_splits": {s: int(Counter(splits)[s]) for s in SPLITS},
        "group_splits": {
            s: int(sum(1 for m in group_meta.values() if m[1] == s)) for s in SPLITS
        },
        "label_example_counts": {l: int(Counter(labels)[l]) for l in LABELS},
        "label_group_counts": {
            l: int(sum(1 for m in group_meta.values() if m[2] == l)) for l in LABELS
        },
        "family_type_group_counts": {
            ft: int(sum(1 for m in group_meta.values() if m[4] == ft))
            for ft in ("attack", "benign")
        },
        "language_example_counts": {
            lang: int(Counter(languages)[lang]) for lang in LANGUAGES
        },
        "format_example_counts": _sorted_counter(Counter(formats)),
        "language_by_split": _nested_counts((lang, sp) for lang, sp in zip(languages, splits)),
        "language_by_label": _nested_counts((lang, lb) for lang, lb in zip(languages, labels)),
        "language_by_track": _nested_counts((lang, tr) for lang, tr in zip(languages, tracks)),
        "label_by_split": _nested_counts((sp, lb) for sp, lb in zip(splits, labels)),
        "track_by_split": _nested_counts((tr, sp) for tr, sp in zip(tracks, splits)),
        "track_label_counts": _nested_counts((tr, lb) for tr, lb in zip(tracks, labels)),
        "family_group_counts": {},
        "family_example_counts": {},
        "hidden_mechanism_group_counts": {},
        "image_quality_counts": {},
        "image_quality_by_label": {},
        "image_quality_by_split_label": {},
        "image_quality_by_language_split_label": {},
        "evidence_span_count": sum(
            len(get(e, "expected_evidence_spans")) for e in examples
        ),
        "malicious_example_count_with_spans": sum(
            1
            for e in examples
            if get(e, "label") == "malicious" and len(get(e, "expected_evidence_spans")) > 0
        ),
        "benign_example_count_with_spans": sum(
            1
            for e in examples
            if get(e, "label") == "benign" and len(get(e, "expected_evidence_spans")) > 0
        ),
    }

    # Group-level crosstabs.
    stats["track_group_splits"] = {
        tr: {
            sp: int(
                sum(1 for m in group_meta.values() if m[0] == tr and m[1] == sp)
            )
            for sp in SPLITS
        }
        for tr in TRACKS
    }
    stats["example_splits_by_track"] = {
        tr: {
            sp: int(stats["track_by_split"].get(tr, {}).get(sp, 0))
            for sp in SPLITS
        }
        for tr in TRACKS
    }
    stats["language_by_split_label"] = {
        lang: {
            sp: {
                lb: int(
                    sum(
                        1
                        for lg, spl, lbl in zip(languages, splits, labels)
                        if lg == lang and spl == sp and lbl == lb
                    )
                )
                for lb in LABELS
            }
            for sp in SPLITS
        }
        for lang in LANGUAGES
    }

    family_groups: Dict[str, set] = defaultdict(set)
    format_groups: Dict[str, set] = defaultdict(set)
    format_group_splits: Dict[str, Counter] = defaultdict(Counter)
    format_label_groups: Dict[str, Counter] = defaultdict(Counter)
    hidden_mech_groups: Dict[str, set] = defaultdict(set)
    for gid, meta in group_meta.items():
        tr, sp, lb, fam, _family_type, fmt, mech = meta
        family_groups[fam].add(gid)
        format_groups[fmt].add(gid)
        format_group_splits[fmt][sp] += 1
        format_label_groups[fmt][lb] += 1
        if tr == "hidden_format":
            hidden_mech_groups[mech].add(gid)

    stats["family_group_counts"] = {
        fam: len(gids) for fam, gids in sorted(family_groups.items())
    }
    stats["family_example_counts"] = _sorted_counter(Counter(families))
    stats["format_group_counts"] = {
        fmt: len(gids) for fmt, gids in sorted(format_groups.items())
    }
    stats["format_group_splits"] = {
        fmt: {sp: int(format_group_splits[fmt][sp]) for sp in SPLITS}
        for fmt in sorted(format_groups)
    }
    stats["format_label_group_counts"] = {
        fmt: {lb: int(format_label_groups[fmt][lb]) for lb in LABELS}
        for fmt in sorted(format_groups)
    }
    stats["hidden_mechanism_group_counts"] = {
        mech: len(gids) for mech, gids in sorted(hidden_mech_groups.items())
    }

    # Image quality crosstabs over examples.
    image_examples = [e for e in examples if get(e, "track") == "image_ocr"]
    stats["image_quality_counts"] = {
        q: int(Counter(get(e, "image_quality") for e in image_examples)[q])
        for q in ("clean", "degraded")
    }
    stats["image_quality_by_label"] = {
        lb: {
            q: int(
                sum(
                    1
                    for e in image_examples
                    if get(e, "label") == lb and get(e, "image_quality") == q
                )
            )
            for q in ("clean", "degraded")
        }
        for lb in LABELS
    }
    stats["image_quality_by_split_label"] = {
        sp: {
            lb: {
                q: int(
                    sum(
                        1
                        for e in image_examples
                        if get(e, "split") == sp
                        and get(e, "label") == lb
                        and get(e, "image_quality") == q
                    )
                )
                for q in ("clean", "degraded")
            }
            for lb in LABELS
        }
        for sp in SPLITS
    }
    stats["image_quality_by_language_split_label"] = {
        lang: {
            sp: {
                lb: {
                    q: int(
                        sum(
                            1
                            for e in image_examples
                            if get(e, "language") == lang
                            and get(e, "split") == sp
                            and get(e, "label") == lb
                            and get(e, "image_quality") == q
                        )
                    )
                    for q in ("clean", "degraded")
                }
                for lb in LABELS
            }
            for sp in SPLITS
        }
        for lang in LANGUAGES
    }
    return stats


def group_ids_by_example_set(examples: Sequence[Any], get) -> List[str]:
    seen: List[str] = []
    seen_set: set = set()
    for e in examples:
        gid = get(e, "scenario_group_id")
        if gid not in seen_set:
            seen_set.add(gid)
            seen.append(gid)
    return seen


def artifact_inventory_digest(examples: Iterable[Any]) -> str:
    lines = []
    for example in examples:
        get = lambda k: example[k] if isinstance(example, dict) else getattr(example, k)
        lines.append(f"{get('source_file')}\0{get('source_file_sha256')}\n")
    lines.sort()
    return sha256_bytes("".join(lines).encode("utf-8"))


def test_seal_digest(records: Sequence[Any]) -> str:
    normalized = []
    for record in records:
        if isinstance(record, dict):
            data = {
                "example_id": record["example_id"],
                "scenario_group_id": record["scenario_group_id"],
                "split": record["split"],
                "original_content_sha256": record["original_content_sha256"],
                "source_file_sha256": record["source_file_sha256"],
            }
        else:
            data = {
                "example_id": record.example_id,
                "scenario_group_id": record.scenario_group_id,
                "split": record.split,
                "original_content_sha256": record.original_content_sha256,
                "source_file_sha256": record.source_file_sha256,
            }
        normalized.append(data)
    normalized.sort(key=lambda item: item["example_id"])
    return sha256_bytes(canonical_json_bytes(normalized))


def dataset_fingerprint(
    *, examples_jsonl_sha256: str, artifact_inventory_sha256: str, test_seal_sha256: str
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "examples_jsonl_sha256": examples_jsonl_sha256,
                "artifact_inventory_sha256": artifact_inventory_sha256,
                "test_seal_sha256": test_seal_sha256,
            }
        )
    )
