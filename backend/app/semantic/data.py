"""Strict core-text-only Stage 3 data access for Stage 4.

Only ``core_text`` examples are eligible. Image/OCR and hidden-format examples
are filtered out and never returned. Development loading (train/validation)
skips non-development raw JSONL lines by example-id allowlist before parsing,
so sealed test rows are not parsed, validated, or used before model freeze.
Accessing the test split additionally requires an explicit ``allow_test=True``;
the training pipeline never passes it, while the post-freeze evaluation command
does after validating the frozen manifest.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from app.benchmark.dataset import (
    EXAMPLES_FILE_NAME,
    MANIFEST_FILE_NAME,
    SPLITS_DIR_NAME,
)
from app.benchmark.models import BenchmarkExample
from app.semantic.constants import (
    CORE_LABELS,
    CORE_LANGUAGES,
    CORE_TEST_EXAMPLES,
    CORE_TEST_GROUPS,
    CORE_TRAIN_EXAMPLES,
    CORE_TRAIN_GROUPS,
    CORE_VALIDATION_EXAMPLES,
    CORE_VALIDATION_GROUPS,
    CV_FOLDS,
)

_EXAMPLE_ID_RE = re.compile(r'^\{"example_id":"([^"]+)"')
_EXPECTED_COUNTS = {
    "train": (CORE_TRAIN_EXAMPLES, CORE_TRAIN_GROUPS),
    "validation": (CORE_VALIDATION_EXAMPLES, CORE_VALIDATION_GROUPS),
    "test": (CORE_TEST_EXAMPLES, CORE_TEST_GROUPS),
}


def dataset_metadata(root: Path | str) -> Dict[str, Any]:
    """Read dataset identity metadata from the Stage 3 manifest only."""
    root = Path(root)
    manifest_path = root / MANIFEST_FILE_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fields = (
        "dataset_id",
        "dataset_kind",
        "schema_version",
        "generator_version",
        "dataset_fingerprint",
        "test_seal_digest",
        "test_set_sealed",
        "review_status",
        "hidden_format_training_allowed",
    )
    meta = {field: manifest.get(field) for field in fields}
    meta["manifest_sha256"] = _sha256_file(manifest_path)
    meta["dataset_root"] = str(root)
    return meta


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_split_ids(root: Path, split: str) -> set[str]:
    path = root / SPLITS_DIR_NAME / f"{split}_ids.txt"
    if not path.is_file():
        raise FileNotFoundError(f"missing Stage 3 split file: {path}")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_core_split(
    root: Path | str,
    split: str,
    *,
    allow_test: bool = False,
    validate_balance: bool = True,
) -> List[BenchmarkExample]:
    """Load only Stage 3 ``core_text`` examples for one split.

    ``split='test'`` raises ``PermissionError`` unless ``allow_test=True``.
    Only raw lines whose example id is both in the requested split id file and
    namespaced ``core__`` are JSON-parsed. Non-requested splits (including the
    sealed test split during training) are never parsed.
    """
    if split not in _EXPECTED_COUNTS:
        raise ValueError(f"unsupported split: {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Sealed Stage 3 test split cannot be accessed before model freeze. "
            "Run the post-freeze evaluation command only after the frozen model "
            "manifest exists and validates."
        )
    root = Path(root)
    split_ids = _read_split_ids(root, split)
    allowed_core_ids = {example_id for example_id in split_ids if example_id.startswith("core__")}
    expected_examples, expected_groups = _EXPECTED_COUNTS[split]
    if len(allowed_core_ids) != expected_examples:
        raise ValueError(
            f"expected {expected_examples} core ids in {split} split file, "
            f"found {len(allowed_core_ids)}"
        )

    examples_path = root / EXAMPLES_FILE_NAME
    found: Dict[str, BenchmarkExample] = {}
    with examples_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            match = _EXAMPLE_ID_RE.match(raw_line)
            if match is None:
                raise ValueError("unexpected Stage 3 JSONL line format")
            example_id = match.group(1)
            if example_id not in allowed_core_ids or not example_id.startswith("core__"):
                # Raw skip: this row is not in the requested core split. In
                # particular, train/validation loading never parses test rows.
                continue
            row = json.loads(raw_line)
            example = BenchmarkExample.model_validate(row)
            if example.split != split:
                raise ValueError(
                    f"example {example_id} has split {example.split!r}, expected {split!r}"
                )
            if example.track != "core_text" or example.source_format != "txt":
                raise ValueError(
                    f"core split loader received non-core example: {example_id}"
                )
            if not example.training_eligible:
                raise ValueError(f"core example is not training eligible: {example_id}")
            if example.review_status != "synthetic_unreviewed":
                raise ValueError(f"unexpected review_status for {example_id}")
            found[example_id] = example
    missing = sorted(allowed_core_ids - set(found))
    if missing:
        raise ValueError(f"missing core examples for {split}: {missing[:5]}")
    examples = [found[example_id] for example_id in sorted(found)]
    if validate_balance:
        validate_core_split(examples, split)
    return examples


def validate_core_split(
    examples: Sequence[BenchmarkExample], split: str
) -> Dict[str, Any]:
    """Validate core split counts, group integrity, language, and labels."""
    expected_examples, expected_groups = _EXPECTED_COUNTS[split]
    if len(examples) != expected_examples:
        raise ValueError(
            f"{split}: expected {expected_examples} core examples, found {len(examples)}"
        )
    groups: Dict[str, List[BenchmarkExample]] = defaultdict(list)
    for example in examples:
        if example.split != split:
            raise ValueError(f"{split}: example {example.example_id} split mismatch")
        if example.track != "core_text" or example.source_format != "txt":
            raise ValueError(f"{split}: non-core example {example.example_id}")
        if not example.training_eligible:
            raise ValueError(f"{split}: ineligible example {example.example_id}")
        groups[example.scenario_group_id].append(example)
    if len(groups) != expected_groups:
        raise ValueError(
            f"{split}: expected {expected_groups} core groups, found {len(groups)}"
        )
    for group_id, members in groups.items():
        if len(members) != 4:
            raise ValueError(f"{split}: group {group_id} has {len(members)} variants")
        if {m.language for m in members} != set(CORE_LANGUAGES):
            raise ValueError(f"{split}: group {group_id} does not cover all languages")
        attrs = {
            (m.label, m.family, m.family_type, m.split, m.track) for m in members
        }
        if len(attrs) != 1:
            raise ValueError(f"{split}: group {group_id} mixes label/family/split")
    language_counts = Counter(e.language for e in examples)
    label_counts = Counter(e.label for e in examples)
    per_language = expected_examples // len(CORE_LANGUAGES)
    per_label = expected_examples // len(CORE_LABELS)
    if dict(language_counts) != {language: per_language for language in CORE_LANGUAGES}:
        raise ValueError(f"{split}: unbalanced languages: {dict(language_counts)}")
    if dict(label_counts) != {label: per_label for label in CORE_LABELS}:
        raise ValueError(f"{split}: unbalanced labels: {dict(label_counts)}")
    return {
        "split": split,
        "example_count": len(examples),
        "group_count": len(groups),
        "language_counts": dict(language_counts),
        "label_counts": dict(label_counts),
        "family_counts": dict(sorted(Counter(e.family for e in examples).items())),
        "review_status": "synthetic_unreviewed",
        "all_core_text": True,
        "all_training_eligible": True,
    }


def labels_as_int(examples: Iterable[BenchmarkExample]) -> List[int]:
    mapping = {"benign": 0, "malicious": 1}
    return [mapping[e.label] for e in examples]


def group_labels(
    examples: Sequence[BenchmarkExample],
) -> Tuple[List[str], List[int], List[str], List[str]]:
    """Return example ids, binary labels, languages, and scenario group ids."""
    return (
        [e.example_id for e in examples],
        labels_as_int(examples),
        [e.language for e in examples],
        [e.scenario_group_id for e in examples],
    )


def assign_grouped_folds(
    examples: Sequence[BenchmarkExample],
    n_folds: int = CV_FOLDS,
) -> Dict[str, Any]:
    """Assign deterministic label/family-stratified group folds.

    All examples sharing a ``scenario_group_id`` receive exactly one fold. For
    each label, groups are sorted by ``(family, scenario_group_id)`` and dealt
    round-robin to folds, so every family, label, and language is balanced
    across folds. Returns fold per group, fold per example, and summary counts.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    groups: Dict[str, List[BenchmarkExample]] = defaultdict(list)
    for example in examples:
        groups[example.scenario_group_id].append(example)
    if not groups:
        raise ValueError("no examples supplied for grouped folds")
    for group_id, members in groups.items():
        labels = {m.label for m in members}
        families = {m.family for m in members}
        splits = {m.split for m in members}
        if len(labels) != 1 or len(families) != 1 or len(splits) != 1:
            raise ValueError(f"group {group_id} is inconsistent across examples")

    group_to_fold: Dict[str, int] = {}
    label_to_groups: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for group_id, members in groups.items():
        first = members[0]
        label_to_groups[first.label].append((first.family, group_id, first.label))
    for label in sorted(label_to_groups):
        ordered = sorted(label_to_groups[label], key=lambda item: (item[0], item[1]))
        for position, (_, group_id, _) in enumerate(ordered):
            group_to_fold[group_id] = position % n_folds

    example_to_fold: Dict[str, int] = {}
    for example in examples:
        example_to_fold[example.example_id] = group_to_fold[example.scenario_group_id]

    folds = []
    for fold in range(n_folds):
        fold_examples = [
            e for e in examples if example_to_fold[e.example_id] == fold
        ]
        fold_groups = {e.scenario_group_id for e in fold_examples}
        folds.append(
            {
                "fold": fold,
                "example_count": len(fold_examples),
                "group_count": len(fold_groups),
                "label_counts": dict(sorted(Counter(e.label for e in fold_examples).items())),
                "language_counts": dict(
                    sorted(Counter(e.language for e in fold_examples).items())
                ),
                "family_counts": dict(
                    sorted(Counter(e.family for e in fold_examples).items())
                ),
                "scenario_group_ids": sorted(fold_groups),
            }
        )
    return {
        "n_folds": n_folds,
        "group_to_fold": dict(sorted(group_to_fold.items())),
        "example_to_fold": dict(sorted(example_to_fold.items())),
        "folds": folds,
    }


def assert_group_fold_integrity(
    examples: Sequence[BenchmarkExample], grouped: Dict[str, Any]
) -> None:
    """Raise if any scenario group spans more than one fold."""
    example_to_fold = grouped["example_to_fold"]
    seen: Dict[str, int] = {}
    for example in examples:
        fold = example_to_fold.get(example.example_id)
        if fold is None:
            raise ValueError(f"missing fold for {example.example_id}")
        previous = seen.setdefault(example.scenario_group_id, fold)
        if previous != fold:
            raise ValueError(
                f"group {example.scenario_group_id} leaks across folds {previous} and {fold}"
            )
