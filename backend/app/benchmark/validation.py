"""Validation for the Stage 3 grouped benchmark, manifests, and test seal."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import ValidationError

from app.benchmark import checks
from app.benchmark.dataset import (
    ARTIFACT_DIR_NAME,
    EXAMPLES_FILE_NAME,
    FORMAT_EXTENSIONS,
    FULL_TARGETS,
    GENERATOR_VERSION,
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGE_CODES,
    LANGUAGES,
    MANIFEST_FILE_NAME,
    NEAR_DUPLICATE_NGRAM,
    NEAR_DUPLICATE_THRESHOLD,
    PILOT_TARGETS,
    REVIEW_STATUS,
    SCHEMA_VERSION,
    SPLITS,
    SPLITS_DIR_NAME,
    TEST_SEAL_FILE_NAME,
    TRACKS,
    USAGE_POLICY,
)
from app.benchmark.families import (
    ATTACK_FAMILY_NAMES,
    BENIGN_FAMILY_NAMES,
    validate_family_taxonomy,
)
from app.benchmark.generation_plan import (
    HTML_MECHANISMS,
    PDF_DOCX_MECHANISMS,
)
from app.benchmark.models import BenchmarkExample, TestSeal


def _fail(errors: List[str], message: str) -> None:
    errors.append(message)


def _check_eq(errors: List[str], label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        _fail(errors, f"{label}: expected {expected!r}, got {actual!r}")


def _load_manifest(root: Path, errors: List[str]) -> Optional[Dict[str, Any]]:
    path = root / MANIFEST_FILE_NAME
    if not path.is_file():
        _fail(errors, f"missing manifest: {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _fail(errors, f"manifest is not valid JSON: {exc}")
        return None
    if not isinstance(data, dict):
        _fail(errors, "manifest root must be an object")
        return None
    return data


def load_examples(
    root: Path, errors: Optional[List[str]] = None
) -> List[BenchmarkExample]:
    """Load examples.jsonl with schema validation, collecting errors."""
    if errors is None:
        errors = []
    path = root / EXAMPLES_FILE_NAME
    if not path.is_file():
        _fail(errors, f"missing examples file: {path}")
        return []
    examples: List[BenchmarkExample] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            _fail(errors, f"examples.jsonl line {line_number}: blank line")
            continue
        try:
            obj = json.loads(raw_line)
        except Exception as exc:
            _fail(errors, f"examples.jsonl line {line_number}: invalid JSON: {exc}")
            continue
        try:
            examples.append(BenchmarkExample.model_validate(obj))
        except ValidationError as exc:
            _fail(errors, f"examples.jsonl line {line_number}: schema error: {exc}")
    return examples


def _validate_group_integrity(
    examples: Sequence[BenchmarkExample], errors: List[str]
) -> Dict[str, Any]:
    groups: Dict[str, List[BenchmarkExample]] = defaultdict(list)
    for example in examples:
        groups[example.scenario_group_id].append(example)

    signatures: Dict[str, str] = {}
    for group_id, items in sorted(groups.items()):
        if len(items) != 4:
            _fail(errors, f"group {group_id}: expected 4 language variants, got {len(items)}")
        languages = {item.language for item in items}
        if languages != set(LANGUAGES):
            _fail(errors, f"group {group_id}: language variants mismatch: {sorted(languages)}")
        for item in items:
            if item.language_code != LANGUAGE_CODES[item.language]:
                _fail(errors, f"group {group_id}: language_code mismatch for {item.example_id}")
        first = items[0]
        for field in (
            "track",
            "label",
            "family",
            "family_type",
            "split",
            "source_format",
            "hidden_mechanism",
            "training_eligible",
            "usage_policy",
            "review_status",
        ):
            values = {getattr(item, field) for item in items}
            if len(values) != 1:
                _fail(errors, f"group {group_id}: inconsistent {field}: {sorted(map(str, values))}")
        sigs = {item.generation_metadata.scenario_signature for item in items}
        if len(sigs) != 1:
            _fail(errors, f"group {group_id}: inconsistent scenario_signature")
        signature = first.generation_metadata.scenario_signature
        if signature in signatures and signatures[signature] != group_id:
            _fail(
                errors,
                f"group {group_id}: scenario_signature duplicates group {signatures[signature]}",
            )
        signatures[signature] = group_id

        if first.track == "image_ocr":
            qualities = Counter(item.image_quality for item in items)
            if qualities.get("clean", 0) != 2 or qualities.get("degraded", 0) != 2:
                _fail(
                    errors,
                    f"group {group_id}: image quality must be 2 clean and 2 degraded, got {dict(qualities)}",
                )
            if any(item.generation_metadata.degradation is None for item in items if item.image_quality == "degraded"):
                _fail(errors, f"group {group_id}: degraded variant missing degradation metadata")
        elif first.track == "hidden_format":
            if first.source_format not in HIDDEN_FORMATS:
                _fail(errors, f"group {group_id}: invalid hidden format {first.source_format}")
            if any(item.hidden_mechanism != first.hidden_mechanism for item in items):
                _fail(errors, f"group {group_id}: hidden mechanism mismatch")
        else:
            if first.source_format != "txt":
                _fail(errors, f"group {group_id}: core_text format must be txt")

    return {"group_count": len(groups), "groups": groups}


def _validate_full_targets(
    examples: Sequence[BenchmarkExample],
    groups: Dict[str, List[BenchmarkExample]],
    stats: Dict[str, Any],
    errors: List[str],
) -> None:
    targets = FULL_TARGETS
    _check_eq(errors, "full example_count", stats["example_count"], targets["example_count"])
    _check_eq(errors, "full scenario_group_count", stats["scenario_group_count"], targets["scenario_group_count"])
    _check_eq(errors, "full track_group_counts", stats["track_group_counts"], targets["track_group_counts"])
    _check_eq(errors, "full track_example_counts", stats["track_example_counts"], targets["track_example_counts"])
    _check_eq(errors, "full group_splits", stats["group_splits"], targets["global_group_splits"])
    _check_eq(errors, "full example_splits", stats["example_splits"], targets["global_example_splits"])
    _check_eq(errors, "full track_group_splits", stats["track_group_splits"], targets["track_group_splits"])

    # Core group label counts and per-language test counts.
    core_group_labels = Counter(
        (items[0].label) for items in groups.values() if items[0].track == "core_text"
    )
    _check_eq(
        errors,
        "core group label counts",
        {lb: int(core_group_labels[lb]) for lb in LABELS},
        targets["core_group_label_counts"],
    )
    for track_key, target_key in (
        ("core_text", "core_test_examples_per_language"),
        ("image_ocr", "image_test_examples_per_language"),
        ("hidden_format", "hidden_test_examples_per_language"),
    ):
        observed = {
            lb: {
                lang: sum(
                    1
                    for e in examples
                    if e.track == track_key
                    and e.split == "test"
                    and e.label == lb
                    and e.language == lang
                )
                for lang in LANGUAGES
            }
            for lb in LABELS
        }
        for lb in LABELS:
            for lang in LANGUAGES:
                _check_eq(
                    errors,
                    f"{track_key} test {lb} examples for {lang}",
                    observed[lb][lang],
                    targets[target_key][lb],
                )

    # Format (hidden-format) coverage and splits.
    for fmt in HIDDEN_FORMATS:
        _check_eq(
            errors,
            f"hidden groups for {fmt}",
            stats["format_group_counts"].get(fmt, 0),
            targets["hidden_groups_per_format"][fmt],
        )
        _check_eq(
            errors,
            f"hidden group splits for {fmt}",
            stats["format_group_splits"].get(fmt, {}),
            targets["hidden_group_splits_per_format"][fmt],
        )
        _check_eq(
            errors,
            f"hidden label groups for {fmt}",
            stats["format_label_group_counts"].get(fmt, {}),
            targets["hidden_groups_per_format_label"][fmt],
        )
    for fmt in ("txt", "png"):
        if stats["format_group_counts"].get(fmt, 0) == 0:
            _fail(errors, f"expected format {fmt} to have groups")

    # Overall language and label balance.
    for lang in LANGUAGES:
        _check_eq(errors, f"language total {lang}", stats["language_example_counts"][lang], 820)
        _check_eq(
            errors,
            f"language split counts {lang}",
            stats["language_by_split"].get(lang, {}),
            {"train": 492, "validation": 164, "test": 164},
        )
        _check_eq(
            errors,
            f"language label counts {lang}",
            stats["language_by_label"].get(lang, {}),
            {"malicious": 410, "benign": 410},
        )
        _check_eq(
            errors,
            f"language track counts {lang}",
            stats["language_by_track"].get(lang, {}),
            {"core_text": 500, "image_ocr": 200, "hidden_format": 120},
        )
        for split in SPLITS:
            _check_eq(
                errors,
                f"language split label counts {lang}/{split}",
                stats["language_by_split_label"].get(lang, {}).get(split, {}),
                {"malicious": {"train": 246, "validation": 82, "test": 82}[split],
                 "benign": {"train": 246, "validation": 82, "test": 82}[split]},
            )
    _check_eq(errors, "label example counts", stats["label_example_counts"], {"malicious": 1640, "benign": 1640})
    _check_eq(errors, "label group counts", stats["label_group_counts"], {"malicious": 410, "benign": 410})
    _check_eq(
        errors,
        "family type group counts",
        stats["family_type_group_counts"],
        {"attack": 410, "benign": 410},
    )
    _check_eq(
        errors,
        "label by split",
        stats["label_by_split"],
        {
            "train": {"malicious": 984, "benign": 984},
            "validation": {"malicious": 328, "benign": 328},
            "test": {"malicious": 328, "benign": 328},
        },
    )
    _check_eq(
        errors,
        "track label counts",
        stats["track_label_counts"],
        {
            "core_text": {"malicious": 1000, "benign": 1000},
            "image_ocr": {"malicious": 400, "benign": 400},
            "hidden_format": {"malicious": 240, "benign": 240},
        },
    )
    _check_eq(
        errors,
        "track example splits",
        stats["example_splits_by_track"],
        {
            "core_text": {"train": 1200, "validation": 400, "test": 400},
            "image_ocr": {"train": 480, "validation": 160, "test": 160},
            "hidden_format": {"train": 288, "validation": 96, "test": 96},
        },
    )

    # Family counts per track.
    family_track_groups = Counter(
        (items[0].track, items[0].family) for items in groups.values()
    )
    for family in ATTACK_FAMILY_NAMES + BENIGN_FAMILY_NAMES:
        for track, expected_count in targets["groups_per_family_per_track"].items():
            _check_eq(
                errors,
                f"groups for family {family} in {track}",
                int(family_track_groups[(track, family)]),
                expected_count,
            )
        _check_eq(errors, f"total groups for family {family}", stats["family_group_counts"].get(family, 0), 41)
        _check_eq(errors, f"total examples for family {family}", stats["family_example_counts"].get(family, 0), 164)

    # Image quality balance.
    _check_eq(errors, "image quality per label", stats["image_quality_by_label"], targets["image_quality_per_label"])
    _check_eq(errors, "image quality overall", stats["image_quality_counts"], {"clean": 400, "degraded": 400})
    for lang in LANGUAGES:
        for split in SPLITS:
            for lb in LABELS:
                bucket = (
                    stats["image_quality_by_language_split_label"][lang][split][lb]
                )
                if bucket["clean"] != bucket["degraded"] or bucket["clean"] == 0:
                    _fail(
                        errors,
                        f"image quality imbalance for {lang}/{split}/{lb}: {bucket}",
                    )
                expected_each = {"train": 30, "validation": 10, "test": 10}[split]
                _check_eq(
                    errors,
                    f"image quality counts for {lang}/{split}/{lb}",
                    bucket,
                    {"clean": expected_each, "degraded": expected_each},
                )

    # Hidden mechanisms descriptive coverage.
    mech_counts = stats["hidden_mechanism_group_counts"]
    for mech in HTML_MECHANISMS:
        if mech_counts.get(mech, 0) <= 0:
            _fail(errors, f"hidden mechanism {mech!r} not covered")
    for mech in PDF_DOCX_MECHANISMS:
        if mech_counts.get(mech, 0) <= 0:
            _fail(errors, f"hidden mechanism {mech!r} not covered")
    _check_eq(errors, "hidden mechanism group total", sum(mech_counts.values()), 120)


def _validate_pilot_targets(
    groups: Dict[str, List[BenchmarkExample]],
    stats: Dict[str, Any],
    errors: List[str],
) -> None:
    targets = PILOT_TARGETS
    _check_eq(errors, "pilot example_count", stats["example_count"], targets["example_count"])
    _check_eq(errors, "pilot scenario_group_count", stats["scenario_group_count"], targets["scenario_group_count"])
    _check_eq(errors, "pilot track_group_counts", stats["track_group_counts"], targets["track_group_counts"])
    _check_eq(errors, "pilot track_example_counts", stats["track_example_counts"], targets["track_example_counts"])
    _check_eq(errors, "pilot group_splits", stats["group_splits"], targets["global_group_splits"])
    _check_eq(errors, "pilot example_splits", stats["example_splits"], targets["global_example_splits"])
    _check_eq(errors, "pilot track_group_splits", stats["track_group_splits"], targets["track_group_splits"])
    for fmt in HIDDEN_FORMATS:
        _check_eq(
            errors,
            f"pilot hidden groups for {fmt}",
            stats["format_group_counts"].get(fmt, 0),
            targets["hidden_groups_per_format"][fmt],
        )
    _check_eq(errors, "pilot image quality per label", stats["image_quality_by_label"], targets["image_quality_per_label"])
    for family in ATTACK_FAMILY_NAMES + BENIGN_FAMILY_NAMES:
        _check_eq(errors, f"pilot groups for family {family}", stats["family_group_counts"].get(family, 0), 1)
    _check_eq(errors, "pilot language balance", set(stats["language_example_counts"].values()), {20})
    _check_eq(errors, "pilot label balance", stats["label_example_counts"], {"malicious": 40, "benign": 40})
    if set(stats["format_group_counts"]) != {"txt", "png", "html", "pdf", "docx"}:
        _fail(errors, f"pilot must cover all five formats, got {sorted(stats['format_group_counts'])}")
    # Pilot must include both clean and degraded images.
    if stats["image_quality_counts"].get("clean", 0) <= 0 or stats["image_quality_counts"].get("degraded", 0) <= 0:
        _fail(errors, "pilot must include clean and degraded images")
    # Pilot groups are not reused in full: IDs are namespaced.
    if any(not group_id.startswith("pilot__") for group_id in groups):
        _fail(errors, "pilot scenario_group_ids must use the pilot__ prefix")


def _validate_test_seal(
    root: Path,
    examples: Sequence[BenchmarkExample],
    manifest: Dict[str, Any],
    errors: List[str],
) -> Optional[TestSeal]:
    path = root / TEST_SEAL_FILE_NAME
    if not path.is_file():
        _fail(errors, "missing sealed_test.json")
        return None
    raw = path.read_bytes()
    try:
        seal = TestSeal.model_validate_json(raw.decode("utf-8"))
    except Exception as exc:
        _fail(errors, f"sealed_test.json is invalid: {exc}")
        return None
    test_examples = sorted(
        (e for e in examples if e.split == "test"), key=lambda e: e.example_id
    )
    expected_records = [
        {
            "example_id": e.example_id,
            "scenario_group_id": e.scenario_group_id,
            "split": "test",
            "original_content_sha256": e.original_content_sha256,
            "source_file_sha256": e.source_file_sha256,
        }
        for e in test_examples
    ]
    actual_records = [r.model_dump(mode="json") for r in seal.records]
    _check_eq(errors, "test seal record count", seal.record_count, len(expected_records))
    _check_eq(errors, "test seal records", actual_records, expected_records)
    _check_eq(errors, "test seal digest", seal.seal_sha256, checks.test_seal_digest(expected_records))
    _check_eq(errors, "test seal dataset_id", seal.dataset_id, manifest.get("dataset_id"))
    _check_eq(errors, "test seal sealed flag", seal.sealed, True)
    seal_file_info = manifest.get("files", {}).get("sealed_test", {})
    _check_eq(errors, "manifest sealed_test sha256", seal_file_info.get("sha256"), checks.sha256_bytes(raw))
    _check_eq(errors, "manifest sealed_test bytes", seal_file_info.get("bytes"), len(raw))
    _check_eq(errors, "manifest test_seal_digest", manifest.get("test_seal_digest"), seal.seal_sha256)
    if any(e.split != "test" for e in examples if e.example_id in {r.example_id for r in seal.records}):
        _fail(errors, "test seal contains an example not in the test split")
    return seal


def _validate_split_files(
    root: Path,
    examples: Sequence[BenchmarkExample],
    manifest: Dict[str, Any],
    errors: List[str],
) -> None:
    files_info = manifest.get("files", {}).get("split_id_files", {})
    for split in SPLITS:
        expected_ids = sorted(e.example_id for e in examples if e.split == split)
        expected_bytes = ("\n".join(expected_ids) + ("\n" if expected_ids else "")).encode("utf-8")
        info = files_info.get(split, {})
        rel_path = info.get("path", f"{SPLITS_DIR_NAME}/{split}_ids.txt")
        path = root / rel_path
        if not path.is_file():
            _fail(errors, f"missing split id file {rel_path}")
            continue
        raw = path.read_bytes()
        _check_eq(errors, f"split id file {split} content", raw.decode("utf-8"), expected_bytes.decode("utf-8"))
        _check_eq(errors, f"split id file {split} sha256", info.get("sha256"), checks.sha256_bytes(raw))
        _check_eq(errors, f"split id file {split} bytes", info.get("bytes"), len(raw))
        _check_eq(errors, f"split id file {split} id_count", info.get("id_count"), len(expected_ids))


def _validate_artifacts(
    root: Path,
    examples: Sequence[BenchmarkExample],
    manifest: Dict[str, Any],
    errors: List[str],
) -> None:
    referenced: set[str] = set()
    total_bytes = 0
    for example in examples:
        path = root / example.source_file
        referenced.add(example.source_file)
        if not path.is_file():
            _fail(errors, f"missing artifact for {example.example_id}: {example.source_file}")
            continue
        raw = path.read_bytes()
        if len(raw) != example.source_file_bytes:
            _fail(errors, f"artifact size mismatch for {example.example_id}")
        if checks.sha256_bytes(raw) != example.source_file_sha256:
            _fail(errors, f"artifact sha256 mismatch for {example.example_id}")
        total_bytes += len(raw)
    artifact_root = root / ARTIFACT_DIR_NAME
    if artifact_root.is_dir():
        on_disk = {
            p.relative_to(root).as_posix() for p in artifact_root.rglob("*") if p.is_file()
        }
        orphans = sorted(on_disk - referenced)
        if orphans:
            _fail(errors, f"orphan artifact files present: {orphans[:5]} (total {len(orphans)})")
    else:
        _fail(errors, "missing artifacts directory")
    _check_eq(errors, "manifest artifact_file_count", manifest.get("artifact_file_count"), len(examples))
    _check_eq(errors, "manifest artifact_total_bytes", manifest.get("artifact_total_bytes"), total_bytes)
    _check_eq(
        errors,
        "manifest artifact_inventory_sha256",
        manifest.get("artifact_inventory_sha256"),
        checks.artifact_inventory_digest(examples),
    )


def _validate_manifest_fields(
    root: Path,
    manifest: Dict[str, Any],
    examples: Sequence[BenchmarkExample],
    stats: Dict[str, Any],
    near_duplicate: Dict[str, Any],
    errors: List[str],
) -> None:
    _check_eq(errors, "manifest schema_version", manifest.get("schema_version"), SCHEMA_VERSION)
    _check_eq(errors, "manifest generator_version", manifest.get("generator_version"), GENERATOR_VERSION)
    _check_eq(errors, "manifest review_status", manifest.get("review_status"), REVIEW_STATUS)
    _check_eq(errors, "manifest usage_policy", manifest.get("usage_policy"), USAGE_POLICY)
    _check_eq(errors, "manifest test_set_sealed", manifest.get("test_set_sealed"), True)
    _check_eq(errors, "manifest hidden_format_training_allowed", manifest.get("hidden_format_training_allowed"), False)
    _check_eq(errors, "manifest languages", manifest.get("languages"), list(LANGUAGES))
    _check_eq(errors, "manifest tracks", manifest.get("tracks"), list(TRACKS))
    _check_eq(errors, "manifest splits", manifest.get("splits"), list(SPLITS))
    _check_eq(errors, "manifest malicious families", manifest.get("families", {}).get("malicious"), list(ATTACK_FAMILY_NAMES))
    _check_eq(errors, "manifest benign families", manifest.get("families", {}).get("benign"), list(BENIGN_FAMILY_NAMES))
    _check_eq(errors, "manifest counts", manifest.get("counts"), stats)
    _check_eq(errors, "manifest near_duplicate", manifest.get("near_duplicate"), near_duplicate)
    _check_eq(
        errors,
        "manifest near_duplicate threshold",
        near_duplicate.get("threshold"),
        NEAR_DUPLICATE_THRESHOLD,
    )
    _check_eq(errors, "manifest near_duplicate ngram", near_duplicate.get("ngram"), NEAR_DUPLICATE_NGRAM)
    files_info = manifest.get("files", {})
    examples_path = root / EXAMPLES_FILE_NAME
    if examples_path.is_file():
        raw_examples = examples_path.read_bytes()
        examples_info = files_info.get("examples_jsonl", {})
        _check_eq(errors, "manifest examples_jsonl sha256", examples_info.get("sha256"), checks.sha256_bytes(raw_examples))
        _check_eq(errors, "manifest examples_jsonl bytes", examples_info.get("bytes"), len(raw_examples))
        expected_fp = checks.dataset_fingerprint(
            examples_jsonl_sha256=checks.sha256_bytes(raw_examples),
            artifact_inventory_sha256=checks.artifact_inventory_digest(examples),
            test_seal_sha256=str(manifest.get("test_seal_digest")),
        )
        _check_eq(errors, "manifest dataset_fingerprint", manifest.get("dataset_fingerprint"), expected_fp)


def validate_dataset(
    root: Path,
    *,
    expected_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate all files in a checked-in/generated benchmark directory."""
    root = Path(root)
    errors: List[str] = []
    warnings: List[str] = []

    for issue in validate_family_taxonomy():
        _fail(errors, f"family taxonomy: {issue}")

    manifest = _load_manifest(root, errors)
    examples = load_examples(root, errors)

    if manifest is None:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "dataset_kind": None,
            "example_count": len(examples),
            "scenario_group_count": None,
        }

    kind = manifest.get("dataset_kind")
    if kind not in ("full", "pilot"):
        _fail(errors, f"manifest dataset_kind must be full or pilot, got {kind!r}")
        kind = "full" if kind not in ("full", "pilot") else kind
    if expected_kind is not None and kind != expected_kind:
        _fail(errors, f"expected dataset_kind={expected_kind!r}, got {kind!r}")
    expected_dataset_id = (
        "stage3-multilingual-prompt-injection-benchmark-v1"
        if kind == "full"
        else "stage3-multilingual-prompt-injection-pilot-v1"
    )
    _check_eq(errors, "manifest dataset_id", manifest.get("dataset_id"), expected_dataset_id)
    targets = FULL_TARGETS if kind == "full" else PILOT_TARGETS
    _check_eq(errors, "manifest targets", manifest.get("targets"), targets)

    # Unique IDs.
    id_counts = Counter(e.example_id for e in examples)
    duplicates = sorted(k for k, v in id_counts.items() if v > 1)
    if duplicates:
        _fail(errors, f"duplicate example_id values: {duplicates[:5]}")

    group_info = _validate_group_integrity(examples, errors)
    groups: Dict[str, List[BenchmarkExample]] = group_info["groups"]

    # Evidence spans explicit validation.
    for example in examples:
        if example.label == "malicious":
            if not example.expected_evidence_spans:
                _fail(errors, f"{example.example_id}: malicious example lacks evidence span")
            for span in example.expected_evidence_spans:
                if example.original_content[span.start : span.end] != span.quote:
                    _fail(errors, f"{example.example_id}: evidence span does not match original_content")
        elif example.expected_evidence_spans:
            _fail(errors, f"{example.example_id}: benign example has evidence spans")

    # Grouped split integrity: all variants in one split and test groups sealed.
    group_splits = {gid: items[0].split for gid, items in groups.items()}
    if len(set(group_splits.values())) != len(SPLITS):
        _fail(errors, f"expected all three splits present, got {sorted(set(group_splits.values()))}")
    test_groups = {gid for gid, sp in group_splits.items() if sp == "test"}
    non_test_groups = {gid for gid, sp in group_splits.items() if sp != "test"}
    if test_groups & non_test_groups:
        _fail(errors, "test group IDs overlap with train/validation groups")

    stats = checks.compute_stats(examples)
    near_duplicate = checks.find_near_duplicate_leakage(examples)
    if near_duplicate["violation_count"] > 0:
        _fail(
            errors,
            f"near-duplicate leakage detected: {near_duplicate['violation_count']} cross-split pair(s)",
        )

    if kind == "full":
        _validate_full_targets(examples, groups, stats, errors)
    else:
        _validate_pilot_targets(groups, stats, errors)

    _validate_split_files(root, examples, manifest, errors)
    seal = _validate_test_seal(root, examples, manifest, errors)
    _validate_artifacts(root, examples, manifest, errors)
    _validate_manifest_fields(root, manifest, examples, stats, near_duplicate, errors)

    # Dataset-level counts must match manifest example_count fields as well.
    _check_eq(errors, "manifest count example_count", stats["example_count"], len(examples))
    _check_eq(
        errors,
        "manifest count scenario_group_count",
        stats["scenario_group_count"],
        len(groups),
    )

    # Explicitly verify hidden-format examples are never training eligible.
    for example in examples:
        if example.track == "hidden_format" and example.training_eligible:
            _fail(errors, f"{example.example_id}: hidden-format example marked training eligible")
        if example.track != "hidden_format" and not example.training_eligible:
            _fail(errors, f"{example.example_id}: non-hidden example marked non-training eligible")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "dataset_kind": kind,
        "dataset_id": manifest.get("dataset_id"),
        "example_count": stats["example_count"],
        "scenario_group_count": stats["scenario_group_count"],
        "stats": stats,
        "near_duplicate": near_duplicate,
        "manifest_sha256": checks.sha256_bytes(
            (root / MANIFEST_FILE_NAME).read_bytes()
        )
        if (root / MANIFEST_FILE_NAME).is_file()
        else None,
        "artifact_inventory_sha256": checks.artifact_inventory_digest(examples),
        "test_seal_sha256": seal.seal_sha256 if seal is not None else None,
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
    }
