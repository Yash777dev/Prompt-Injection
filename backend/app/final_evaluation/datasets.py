"""Dataset, seal, leakage, and frozen Stage 4 integrity verification for M6.

All checks here are read-only. The sealed Stage 3 test split is opened only
through ``load_split(..., 'test', unseal_test=True)`` for final evaluation; no
training, threshold selection, or tuning is performed by this package.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.benchmark import checks as benchmark_checks
from app.benchmark.dataset import (
    DEFAULT_FULL_ROOT,
    EXAMPLES_FILE_NAME,
    MANIFEST_FILE_NAME,
    TEST_SEAL_FILE_NAME,
)
from app.benchmark.loader import load_manifest, verify_test_seal
from app.benchmark.models import BenchmarkExample
from app.final_evaluation.fixtures import relative_path_string, sha256_file


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_all_examples(benchmark_root: Path) -> List[BenchmarkExample]:
    path = Path(benchmark_root) / EXAMPLES_FILE_NAME
    examples: List[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    examples.append(BenchmarkExample.model_validate(json.loads(line)))
                except Exception as exc:
                    raise ValueError(
                        f"invalid benchmark example at line {line_number}: {exc}"
                    ) from exc
    return examples


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sealed_test_integrity(
    benchmark_root: Path,
    examples: List[BenchmarkExample],
    manifest: Dict[str, Any],
    seal_summary: Dict[str, Any],
) -> Dict[str, Any]:
    seal_path = Path(benchmark_root) / TEST_SEAL_FILE_NAME
    seal = _load_json(seal_path)
    records = seal.get("records", [])
    records_by_id = {record["example_id"]: record for record in records}
    test_examples = [example for example in examples if example.split == "test"]
    dev_groups = {
        example.scenario_group_id for example in examples if example.split != "test"
    }
    test_groups = {example.scenario_group_id for example in test_examples}

    mismatches: List[Dict[str, Any]] = []
    if len(records) != len(test_examples):
        mismatches.append(
            {
                "kind": "seal_test_count_mismatch",
                "seal_records": len(records),
                "test_examples": len(test_examples),
            }
        )
    checked_artifacts = 0
    verified_artifacts = 0
    for example in test_examples:
        record = records_by_id.get(example.example_id)
        if record is None:
            mismatches.append(
                {"kind": "missing_seal_record", "example_id": example.example_id}
            )
        else:
            if record.get("split") != "test":
                mismatches.append(
                    {
                        "kind": "seal_split_mismatch",
                        "example_id": example.example_id,
                        "seal_split": record.get("split"),
                    }
                )
            if record.get("scenario_group_id") != example.scenario_group_id:
                mismatches.append(
                    {
                        "kind": "seal_group_mismatch",
                        "example_id": example.example_id,
                    }
                )
            if record.get("source_file_sha256") != example.source_file_sha256:
                mismatches.append(
                    {
                        "kind": "seal_source_hash_mismatch",
                        "example_id": example.example_id,
                    }
                )
            if record.get("original_content_sha256") != example.original_content_sha256:
                mismatches.append(
                    {
                        "kind": "seal_original_hash_mismatch",
                        "example_id": example.example_id,
                    }
                )
        if sha256_text(example.original_content) != example.original_content_sha256:
            mismatches.append(
                {
                    "kind": "example_original_content_hash_mismatch",
                    "example_id": example.example_id,
                }
            )
        artifact_path = Path(benchmark_root) / example.source_file
        checked_artifacts += 1
        if not artifact_path.is_file():
            mismatches.append(
                {
                    "kind": "missing_source_artifact",
                    "example_id": example.example_id,
                    "source_file": example.source_file,
                }
            )
            continue
        data = artifact_path.read_bytes()
        if len(data) != example.source_file_bytes:
            mismatches.append(
                {
                    "kind": "source_artifact_size_mismatch",
                    "example_id": example.example_id,
                }
            )
        if hashlib.sha256(data).hexdigest() != example.source_file_sha256:
            mismatches.append(
                {
                    "kind": "source_artifact_hash_mismatch",
                    "example_id": example.example_id,
                }
            )
        else:
            verified_artifacts += 1

    group_overlap = sorted(test_groups & dev_groups)
    if group_overlap:
        mismatches.append(
            {
                "kind": "scenario_group_leakage_between_test_and_dev",
                "groups": group_overlap[:20],
                "count": len(group_overlap),
            }
        )
    seal_ids = set(records_by_id)
    test_ids = {example.example_id for example in test_examples}
    if seal_ids != test_ids:
        mismatches.append(
            {
                "kind": "seal_example_id_set_mismatch",
                "missing_from_test": sorted(seal_ids - test_ids)[:20],
                "missing_from_seal": sorted(test_ids - seal_ids)[:20],
            }
        )

    near_duplicate = manifest.get("near_duplicate", {}) or {}
    violation_count = near_duplicate.get("violation_count")
    if violation_count is None:
        by_language = near_duplicate.get("by_language", {}) or {}
        violation_count = sum(
            int(bucket.get("violation_count", 0))
            for bucket in by_language.values()
            if isinstance(bucket, dict)
        )
    if int(violation_count or 0) != 0:
        mismatches.append(
            {
                "kind": "near_duplicate_cross_split_violations",
                "violation_count": int(violation_count),
            }
        )

    return {
        "seal": seal_summary,
        "sealed_test": seal.get("sealed") is True,
        "test_example_count": len(test_examples),
        "seal_record_count": len(records),
        "records_checked": len(test_examples),
        "source_artifacts_checked": checked_artifacts,
        "source_artifacts_verified": verified_artifacts,
        "original_content_hashes_verified": len(test_examples)
        - sum(
            1
            for mismatch in mismatches
            if mismatch.get("kind") == "example_original_content_hash_mismatch"
        ),
        "test_scenario_group_count": len(test_groups),
        "dev_scenario_group_count": len(dev_groups),
        "scenario_group_overlap_count": len(group_overlap),
        "test_vs_development_grouped_split_rule": "disjoint scenario_group_id sets",
        "near_duplicate_violation_count": int(violation_count or 0),
        "near_duplicate_detail": {
            "ngram": near_duplicate.get("ngram"),
            "threshold": near_duplicate.get("threshold"),
            "pairs_checked": near_duplicate.get("pairs_checked"),
            "max_cross_split_similarity": near_duplicate.get(
                "max_cross_split_similarity"
            ),
        },
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:50],
        "verified": len(mismatches) == 0,
    }


def _stage4_integrity(model_root: Path) -> Dict[str, Any]:
    model_root = Path(model_root)
    manifest_path = model_root / "model_manifest.json"
    report_path = model_root / "reports" / "test_evaluation.json"
    checks: List[Dict[str, Any]] = []
    failures: List[str] = []

    def _check(name: str, expected: Any, actual: Any, detail: Optional[str] = None) -> None:
        matched = expected == actual
        entry: Dict[str, Any] = {
            "check": name,
            "matched": matched,
            "expected": expected,
            "actual": actual,
        }
        if detail:
            entry["detail"] = detail
        checks.append(entry)
        if not matched:
            failures.append(name)

    if not manifest_path.is_file() or not report_path.is_file():
        return {
            "model_root": relative_path_string(model_root),
            "verified": False,
            "failures": ["missing_stage4_manifest_or_report"],
            "checks": checks,
        }

    manifest = _load_json(manifest_path)
    report = _load_json(report_path)
    manifest_sha = sha256_file(manifest_path)

    _check(
        "stage4_manifest_sha256_matches_frozen_report",
        report.get("frozen_manifest_sha256"),
        manifest_sha,
    )
    _check("stage4_frozen_flag_true", True, manifest.get("frozen") is True)
    _check("stage4_report_model_or_thresholds_modified_after_test_false", False, report.get("model_or_thresholds_modified_after_test"))
    _check("stage4_stage_label", "stage4", manifest.get("stage"))

    thresholds = manifest.get("thresholds", {}) or {}
    primary_threshold = thresholds.get("primary_threshold")
    _check(
        "stage4_primary_threshold_matches_report",
        report.get("thresholds_used", {}).get("primary_threshold"),
        primary_threshold,
    )
    _check(
        "stage4_thresholds_not_modified_after_test",
        False,
        thresholds.get("modified_after_test", False),
    )

    dataset = manifest.get("dataset", {}) or {}
    evaluation = manifest.get("evaluation", {}) or {}
    _check(
        "stage4_manifest_dataset_id_matches_report",
        report.get("test_dataset", {}).get("dataset_id"),
        dataset.get("dataset_id"),
    )
    _check(
        "stage4_manifest_dataset_fingerprint_matches_report",
        report.get("test_dataset", {}).get("dataset_fingerprint"),
        dataset.get("dataset_fingerprint"),
    )
    _check(
        "stage4_manifest_test_seal_digest_matches_report",
        report.get("test_seal", {}).get("seal_sha256"),
        dataset.get("test_seal_digest"),
    )
    _check(
        "stage4_manifest_evaluation_test_split_not_opened_before_freeze",
        False,
        evaluation.get("test_split_opened_before_freeze"),
    )

    artifact_specs = [
        (
            "stage4_classifier_sha256",
            model_root / "artifacts" / "classifier.json",
            (manifest.get("classifier", {}) or {}).get("artifact", {}).get("sha256"),
            report.get("classifier_artifact_sha256"),
        ),
        (
            "stage4_calibrator_sha256",
            model_root / "artifacts" / "calibrator.json",
            (manifest.get("calibrator", {}) or {}).get("artifact", {}).get("sha256"),
            report.get("calibrator_artifact_sha256"),
        ),
        (
            "stage4_test_predictions_sha256",
            model_root / "artifacts" / "test_predictions.jsonl",
            (report.get("predictions_artifact", {}) or {}).get("sha256"),
            (report.get("predictions_artifact", {}) or {}).get("sha256"),
        ),
    ]
    artifact_records: List[Dict[str, Any]] = []
    for name, path, manifest_expected, report_expected in artifact_specs:
        if not path.is_file():
            failures.append(f"{name}_missing_file")
            artifact_records.append(
                {
                    "name": name,
                    "path": relative_path_string(path),
                    "exists": False,
                }
            )
            continue
        actual_sha = sha256_file(path)
        artifact_records.append(
            {
                "name": name,
                "path": relative_path_string(path),
                "exists": True,
                "bytes": path.stat().st_size,
                "sha256": actual_sha,
            }
        )
        if name == "stage4_test_predictions_sha256":
            _check(name, report_expected, actual_sha)
            if manifest_expected is not None:
                _check(f"{name}_manifest", manifest_expected, actual_sha)
        else:
            _check(name, manifest_expected, actual_sha)
            _check(f"{name}_report", report_expected, actual_sha)

    _check(
        "stage4_manifest_review_status_synthetic_unreviewed",
        "synthetic_unreviewed",
        dataset.get("review_status"),
    )
    model = manifest.get("model", {}) or {}
    coarse = manifest.get("selected_config", {}) or {}
    identity = {
        "model_id": model.get("model_id"),
        "model_revision": model.get("model_revision")
        or (model.get("tokenizer") or {}).get("revision"),
        "artifact_key": model.get("selected_artifact_key"),
        "artifact_filename": model.get("selected_artifact"),
        "artifact_sha256": model.get("artifact_sha256"),
        "artifact_bytes": model.get("artifact_bytes"),
        "manifest_sha256": manifest_sha,
        "primary_threshold": primary_threshold,
        "primary_budget": thresholds.get("primary_budget"),
        "threshold_rule": thresholds.get("rule"),
        "selected_on_split": thresholds.get("selected_on_split"),
        "dataset_id": dataset.get("dataset_id"),
        "dataset_fingerprint": dataset.get("dataset_fingerprint"),
        "test_seal_digest": dataset.get("test_seal_digest"),
        "review_status": dataset.get("review_status"),
        "selected_config": coarse,
        "frozen": manifest.get("frozen"),
        "stage": manifest.get("stage"),
        "manifest_path": relative_path_string(manifest_path),
        "report_path": relative_path_string(report_path),
    }
    return {
        "model_root": relative_path_string(model_root),
        "verified": len(failures) == 0,
        "failures": failures,
        "checks": checks,
        "artifact_records": artifact_records,
        "identity": identity,
    }


def _counts_for_examples(examples: List[BenchmarkExample]) -> Dict[str, Any]:
    def _sorted(counter: Counter) -> Dict[str, int]:
        return {key: int(counter[key]) for key in sorted(counter)}

    by_split = Counter(example.split for example in examples)
    by_track = Counter(example.track for example in examples)
    by_track_split: Dict[str, Dict[str, int]] = {}
    for track in sorted(by_track):
        subset = [example for example in examples if example.track == track]
        by_track_split[track] = _sorted(Counter(ex.split for ex in subset))
    test = [example for example in examples if example.split == "test"]
    test_by_track: Dict[str, Any] = {}
    for track in sorted({example.track for example in test}):
        subset = [example for example in test if example.track == track]
        entry: Dict[str, Any] = {
            "n": len(subset),
            "labels": _sorted(Counter(ex.label for ex in subset)),
            "languages": _sorted(Counter(ex.language for ex in subset)),
            "formats": _sorted(Counter(ex.source_format for ex in subset)),
            "families": _sorted(Counter(ex.family for ex in subset)),
            "groups": len({ex.scenario_group_id for ex in subset}),
        }
        if track == "hidden_format":
            entry["hidden_mechanisms"] = _sorted(
                Counter(ex.hidden_mechanism or "unspecified" for ex in subset)
            )
        if track == "image_ocr":
            entry["image_quality"] = _sorted(
                Counter(ex.image_quality or "unspecified" for ex in subset)
            )
        test_by_track[track] = entry
    return {
        "total_examples": len(examples),
        "by_split": _sorted(by_split),
        "by_track": _sorted(by_track),
        "by_track_split": by_track_split,
        "by_label": _sorted(Counter(example.label for example in examples)),
        "by_language": _sorted(Counter(example.language for example in examples)),
        "review_statuses": _sorted(Counter(ex.review_status for ex in examples)),
        "training_eligible_counts": _sorted(
            Counter(str(ex.training_eligible).lower() for ex in examples)
        ),
        "test": {
            "n": len(test),
            "labels": _sorted(Counter(ex.label for ex in test)),
            "languages": _sorted(Counter(ex.language for ex in test)),
            "formats": _sorted(Counter(ex.source_format for ex in test)),
            "groups": len({ex.scenario_group_id for ex in test}),
            "by_track": test_by_track,
        },
    }


def verify_dataset_and_artifacts(
    benchmark_root: Optional[Path] = None,
    model_root: Optional[Path] = None,
) -> Tuple[List[BenchmarkExample], Dict[str, Any]]:
    """Load all benchmark examples and verify dataset/Stage 4 integrity.

    Returns ``(examples, integrity_report)``. ``examples`` includes train,
    validation, and test splits; callers must select test examples explicitly
    for final evaluation only and must never use them for training/tuning.
    """
    benchmark_root = Path(benchmark_root) if benchmark_root is not None else DEFAULT_FULL_ROOT
    model_root = Path(model_root) if model_root is not None else Path(__file__).resolve().parents[3] / "data" / "models" / "stage4"

    manifest = load_manifest(benchmark_root)
    manifest_path = benchmark_root / MANIFEST_FILE_NAME
    examples_path = benchmark_root / EXAMPLES_FILE_NAME
    seal_path = benchmark_root / TEST_SEAL_FILE_NAME

    file_checks: List[Dict[str, Any]] = []
    failures: List[str] = []
    files_manifest = manifest.get("files", {}) or {}
    for key, path in (
        ("examples_jsonl", examples_path),
        ("sealed_test", seal_path),
    ):
        expected = (files_manifest.get(key, {}) or {}).get("sha256")
        actual = sha256_file(path) if path.is_file() else None
        matched = expected == actual and actual is not None
        file_checks.append(
            {
                "key": key,
                "path": relative_path_string(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "matched": matched,
            }
        )
        if not matched:
            failures.append(f"manifest_file_hash_mismatch:{key}")

    seal_summary = verify_test_seal(benchmark_root)
    examples = load_all_examples(benchmark_root)
    counts = _counts_for_examples(examples)

    manifest_counts = manifest.get("counts", {}) or {}
    expected_splits = manifest_counts.get("example_splits", {}) or {}
    split_mismatches = {
        key: {"manifest": expected_splits.get(key), "actual": counts["by_split"].get(key, 0)}
        for key in sorted(set(expected_splits) | set(counts["by_split"]))
        if expected_splits.get(key) != counts["by_split"].get(key, 0)
    }
    if split_mismatches:
        failures.append("example_split_counts_mismatch_manifest")

    sealed_detail = _sealed_test_integrity(benchmark_root, examples, manifest, seal_summary)
    if not sealed_detail["verified"]:
        failures.append("sealed_test_integrity_failed")

    stage4_detail = _stage4_integrity(model_root)
    if not stage4_detail["verified"]:
        failures.append("stage4_frozen_artifact_integrity_failed")

    all_test_review = all(
        example.review_status == "synthetic_unreviewed" for example in examples
    )
    if not all_test_review:
        failures.append("non_synthetic_unreviewed_example_present")
    if manifest.get("test_set_sealed") is not True:
        failures.append("manifest_test_set_not_sealed")
    if manifest.get("review_status") != "synthetic_unreviewed":
        failures.append("manifest_review_status_unexpected")
    if sealed_detail["seal"].get("seal_sha256") != manifest.get("test_seal_digest"):
        failures.append("seal_digest_manifest_mismatch")
    if (
        stage4_detail.get("identity", {}).get("dataset_fingerprint")
        != manifest.get("dataset_fingerprint")
    ):
        failures.append("dataset_fingerprint_stage4_manifest_mismatch")

    report = {
        "dataset_id": manifest.get("dataset_id"),
        "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_path": relative_path_string(manifest_path),
        "review_status": manifest.get("review_status"),
        "review_note": manifest.get("review_note"),
        "usage_policy": manifest.get("usage_policy"),
        "test_set_sealed": manifest.get("test_set_sealed"),
        "hidden_format_training_allowed": manifest.get("hidden_format_training_allowed"),
        "generator_version": manifest.get("generator_version"),
        "counts": counts,
        "manifest_file_checks": file_checks,
        "manifest_split_count_mismatches": split_mismatches,
        "sealed_test_integrity": sealed_detail,
        "stage4_frozen_model": stage4_detail,
        "all_integrity_checks_passed": len(failures) == 0,
        "failures": failures,
        "data_provenance_classification": {
            "sealed_benchmark_test": (
                "Stage 3 machine-generated synthetic_unreviewed benchmark. Not "
                "external or human-reviewed real-world data."
            ),
            "stage4_frozen_model": (
                "Frozen Stage 4 semantic model trained/tuned only on synthetic "
                "core_text train/validation splits; sealed test opened once for "
                "Stage 4 final evaluation and is re-used read-only here for M6 "
                "independent validation without training/tuning."
            ),
            "m6_diagnostic_fixtures": (
                "Hand-authored synthetic_unreviewed fixtures created for M6 "
                "deterministic detector behavior and known-limitation checks; "
                "not external or real-world data."
            ),
        },
    }
    return examples, report


__all__ = [
    "load_all_examples",
    "sha256_text",
    "verify_dataset_and_artifacts",
]
