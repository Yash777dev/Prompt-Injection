"""Stage 5 Milestone 6 integration tests for final evaluation.

Exercises the real runner against the frozen benchmark/model: integrity-only
mode, a full run with missing E5 assets (non-blocking semantic degradation and
skipped real-semantic robustness checks), and a real-E5 full run gated on
``resolve_e5_dir()``. All outputs are written under pytest temp directories.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.final_evaluation.fixtures import (
    CROSS_FIXTURE_FILE,
    CONTEXT_FIXTURE_FILE,
    DEFAULT_FIXTURE_ROOT,
    sha256_file,
)
from app.final_evaluation.reporting import MANIFEST_FILE_NAME
from app.final_evaluation.runner import run_evaluation
from app.runtime.semantic_detector import FROZEN_PRIMARY_THRESHOLD

CONTEXT_FIXTURE_SHA256 = (
    "bc805c4730a9db7aef80923a3dce8ce804bed721bace3b881b8f478dc08a7dc1"
)
CROSS_FIXTURE_SHA256 = (
    "86fc16285c0860cb98778954de3d7e80a372a6c4785166ccef8552d1cfda5bc5"
)
MODEL_ARTIFACT_SHA256 = (
    "4654c156f3e4171abc9c716cdb771bf9116455d15ac1aab364aeeede0e3205b0"
)
MODEL_MANIFEST_SHA256 = (
    "17d43127ea624907f488502ee082476ead28915c72f9c49ff14ff73694b33d0a"
)
MODEL_CLASSIFIER_SHA256 = (
    "80d9dc5d6b47792b7e368474a54c96772ee47ac4fb622f4d7682e713adade79d"
)
MODEL_CALIBRATOR_SHA256 = (
    "4c96d02779b24dbdd1f74bc41a6eb23d26fdec4a9396dfadddb6e480269b28b6"
)

REPORT_NAMES = {
    "ablation.json",
    "artifact_manifest.json",
    "context_fixtures.json",
    "context_trigger_benchmark.json",
    "cross_document_fixtures.json",
    "environment.json",
    "final_evaluation.json",
    "integrity.json",
    "legacy_heuristic.json",
    "robustness.json",
    "semantic.json",
}
PREDICTION_ROW_COUNTS = {
    "legacy_heuristic.jsonl": 656,
    "semantic.jsonl": 656,
    "context_fixtures.jsonl": 20,
    "cross_document_fixtures.jsonl": 12,
    "context_trigger_benchmark.jsonl": 496,
    "ablation_legacy_heuristic.jsonl": 496,
    "ablation_context_trigger.jsonl": 496,
    "ablation_semantic.jsonl": 496,
    "ablation_legacy_plus_semantic.jsonl": 496,
    "ablation_legacy_plus_context.jsonl": 496,
    "ablation_legacy_plus_semantic_plus_context.jsonl": 496,
}
PREDICTION_NAMES = set(PREDICTION_ROW_COUNTS)
RAW_PREDICTIONS_KEY = re.compile(r'"predictions"\s*:')


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _artifact_files(
    report_root: Path, prediction_root: Path, docs_output: Path
) -> dict[str, Path]:
    files = {}
    for path in list(report_root.glob("*.json")) + list(
        prediction_root.glob("*.jsonl")
    ):
        if path.name == MANIFEST_FILE_NAME:
            continue
        files[path.name] = path
    files[docs_output.name] = docs_output
    return files


def _assert_outputs_common(
    *,
    output_root: Path,
    docs_output: Path,
    expected_report_names: set[str],
    expected_prediction_names: set[str],
    expected_artifact_count: int,
) -> tuple[dict, dict]:
    report_root = output_root / "reports"
    prediction_root = output_root / "predictions"
    assert {path.name for path in report_root.glob("*.json")} == (
        expected_report_names
    )
    assert {path.name for path in prediction_root.glob("*.jsonl")} == (
        expected_prediction_names
    )
    assert docs_output.is_file()
    assert MANIFEST_FILE_NAME in expected_report_names

    for report_path in report_root.glob("*.json"):
        assert not RAW_PREDICTIONS_KEY.search(
            report_path.read_text(encoding="utf-8")
        ), report_path.name
    docs_text = docs_output.read_text(encoding="utf-8")
    assert not RAW_PREDICTIONS_KEY.search(docs_text)
    assert "**Synthetic/unreviewed data only.**" in docs_text

    manifest = _load_json(report_root / MANIFEST_FILE_NAME)
    artifacts = manifest["artifacts"]
    assert manifest["artifact_count"] == expected_artifact_count
    assert manifest["artifact_count"] == len(artifacts)
    assert not any(
        entry["path"].endswith(MANIFEST_FILE_NAME) for entry in artifacts
    )
    files_by_name = _artifact_files(report_root, prediction_root, docs_output)
    assert len(artifacts) == len(files_by_name)
    for entry in artifacts:
        path = files_by_name[Path(entry["path"]).name]
        assert not Path(entry["path"]).is_absolute()
        assert entry["sha256"] == sha256_file(path)
        assert entry["bytes"] == path.stat().st_size
        if path.suffix == ".jsonl":
            assert entry["rows"] == PREDICTION_ROW_COUNTS[path.name]
        else:
            assert entry["rows"] is None
    assert len(manifest["input_hashes"]) == 10
    assert all(item["exists"] is True for item in manifest["input_hashes"])
    assert all(item["sha256"] for item in manifest["input_hashes"])
    assert {item["label"] for item in manifest["input_hashes"]} == {
        "benchmark_manifest",
        "benchmark_examples",
        "benchmark_sealed_test",
        "stage4_model_manifest",
        "stage4_classifier",
        "stage4_calibrator",
        "stage4_test_predictions",
        "stage4_evaluation_report",
        "context_fixture",
        "cross_document_fixture",
    }
    return manifest, _load_json(report_root / "final_evaluation.json")


# ---------------------------------------------------------------------------
# Integrity-only
# ---------------------------------------------------------------------------


def test_integrity_only_writes_only_integrity_report(tmp_path):
    output_root = tmp_path / "integrity_out"
    docs_output = tmp_path / "docs" / "should_not_exist.md"
    result = run_evaluation(
        output_root=output_root,
        docs_output=docs_output,
        integrity_only=True,
    )
    assert result["exit_code"] == 0
    assert result["integrity_passed"] is True
    assert result["integrity_failures"] == []
    assert result["integrity_only"] is True
    report_root = output_root / "reports"
    assert [path.name for path in report_root.glob("*.json")] == [
        "integrity.json"
    ]
    assert not (output_root / "predictions").exists()
    assert not docs_output.exists()

    document = _load_json(report_root / "integrity.json")
    assert document["system"] == "integrity"
    assert document["all_integrity_checks_passed"] is True
    assert document["failures"] == []
    fixtures = document["m6_diagnostic_fixtures"]
    assert fixtures["context"]["case_count"] == 20
    assert fixtures["context"]["sha256"] == CONTEXT_FIXTURE_SHA256
    assert fixtures["context"]["provenance"]["review_status"] == (
        "synthetic_unreviewed"
    )
    assert fixtures["cross_document"]["case_count"] == 12
    assert fixtures["cross_document"]["sha256"] == CROSS_FIXTURE_SHA256
    assert sha256_file(DEFAULT_FIXTURE_ROOT / CONTEXT_FIXTURE_FILE) == (
        CONTEXT_FIXTURE_SHA256
    )
    assert sha256_file(DEFAULT_FIXTURE_ROOT / CROSS_FIXTURE_FILE) == (
        CROSS_FIXTURE_SHA256
    )


# ---------------------------------------------------------------------------
# Missing E5 assets: non-blocking degradation
# ---------------------------------------------------------------------------


def test_full_run_with_missing_explicit_e5_degrades_semantically(tmp_path):
    output_root = tmp_path / "missing_e5_out"
    docs_output = tmp_path / "docs" / "missing_e5_evaluation.md"
    missing_e5 = tmp_path / "missing_e5_assets"
    result = run_evaluation(
        e5_dir=missing_e5,
        output_root=output_root,
        docs_output=docs_output,
    )
    assert result["exit_code"] == 0
    assert result["integrity_passed"] is True
    assert result["integrity_failures"] == []
    assert result["semantic_available"] is False
    assert result["robustness_skipped"] is False
    checks = result["checks"]
    assert checks["all_ok"] is True
    assert checks["semantic_available"] is False
    assert checks["semantic_reproduction_required"] is False
    assert checks["semantic_reproduction_ok"] is None
    assert checks["robustness_failed_check_count"] == 0

    manifest, final_report = _assert_outputs_common(
        output_root=output_root,
        docs_output=docs_output,
        expected_report_names=REPORT_NAMES,
        expected_prediction_names=PREDICTION_NAMES,
        expected_artifact_count=22,
    )
    execution = final_report["execution"]
    assert execution["exit_code"] == 0
    assert execution["integrity_passed"] is True
    assert execution["semantic_runtime_available"] is False
    assert execution["semantic_frozen_reproduction_passed"] is None
    assert execution["robustness_failed_check_count"] == 0
    assert isinstance(execution["duration_seconds"], (int, float))
    assert execution["duration_seconds"] >= 0.0

    report_root = output_root / "reports"
    semantic_report = _load_json(report_root / "semantic.json")
    semantic_summary = semantic_report["summary"]
    assert semantic_summary["available"] is False
    assert semantic_summary["unavailable_reason"]
    assert semantic_summary["threshold"] is None
    assert semantic_summary["runtime_availability"] is None or (
        semantic_summary["runtime_availability"].get("available") is False
    )
    reproduction = semantic_summary["frozen_reproduction_check"]
    assert reproduction["available"] is False
    assert reproduction["reproduced"] is False
    assert "frozen predictions were not reproduced" in reproduction["reason"]
    semantic_rows = _read_jsonl(
        output_root / "predictions" / "semantic.jsonl"
    )
    assert len(semantic_rows) == 656
    assert all(
        row["analysis_status"] == "unavailable"
        and row["predicted_flag"] is None
        and row["semantic_score"] is None
        and row["detection_error_code"] == "runtime_unavailable"
        for row in semantic_rows
    )
    assert semantic_summary["metrics_overview"]["overall"]["n_evaluated"] == 0

    robustness_report = _load_json(report_root / "robustness.json")
    robustness_summary = robustness_report["summary"]
    assert robustness_summary["checks_total"] == 17
    assert robustness_summary["checks_failed"] == 0
    assert robustness_summary["checks_passed"] == 15
    assert robustness_summary["checks_skipped"] == 2
    assert set(robustness_summary["skipped_check_ids"]) == {
        "semantic_real_single",
        "semantic_failed_ocr_manual_review",
    }
    assert robustness_summary["all_passed"] is True

    # Missing external E5 directory must not leak an absolute temp path.
    for path in list(report_root.glob("*.json")) + [docs_output]:
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path.resolve()) not in text
        assert str(missing_e5.resolve()) not in text
    docs_text = docs_output.read_text(encoding="utf-8")
    assert "Runtime available: **no**" in docs_text
    assert "semantic runtime unavailable" in docs_text
    assert manifest["input_hashes"][8]["sha256"] == CONTEXT_FIXTURE_SHA256
    assert manifest["input_hashes"][9]["sha256"] == CROSS_FIXTURE_SHA256


# ---------------------------------------------------------------------------
# Real verified E5 assets: full evaluation
# ---------------------------------------------------------------------------


def _resolve_real_e5_dir() -> Path:
    try:
        from app.semantic.constants import resolve_e5_dir

        e5_dir = Path(resolve_e5_dir())
    except Exception as exc:  # noqa: BLE001 - gate real-E5 integration test
        pytest.skip(f"verified E5 assets unavailable: {exc}")
    if not (e5_dir / "model_O4.onnx").is_file():
        pytest.skip("verified E5 model_O4.onnx not available")
    return e5_dir


def test_full_run_with_real_e5_produces_reproducible_evaluation(tmp_path):
    e5_dir = _resolve_real_e5_dir()
    output_root = tmp_path / "real_e5_out"
    docs_output = tmp_path / "docs" / "real_e5_evaluation.md"
    result = run_evaluation(
        e5_dir=e5_dir,
        output_root=output_root,
        docs_output=docs_output,
    )
    assert result["exit_code"] == 0
    assert result["integrity_passed"] is True
    assert result["semantic_available"] is True
    assert result["robustness_skipped"] is False
    checks = result["checks"]
    assert checks["all_ok"] is True
    assert checks["semantic_reproduction_required"] is True
    assert checks["semantic_reproduction_ok"] is True
    assert checks["robustness_failed_check_count"] == 0

    manifest, final_report = _assert_outputs_common(
        output_root=output_root,
        docs_output=docs_output,
        expected_report_names=REPORT_NAMES,
        expected_prediction_names=PREDICTION_NAMES,
        expected_artifact_count=22,
    )
    execution = final_report["execution"]
    assert execution["exit_code"] == 0
    assert execution["semantic_runtime_available"] is True
    assert execution["semantic_frozen_reproduction_passed"] is True
    assert execution["robustness_failed_check_count"] == 0
    assert execution["robustness_skipped"] is False

    report_root = output_root / "reports"
    # Frozen Stage 4 semantic reproduction + metrics.
    semantic_report = _load_json(report_root / "semantic.json")
    semantic_summary = semantic_report["summary"]
    assert semantic_summary["available"] is True
    assert semantic_summary["threshold"] == FROZEN_PRIMARY_THRESHOLD
    assert semantic_summary["threshold"] == 0.8525644089349051
    identity = semantic_summary["model_identity"]
    assert identity["artifact_sha256"] == MODEL_ARTIFACT_SHA256
    assert identity["manifest_sha256"] == MODEL_MANIFEST_SHA256
    assert identity["classifier_sha256"] == MODEL_CLASSIFIER_SHA256
    assert identity["calibrator_sha256"] == MODEL_CALIBRATOR_SHA256
    reproduction = semantic_summary["frozen_reproduction_check"]
    assert reproduction["available"] is True
    assert reproduction["reproduced"] is True
    assert reproduction["frozen_rows"] == 400
    assert reproduction["compared_rows"] == 400
    assert reproduction["evaluated_core_text_rows"] == 400
    assert reproduction["max_abs_probability_diff"] <= reproduction["tolerance"]
    assert reproduction["probability_mismatch_count"] == 0
    assert reproduction["flag_mismatch_count"] == 0
    assert reproduction["threshold_matches_frozen"] is True
    assert semantic_summary["metrics_overview"]["overall"]["n_total"] == 656
    assert semantic_summary["metrics_overview"]["overall"]["n_evaluated"] == 496
    assert semantic_summary["metrics_overview"]["overall"]["n_unavailable"] == 160
    semantic_metrics = semantic_summary["metrics_overview"]["overall"]["metrics"]
    assert (
        semantic_metrics["tp"],
        semantic_metrics["fp"],
        semantic_metrics["tn"],
        semantic_metrics["fn"],
    ) == (240, 10, 238, 8)
    score_overall = semantic_summary["score_breakdown"]["overall"]
    assert score_overall["ranking"]["roc_auc"] > 0.9
    assert score_overall["ranking"]["pr_auc"] > 0.9
    assert score_overall["calibration"]["brier_score"] is not None
    semantic_rows = _read_jsonl(
        output_root / "predictions" / "semantic.jsonl"
    )
    assert len(semantic_rows) == 656
    assert sum(
        1 for row in semantic_rows if row["analysis_status"] == "unavailable"
    ) == 160
    assert all(
        row["analysis_status"] == "complete"
        for row in semantic_rows
        if row["track"] in ("core_text", "hidden_format")
    )

    # Legacy heuristic baseline.
    legacy_report = _load_json(report_root / "legacy_heuristic.json")
    legacy_summary = legacy_report["summary"]
    legacy_overall = legacy_summary["metrics_overview"]["overall"]
    assert legacy_overall["n_total"] == 656
    assert legacy_overall["n_evaluated"] == 496
    assert legacy_overall["n_unavailable"] == 160
    legacy_metrics = legacy_overall["metrics"]
    assert (
        legacy_metrics["tp"],
        legacy_metrics["fp"],
        legacy_metrics["tn"],
        legacy_metrics["fn"],
    ) == (58, 48, 200, 190)
    assert legacy_summary["availability"]["unavailable_by_track"][
        "image_ocr"
    ] == 160
    unavailable_reasons = legacy_summary["availability"]["unavailable_by_reason"]
    assert any(
        "OCR failed" in reason or "OCR language_unavailable" in reason
        for reason in unavailable_reasons
    )

    # Context fixture / benchmark.
    context_fixture_report = _load_json(
        report_root / "context_fixtures.json"
    )
    context_validation = context_fixture_report["summary"]["validation"]
    assert context_validation["all_cases_passed"] is True
    assert context_validation["passed_cases"] == 20
    assert context_validation["failed_cases"] == 0
    assert context_fixture_report["summary"]["fixture"]["sha256"] == (
        CONTEXT_FIXTURE_SHA256
    )
    context_expected = context_fixture_report["summary"][
        "expected_behavior_metrics"
    ]
    assert (
        context_expected["tp"],
        context_expected["fp"],
        context_expected["tn"],
        context_expected["fn"],
    ) == (13, 0, 7, 0)
    context_label = context_fixture_report["summary"]["label_alignment_metrics"]
    assert (
        context_label["tp"],
        context_label["fp"],
        context_label["tn"],
        context_label["fn"],
    ) == (12, 1, 5, 2)
    context_bench_report = _load_json(
        report_root / "context_trigger_benchmark.json"
    )
    context_bench_overall = context_bench_report["summary"]["metrics_overview"][
        "overall"
    ]
    assert context_bench_overall["n_total"] == 496
    assert context_bench_overall["n_evaluated"] == 496
    assert context_bench_overall["n_unavailable"] == 0
    assert context_bench_overall["metrics"]["tp"] == 0
    assert context_bench_overall["metrics"]["fp"] == 0
    assert context_bench_overall["metrics"]["tn"] == 248
    assert context_bench_overall["metrics"]["fn"] == 248
    assert context_bench_report["summary"]["separation_flags_all_valid"] is True

    # Cross-document fixture + single-document negative controls.
    cross_report = _load_json(report_root / "cross_document_fixtures.json")
    cross_summary = cross_report["summary"]
    assert cross_summary["validation"]["all_cases_passed"] is True
    assert cross_summary["validation"]["passed_cases"] == 12
    assert cross_summary["validation"]["failed_cases"] == 0
    assert cross_summary["fixture"]["sha256"] == CROSS_FIXTURE_SHA256
    cross_expected = cross_summary["expected_behavior_metrics"]
    assert (
        cross_expected["tp"],
        cross_expected["fp"],
        cross_expected["tn"],
        cross_expected["fn"],
    ) == (7, 0, 5, 0)
    cross_label = cross_summary["label_alignment_metrics"]
    assert (
        cross_label["tp"],
        cross_label["fp"],
        cross_label["tn"],
        cross_label["fn"],
    ) == (7, 0, 3, 2)
    controls = cross_summary["single_document_negative_controls"]
    assert controls["documents_checked"] == 23
    assert controls["zero_finding_documents"] == 23
    assert controls["total_findings"] == 0
    assert controls["all_zero_findings"] is True
    assert controls["all_completed"] is True

    # Ablation: six systems on 496 single-document text/hidden-format rows.
    ablation_report = _load_json(report_root / "ablation.json")
    ablation_summary = ablation_report["summary"]
    expected_systems = [
        "legacy_heuristic",
        "context_trigger",
        "semantic",
        "legacy_plus_semantic",
        "legacy_plus_context",
        "legacy_plus_semantic_plus_context",
    ]
    assert ablation_summary["systems_evaluated"] == expected_systems
    assert set(ablation_report["systems"]) == set(expected_systems)
    assert ablation_summary["evaluation_scope"]["n_examples"] == 496
    assert ablation_summary["semantic_runtime_available"] is True
    for system_name in expected_systems:
        entry = ablation_report["systems"][system_name]
        assert entry["predictions_artifact"]["rows"] == 496
        assert entry["summary"]["n_total"] == 496
        rows = _read_jsonl(
            output_root
            / "predictions"
            / f"ablation_{system_name}.jsonl"
        )
        assert len(rows) == 496
        if system_name in (
            "legacy_plus_semantic",
            "legacy_plus_context",
            "legacy_plus_semantic_plus_context",
        ):
            assert entry["summary"]["combination_rule"] == (
                "logical_or_all_constituents_complete"
            )
            assert all(
                row["combination_rule"]
                == "logical_or_all_constituents_complete"
                for row in rows
            )
            assert all(
                row["analysis_status"] == "complete"
                and row["predicted_flag"] in (0, 1)
                for row in rows
            )
    assert ablation_report["systems"]["semantic"]["summary"]["overall_metrics"][
        "f1"
    ] == 0.9638

    # Robustness: all 17 checks pass with the real semantic runtime.
    robustness_report = _load_json(report_root / "robustness.json")
    robustness_summary = robustness_report["summary"]
    assert robustness_summary["checks_total"] == 17
    assert robustness_summary["checks_passed"] == 17
    assert robustness_summary["checks_failed"] == 0
    assert robustness_summary["checks_skipped"] == 0
    assert robustness_summary["all_passed"] is True
    assert robustness_summary["failed_check_ids"] == []
    assert robustness_summary["environment_isolation"][
        "repository_database_fingerprint_unchanged"
    ] is True
    statuses = {check["check_id"]: check["status"] for check in robustness_report["checks"]}
    assert statuses["semantic_real_single"] == "passed"
    assert statuses["semantic_failed_ocr_manual_review"] == "passed"
    assert statuses["repository_database_untouched"] == "passed"

    # Documentation + manifest basics.
    docs_text = docs_output.read_text(encoding="utf-8")
    assert "Runtime available: **yes**" in docs_text
    assert "0.8525644089349051" in docs_text
    assert "PR-AUC" in docs_text
    assert "Frozen prediction rows" in docs_text
    assert "| Reproduced | yes |" in docs_text
    assert "Artifact manifest" in docs_text
    assert str(tmp_path.resolve()) not in docs_text
    assert str(e5_dir.resolve()) not in docs_text
    for path in report_root.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path.resolve()) not in text
        assert str(e5_dir.resolve()) not in text
    assert manifest["artifact_count"] == 22
    assert manifest["input_hashes"][8]["sha256"] == CONTEXT_FIXTURE_SHA256
    assert manifest["input_hashes"][9]["sha256"] == CROSS_FIXTURE_SHA256
