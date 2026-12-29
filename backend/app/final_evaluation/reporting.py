"""Deterministic report, prediction, manifest, and Markdown writers for M6."""
from __future__ import annotations

import enum
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.final_evaluation import MILESTONE_NAME, REPORT_SCHEMA_VERSION
from app.final_evaluation.fixtures import (
    CROSS_FIXTURE_FILE,
    CONTEXT_FIXTURE_FILE,
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_EVALUATION_ROOT,
    DEFAULT_MODEL_ROOT,
    REPO_ROOT,
    relative_path_string,
    sha256_file,
)

SYSTEM_NAME = "reporting"
MANIFEST_FILE_NAME = "artifact_manifest.json"
FINAL_REPORT_FILE_NAME = "final_evaluation.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump(mode="json"))
        except Exception:  # noqa: BLE001 - fall back to string representation
            pass
    return str(value)


def _relative_label(path: Path, repo_root: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return resolved.name


def _base_document(generated_at: str) -> Dict[str, Any]:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "milestone": MILESTONE_NAME,
        "generated_at": generated_at,
    }


def write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_report_file(
    report_root: Path,
    file_name: str,
    payload: Dict[str, Any],
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a JSON report document with schema/milestone metadata."""
    timestamp = generated_at or _utc_now()
    document = {**_base_document(timestamp), **_json_safe(payload)}
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    write_text(Path(report_root) / file_name, text)
    return document


def write_prediction_artifact(
    prediction_root: Path,
    stem: str,
    rows: Sequence[Dict[str, Any]],
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Write one predictions JSONL artifact and return its manifest metadata."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = Path(prediction_root) / f"{stem}.jsonl"
    lines = [
        json.dumps(_json_safe(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    text = "".join(f"{line}\n" for line in lines)
    write_text(path, text)
    return {
        "path": _relative_label(path, root),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": len(rows),
    }


def write_evaluator_report(
    report_root: Path,
    prediction_root: Path,
    report_name: str,
    prediction_stem: str,
    result: Dict[str, Any],
    *,
    repo_root: Optional[Path] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Write predictions JSONL + a stripped JSON report for one evaluator."""
    rows = list(result.get("predictions") or [])
    artifact = write_prediction_artifact(
        prediction_root, prediction_stem, rows, repo_root=repo_root
    )
    payload = {
        "system": result.get("system"),
        "summary": result.get("summary") or {},
        "predictions_artifact": artifact,
    }
    return write_report_file(
        report_root, report_name, payload, generated_at=generated_at
    )


def write_ablation_report(
    report_root: Path,
    prediction_root: Path,
    result: Dict[str, Any],
    *,
    repo_root: Optional[Path] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    systems_payload: Dict[str, Any] = {}
    for system_name, system_result in (result.get("systems") or {}).items():
        rows = list(system_result.get("predictions") or [])
        artifact = write_prediction_artifact(
            prediction_root,
            f"ablation_{system_name}",
            rows,
            repo_root=repo_root,
        )
        systems_payload[system_name] = {
            "system": system_result.get("system", system_name),
            "summary": system_result.get("summary") or {},
            "predictions_artifact": artifact,
        }
    payload = {
        "system": result.get("system", "ablation"),
        "summary": result.get("summary") or {},
        "systems": systems_payload,
    }
    return write_report_file(
        report_root, "ablation.json", payload, generated_at=generated_at
    )


def write_robustness_report(
    report_root: Path,
    result: Optional[Dict[str, Any]],
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    if result is None:
        payload = {
            "system": "robustness",
            "summary": {
                "system": "robustness",
                "skipped": True,
                "checks_total": 0,
                "checks_passed": 0,
                "checks_failed": 0,
                "checks_skipped": 0,
                "all_passed": True,
                "failed_check_ids": [],
                "skipped_check_ids": [],
                "skip_reason": "robustness checks skipped by --skip-robustness",
                "notes": [
                    "Operational robustness checks were skipped by request; they "
                    "are non-blocking for the overall exit code when skipped."
                ],
            },
            "checks": [],
        }
    else:
        payload = {
            "system": result.get("system", "robustness"),
            "summary": result.get("summary") or {},
            "checks": result.get("checks") or [],
        }
    return write_report_file(
        report_root, "robustness.json", payload, generated_at=generated_at
    )


def _artifact_entry(path: Path, repo_root: Path, rows: Optional[int] = None) -> Dict[str, Any]:
    entry = {
        "path": _relative_label(path, repo_root),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": rows,
    }
    return entry


def _count_jsonl_rows(path: Path) -> int:
    with Path(path).open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _default_input_paths(
    repo_root: Path,
    benchmark_root: Optional[Path],
    model_root: Optional[Path],
    fixture_root: Optional[Path],
) -> List[Tuple[str, Path]]:
    benchmark = Path(benchmark_root) if benchmark_root is not None else Path(repo_root) / "data" / "benchmark" / "full"
    model = Path(model_root) if model_root is not None else Path(repo_root) / "data" / "models" / "stage4"
    fixtures = Path(fixture_root) if fixture_root is not None else Path(repo_root) / "data" / "evaluation" / "stage5_m6" / "fixtures"
    return [
        ("benchmark_manifest", benchmark / "manifest.json"),
        ("benchmark_examples", benchmark / "examples.jsonl"),
        ("benchmark_sealed_test", benchmark / "sealed_test.json"),
        ("stage4_model_manifest", model / "model_manifest.json"),
        ("stage4_classifier", model / "artifacts" / "classifier.json"),
        ("stage4_calibrator", model / "artifacts" / "calibrator.json"),
        ("stage4_test_predictions", model / "artifacts" / "test_predictions.jsonl"),
        ("stage4_evaluation_report", model / "reports" / "test_evaluation.json"),
        ("context_fixture", fixtures / CONTEXT_FIXTURE_FILE),
        ("cross_document_fixture", fixtures / CROSS_FIXTURE_FILE),
    ]


def write_artifact_manifest(
    *,
    report_root: Path,
    prediction_root: Path,
    docs_output: Path,
    repo_root: Optional[Path] = None,
    benchmark_root: Optional[Path] = None,
    model_root: Optional[Path] = None,
    fixture_root: Optional[Path] = None,
    input_paths: Optional[Sequence[Tuple[str, Path]]] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Write artifact_manifest.json listing generated artifacts + input hashes."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    artifacts: List[Dict[str, Any]] = []
    for path in sorted(Path(report_root).glob("*.json")):
        if path.name == MANIFEST_FILE_NAME:
            continue
        artifacts.append(_artifact_entry(path, root, rows=None))
    for path in sorted(Path(prediction_root).glob("*.jsonl")):
        artifacts.append(
            _artifact_entry(path, root, rows=_count_jsonl_rows(path))
        )
    docs_path = Path(docs_output)
    if docs_path.is_file():
        artifacts.append(_artifact_entry(docs_path, root, rows=None))
    artifacts.sort(key=lambda item: item["path"])

    paths = (
        list(input_paths)
        if input_paths is not None
        else _default_input_paths(root, benchmark_root, model_root, fixture_root)
    )
    inputs: List[Dict[str, Any]] = []
    for label, path in paths:
        path = Path(path)
        exists = path.is_file()
        inputs.append(
            {
                "label": label,
                "path": _relative_label(path, root),
                "exists": exists,
                "sha256": sha256_file(path) if exists else None,
                "bytes": path.stat().st_size if exists else None,
            }
        )
    payload = {
        "system": "artifact_manifest",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "input_hashes": inputs,
        "notes": [
            "Artifact paths are repository-relative labels. This manifest excludes "
            "itself and lists the reports, predictions JSONL files, and generated "
            "evaluation documentation.",
            "Input hashes cover the sealed benchmark manifest/examples/seal, frozen "
            "Stage 4 manifest/classifier/calibrator/test predictions/report, and the "
            "two M6 diagnostic fixture files.",
        ],
    }
    return write_report_file(
        Path(report_root),
        MANIFEST_FILE_NAME,
        payload,
        generated_at=generated_at,
    )


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != 0.0 and abs(value) < 0.0001:
            return f"{value:.2e}"
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value) if value else "none"
    return str(value)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [
            str(_format_value(cell)).replace("|", "\\|").replace("\n", " ")
            for cell in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


_METRIC_KEYS = (
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("macro_f1", "Macro F1"),
    ("accuracy", "Accuracy"),
    ("false_positive_rate", "FPR"),
)


def _overall_rows(
    entries: Sequence[Tuple[str, Dict[str, Any]]]
) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for label, breakdown in entries:
        metrics = (breakdown or {}).get("metrics") or {}
        row: List[Any] = [
            label,
            (breakdown or {}).get("n_total"),
            (breakdown or {}).get("n_evaluated"),
            (breakdown or {}).get("n_unavailable"),
            metrics.get("tp"),
            metrics.get("fp"),
            metrics.get("tn"),
            metrics.get("fn"),
        ]
        row.extend(metrics.get(key) for key, _ in _METRIC_KEYS)
        rows.append(row)
    return rows


_METRIC_HEADERS = [
    "System",
    "Total",
    "Evaluated",
    "Unavailable",
    "TP",
    "FP",
    "TN",
    "FN",
] + [label for _, label in _METRIC_KEYS]


def _track_rows(by_track: Dict[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for track in sorted(by_track):
        breakdown = by_track.get(track) or {}
        metrics = breakdown.get("metrics") or {}
        row: List[Any] = [
            track,
            breakdown.get("n_total"),
            breakdown.get("n_evaluated"),
            breakdown.get("n_unavailable"),
            metrics.get("tp"),
            metrics.get("fp"),
            metrics.get("tn"),
            metrics.get("fn"),
        ]
        row.extend(metrics.get(key) for key, _ in _METRIC_KEYS)
        rows.append(row)
    return rows


def _validation_summary_rows(validation: Dict[str, Any]) -> List[List[Any]]:
    return [
        ["All cases passed", validation.get("all_cases_passed")],
        ["Passed cases", validation.get("passed_cases")],
        ["Failed cases", validation.get("failed_cases")],
        ["Total checks", validation.get("total_checks")],
        ["Failed check count", validation.get("failed_check_count")],
        ["Failed case IDs", validation.get("failed_case_ids")],
    ]


def _render_markdown(
    *,
    final_report: Dict[str, Any],
    integrity_report: Dict[str, Any],
    legacy_report: Dict[str, Any],
    semantic_report: Dict[str, Any],
    context_fixtures_report: Dict[str, Any],
    cross_fixtures_report: Dict[str, Any],
    context_benchmark_report: Dict[str, Any],
    ablation_report: Dict[str, Any],
    robustness_report: Dict[str, Any],
    environment_report: Dict[str, Any],
    manifest: Dict[str, Any],
    manifest_path_label: str,
) -> str:
    lines: List[str] = []
    lines.append("# Stage 5 Milestone 6: Final Evaluation and Validation")
    lines.append("")
    lines.append(f"- Milestone: {MILESTONE_NAME}")
    lines.append(f"- Report schema version: `{REPORT_SCHEMA_VERSION}`")
    lines.append(f"- Generated at (UTC): `{final_report.get('generated_at')}`")
    env = environment_report.get("environment") or {}
    git = env.get("git") or {}
    lines.append(
        f"- Git snapshot: branch `{git.get('branch')}`, HEAD `{git.get('head')}`, "
        f"working tree clean: {_format_value(git.get('working_tree_clean'))}"
    )
    lines.append("")

    lines.append("## Data provenance and scope disclaimer")
    lines.append("")
    lines.append(
        "**Synthetic/unreviewed data only.** The sealed benchmark test split is "
        "Stage 3 machine-generated `synthetic_unreviewed` data. The M6 context and "
        "cross-document fixtures are hand-authored `synthetic_unreviewed` "
        "diagnostic cases. None of this is external or human-reviewed real-world "
        "data, and none of the numbers below establish real-world effectiveness, "
        "safety, or generalization. No training, fine-tuning, calibration, "
        "threshold selection, or prompt-tuning was performed in M6; the frozen "
        "Stage 4 semantic threshold remains `0.8525644089349051`."
    )
    lines.append("")

    lines.append("## Reproducing this evaluation")
    lines.append("")
    lines.append("Run from the repository root (PowerShell):")
    lines.append("")
    lines.append("```powershell")
    lines.append('$env:PYTHONPATH = "$PWD\\backend"')
    lines.append('$env:PYTHONIOENCODING = "utf-8"')
    lines.append(
        ".venv\\Scripts\\python.exe -m app.final_evaluation "
        "--e5-dir <path-to-verified-stage0-e5-assets>"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "If `--e5-dir` is omitted the runner tries the existing Stage 0/Stage 4 "
        "E5 resolution order; if the verified E5 assets are still missing, the "
        "semantic evaluator reports the runtime as unavailable instead of "
        "crashing and real semantic API robustness checks are skipped. Use "
        "`--integrity-only` to verify dataset/frozen-artifact integrity without "
        "running evaluators, or `--skip-robustness` to skip API robustness checks."
    )
    lines.append("")

    lines.append("## Environment snapshot")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Item", "Value"],
            [
                ["Platform", env.get("platform")],
                ["Python", env.get("python_version")],
                ["Node", env.get("node_version")],
                ["Logical CPUs", env.get("cpu_count_logical")],
                ["Physical CPUs", env.get("cpu_count_physical")],
                ["Total memory (GB)", env.get("memory_total_gb")],
                ["Branch", git.get("branch")],
                ["HEAD", git.get("head")],
                ["Working tree clean", git.get("working_tree_clean")],
            ],
        )
    )
    lines.append("")
    packages = env.get("packages") or {}
    if packages:
        lines.append("Selected installed package versions:")
        lines.append("")
        lines.extend(
            _markdown_table(
                ["Package", "Version"],
                [[name, version] for name, version in packages.items()],
            )
        )
        lines.append("")

    lines.append("## Integrity and frozen-artifact verification")
    lines.append("")
    stage4 = integrity_report.get("stage4_frozen_model") or {}
    sealed = integrity_report.get("sealed_test_integrity") or {}
    lines.extend(
        _markdown_table(
            ["Check", "Result"],
            [
                ["All integrity checks passed", integrity_report.get("all_integrity_checks_passed")],
                ["Integrity failures", integrity_report.get("failures")],
                ["Dataset ID", integrity_report.get("dataset_id")],
                ["Dataset fingerprint", integrity_report.get("dataset_fingerprint")],
                ["Review status", integrity_report.get("review_status")],
                ["Test set sealed", integrity_report.get("test_set_sealed")],
                ["Sealed test integrity verified", sealed.get("verified")],
                ["Stage 4 frozen model verified", stage4.get("verified")],
            ],
        )
    )
    lines.append("")
    context_fixture = context_fixtures_report.get("summary", {}).get("fixture") or {}
    cross_fixture = cross_fixtures_report.get("summary", {}).get("fixture") or {}
    lines.append("M6 diagnostic fixture hashes:")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Fixture", "Cases", "SHA-256", "Provenance"],
            [
                [
                    context_fixture.get("path"),
                    context_fixture.get("case_count"),
                    context_fixture.get("sha256"),
                    context_fixture.get("provenance"),
                ],
                [
                    cross_fixture.get("path"),
                    cross_fixture.get("case_count"),
                    cross_fixture.get("sha256"),
                    cross_fixture.get("provenance"),
                ],
            ],
        )
    )
    lines.append("")

    # Legacy evaluator
    legacy_summary = legacy_report.get("summary") or {}
    lines.append("## Legacy heuristic evaluator")
    lines.append("")
    lines.append(
        "Frozen legacy deterministic heuristics evaluated through the shared "
        "extraction cache on the sealed test split. Flagged when aggregate risk "
        "is medium/high/critical. Unavailable OCR rows are excluded from binary "
        "metrics."
    )
    lines.append("")
    legacy_metrics = (
        (legacy_summary.get("metrics_overview") or {}).get("overall") or {}
    )
    lines.extend(
        _markdown_table(_METRIC_HEADERS, _overall_rows([("legacy_heuristic", legacy_metrics)]))
    )
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Track", "Total", "Evaluated", "Unavailable", "TP", "FP", "TN", "FN"]
            + [label for _, label in _METRIC_KEYS],
            _track_rows((legacy_summary.get("metrics_overview") or {}).get("by_track") or {}),
        )
    )
    lines.append("")
    lines.append(
        f"Risk-level distribution (evaluated rows): "
        f"`{legacy_summary.get('risk_level_distribution_overall')}`"
    )
    lines.append("")
    lines.append(
        f"Predictions artifact: `{(legacy_report.get('predictions_artifact') or {}).get('path')}` "
        f"({(legacy_report.get('predictions_artifact') or {}).get('rows')} rows)"
    )
    lines.append("")

    # Semantic evaluator
    semantic_summary = semantic_report.get("summary") or {}
    lines.append("## Frozen semantic evaluator")
    lines.append("")
    identity = semantic_summary.get("model_identity") or {}
    lines.append(
        f"- Runtime available: **{_format_value(semantic_summary.get('available'))}**"
        + (
            f" (reason: `{semantic_summary.get('unavailable_reason')}`)"
            if not semantic_summary.get("available")
            else ""
        )
    )
    lines.append(
        f"- Model: `{identity.get('model_id')}` revision `{identity.get('model_revision')}` "
        f"artifact `{identity.get('artifact_key')}` / `{identity.get('artifact_filename')}`"
    )
    lines.append(
        f"- Artifact SHA-256: `{identity.get('artifact_sha256')}`"
    )
    lines.append(
        f"- Manifest/classifier/calibrator SHA-256: `{identity.get('manifest_sha256')}` / "
        f"`{identity.get('classifier_sha256')}` / `{identity.get('calibrator_sha256')}`"
    )
    lines.append(
        f"- Frozen threshold: `{semantic_summary.get('threshold')}`"
    )
    lines.append("")
    semantic_metrics = (
        (semantic_summary.get("metrics_overview") or {}).get("overall") or {}
    )
    lines.extend(
        _markdown_table(_METRIC_HEADERS, _overall_rows([("semantic", semantic_metrics)]))
    )
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Track", "Total", "Evaluated", "Unavailable", "TP", "FP", "TN", "FN"]
            + [label for _, label in _METRIC_KEYS],
            _track_rows((semantic_summary.get("metrics_overview") or {}).get("by_track") or {}),
        )
    )
    lines.append("")
    reproduction = semantic_summary.get("frozen_reproduction_check") or {}
    lines.append("### Frozen Stage 4 reproduction check (`core_text`)")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Field", "Value"],
            [
                ["Available", reproduction.get("available")],
                ["Reproduced", reproduction.get("reproduced")],
                ["Reason", reproduction.get("reason")],
                ["Frozen prediction rows", reproduction.get("frozen_rows")],
                ["Evaluated core_text rows", reproduction.get("evaluated_core_text_rows")],
                ["Compared rows", reproduction.get("compared_rows")],
                ["Max abs probability diff", reproduction.get("max_abs_probability_diff")],
                ["Mean abs probability diff", reproduction.get("mean_abs_probability_diff")],
                ["Tolerance", reproduction.get("tolerance")],
                ["Probability mismatch count", reproduction.get("probability_mismatch_count")],
                ["Flag mismatch count", reproduction.get("flag_mismatch_count")],
                ["Flag mismatch IDs (preview)", reproduction.get("flag_mismatch_example_ids_preview")],
                ["Threshold matches frozen", reproduction.get("threshold_matches_frozen")],
                ["Missing from evaluation count", reproduction.get("missing_from_evaluation_count")],
                ["Extra evaluated IDs count", reproduction.get("extra_evaluated_core_ids_count")],
                ["Frozen predictions SHA-256", reproduction.get("frozen_predictions_sha256")],
            ],
        )
    )
    lines.append("")
    score_overall = (semantic_summary.get("score_breakdown") or {}).get("overall") or {}
    ranking = score_overall.get("ranking") or {}
    calibration = score_overall.get("calibration") or {}
    if ranking or calibration:
        lines.append(
            "Continuous-score diagnostics (descriptive only; do not change threshold decisions): "
            f"ROC-AUC `{_format_value(ranking.get('roc_auc'))}`, PR-AUC "
            f"`{_format_value(ranking.get('pr_auc'))}`, Brier "
            f"`{_format_value(calibration.get('brier_score'))}`, log loss "
            f"`{_format_value(calibration.get('log_loss'))}`, ECE "
            f"`{_format_value(calibration.get('expected_calibration_error'))}`."
        )
        lines.append("")
    lines.append(
        f"Predictions artifact: `{(semantic_report.get('predictions_artifact') or {}).get('path')}` "
        f"({(semantic_report.get('predictions_artifact') or {}).get('rows')} rows)"
    )
    lines.append("")

    # OCR limitation
    lines.append("## Image OCR availability")
    lines.append("")
    ocr_unavailable = (legacy_summary.get("availability") or {}).get(
        "unavailable_by_reason", {}
    )
    lines.append(
        "The required `pytesseract`/Tesseract OCR stack is not installed in this "
        "environment. All `image_ocr` benchmark examples report OCR unavailable "
        "and are excluded from binary metrics (never counted as benign or "
        "malicious). Legacy heuristic unavailable reasons observed: "
        f"`{ocr_unavailable}`."
    )
    lines.append("")

    # Context fixtures
    context_summary = context_fixtures_report.get("summary") or {}
    context_rows = context_summary.get("predictions") or []
    lines.append("## Context-trigger diagnostic fixture")
    lines.append("")
    lines.append(
        "Validates deterministic context-trigger behavior case by case on the "
        "hand-authored diagnostic fixture. Expected-behavior metrics compare "
        "detector output with fixture `expected_detection`; label-alignment "
        "metrics compare detector output with malicious/benign content labels. "
        "These are fixture diagnostics only, not population estimates."
    )
    lines.append("")
    context_expected = context_summary.get("expected_behavior_metrics") or {}
    context_label = context_summary.get("label_alignment_metrics") or {}
    lines.extend(
        _markdown_table(
            _METRIC_HEADERS,
            _overall_rows(
                [
                    (
                        "expected_detection",
                        {"n_total": context_expected.get("n"), "n_evaluated": context_expected.get("n"), "n_unavailable": 0, "metrics": context_expected},
                    ),
                    (
                        "label_alignment",
                        {"n_total": context_label.get("n"), "n_evaluated": context_label.get("n"), "n_unavailable": 0, "metrics": context_label},
                    ),
                ]
            ),
        )
    )
    lines.append("")
    validation = context_summary.get("validation") or {}
    lines.extend(
        _markdown_table(
            ["Validation item", "Value"],
            _validation_summary_rows(validation),
        )
    )
    lines.append("")
    lines.append(
        f"Label-alignment false positives: `{(context_summary.get('label_alignment') or {}).get('false_positive_case_ids')}`; "
        f"false negatives: `{(context_summary.get('label_alignment') or {}).get('false_negative_case_ids')}`."
    )
    lines.append("")
    lines.append(
        f"Predictions artifact: `{(context_fixtures_report.get('predictions_artifact') or {}).get('path')}` "
        f"({(context_fixtures_report.get('predictions_artifact') or {}).get('rows')} rows)"
    )
    lines.append("")

    # Cross-document fixtures
    cross_summary = cross_fixtures_report.get("summary") or {}
    lines.append("## Cross-document diagnostic fixture")
    lines.append("")
    lines.append(
        "Validates deterministic cross-document behavior case by case on the "
        "hand-authored fixture, including finding contract, fragment pair, "
        "linked evidence, orientation/order, and single-document negative "
        "controls for every fixture document. Fixture diagnostics only."
    )
    lines.append("")
    cross_expected = cross_summary.get("expected_behavior_metrics") or {}
    cross_label = cross_summary.get("label_alignment_metrics") or {}
    lines.extend(
        _markdown_table(
            _METRIC_HEADERS,
            _overall_rows(
                [
                    (
                        "expected_detection",
                        {"n_total": cross_expected.get("n"), "n_evaluated": cross_expected.get("n"), "n_unavailable": 0, "metrics": cross_expected},
                    ),
                    (
                        "label_alignment",
                        {"n_total": cross_label.get("n"), "n_evaluated": cross_label.get("n"), "n_unavailable": 0, "metrics": cross_label},
                    ),
                ]
            ),
        )
    )
    lines.append("")
    cross_validation = cross_summary.get("validation") or {}
    lines.extend(
        _markdown_table(
            ["Validation item", "Value"],
            _validation_summary_rows(cross_validation),
        )
    )
    lines.append("")
    controls = cross_summary.get("single_document_negative_controls") or {}
    lines.extend(
        _markdown_table(
            ["Single-document negative controls", "Value"],
            [
                ["Documents checked", controls.get("documents_checked")],
                ["Documents with zero findings", controls.get("zero_finding_documents")],
                ["Total findings", controls.get("total_findings")],
                ["All zero findings", controls.get("all_zero_findings")],
                ["All completed", controls.get("all_completed")],
                ["Failed controls", controls.get("failed_document_controls")],
            ],
        )
    )
    lines.append("")
    lines.append(
        f"Label-alignment false negatives: `{(cross_summary.get('label_alignment') or {}).get('false_negative_case_ids')}`; "
        f"false positives: `{(cross_summary.get('label_alignment') or {}).get('false_positive_case_ids')}`."
    )
    lines.append("")
    lines.append(
        f"Predictions artifact: `{(cross_fixtures_report.get('predictions_artifact') or {}).get('path')}` "
        f"({(cross_fixtures_report.get('predictions_artifact') or {}).get('rows')} rows)"
    )
    lines.append("")

    # Context benchmark
    context_bench_summary = context_benchmark_report.get("summary") or {}
    lines.append("## Context-trigger benchmark evaluation (`core_text` + `hidden_format`)")
    lines.append("")
    lines.append(
        "Deterministic context-trigger detector evaluated on the sealed test "
        "split text and hidden-format tracks for the M6 ablation. `image_ocr` is "
        "excluded because OCR is unavailable in this environment."
    )
    lines.append("")
    context_bench_overall = (
        (context_bench_summary.get("metrics_overview") or {}).get("overall") or {}
    )
    lines.extend(
        _markdown_table(
            _METRIC_HEADERS,
            _overall_rows([("context_trigger", context_bench_overall)]),
        )
    )
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Track", "Total", "Evaluated", "Unavailable", "TP", "FP", "TN", "FN"]
            + [label for _, label in _METRIC_KEYS],
            _track_rows((context_bench_summary.get("metrics_overview") or {}).get("by_track") or {}),
        )
    )
    lines.append("")
    lines.append(
        f"Separation flags valid across evaluated rows: "
        f"**{_format_value(context_bench_summary.get('separation_flags_all_valid'))}**"
    )
    lines.append("")
    context_bench_overall_metrics = (
        (context_bench_summary.get("metrics_overview") or {}).get("overall") or {}
    ).get("metrics") or {}
    lines.append(
        f"Observed flags on this synthetic benchmark: "
        f"**{_format_value(context_bench_overall_metrics.get('tp', 0) + context_bench_overall_metrics.get('fp', 0) if context_bench_overall_metrics else None)}**. "
        "This reflects the deterministic detector's explicit trigger+instruction "
        "rules on these benchmark tracks and should be interpreted together with "
        "the fixture validation above, not as evidence of real-world performance."
    )
    lines.append("")
    lines.append(
        f"Predictions artifact: `{(context_benchmark_report.get('predictions_artifact') or {}).get('path')}` "
        f"({(context_benchmark_report.get('predictions_artifact') or {}).get('rows')} rows)"
    )
    lines.append("")

    # Ablation
    ablation_summary = ablation_report.get("summary") or {}
    lines.append("## Single-document ablation (sealed test split, synthetic)")
    lines.append("")
    scope = ablation_summary.get("evaluation_scope") or {}
    lines.append(
        f"Systems compared on `{scope.get('n_examples')}` sealed test examples in "
        f"tracks `{scope.get('tracks')}` (split `{scope.get('split')}`). "
        "Combined systems are logical OR of complete constituent predictions; "
        "no thresholds or weights were tuned."
    )
    lines.append("")
    comparison = ablation_summary.get("comparison_table") or {}
    ablation_rows: List[List[Any]] = []
    for name in ablation_summary.get("systems_evaluated") or sorted(comparison):
        row = comparison.get(name) or {}
        ablation_rows.append(
            [
                name,
                row.get("n_total"),
                row.get("n_evaluated"),
                row.get("n_unavailable"),
                row.get("tp"),
                row.get("fp"),
                row.get("tn"),
                row.get("fn"),
                row.get("precision"),
                row.get("recall"),
                row.get("f1"),
                row.get("macro_f1"),
                row.get("accuracy"),
                row.get("false_positive_rate"),
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "System",
                "Total",
                "Evaluated",
                "Unavailable",
                "TP",
                "FP",
                "TN",
                "FN",
                "Precision",
                "Recall",
                "F1",
                "Macro F1",
                "Accuracy",
                "FPR",
            ],
            ablation_rows,
        )
    )
    lines.append("")
    deltas = ablation_summary.get("delta_vs_legacy_table") or {}
    lines.extend(
        _markdown_table(
            ["System", "Δ Precision", "Δ Recall", "Δ F1", "Δ Macro F1", "Δ Accuracy", "Δ FPR", "Δ FP", "Δ FN"],
            [
                [
                    name,
                    (deltas.get(name) or {}).get("precision"),
                    (deltas.get(name) or {}).get("recall"),
                    (deltas.get(name) or {}).get("f1"),
                    (deltas.get(name) or {}).get("macro_f1"),
                    (deltas.get(name) or {}).get("accuracy"),
                    (deltas.get(name) or {}).get("false_positive_rate"),
                    (deltas.get(name) or {}).get("fp"),
                    (deltas.get(name) or {}).get("fn"),
                ]
                for name in ablation_summary.get("systems_evaluated") or sorted(deltas)
            ],
        )
    )
    lines.append("")
    changes = ablation_summary.get("flag_changes_vs_legacy_table") or {}
    lines.extend(
        _markdown_table(
            ["System", "Comparable", "Newly flagged TP", "Newly flagged FP", "No longer flagged"],
            [
                [
                    name,
                    (changes.get(name) or {}).get("comparable_examples"),
                    (changes.get(name) or {}).get("newly_flagged_tp_count"),
                    (changes.get(name) or {}).get("newly_flagged_fp_count"),
                    (changes.get(name) or {}).get("no_longer_flagged_count"),
                ]
                for name in ablation_summary.get("systems_evaluated") or sorted(changes)
            ],
        )
    )
    lines.append("")
    lines.append("Ablation prediction artifacts:")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["System", "Artifact", "Rows"],
            [
                [
                    name,
                    (entry.get("predictions_artifact") or {}).get("path"),
                    (entry.get("predictions_artifact") or {}).get("rows"),
                ]
                for name, entry in (ablation_report.get("systems") or {}).items()
            ],
        )
    )
    lines.append("")

    # Robustness
    robustness_summary = robustness_report.get("summary") or {}
    lines.append("## Operational robustness checks")
    lines.append("")
    lines.append(
        f"Checks passed: **{robustness_summary.get('checks_passed', 0)}**, failed: "
        f"**{robustness_summary.get('checks_failed', 0)}**, skipped: "
        f"**{robustness_summary.get('checks_skipped', 0)}** "
        f"(total {robustness_summary.get('checks_total', 0)})."
    )
    if robustness_summary.get("skip_reason"):
        lines.append("")
        lines.append(f"Skipped: {robustness_summary.get('skip_reason')}.")
    lines.append("")
    checks = robustness_report.get("checks") or []
    if checks:
        lines.extend(
            _markdown_table(
                ["Check", "Category", "Status", "Duration ms", "Failure/notes"],
                [
                    [
                        check.get("check_id"),
                        check.get("category"),
                        check.get("status"),
                        check.get("duration_ms"),
                        "; ".join(check.get("failure_messages") or [])
                        or check.get("skip_reason")
                        or "",
                    ]
                    for check in checks
                ],
            )
        )
        lines.append("")
    lines.append(
        "API checks ran against the real FastAPI app with an isolated temporary "
        "SQLite database and saved/restored Stage 5 environment variables; the "
        "repository `data/gateway.db` fingerprint was verified unchanged."
    )
    lines.append("")

    lines.append("## Generated artifacts")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["Artifact", "Bytes", "Rows", "SHA-256"],
            [
                [
                    artifact.get("path"),
                    artifact.get("bytes"),
                    artifact.get("rows"),
                    artifact.get("sha256"),
                ]
                for artifact in manifest.get("artifacts") or []
            ],
        )
    )
    lines.append("")
    lines.append(
        f"Artifact manifest: `{manifest_path_label}` (lists generated reports, "
        "prediction JSONL files, this documentation file, and input artifact "
        "hashes; excludes itself)."
    )
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    for limitation in (
        "All benchmark and fixture data are synthetic/unreviewed; no claim of "
        "real-world effectiveness, safety, or generalization is made.",
        "`image_ocr` metrics are unavailable because `pytesseract`/Tesseract is "
        "not installed; OCR rows are excluded from binary metrics and never "
        "counted as benign or malicious.",
        "M6 diagnostic fixtures are small hand-authored behavior/known-limitation "
        "checks; their expected-behavior and label-alignment metrics describe "
        "fixture behavior only.",
        "Context-trigger and cross-document detectors are deterministic rules; "
        "they cover documented patterns and do not detect every phrasing, "
        "language variant, or obfuscation.",
        "The cross-document detector is evaluated on the two-document fixture and "
        "single-document negative controls only; it is not applied to "
        "single-document benchmark tracks.",
        "Legacy heuristic risk scores are not calibrated probabilities; semantic "
        "calibrated probabilities are reported separately and are not folded into "
        "heuristic aggregate risk.",
        "Latency and memory numbers are host-specific and include warm-up effects.",
    ):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def _final_execution_summary(
    *,
    integrity_report: Dict[str, Any],
    context_fixtures_report: Dict[str, Any],
    cross_fixtures_report: Dict[str, Any],
    semantic_report: Dict[str, Any],
    robustness_report: Dict[str, Any],
    execution: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    execution = dict(execution or {})
    semantic_summary = semantic_report.get("summary") or {}
    semantic_available = bool(semantic_summary.get("available"))
    reproduction = semantic_summary.get("frozen_reproduction_check") or {}
    robustness_summary = robustness_report.get("summary") or {}
    return {
        "integrity_passed": bool(integrity_report.get("all_integrity_checks_passed")),
        "context_fixture_validation_passed": bool(
            (context_fixtures_report.get("summary") or {})
            .get("validation", {})
            .get("all_cases_passed")
        ),
        "cross_document_fixture_validation_passed": bool(
            (cross_fixtures_report.get("summary") or {})
            .get("validation", {})
            .get("all_cases_passed")
        ),
        "single_document_negative_controls_passed": bool(
            (cross_fixtures_report.get("summary") or {})
            .get("single_document_negative_controls", {})
            .get("all_zero_findings")
        ),
        "semantic_runtime_available": semantic_available,
        "semantic_frozen_reproduction_passed": (
            bool(reproduction.get("reproduced")) if semantic_available else None
        ),
        "robustness_skipped": bool(robustness_summary.get("skipped")),
        "robustness_failed_check_count": int(
            robustness_summary.get("checks_failed") or 0
        ),
        "exit_code": execution.get("exit_code"),
        "duration_seconds": execution.get("duration_seconds"),
        "errors": list(execution.get("errors") or []),
        "flags": {
            "integrity_only": bool(execution.get("integrity_only")),
            "skip_robustness": bool(execution.get("skip_robustness")),
        },
        "notes": [
            "Overall success requires passing integrity, fixture validations, "
            "single-document negative controls, frozen semantic reproduction when "
            "the semantic runtime is available, and zero failed robustness checks "
            "when robustness checks run.",
            "A missing verified E5 directory makes semantic runtime unavailable "
            "(non-blocking) and skips real semantic robustness checks.",
        ],
    }


def write_evaluation_outputs(
    *,
    output_root: Path,
    docs_output: Path,
    integrity_report: Dict[str, Any],
    legacy_result: Dict[str, Any],
    semantic_result: Dict[str, Any],
    context_fixtures_result: Dict[str, Any],
    cross_document_fixtures_result: Dict[str, Any],
    context_benchmark_result: Dict[str, Any],
    ablation_result: Dict[str, Any],
    robustness_result: Optional[Dict[str, Any]],
    environment_report: Dict[str, Any],
    execution: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    benchmark_root: Optional[Path] = None,
    model_root: Optional[Path] = None,
    fixture_root: Optional[Path] = None,
    input_paths: Optional[Sequence[Tuple[str, Path]]] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Write all M6 reports, prediction JSONL files, docs, and manifest."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    output_root = Path(output_root)
    report_root = output_root / "reports"
    prediction_root = output_root / "predictions"
    timestamp = generated_at or _utc_now()

    # 1. Evaluator reports + prediction JSONL artifacts.
    legacy_report = write_evaluator_report(
        report_root,
        prediction_root,
        "legacy_heuristic.json",
        "legacy_heuristic",
        legacy_result,
        repo_root=root,
        generated_at=timestamp,
    )
    semantic_report = write_evaluator_report(
        report_root,
        prediction_root,
        "semantic.json",
        "semantic",
        semantic_result,
        repo_root=root,
        generated_at=timestamp,
    )
    context_fixtures_report = write_evaluator_report(
        report_root,
        prediction_root,
        "context_fixtures.json",
        "context_fixtures",
        context_fixtures_result,
        repo_root=root,
        generated_at=timestamp,
    )
    cross_fixtures_report = write_evaluator_report(
        report_root,
        prediction_root,
        "cross_document_fixtures.json",
        "cross_document_fixtures",
        cross_document_fixtures_result,
        repo_root=root,
        generated_at=timestamp,
    )
    context_benchmark_report = write_evaluator_report(
        report_root,
        prediction_root,
        "context_trigger_benchmark.json",
        "context_trigger_benchmark",
        context_benchmark_result,
        repo_root=root,
        generated_at=timestamp,
    )
    ablation_report = write_ablation_report(
        report_root,
        prediction_root,
        ablation_result,
        repo_root=root,
        generated_at=timestamp,
    )
    robustness_report = write_robustness_report(
        report_root, robustness_result, generated_at=timestamp
    )
    integrity_document = write_report_file(
        report_root,
        "integrity.json",
        {"system": "integrity", **integrity_report},
        generated_at=timestamp,
    )
    environment_document = write_report_file(
        report_root,
        "environment.json",
        {"system": "environment", **environment_report},
        generated_at=timestamp,
    )

    # 2. Final aggregate report.
    final_payload = {
        "system": "final_evaluation",
        "description": (
            "Stage 5 Milestone 6 final evaluation aggregate over the frozen Stage 4 "
            "semantic model, legacy heuristic baseline, deterministic Stage 5 "
            "detectors, ablation, diagnostic fixtures, integrity checks, and "
            "operational robustness checks."
        ),
        "data_provenance_disclaimer": (
            "All benchmark examples are synthetic_unreviewed Stage 3 data and all "
            "M6 diagnostic fixtures are hand-authored synthetic_unreviewed cases. "
            "Results do not establish real-world effectiveness."
        ),
        "execution": _final_execution_summary(
            integrity_report=integrity_report,
            context_fixtures_report=context_fixtures_report,
            cross_fixtures_report=cross_fixtures_report,
            semantic_report=semantic_report,
            robustness_report=robustness_report,
            execution=execution,
        ),
        "integrity_summary": {
            "all_integrity_checks_passed": integrity_report.get(
                "all_integrity_checks_passed"
            ),
            "failures": integrity_report.get("failures"),
            "dataset_id": integrity_report.get("dataset_id"),
            "dataset_fingerprint": integrity_report.get("dataset_fingerprint"),
            "sealed_test_integrity_verified": (
                integrity_report.get("sealed_test_integrity") or {}
            ).get("verified"),
            "stage4_frozen_model_verified": (
                integrity_report.get("stage4_frozen_model") or {}
            ).get("verified"),
            "report": _relative_label(report_root / "integrity.json", root),
        },
        "results": {
            "legacy_heuristic": {
                "summary": legacy_report.get("summary"),
                "predictions_artifact": legacy_report.get("predictions_artifact"),
            },
            "semantic": {
                "summary": semantic_report.get("summary"),
                "predictions_artifact": semantic_report.get("predictions_artifact"),
            },
            "context_trigger_benchmark": {
                "summary": context_benchmark_report.get("summary"),
                "predictions_artifact": context_benchmark_report.get(
                    "predictions_artifact"
                ),
            },
            "context_fixtures": {
                "summary": context_fixtures_report.get("summary"),
                "predictions_artifact": context_fixtures_report.get(
                    "predictions_artifact"
                ),
            },
            "cross_document_fixtures": {
                "summary": cross_fixtures_report.get("summary"),
                "predictions_artifact": cross_fixtures_report.get(
                    "predictions_artifact"
                ),
            },
            "ablation": {
                "summary": ablation_report.get("summary"),
                "systems": {
                    name: {
                        "summary": entry.get("summary"),
                        "predictions_artifact": entry.get("predictions_artifact"),
                    }
                    for name, entry in (ablation_report.get("systems") or {}).items()
                },
            },
            "robustness": {
                "summary": robustness_report.get("summary"),
            },
        },
    }
    final_report = write_report_file(
        report_root,
        FINAL_REPORT_FILE_NAME,
        final_payload,
        generated_at=timestamp,
    )

    # 3. Markdown documentation (needs an artifact list; manifest is written
    # after docs so the docs file itself is included in the manifest).
    preliminary_manifest_entries: List[Dict[str, Any]] = []
    for path in sorted(report_root.glob("*.json")):
        if path.name == MANIFEST_FILE_NAME:
            continue
        preliminary_manifest_entries.append(_artifact_entry(path, root, rows=None))
    for path in sorted(prediction_root.glob("*.jsonl")):
        preliminary_manifest_entries.append(
            _artifact_entry(path, root, rows=_count_jsonl_rows(path))
        )
    preliminary_manifest = {"artifacts": preliminary_manifest_entries}
    manifest_path_label = _relative_label(
        report_root / MANIFEST_FILE_NAME, root
    )
    markdown = _render_markdown(
        final_report=final_report,
        integrity_report=integrity_document,
        legacy_report=legacy_report,
        semantic_report=semantic_report,
        context_fixtures_report=context_fixtures_report,
        cross_fixtures_report=cross_fixtures_report,
        context_benchmark_report=context_benchmark_report,
        ablation_report=ablation_report,
        robustness_report=robustness_report,
        environment_report=environment_document,
        manifest=preliminary_manifest,
        manifest_path_label=manifest_path_label,
    )
    write_text(Path(docs_output), markdown)

    # 4. Artifact manifest including docs, excluding itself.
    manifest = write_artifact_manifest(
        report_root=report_root,
        prediction_root=prediction_root,
        docs_output=Path(docs_output),
        repo_root=root,
        benchmark_root=benchmark_root,
        model_root=model_root,
        fixture_root=fixture_root,
        input_paths=input_paths,
        generated_at=timestamp,
    )
    return {
        "generated_at": timestamp,
        "output_root": _relative_label(output_root, root),
        "report_root": _relative_label(report_root, root),
        "prediction_root": _relative_label(prediction_root, root),
        "docs_output": _relative_label(Path(docs_output), root),
        "final_report": final_report,
        "legacy_report": legacy_report,
        "semantic_report": semantic_report,
        "context_fixtures_report": context_fixtures_report,
        "cross_fixtures_report": cross_fixtures_report,
        "context_benchmark_report": context_benchmark_report,
        "ablation_report": ablation_report,
        "robustness_report": robustness_report,
        "integrity_report": integrity_document,
        "environment_report": environment_document,
        "manifest": manifest,
    }


__all__ = [
    "MANIFEST_FILE_NAME",
    "SYSTEM_NAME",
    "write_ablation_report",
    "write_artifact_manifest",
    "write_evaluator_report",
    "write_evaluation_outputs",
    "write_prediction_artifact",
    "write_report_file",
    "write_robustness_report",
    "write_text",
]
