"""Command-line runner for Stage 5 Milestone 6 final evaluation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.final_evaluation.ablation import evaluate_ablation
from app.final_evaluation.common import ExtractionCache
from app.final_evaluation.context_evaluator import (
    evaluate_context_fixtures,
    evaluate_context_trigger_benchmark,
)
from app.final_evaluation.cross_document_evaluator import (
    evaluate_cross_document_fixtures,
)
from app.final_evaluation.datasets import verify_dataset_and_artifacts
from app.final_evaluation.environment import collect_environment, memory_snapshot
from app.final_evaluation.fixtures import (
    CROSS_FIXTURE_FILE,
    CONTEXT_FIXTURE_FILE,
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_DOCS_REPORT,
    DEFAULT_EVALUATION_ROOT,
    DEFAULT_FIXTURE_ROOT,
    DEFAULT_MODEL_ROOT,
    REPO_ROOT,
    fixture_metadata,
    load_context_fixtures,
    load_cross_fixtures,
    relative_path_string,
)
from app.final_evaluation.heuristic_evaluator import evaluate_legacy_heuristics
from app.final_evaluation.reporting import write_evaluation_outputs, write_report_file
from app.final_evaluation.robustness import evaluate_robustness
from app.final_evaluation.semantic_evaluator import evaluate_semantic

ABLATION_TRACKS = ("core_text", "hidden_format")


def resolve_e5_directory(explicit: Optional[Path] = None) -> Optional[Path]:
    """Resolve the verified E5 directory, returning None when unavailable."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    try:
        from app.semantic.constants import resolve_e5_dir

        return Path(resolve_e5_dir())
    except Exception:  # noqa: BLE001 - missing E5 is non-blocking
        return None


def build_integrity_payload(
    integrity: Dict[str, Any],
    *,
    fixture_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Add M6 fixture provenance metadata to the dataset/artifact integrity report."""
    payload = dict(integrity)
    fixtures_root = Path(fixture_root) if fixture_root is not None else DEFAULT_FIXTURE_ROOT
    fixture_section: Dict[str, Any] = {}
    for label, file_name, loader in (
        ("context", CONTEXT_FIXTURE_FILE, load_context_fixtures),
        ("cross_document", CROSS_FIXTURE_FILE, load_cross_fixtures),
    ):
        path = fixtures_root / file_name
        try:
            loaded = loader(path)
            fixture_section[label] = fixture_metadata(loaded, path)
        except Exception as exc:  # noqa: BLE001 - fixture failure handled by validation
            fixture_section[label] = {
                "path": relative_path_string(path),
                "error": f"{type(exc).__name__}: {exc}",
                "loaded": False,
            }
    payload["m6_diagnostic_fixtures"] = fixture_section
    return payload


def build_environment_report(
    *,
    repo_root: Path,
    benchmark_root: Path,
    model_root: Path,
    output_root: Path,
    docs_output: Path,
    e5_dir: Optional[Path],
    memory_before: Optional[Dict[str, Any]] = None,
    memory_after: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "environment": collect_environment(repo_root),
        "memory_mb": {
            "before_evaluation": memory_before or {},
            "after_evaluation": memory_after or {},
            "notes": (
                "Process memory snapshots are host-specific and include loaded "
                "model/runtime memory only for the process running the evaluation."
            ),
        },
        "paths": {
            "repository": "repository root",
            "benchmark_root": relative_path_string(benchmark_root),
            "model_root": relative_path_string(model_root),
            "output_root": relative_path_string(output_root),
            "docs_output": relative_path_string(docs_output),
            "e5_assets_directory_label": (
                relative_path_string(e5_dir) if e5_dir is not None else None
            ),
        },
        "e5_assets_available": e5_dir is not None,
    }


def _write_integrity_only(
    *,
    report_root: Path,
    integrity_payload: Dict[str, Any],
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    return write_report_file(
        report_root,
        "integrity.json",
        {"system": "integrity", **integrity_payload},
        generated_at=generated_at,
    )


def run_evaluation(
    *,
    benchmark_root: Optional[Path] = None,
    model_root: Optional[Path] = None,
    e5_dir: Optional[Path] = None,
    output_root: Optional[Path] = None,
    docs_output: Optional[Path] = None,
    fixture_root: Optional[Path] = None,
    skip_robustness: bool = False,
    integrity_only: bool = False,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the M6 evaluation pipeline and write reports/artifacts/docs."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    benchmark = (
        Path(benchmark_root).expanduser().resolve()
        if benchmark_root is not None
        else Path(DEFAULT_BENCHMARK_ROOT)
    )
    model = (
        Path(model_root).expanduser().resolve()
        if model_root is not None
        else Path(DEFAULT_MODEL_ROOT)
    )
    output = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else Path(DEFAULT_EVALUATION_ROOT)
    )
    docs = (
        Path(docs_output).expanduser().resolve()
        if docs_output is not None
        else Path(DEFAULT_DOCS_REPORT)
    )
    fixtures = (
        Path(fixture_root).expanduser().resolve()
        if fixture_root is not None
        else Path(DEFAULT_FIXTURE_ROOT)
    )
    report_root = output / "reports"

    examples, integrity = verify_dataset_and_artifacts(benchmark, model)
    integrity_payload = build_integrity_payload(integrity, fixture_root=fixtures)

    if not integrity.get("all_integrity_checks_passed"):
        document = _write_integrity_only(
            report_root=report_root, integrity_payload=integrity_payload
        )
        return {
            "exit_code": 1,
            "integrity_passed": False,
            "integrity_failures": list(integrity.get("failures") or []),
            "integrity_report": document,
            "integrity_only": integrity_only,
        }

    if integrity_only:
        document = _write_integrity_only(
            report_root=report_root, integrity_payload=integrity_payload
        )
        return {
            "exit_code": 0,
            "integrity_passed": True,
            "integrity_failures": [],
            "integrity_report": document,
            "integrity_only": True,
        }

    resolved_e5 = resolve_e5_directory(e5_dir)
    memory_before = memory_snapshot()
    started = time.perf_counter()
    execution_errors: List[str] = []

    test_examples = sorted(
        (example for example in examples if example.split == "test"),
        key=lambda example: str(example.example_id),
    )
    cache = ExtractionCache(benchmark)

    legacy_result = evaluate_legacy_heuristics(test_examples, cache, tracks=None)
    semantic_result = evaluate_semantic(
        test_examples,
        cache,
        model_root=model,
        e5_dir=resolved_e5,
        tracks=None,
    )
    context_fixtures_result = evaluate_context_fixtures(
        fixture_path=fixtures / CONTEXT_FIXTURE_FILE
    )
    cross_fixtures_result = evaluate_cross_document_fixtures(
        fixture_path=fixtures / CROSS_FIXTURE_FILE
    )
    context_benchmark_result = evaluate_context_trigger_benchmark(
        test_examples,
        cache,
        tracks=ABLATION_TRACKS,
    )
    ablation_result = evaluate_ablation(
        test_examples,
        cache,
        model_root=model,
        e5_dir=resolved_e5,
        tracks=ABLATION_TRACKS,
        legacy_result=legacy_result,
        semantic_result=semantic_result,
        context_result=context_benchmark_result,
    )
    robustness_result: Optional[Dict[str, Any]] = None
    if not skip_robustness:
        robustness_result = evaluate_robustness(
            model_root=model, e5_dir=resolved_e5
        )

    checks = _execution_checks(
        integrity=integrity,
        context_fixtures_result=context_fixtures_result,
        cross_fixtures_result=cross_fixtures_result,
        semantic_result=semantic_result,
        robustness_result=robustness_result,
        skip_robustness=skip_robustness,
        execution_errors=execution_errors,
    )
    exit_code = 0 if checks["all_ok"] else 1
    memory_after = memory_snapshot()
    environment_report = build_environment_report(
        repo_root=root,
        benchmark_root=benchmark,
        model_root=model,
        output_root=output,
        docs_output=docs,
        e5_dir=resolved_e5,
        memory_before=memory_before,
        memory_after=memory_after,
    )
    execution = {
        "exit_code": exit_code,
        "errors": execution_errors,
        "integrity_only": False,
        "skip_robustness": bool(skip_robustness),
        "duration_seconds": round(time.perf_counter() - started, 3),
        "checks": checks,
    }
    outputs = write_evaluation_outputs(
        output_root=output,
        docs_output=docs,
        integrity_report=integrity_payload,
        legacy_result=legacy_result,
        semantic_result=semantic_result,
        context_fixtures_result=context_fixtures_result,
        cross_document_fixtures_result=cross_fixtures_result,
        context_benchmark_result=context_benchmark_result,
        ablation_result=ablation_result,
        robustness_result=robustness_result,
        environment_report=environment_report,
        execution=execution,
        repo_root=root,
        benchmark_root=benchmark,
        model_root=model,
        fixture_root=fixtures,
    )
    return {
        "exit_code": exit_code,
        "integrity_passed": True,
        "integrity_failures": [],
        "checks": checks,
        "semantic_available": bool(
            (semantic_result.get("summary") or {}).get("available")
        ),
        "robustness_skipped": bool(skip_robustness),
        "e5_directory_label": (
            relative_path_string(resolved_e5) if resolved_e5 is not None else None
        ),
        "outputs": outputs,
    }


def _execution_checks(
    *,
    integrity: Dict[str, Any],
    context_fixtures_result: Dict[str, Any],
    cross_fixtures_result: Dict[str, Any],
    semantic_result: Dict[str, Any],
    robustness_result: Optional[Dict[str, Any]],
    skip_robustness: bool,
    execution_errors: Sequence[str],
) -> Dict[str, Any]:
    context_summary = context_fixtures_result.get("summary") or {}
    cross_summary = cross_fixtures_result.get("summary") or {}
    semantic_summary = semantic_result.get("summary") or {}
    semantic_available = bool(semantic_summary.get("available"))
    reproduction = semantic_summary.get("frozen_reproduction_check") or {}
    semantic_reproduction_ok = (
        bool(reproduction.get("reproduced")) if semantic_available else True
    )
    context_ok = bool(
        (context_summary.get("validation") or {}).get("all_cases_passed")
    )
    cross_ok = bool((cross_summary.get("validation") or {}).get("all_cases_passed"))
    controls = cross_summary.get("single_document_negative_controls") or {}
    controls_ok = bool(
        controls.get("all_zero_findings") and controls.get("all_completed")
    )
    robustness_ok = True
    robustness_failed = 0
    if not skip_robustness and robustness_result is not None:
        robustness_summary = robustness_result.get("summary") or {}
        robustness_failed = int(robustness_summary.get("checks_failed") or 0)
        robustness_ok = robustness_failed == 0
    integrity_ok = bool(integrity.get("all_integrity_checks_passed"))
    all_ok = all(
        [
            integrity_ok,
            context_ok,
            cross_ok,
            controls_ok,
            semantic_reproduction_ok,
            robustness_ok,
            not list(execution_errors),
        ]
    )
    return {
        "integrity_ok": integrity_ok,
        "context_fixture_validation_ok": context_ok,
        "cross_document_fixture_validation_ok": cross_ok,
        "single_document_negative_controls_ok": controls_ok,
        "semantic_available": semantic_available,
        "semantic_reproduction_required": semantic_available,
        "semantic_reproduction_ok": (
            semantic_reproduction_ok if semantic_available else None
        ),
        "robustness_skipped": bool(skip_robustness),
        "robustness_failed_check_count": robustness_failed,
        "robustness_ok": robustness_ok,
        "execution_errors": list(execution_errors),
        "all_ok": all_ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.final_evaluation",
        description=(
            "Stage 5 Milestone 6 final evaluation: verifies frozen benchmark/Stage 4 "
            "integrity, runs legacy/semantic/context/cross/ablation/robustness "
            "evaluations, and writes reproducible reports under "
            "data/evaluation/stage5_m6/ plus docs/stage5_m6_evaluation.md."
        ),
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=None,
        help="Sealed benchmark root (default: data/benchmark/full).",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Frozen Stage 4 model root (default: data/models/stage4).",
    )
    parser.add_argument(
        "--e5-dir",
        type=Path,
        default=None,
        help=(
            "Verified Stage 0 E5 assets directory. If omitted, the existing E5 "
            "resolution order is tried; missing assets make the semantic runtime "
            "unavailable instead of failing."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output root for reports/ and predictions/ (default: data/evaluation/stage5_m6).",
    )
    parser.add_argument(
        "--docs-output",
        type=Path,
        default=None,
        help="Generated Markdown report path (default: docs/stage5_m6_evaluation.md).",
    )
    parser.add_argument(
        "--skip-robustness",
        action="store_true",
        help="Skip operational API robustness checks (non-blocking).",
    )
    parser.add_argument(
        "--integrity-only",
        action="store_true",
        help="Only verify dataset/frozen-artifact integrity and write integrity.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(
            benchmark_root=args.benchmark_root,
            model_root=args.model_root,
            e5_dir=args.e5_dir,
            output_root=args.output_root,
            docs_output=args.docs_output,
            skip_robustness=args.skip_robustness,
            integrity_only=args.integrity_only,
        )
    except Exception as exc:  # noqa: BLE001 - CLI must fail with a clear code
        print(f"M6 evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if result.get("integrity_only"):
        if result.get("integrity_passed"):
            print("M6 integrity check passed.")
            return 0
        print("M6 integrity check FAILED:", file=sys.stderr)
        for failure in result.get("integrity_failures") or []:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    if not result.get("integrity_passed"):
        print("M6 integrity check FAILED; evaluation aborted.", file=sys.stderr)
        for failure in result.get("integrity_failures") or []:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    outputs = result.get("outputs") or {}
    final_report = outputs.get("final_report") or {}
    execution = final_report.get("execution") or {}
    print(
        json.dumps(
            {
                "exit_code": result.get("exit_code"),
                "semantic_available": result.get("semantic_available"),
                "e5_directory_label": result.get("e5_directory_label"),
                "robustness_skipped": result.get("robustness_skipped"),
                "integrity_passed": execution.get("integrity_passed"),
                "context_fixture_validation_passed": execution.get(
                    "context_fixture_validation_passed"
                ),
                "cross_document_fixture_validation_passed": execution.get(
                    "cross_document_fixture_validation_passed"
                ),
                "single_document_negative_controls_passed": execution.get(
                    "single_document_negative_controls_passed"
                ),
                "semantic_frozen_reproduction_passed": execution.get(
                    "semantic_frozen_reproduction_passed"
                ),
                "robustness_failed_check_count": execution.get(
                    "robustness_failed_check_count"
                ),
                "report_root": outputs.get("report_root"),
                "prediction_root": outputs.get("prediction_root"),
                "docs_output": outputs.get("docs_output"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(result.get("exit_code") or 0)


__all__ = [
    "ABLATION_TRACKS",
    "build_environment_report",
    "build_integrity_payload",
    "build_parser",
    "main",
    "resolve_e5_directory",
    "run_evaluation",
]
