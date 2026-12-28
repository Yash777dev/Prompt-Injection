"""CLI entry point for the Stage 2 OCR-quality evaluation runner."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from app.ocr_evaluation.dataset import DEFAULT_MANIFEST_PATH
from app.ocr_evaluation.runner import evaluate_dataset


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _print_group(label: str, metrics: Dict[str, Any]) -> None:
    print(
        f"{label}: cases={metrics['cases']} "
        f"CER(macro)={_fmt(metrics['cer_macro'])} "
        f"CER(micro)={_fmt(metrics['cer_micro'])} "
        f"WER(macro)={_fmt(metrics['wer_macro'])} "
        f"WER(micro)={_fmt(metrics['wer_micro'])} "
        f"snippet_recall={_fmt(metrics['suspicious_snippet_recall'])} "
        f"({metrics['matched_snippets']}/{metrics['total_snippets']})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate OCR quality on the controlled Tamil-English images. "
            "This does not run prompt-injection detectors or detector metrics."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the OCR evaluation manifest JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the full JSON report.",
    )
    parser.add_argument(
        "--tesseract-cmd",
        default=None,
        help="Optional explicit path to the Tesseract executable.",
    )
    args = parser.parse_args(argv)

    if args.tesseract_cmd:
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
        except ImportError:
            print("pytesseract is not importable; --tesseract-cmd was ignored.")

    report = evaluate_dataset(args.dataset, output_path=args.output)
    summary = report["summary"]
    print(
        f"OCR evaluation dataset={report['dataset_id']} "
        f"validation_status={report['validation_status']} "
        f"cases={summary['total_cases']}"
    )
    print(
        "OCR status counts: "
        + ", ".join(
            f"{key}={value}"
            for key, value in summary["ocr_status_counts"].items()
        )
    )
    print(
        "Language-pack availability: "
        + ", ".join(
            f"{lang}={stats['available_runs']}/{stats['total_runs']}"
            for lang, stats in summary["availability_by_language"].items()
        )
    )
    _print_group("overall", summary["overall"])
    for language, metrics in summary["by_language"].items():
        _print_group(f"language={language}", metrics)
    for quality, metrics in summary["by_quality"].items():
        _print_group(f"quality={quality}", metrics)
    retention = summary["evidence_retention"]
    print(
        "Evidence retention: "
        f"tokens={retention['total_ocr_tokens']} "
        f"with_confidence={retention['tokens_with_confidence']} "
        f"with_bbox={retention['tokens_with_bbox']} "
        f"with_valid_offsets={retention['tokens_with_valid_offsets']} "
        f"low_confidence={retention['low_confidence_tokens']} "
        f"all_ocr_cases_complete={retention['all_ocr_cases_evidence_complete']}"
    )
    if args.output:
        print(f"Wrote report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
