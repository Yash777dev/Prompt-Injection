"""Command-line interface for Stage 3 benchmark generation and validation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.benchmark.dataset import (
    DEFAULT_FULL_ROOT,
    DEFAULT_PILOT_ROOT,
    MANIFEST_FILE_NAME,
)
from app.benchmark.generator import generate_dataset
from app.benchmark.loader import load_manifest, verify_test_seal
from app.benchmark.validation import validate_dataset


def _default_output(mode: str) -> Path:
    return DEFAULT_PILOT_ROOT if mode == "pilot" else DEFAULT_FULL_ROOT


def _cmd_generate(args: argparse.Namespace) -> int:
    output = Path(args.output) if args.output else _default_output(args.mode)
    font = Path(args.font) if args.font else None
    manifest = generate_dataset(output, mode=args.mode, font_path=font)
    counts = manifest["counts"]
    print(f"Generated {manifest['dataset_id']} at {output}")
    print(
        "examples={} groups={} splits={} tracks={}".format(
            counts["example_count"],
            counts["scenario_group_count"],
            counts["example_splits"],
            counts["track_example_counts"],
        )
    )
    print(
        "near_duplicate_violations={} max_cross_split_similarity={}".format(
            manifest["near_duplicate"]["violation_count"],
            manifest["near_duplicate"]["max_cross_split_similarity"],
        )
    )
    print(f"test_seal_digest={manifest['test_seal_digest']}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_dataset(Path(args.root), expected_kind=args.kind)
    print(f"dataset_kind={report.get('dataset_kind')} valid={report['valid']}")
    if report.get("stats"):
        stats = report["stats"]
        print(
            "examples={} groups={} splits={}".format(
                stats["example_count"],
                stats["scenario_group_count"],
                stats["example_splits"],
            )
        )
        print(f"near_duplicate={report['near_duplicate']['violation_count']} max_similarity={report['near_duplicate']['max_cross_split_similarity']}")
        print(f"dataset_fingerprint={report.get('dataset_fingerprint')}")
    if report["errors"]:
        for error in report["errors"]:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    root = Path(args.root)
    manifest = load_manifest(root)
    counts = manifest["counts"]
    summary = {
        "dataset_id": manifest["dataset_id"],
        "dataset_kind": manifest["dataset_kind"],
        "review_status": manifest["review_status"],
        "example_count": counts["example_count"],
        "scenario_group_count": counts["scenario_group_count"],
        "example_splits": counts["example_splits"],
        "group_splits": counts["group_splits"],
        "track_group_counts": counts["track_group_counts"],
        "track_example_counts": counts["track_example_counts"],
        "track_group_splits": counts["track_group_splits"],
        "language_example_counts": counts["language_example_counts"],
        "label_example_counts": counts["label_example_counts"],
        "family_group_counts": counts["family_group_counts"],
        "format_group_counts": counts["format_group_counts"],
        "format_group_splits": counts["format_group_splits"],
        "hidden_mechanism_group_counts": counts["hidden_mechanism_group_counts"],
        "image_quality_counts": counts["image_quality_counts"],
        "image_quality_by_label": counts["image_quality_by_label"],
        "near_duplicate": {
            "threshold": manifest["near_duplicate"]["threshold"],
            "pairs_checked": manifest["near_duplicate"]["pairs_checked"],
            "violation_count": manifest["near_duplicate"]["violation_count"],
            "max_cross_split_similarity": manifest["near_duplicate"]["max_cross_split_similarity"],
        },
        "test_seal_digest": manifest["test_seal_digest"],
        "dataset_fingerprint": manifest["dataset_fingerprint"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _cmd_verify_seal(args: argparse.Namespace) -> int:
    summary = verify_test_seal(Path(args.root))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.benchmark",
        description="Stage 3 grouped multilingual prompt-injection benchmark tooling.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="Generate pilot or full dataset.")
    generate.add_argument("--mode", choices=("pilot", "full"), default="full")
    generate.add_argument("--output", default=None)
    generate.add_argument("--font", default=None)
    generate.set_defaults(func=_cmd_generate)

    validate = sub.add_parser("validate", help="Validate manifest, artifacts, leakage, and seal.")
    validate.add_argument("--root", required=True)
    validate.add_argument("--kind", choices=("pilot", "full"), default=None)
    validate.set_defaults(func=_cmd_validate)

    summary = sub.add_parser("summary", help="Print manifest summary.")
    summary.add_argument("--root", required=True)
    summary.set_defaults(func=_cmd_summary)

    seal = sub.add_parser("verify-seal", help="Verify sealed test split digest.")
    seal.add_argument("--root", required=True)
    seal.set_defaults(func=_cmd_verify_seal)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
