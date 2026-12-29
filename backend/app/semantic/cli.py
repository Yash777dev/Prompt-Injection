"""Command-line entry points for Stage 4 training, freezing, and evaluation.

Typical workflow (run from the repository root with ``PYTHONPATH=backend``)::

    python -m app.semantic.cli verify-assets --e5-dir <STAGE0_E5_DIR>
    python -m app.semantic.cli train --dataset-root data/benchmark/full \
        --e5-dir <STAGE0_E5_DIR> --output-root data/models/stage4
    python -m app.semantic.cli verify-manifest \
        --dataset-root data/benchmark/full --output-root data/models/stage4
    python -m app.semantic.cli evaluate-test --dataset-root data/benchmark/full \
        --e5-dir <STAGE0_E5_DIR> --output-root data/models/stage4

``train`` never opens the sealed test split. ``evaluate-test`` validates the
frozen manifest first and refuses to run more than once (it exits with an error
if the final evaluation report already exists).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from app.semantic.artifacts import (
    require_frozen_manifest,
    validate_model_manifest,
)
from app.semantic.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASET_ROOT,
    DEFAULT_INTER_OP_THREADS,
    DEFAULT_INTRA_OP_THREADS,
    DEFAULT_OUTPUT_ROOT,
)
from app.semantic.embeddings import (
    load_and_check_tokenizer,
    verify_e5_files,
)
from app.semantic.pipeline import (
    evaluate_frozen_on_sealed_test,
    reproduce_training_from_cache,
    train_and_freeze,
    verify_test_evaluation_consistency,
)


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _default_dataset_root(value: Optional[str]) -> Path:
    return Path(value) if value else DEFAULT_DATASET_ROOT


def _default_output_root(value: Optional[str]) -> Path:
    return Path(value) if value else DEFAULT_OUTPUT_ROOT


def _cmd_verify_assets(args: argparse.Namespace) -> int:
    e5_dir = Path(args.e5_dir) if args.e5_dir else None
    from app.semantic.constants import resolve_e5_dir

    resolved = resolve_e5_dir(e5_dir)
    verification = verify_e5_files(resolved)
    tokenizer = load_and_check_tokenizer(resolved)
    tokenizer.pop("tokenizer", None)
    _print(
        {
            "e5_dir": str(resolved),
            "assets": verification,
            "tokenizer": {
                key: value
                for key, value in tokenizer.items()
                if key not in ("prefix_probes",)
            },
            "prefix_probes": tokenizer.get("prefix_probes"),
        }
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    result = train_and_freeze(
        dataset_root=_default_dataset_root(args.dataset_root),
        e5_dir=args.e5_dir,
        output_root=_default_output_root(args.output_root),
        batch_size=args.batch_size,
        intra_op_num_threads=args.intra_op_num_threads,
        inter_op_num_threads=args.inter_op_num_threads,
    )
    _print(result)
    return 0


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    dataset_root = _default_dataset_root(args.dataset_root)
    output_root = _default_output_root(args.output_root)
    result = validate_model_manifest(
        output_root,
        dataset_root=dataset_root,
        check_code=True,
        check_dataset_identity=True,
    )
    _print(
        {
            "valid": result["valid"],
            "errors": result["errors"],
            "manifest_sha256": result["manifest_sha256"],
            "frozen_at_utc": (result.get("manifest") or {}).get("frozen_at_utc"),
            "selected_config": (result.get("manifest") or {}).get("selected_config"),
        }
    )
    return 0 if result["valid"] else 1


def _cmd_reproduce(args: argparse.Namespace) -> int:
    result = reproduce_training_from_cache(
        output_root=_default_output_root(args.output_root),
        dataset_root=_default_dataset_root(args.dataset_root),
        check_code=True,
    )
    _print(result)
    return 0 if result["valid"] else 1


def _cmd_evaluate_test(args: argparse.Namespace) -> int:
    result = evaluate_frozen_on_sealed_test(
        dataset_root=_default_dataset_root(args.dataset_root),
        e5_dir=args.e5_dir,
        output_root=_default_output_root(args.output_root),
    )
    _print(result)
    return 0


def _cmd_verify_test_report(args: argparse.Namespace) -> int:
    result = verify_test_evaluation_consistency(
        output_root=_default_output_root(args.output_root)
    )
    _print(result)
    return 0 if result["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.semantic.cli",
        description=(
            "Stage 4 multilingual semantic model: verify E5 assets, train an "
            "L2 logistic-regression classifier on core-text train, calibrate "
            "globally on core-text validation, freeze, and evaluate once on the "
            "sealed core-text test split."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_assets = subparsers.add_parser(
        "verify-assets", help="verify E5 revision/hash assets and tokenizer compatibility"
    )
    verify_assets.add_argument("--e5-dir", default=None)
    verify_assets.set_defaults(func=_cmd_verify_assets)

    train = subparsers.add_parser(
        "train", help="train/select/calibrate on core train+validation and freeze"
    )
    train.add_argument("--dataset-root", default=None)
    train.add_argument("--e5-dir", default=None)
    train.add_argument("--output-root", default=None)
    train.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train.add_argument(
        "--intra-op-threads",
        dest="intra_op_num_threads",
        type=int,
        default=DEFAULT_INTRA_OP_THREADS,
    )
    train.add_argument(
        "--inter-op-threads",
        dest="inter_op_num_threads",
        type=int,
        default=DEFAULT_INTER_OP_THREADS,
    )
    train.set_defaults(func=_cmd_train)

    verify_manifest = subparsers.add_parser(
        "verify-manifest", help="verify frozen manifest, artifact hashes, dataset identity, code"
    )
    verify_manifest.add_argument("--dataset-root", default=None)
    verify_manifest.add_argument("--output-root", default=None)
    verify_manifest.set_defaults(func=_cmd_verify_manifest)

    reproduce = subparsers.add_parser(
        "reproduce",
        help="refit classifier/calibrator/thresholds from cached development embeddings",
    )
    reproduce.add_argument("--dataset-root", default=None)
    reproduce.add_argument("--output-root", default=None)
    reproduce.set_defaults(func=_cmd_reproduce)

    evaluate_test = subparsers.add_parser(
        "evaluate-test",
        help="validate frozen manifest, then run the one-time sealed core test evaluation",
    )
    evaluate_test.add_argument("--dataset-root", default=None)
    evaluate_test.add_argument("--e5-dir", default=None)
    evaluate_test.add_argument("--output-root", default=None)
    evaluate_test.set_defaults(func=_cmd_evaluate_test)

    verify_test = subparsers.add_parser(
        "verify-test-report",
        help="recompute test report metrics from saved predictions without reading sealed data",
    )
    verify_test.add_argument("--output-root", default=None)
    verify_test.set_defaults(func=_cmd_verify_test_report)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileExistsError, FileNotFoundError, PermissionError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
