"""Safe loader helpers for the Stage 3 benchmark.

The test split is sealed: loader helpers exclude it by default, and reading it
requires an explicit ``unseal_test=True`` argument. No model training or
calibration is performed by this module.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.benchmark import checks
from app.benchmark.dataset import (
    EXAMPLES_FILE_NAME,
    MANIFEST_FILE_NAME,
    TEST_SEAL_FILE_NAME,
)
from app.benchmark.models import BenchmarkExample, TestSeal


def load_manifest(root: Path) -> Dict[str, Any]:
    return json.loads((Path(root) / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))


def _read_all_examples(root: Path) -> List[BenchmarkExample]:
    path = Path(root) / EXAMPLES_FILE_NAME
    examples: List[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(BenchmarkExample.model_validate(json.loads(line)))
    return examples


def load_development_examples(root: Path) -> List[BenchmarkExample]:
    """Return train and validation examples only; the sealed test split is excluded."""
    return [e for e in _read_all_examples(root) if e.split != "test"]


def load_split(
    root: Path, split: str, *, unseal_test: bool = False
) -> List[BenchmarkExample]:
    """Load one split. Accessing the test split requires ``unseal_test=True``."""
    if split == "test" and not unseal_test:
        raise PermissionError(
            "The Stage 3 test split is sealed. Pass unseal_test=True only for "
            "final one-time evaluation; never use it for training, tuning, or calibration."
        )
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unsupported split: {split!r}")
    return [e for e in _read_all_examples(root) if e.split == split]


def verify_test_seal(root: Path) -> Dict[str, Any]:
    """Verify sealed_test.json and return a small integrity summary."""
    root = Path(root)
    seal_path = root / TEST_SEAL_FILE_NAME
    raw = seal_path.read_bytes()
    seal = TestSeal.model_validate_json(raw.decode("utf-8"))
    expected_digest = checks.test_seal_digest(seal.records)
    if expected_digest != seal.seal_sha256:
        raise ValueError("test seal digest does not match sealed records")
    manifest = load_manifest(root)
    if manifest.get("test_seal_digest") != seal.seal_sha256:
        raise ValueError("manifest test_seal_digest does not match sealed_test.json")
    if manifest.get("files", {}).get("sealed_test", {}).get("sha256") != checks.sha256_bytes(raw):
        raise ValueError("manifest sealed_test file hash does not match sealed_test.json")
    if not manifest.get("test_set_sealed") is True:
        raise ValueError("manifest does not mark the test set as sealed")
    return {
        "sealed": True,
        "record_count": seal.record_count,
        "seal_sha256": seal.seal_sha256,
        "dataset_id": seal.dataset_id,
    }
