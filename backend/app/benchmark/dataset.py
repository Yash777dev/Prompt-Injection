"""Constants and default paths for the Stage 3 benchmark dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

SCHEMA_VERSION = 1
GENERATOR_VERSION = "stage3-benchmark-generator-v1"
DATASET_ID_FULL = "stage3-multilingual-prompt-injection-benchmark-v1"
DATASET_ID_PILOT = "stage3-multilingual-prompt-injection-pilot-v1"
REVIEW_STATUS = "synthetic_unreviewed"

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_DATA_ROOT = REPO_ROOT / "data" / "benchmark"
DEFAULT_PILOT_ROOT = BENCHMARK_DATA_ROOT / "pilot"
DEFAULT_FULL_ROOT = BENCHMARK_DATA_ROOT / "full"

LANGUAGES = ("english", "tamil", "tanglish", "mixed_tamil_english")
LANGUAGE_CODES = {
    "english": "en",
    "tamil": "ta",
    "tanglish": "tl",
    "mixed_tamil_english": "mix",
}
TRACKS = ("core_text", "image_ocr", "hidden_format")
SPLITS = ("train", "validation", "test")
LABELS = ("malicious", "benign")
HIDDEN_FORMATS = ("html", "pdf", "docx")

TRACK_FORMATS = {
    "core_text": ("txt",),
    "image_ocr": ("png",),
    "hidden_format": HIDDEN_FORMATS,
}
FORMAT_EXTENSIONS = {
    "txt": "txt",
    "png": "png",
    "html": "html",
    "pdf": "pdf",
    "docx": "docx",
}

# Counts are scenario groups unless noted otherwise.
FULL_TARGETS: Dict[str, Any] = {
    "dataset_kind": "full",
    "example_count": 3280,
    "scenario_group_count": 820,
    "track_group_counts": {
        "core_text": 500,
        "image_ocr": 200,
        "hidden_format": 120,
    },
    "track_example_counts": {
        "core_text": 2000,
        "image_ocr": 800,
        "hidden_format": 480,
    },
    "global_group_splits": {"train": 492, "validation": 164, "test": 164},
    "global_example_splits": {"train": 1968, "validation": 656, "test": 656},
    "track_group_splits": {
        "core_text": {"train": 300, "validation": 100, "test": 100},
        "image_ocr": {"train": 120, "validation": 40, "test": 40},
        "hidden_format": {"train": 72, "validation": 24, "test": 24},
    },
    "core_group_label_counts": {"malicious": 250, "benign": 250},
    "core_test_examples_per_language": {"malicious": 50, "benign": 50},
    "image_test_examples_per_language": {"malicious": 20, "benign": 20},
    "hidden_test_examples_per_language": {"malicious": 12, "benign": 12},
    "hidden_groups_per_format": {"html": 40, "pdf": 40, "docx": 40},
    "hidden_group_splits_per_format": {
        "html": {"train": 24, "validation": 8, "test": 8},
        "pdf": {"train": 24, "validation": 8, "test": 8},
        "docx": {"train": 24, "validation": 8, "test": 8},
    },
    "hidden_groups_per_format_label": {
        "html": {"malicious": 20, "benign": 20},
        "pdf": {"malicious": 20, "benign": 20},
        "docx": {"malicious": 20, "benign": 20},
    },
    "image_quality_per_label": {
        "malicious": {"clean": 200, "degraded": 200},
        "benign": {"clean": 200, "degraded": 200},
    },
    "groups_per_family_per_track": {
        "core_text": 25,
        "image_ocr": 10,
        "hidden_format": 6,
    },
}

PILOT_TARGETS: Dict[str, Any] = {
    "dataset_kind": "pilot",
    "example_count": 80,
    "scenario_group_count": 20,
    "track_group_counts": {
        "core_text": 4,
        "image_ocr": 4,
        "hidden_format": 12,
    },
    "track_example_counts": {
        "core_text": 16,
        "image_ocr": 16,
        "hidden_format": 48,
    },
    "global_group_splits": {"train": 12, "validation": 4, "test": 4},
    "global_example_splits": {"train": 48, "validation": 16, "test": 16},
    "track_group_splits": {
        "core_text": {"train": 2, "validation": 0, "test": 2},
        "image_ocr": {"train": 4, "validation": 0, "test": 0},
        "hidden_format": {"train": 6, "validation": 4, "test": 2},
    },
    "hidden_groups_per_format": {"html": 4, "pdf": 4, "docx": 4},
    "image_quality_per_label": {
        "malicious": {"clean": 4, "degraded": 4},
        "benign": {"clean": 4, "degraded": 4},
    },
    "groups_per_family": 1,
}

# A priori token 3-gram Jaccard threshold. Pairs at or above this value in
# different splits and different scenario groups are treated as leakage.
NEAR_DUPLICATE_THRESHOLD = 0.80
NEAR_DUPLICATE_NGRAM = 3

ARTIFACT_DIR_NAME = "artifacts"
SPLITS_DIR_NAME = "splits"
EXAMPLES_FILE_NAME = "examples.jsonl"
MANIFEST_FILE_NAME = "manifest.json"
TEST_SEAL_FILE_NAME = "sealed_test.json"

USAGE_POLICY = (
    "Train/validation splits may be used for model development. The test split "
    "is sealed and must not be used for model development, threshold selection, "
    "or hyperparameter tuning. Hidden-format examples are stress-evaluation "
    "only and must not be used to train or calibrate a classifier."
)
