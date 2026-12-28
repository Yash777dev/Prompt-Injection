"""Constants, verified Stage 0 E5 asset hashes, and selection policy for Stage 4."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from app.benchmark.dataset import DEFAULT_FULL_ROOT, REPO_ROOT

SCRIPT_VERSION = "stage4-semantic-train-eval-v1"
MANIFEST_FORMAT_VERSION = 1

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_SOURCE_URL = "https://huggingface.co/intfloat/multilingual-e5-small"

# These hashes were verified in Stage 0 and are re-verified before every model
# load in Stage 4. Sizes are exact byte lengths.
E5_ARTIFACT_SPECS: Dict[str, Dict[str, Any]] = {
    "o4": {
        "key": "o4",
        "filename": "model_O4.onnx",
        "relative_path": "model_O4.onnx",
        "bytes": 235_052_531,
        "sha256": "4654c156f3e4171abc9c716cdb771bf9116455d15ac1aab364aeeede0e3205b0",
        "role": "primary_verified_O4_candidate",
        "selectable": True,
        "priority": 0,
    },
    "fp32": {
        "key": "fp32",
        "filename": "model.onnx",
        "relative_path": "model.onnx",
        "bytes": 470_268_510,
        "sha256": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        "role": "FP32_fallback_and_comparison_candidate",
        "selectable": True,
        "priority": 1,
    },
    "qint8_avx512_vnni": {
        "key": "qint8_avx512_vnni",
        "filename": "model_qint8_avx512_vnni.onnx",
        "relative_path": "model_qint8_avx512_vnni.onnx",
        "bytes": 118_346_824,
        "sha256": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
        "role": "not_selectable_AVX512_VNNI_quantized_must_not_become_default",
        "selectable": False,
        "priority": None,
    },
}

SELECTABLE_ARTIFACT_KEYS = ("o4", "fp32")
PRIMARY_ARTIFACT_KEY = "o4"
FORBIDDEN_DEFAULT_ARTIFACT_KEYS = ("qint8_avx512_vnni",)

# Relative paths under the Stage 0 e5 directory. The tokenizer/config files
# are verified before loading the tokenizer and before any model inference.
E5_CONFIG_FILES: Dict[str, Dict[str, Any]] = {
    "onnx/tokenizer.json": {
        "bytes": 17_082_730,
        "sha256": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    },
    "onnx/sentencepiece.bpe.model": {
        "bytes": 5_069_051,
        "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    },
    "onnx/tokenizer_config.json": {
        "bytes": 443,
        "sha256": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    },
    "onnx/special_tokens_map.json": {
        "bytes": 167,
        "sha256": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    },
    "onnx/config.json": {
        "bytes": 653,
        "sha256": "bbb7c1333fc4b3e27fbc9cd5d2070aabcc1d4dfb99917c3633e772f97545a6b6",
    },
    "config.json": {
        "bytes": 655,
        "sha256": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    },
    "modules.json": {
        "bytes": 387,
        "sha256": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    },
}

TOKENIZER_JSON_RELATIVE = "onnx/tokenizer.json"
PAD_TOKEN = "<pad>"
PAD_ID = 1  # Explicitly verified; never assume padding id zero.
PAD_TYPE_ID = 0
CLS_ID = 0
SEP_ID = 2
UNK_ID = 3
MAX_LENGTH = 512
EMBEDDING_DIMENSION = 384
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
OUTPUT_NAME = "last_hidden_state"

PREFIX_SPECS: Dict[str, str] = {
    "query": "query: ",
    "passage": "passage: ",
    "none": "",
}
PREFIX_PRIORITY = ("query", "passage", "none")
INITIAL_PREFIX_CONVENTION = "query"

POOLING_METHODS = ("mean", "cls")
POOLING_PRIORITY = ("mean", "cls")

# L2-regularized logistic regression. scikit-learn 1.10 uses ``alpha`` where
# alpha = 1 / C_equivalent and the pure-L2 setting is l1_ratio = 0.0.
L1_RATIO = 0.0
ALPHA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
TOLERANCE = 1e-8
MAX_ITER = 5000
ARTIFACT_EQUIVALENCE_MARGIN = 0.002

CV_FOLDS = 5
FPR_BUDGETS = (0.01, 0.05, 0.10)
PRIMARY_FPR_BUDGET = 0.05
CALIBRATION_BINS = 10

DEFAULT_BATCH_SIZE = 16
DEFAULT_INTRA_OP_THREADS = 4
DEFAULT_INTER_OP_THREADS = 1

CORE_TRAIN_EXAMPLES = 1200
CORE_TRAIN_GROUPS = 300
CORE_VALIDATION_EXAMPLES = 400
CORE_VALIDATION_GROUPS = 100
CORE_TEST_EXAMPLES = 400
CORE_TEST_GROUPS = 100
CORE_LANGUAGES = ("english", "tamil", "tanglish", "mixed_tamil_english")
CORE_LABELS = ("benign", "malicious")

DEFAULT_DATASET_ROOT = DEFAULT_FULL_ROOT
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "models" / "stage4"
MODEL_MANIFEST_FILE_NAME = "model_manifest.json"
TRAINING_REPORT_RELATIVE = "reports/training_report.json"
TEST_EVALUATION_REPORT_RELATIVE = "reports/test_evaluation.json"
ARTIFACTS_DIR_NAME = "artifacts"
REPORTS_DIR_NAME = "reports"

OCR_CONFIGURATION_REFERENCE: Dict[str, Any] = {
    "verified_in_stage": "Stage 0 / Stage 2",
    "languages": "tam+eng",
    "tesseract_psm": 6,
    "tessdata_variant": "tessdata_best",
    "documentation": "docs/ocr_validation.md",
    "stage2_validation_report": "data/ocr_eval/results/ocr_validation_report.json",
    "used_in_stage4_training_or_evaluation": False,
    "note": (
        "Stage 4 trains and evaluates on Stage 3 core text only. The verified "
        "OCR configuration is recorded for reproducibility reference and is "
        "not used by the frozen semantic classifier."
    ),
}

DATASET_USAGE_POLICY: Dict[str, Any] = {
    "training_and_cv": "core_text / train only (1200 examples, 300 groups)",
    "probability_calibration": "core_text / validation only (400 examples, 100 groups)",
    "threshold_selection": "core_text / validation only (global thresholds)",
    "final_evaluation": "core_text / test only (400 examples, 100 groups), unsealed once after freeze",
    "excluded_from_training_and_calibration": [
        "image_ocr",
        "hidden_format",
        "sealed test split before model freeze",
    ],
    "external_datasets_used": False,
    "language_specific_calibrators": False,
    "primary_threshold_rule": (
        "global validation threshold maximizing validation macro F1 subject "
        "to validation FPR <= 5%"
    ),
}


def artifact_spec(artifact_key: str) -> Dict[str, Any]:
    """Return a selectable E5 artifact specification or raise ``ValueError``."""
    if artifact_key in FORBIDDEN_DEFAULT_ARTIFACT_KEYS:
        raise ValueError(
            "The AVX-512 VNNI quantized artifact is not selectable and must not "
            "become the default. Use 'o4' (primary) or 'fp32' (fallback)."
        )
    spec = E5_ARTIFACT_SPECS.get(artifact_key)
    if spec is None or not spec.get("selectable"):
        raise ValueError(f"unsupported or non-selectable E5 artifact: {artifact_key!r}")
    return spec


def resolve_e5_dir(explicit: Optional[Path | str] = None) -> Path:
    """Resolve the Stage 0 E5 asset directory without downloading anything.

    Priority: explicit argument, ``STAGE4_E5_DIR``, ``STAGE0_E5_DIR``,
    ``<repo>/data/models/e5``, then a Stage 0 temp path under the current
    user's temp directory.
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for env_name in ("STAGE4_E5_DIR", "STAGE0_E5_DIR"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))
    candidates.append(REPO_ROOT / "data" / "models" / "e5")
    candidates.append(Path(tempfile.gettempdir()) / "opencode" / "stage0" / "e5")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "E5 asset directory not found. Pass --e5-dir or set STAGE4_E5_DIR. "
        f"Searched: {searched}"
    )
