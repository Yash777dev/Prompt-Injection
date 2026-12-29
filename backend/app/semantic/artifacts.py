"""Deterministic artifact serialization, hashing, and frozen-manifest validation."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from app.benchmark.dataset import MANIFEST_FILE_NAME, REPO_ROOT
from app.semantic.constants import (
    ARTIFACTS_DIR_NAME,
    CALIBRATION_BINS,
    E5_ARTIFACT_SPECS,
    E5_CONFIG_FILES,
    EMBEDDING_DIMENSION,
    FPR_BUDGETS,
    MANIFEST_FORMAT_VERSION,
    MODEL_ID,
    MODEL_MANIFEST_FILE_NAME,
    MODEL_REVISION,
    OCR_CONFIGURATION_REFERENCE,
    PAD_ID,
    PAD_TOKEN,
    POOLING_METHODS,
    PREFIX_SPECS,
    PRIMARY_ARTIFACT_KEY,
    PRIMARY_FPR_BUDGET,
    SCRIPT_VERSION,
    SELECTABLE_ARTIFACT_KEYS,
    TRAINING_REPORT_RELATIVE,
    TEST_EVALUATION_REPORT_RELATIVE,
    artifact_spec,
)
from app.semantic.data import dataset_metadata
from app.semantic.embeddings import sha256_bytes, sha256_file

SEMANTIC_DIR_RELATIVE = Path("backend") / "app" / "semantic"


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def write_canonical_json(path: Path | str, payload: Any) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = canonical_json_bytes(payload)
    path.write_bytes(payload_bytes)
    return {
        "path": path.as_posix().split("/")[-1],
        "bytes": int(len(payload_bytes)),
        "sha256": sha256_bytes(payload_bytes),
    }


def file_record(root: Path | str, relative_path: str) -> Dict[str, Any]:
    root = Path(root)
    relative = Path(relative_path).as_posix()
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"artifact file missing: {path}")
    return {
        "relative_path": relative,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def verify_file_record(
    root: Path | str, record: Dict[str, Any], label: str
) -> List[str]:
    errors: List[str] = []
    root = Path(root)
    relative = str(record.get("relative_path") or record.get("path") or "")
    if not relative:
        return [f"{label}: missing relative path"]
    if relative.startswith("/") or "\\" in relative or ".." in relative.split("/"):
        return [f"{label}: unsafe relative path {relative!r}"]
    path = root / relative
    if not path.is_file():
        return [f"{label}: file missing at {relative}"]
    actual_bytes = int(path.stat().st_size)
    actual_sha = sha256_file(path)
    if actual_bytes != record.get("bytes"):
        errors.append(
            f"{label}: byte size mismatch for {relative}: {actual_bytes} != {record.get('bytes')}"
        )
    if actual_sha != record.get("sha256"):
        errors.append(
            f"{label}: SHA-256 mismatch for {relative}: {actual_sha} != {record.get('sha256')}"
        )
    return errors


def save_embedding_array(path: Path | str, array: np.ndarray) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(array, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(f"unexpected embedding array shape: {values.shape}")
    if not np.isfinite(values).all():
        raise FloatingPointError("embedding array contains non-finite values")
    with path.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    return {
        "relative_path": path.name,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "shape": [int(values.shape[0]), int(values.shape[1])],
        "dtype": "float32",
    }


def load_embedding_array(path: Path | str) -> np.ndarray:
    with Path(path).open("rb") as handle:
        array = np.load(handle, allow_pickle=False)
    values = np.asarray(array, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(f"unexpected embedding array shape: {values.shape}")
    if not np.isfinite(values).all():
        raise FloatingPointError("loading embedding array found non-finite values")
    return values


def semantic_source_files(repo_root: Path | str = REPO_ROOT) -> List[Path]:
    directory = Path(repo_root) / SEMANTIC_DIR_RELATIVE
    return sorted(
        path
        for path in directory.glob("*.py")
        if path.is_file() and "__pycache__" not in path.parts
    )


def semantic_source_state(repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    repo_root = Path(repo_root)
    files = semantic_source_files(repo_root)
    digest = hashlib.sha256()
    per_file: Dict[str, str] = {}
    for path in files:
        relative = path.relative_to(repo_root).as_posix()
        file_hash = sha256_file(path)
        per_file[relative] = file_hash
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return {
        "semantic_source_sha256": digest.hexdigest(),
        "source_file_count": len(per_file),
        "source_files": per_file,
    }


def git_state(repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    repo_root = Path(repo_root)

    def _run(args: Sequence[str]) -> bytes:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            return b""
        return completed.stdout

    head = _run(["rev-parse", "HEAD"]).decode("utf-8", errors="replace").strip()
    status_bytes = _run(["status", "--porcelain"])
    dirty = bool(status_bytes.strip())
    short = head[:7] if head else "unknown"
    return {
        "git_head": head or None,
        "git_dirty": bool(dirty),
        "code_revision": f"{short}{'-dirty' if dirty else ''}",
        "working_tree_status_sha256": sha256_bytes(status_bytes),
        "working_tree_status_line_count": int(len(status_bytes.splitlines())),
    }


def code_state(repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    state = git_state(repo_root)
    state.update(semantic_source_state(repo_root))
    state["evaluation_script_version"] = SCRIPT_VERSION
    return state


def build_embedding_index(
    *,
    artifact_key: str,
    prefix: str,
    pooling: str,
    max_length: int,
    batch_size: int,
    train_examples: Sequence[Any],
    validation_examples: Sequence[Any],
    train_array: np.ndarray,
    validation_array: np.ndarray,
) -> Dict[str, Any]:
    def _split_record(examples: Sequence[Any], array: np.ndarray) -> Dict[str, Any]:
        if len(examples) != array.shape[0]:
            raise ValueError("embedding index example count does not match array rows")
        return {
            "example_count": int(len(examples)),
            "example_ids": [e.example_id for e in examples],
            "scenario_group_ids": [e.scenario_group_id for e in examples],
            "languages": [e.language for e in examples],
            "labels": [1 if e.label == "malicious" else 0 for e in examples],
            "embedding_rows": int(array.shape[0]),
        }

    return {
        "format": "stage4-embedding-index-v1",
        "artifact_key": artifact_key,
        "prefix": prefix,
        "pooling": pooling,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "dtype": "float32",
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "train": _split_record(train_examples, train_array),
        "validation": _split_record(validation_examples, validation_array),
    }


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_classifier_artifact_payload(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if payload.get("format") != "stage4-l2-logistic-regression-v1":
        errors.append("classifier artifact format mismatch")
    if payload.get("type") != "L2-regularized logistic regression":
        errors.append("classifier artifact type mismatch")
    if payload.get("penalty") != "l2" or payload.get("l1_ratio") != 0.0:
        errors.append("classifier artifact is not configured as pure L2 regularization")
    coefficient = payload.get("coefficients")
    if not isinstance(coefficient, list) or len(coefficient) != EMBEDDING_DIMENSION:
        errors.append("classifier artifact coefficient dimension mismatch")
    elif not all(_is_finite_number(value) for value in coefficient):
        errors.append("classifier artifact contains non-finite coefficients")
    if not _is_finite_number(payload.get("intercept")):
        errors.append("classifier artifact intercept is not finite")
    alpha = payload.get("alpha")
    if not _is_finite_number(alpha) or float(alpha) <= 0:
        errors.append("classifier artifact alpha is invalid")
    elif _is_finite_number(payload.get("C_equivalent")):
        if abs(float(payload["C_equivalent"]) - 1.0 / float(alpha)) > 1e-12:
            errors.append("classifier artifact C_equivalent is inconsistent with alpha")
    else:
        errors.append("classifier artifact C_equivalent is missing")
    if payload.get("classes") != ["benign", "malicious"]:
        errors.append("classifier artifact classes mismatch")
    if payload.get("feature_dimension") != EMBEDDING_DIMENSION:
        errors.append("classifier artifact feature_dimension mismatch")
    return errors


def validate_calibrator_artifact_payload(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if payload.get("format") != "stage4-global-platt-calibrator-v1":
        errors.append("calibrator artifact format mismatch")
    if payload.get("type") != "global_platt_scaling":
        errors.append("calibrator artifact type mismatch")
    if payload.get("fit_split") != "validation":
        errors.append("calibrator must be fitted only on validation")
    if payload.get("language_specific_calibrators") not in (None, False):
        errors.append("language-specific calibrators are not allowed")
    for key in ("slope", "intercept"):
        if not _is_finite_number(payload.get(key)):
            errors.append(f"calibrator artifact {key} is not finite")
    if _is_finite_number(payload.get("slope")) and float(payload["slope"]) < 0:
        errors.append("calibrator artifact slope must be non-negative")
    return errors


def validate_model_manifest(
    output_root: Path | str,
    *,
    dataset_root: Optional[Path | str] = None,
    check_code: bool = True,
    check_dataset_identity: bool = True,
    repo_root: Path | str = REPO_ROOT,
) -> Dict[str, Any]:
    """Validate a frozen Stage 4 manifest and all referenced artifacts.

    This function never opens the sealed test split or sealed_test.json. It
    reads only the model manifest, artifact files, training metadata, the
    current code hashes, and the Stage 3 dataset manifest (when requested).
    """
    output_root = Path(output_root)
    manifest_path = output_root / MODEL_MANIFEST_FILE_NAME
    errors: List[str] = []
    if not manifest_path.is_file():
        return {
            "valid": False,
            "errors": [f"frozen model manifest missing: {manifest_path}"],
            "manifest": None,
            "manifest_sha256": None,
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "valid": False,
            "errors": [f"model manifest is not valid JSON: {exc}"],
            "manifest": None,
            "manifest_sha256": sha256_file(manifest_path),
        }

    if manifest.get("manifest_format_version") != MANIFEST_FORMAT_VERSION:
        errors.append("manifest_format_version mismatch")
    if manifest.get("stage") != "stage4":
        errors.append("manifest stage must be stage4")
    if manifest.get("status") != "frozen" or manifest.get("frozen") is not True:
        errors.append("model manifest is not frozen")
    if not manifest.get("frozen_at_utc"):
        errors.append("frozen_at_utc missing")

    model = manifest.get("model") or {}
    classifier = manifest.get("classifier") or {}
    calibrator = manifest.get("calibrator") or {}
    thresholds = manifest.get("thresholds") or {}
    selected = manifest.get("selected_config") or {}
    evaluation = manifest.get("evaluation") or {}
    dataset = manifest.get("dataset") or {}
    code = manifest.get("code") or {}
    ocr_ref = manifest.get("ocr_configuration_reference") or {}

    # Model identity and verified hashes.
    if model.get("model_id") != MODEL_ID:
        errors.append("model_id mismatch")
    if model.get("model_revision") != MODEL_REVISION:
        errors.append("model_revision mismatch")
    selected_key = model.get("selected_artifact_key")
    if selected_key not in SELECTABLE_ARTIFACT_KEYS:
        errors.append("selected artifact must be selectable o4 or fp32")
    else:
        spec = artifact_spec(selected_key)
        if model.get("selected_artifact") != spec["filename"]:
            errors.append("selected artifact filename mismatch")
        if model.get("artifact_sha256") != spec["sha256"]:
            errors.append("selected artifact SHA-256 mismatch with verified Stage 0 hash")
        if model.get("artifact_bytes") != spec["bytes"]:
            errors.append("selected artifact byte size mismatch with verified Stage 0 hash")
        if selected.get("artifact_key") != selected_key:
            errors.append("selected_config artifact_key mismatch")
        if selected.get("artifact") != spec["filename"]:
            errors.append("selected_config artifact filename mismatch")
    if model.get("selected_artifact_key") in ("qint8_avx512_vnni",):
        errors.append("quantized AVX-512 VNNI artifact must not be selected")
    assets_verified = model.get("assets_verified_before_freeze") or {}
    if assets_verified.get("all_verified") is not True:
        errors.append("pre-freeze asset verification was not marked all_verified")
    if assets_verified.get("model_revision") != MODEL_REVISION:
        errors.append("verified asset model revision mismatch")
    artifacts_verified = assets_verified.get("artifacts") or {}
    for key in SELECTABLE_ARTIFACT_KEYS:
        record = artifacts_verified.get(key) or {}
        spec = E5_ARTIFACT_SPECS[key]
        if record.get("sha256") != spec["sha256"] or record.get("bytes") != spec["bytes"]:
            errors.append(f"asset verification record mismatch for {key}")
        if record.get("verified") is not True:
            errors.append(f"asset verification record not verified for {key}")
    if selected_key not in artifacts_verified:
        errors.append("selected artifact is absent from pre-freeze verification")

    tokenizer = model.get("tokenizer") or {}
    if tokenizer.get("pad_id") != PAD_ID or tokenizer.get("pad_token") != PAD_TOKEN:
        errors.append("tokenizer padding configuration mismatch")
    tokenizer_files = tokenizer.get("tokenizer_and_config_files") or {}
    for relative, spec in E5_CONFIG_FILES.items():
        record = tokenizer_files.get(relative) or {}
        if record.get("sha256") != spec["sha256"] or record.get("bytes") != spec["bytes"]:
            errors.append(f"tokenizer/config hash mismatch for {relative}")
        if record.get("verified") is not True:
            errors.append(f"tokenizer/config record not verified for {relative}")

    determinism = model.get("embedding_determinism") or {}
    for check_key in (
        "o4_fixed_probes_repeat_exact_equal",
        "fp32_fixed_probes_repeat_exact_equal",
    ):
        if determinism.get(check_key) is not True:
            errors.append(
                f"embedding determinism check not verified: {check_key}"
            )

    prefix_policy = model.get("prefix_convention") or {}
    prefix_name = prefix_policy.get("name")
    if prefix_name not in PREFIX_SPECS:
        errors.append("unknown prefix convention")
    elif prefix_policy.get("value") != PREFIX_SPECS[prefix_name]:
        errors.append("prefix convention value mismatch")
    if prefix_policy.get("applies_to") != "all_input_segments":
        errors.append("prefix convention must apply to all input segments")
    pooling_policy = model.get("pooling") or {}
    pooling_name = pooling_policy.get("method")
    if pooling_name not in POOLING_METHODS:
        errors.append("unknown pooling method")
    if pooling_policy.get("l2_normalize") is not True or pooling_policy.get("attention_mask_aware") is not True:
        errors.append("pooling must be attention-mask-aware and L2-normalized")
    tokenization = model.get("tokenization") or {}
    if tokenization.get("pad_id") != PAD_ID or tokenization.get("pad_token") != PAD_TOKEN:
        errors.append("tokenization pad configuration mismatch")
    padding = tokenization.get("padding") or {}
    if padding.get("pad_id") != PAD_ID or padding.get("pad_token") != PAD_TOKEN:
        errors.append("tokenization padding object mismatch")
    if tokenization.get("embedding_dimension") != EMBEDDING_DIMENSION:
        errors.append("tokenization embedding dimension mismatch")
    truncation = tokenization.get("truncation") or {}
    if truncation.get("direction") != "right" or tokenization.get("max_length") != 512:
        errors.append("tokenization truncation configuration mismatch")

    if selected.get("prefix") != prefix_name:
        errors.append("selected_config prefix mismatch")
    if selected.get("pooling") != pooling_name:
        errors.append("selected_config pooling mismatch")

    # Classifier artifact and hyperparameters.
    classifier_files = []
    for label, record in (
        ("classifier artifact", classifier.get("artifact") or {}),
        ("training embeddings", classifier.get("training_embeddings") or {}),
        ("training embedding index", classifier.get("embedding_index") or {}),
        ("calibrator artifact", calibrator.get("artifact") or {}),
        ("validation embeddings", calibrator.get("validation_embeddings") or {}),
        ("training report", manifest.get("training_report") or {}),
    ):
        classifier_files.extend(verify_file_record(output_root, record, label))
    errors.extend(classifier_files)

    classifier_artifact_path = output_root / str((classifier.get("artifact") or {}).get("relative_path", ""))
    if classifier_artifact_path.is_file():
        try:
            classifier_payload = json.loads(classifier_artifact_path.read_text(encoding="utf-8"))
            errors.extend(validate_classifier_artifact_payload(classifier_payload))
            if _is_finite_number(classifier.get("alpha")) and classifier_payload.get("alpha") != classifier.get("alpha"):
                errors.append("classifier artifact alpha does not match manifest")
            if selected.get("alpha") != classifier.get("alpha"):
                errors.append("selected_config alpha does not match classifier")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"classifier artifact cannot be parsed: {exc}")
    calibrator_artifact_path = output_root / str((calibrator.get("artifact") or {}).get("relative_path", ""))
    if calibrator_artifact_path.is_file():
        try:
            calibrator_payload = json.loads(calibrator_artifact_path.read_text(encoding="utf-8"))
            errors.extend(validate_calibrator_artifact_payload(calibrator_payload))
            for key in ("slope", "intercept"):
                if _is_finite_number(calibrator.get(key)) and calibrator_payload.get(key) != calibrator.get(key):
                    errors.append(f"calibrator artifact {key} does not match manifest")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"calibrator artifact cannot be parsed: {exc}")

    if classifier.get("fit_split") != "core_text/train":
        errors.append("classifier must be fitted on core_text/train only")
    if classifier.get("fit_examples") != 1200 or classifier.get("fit_groups") != 300:
        errors.append("classifier fit counts do not match core train split")
    if classifier.get("penalty") != "l2" or classifier.get("l1_ratio") != 0.0:
        errors.append("classifier manifest does not specify pure L2 regularization")
    if classifier.get("type") != "L2-regularized logistic regression":
        errors.append("classifier manifest type mismatch")
    if calibrator.get("type") != "global_platt_scaling":
        errors.append("calibrator must be global Platt scaling")
    if calibrator.get("fit_split") != "core_text/validation":
        errors.append("calibrator must be fitted on core_text/validation only")
    if calibrator.get("fit_examples") != 400 or calibrator.get("fit_groups") != 100:
        errors.append("calibrator fit counts do not match core validation split")
    if calibrator.get("language_specific_calibrators") is not False:
        errors.append("manifest must state no language-specific calibrators")

    # Thresholds.
    budget_table = thresholds.get("budgets") or {}
    for budget in FPR_BUDGETS:
        key = f"{budget:.2f}"
        entry = budget_table.get(key)
        if not isinstance(entry, dict):
            errors.append(f"threshold budget {key} missing")
            continue
        if not _is_finite_number(entry.get("threshold")):
            errors.append(f"threshold {key} is not finite")
        if not _is_finite_number(entry.get("achieved_validation_fpr")):
            errors.append(f"validation FPR {key} missing")
        elif float(entry["achieved_validation_fpr"]) > float(budget) + 1e-12:
            errors.append(f"validation FPR exceeds budget for {key}")
    primary_key = f"{PRIMARY_FPR_BUDGET:.2f}"
    if thresholds.get("primary_budget") != PRIMARY_FPR_BUDGET:
        errors.append("primary budget must be 0.05")
    primary_entry = budget_table.get(primary_key) or {}
    if thresholds.get("primary_threshold") != primary_entry.get("threshold"):
        errors.append("primary threshold does not match 0.05 FPR-budget threshold")
    if thresholds.get("selected_on_split") != "core_text/validation":
        errors.append("thresholds must be selected on core validation only")
    if thresholds.get("test_data_used") is not False:
        errors.append("threshold selection must not use test data")

    # Dataset identity and isolation declarations.
    if evaluation.get("test_split_opened_before_freeze") is not False:
        errors.append("manifest must declare test split was not opened before freeze")
    if evaluation.get("test_split_used_for_model_selection") is not False:
        errors.append("manifest must declare test split was not used for model selection")
    if evaluation.get("final_evaluation_split") != "core_text/test":
        errors.append("final evaluation split must be core_text/test")
    if evaluation.get("final_evaluation_examples") != 400 or evaluation.get("final_evaluation_groups") != 100:
        errors.append("final evaluation counts mismatch")
    if evaluation.get("test_set_sealed_before_freeze") is not True:
        errors.append("test set must be sealed before freeze")
    if dataset.get("test_split_opened_before_freeze") is not False:
        errors.append("dataset section must declare test split not opened before freeze")
    if ocr_ref.get("used_in_stage4_training_or_evaluation") is not False:
        errors.append("OCR configuration must not be used in Stage 4 training/evaluation")
    if ocr_ref.get("languages") != OCR_CONFIGURATION_REFERENCE["languages"]:
        errors.append("OCR configuration reference mismatch")

    if check_dataset_identity:
        target_dataset_root = Path(dataset_root) if dataset_root else None
        if target_dataset_root is None:
            from app.semantic.constants import DEFAULT_DATASET_ROOT

            target_dataset_root = DEFAULT_DATASET_ROOT
        try:
            actual_dataset = dataset_metadata(target_dataset_root)
            for key in (
                "dataset_id",
                "dataset_fingerprint",
                "test_seal_digest",
                "review_status",
                "manifest_sha256",
            ):
                if dataset.get(key) != actual_dataset.get(key):
                    errors.append(f"dataset {key} does not match benchmark manifest")
            if evaluation.get("dataset_fingerprint") != actual_dataset.get("dataset_fingerprint"):
                errors.append("evaluation dataset_fingerprint mismatch")
            if evaluation.get("test_seal_digest") != actual_dataset.get("test_seal_digest"):
                errors.append("evaluation test_seal_digest mismatch")
            if actual_dataset.get("dataset_id") != "stage3-multilingual-prompt-injection-benchmark-v1":
                errors.append("unexpected benchmark dataset_id")
            if actual_dataset.get("test_set_sealed") is not True:
                errors.append("benchmark test set is not marked sealed")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot verify benchmark dataset identity: {exc}")

    # Code state integrity.
    if check_code:
        current_code = code_state(repo_root)
        for key in ("semantic_source_sha256", "evaluation_script_version"):
            if code.get(key) != current_code.get(key):
                errors.append(f"manifest code {key} does not match current code")
        if code.get("evaluation_script_version") != SCRIPT_VERSION:
            errors.append("manifest evaluation_script_version mismatch")
    else:
        if code.get("evaluation_script_version") != SCRIPT_VERSION:
            errors.append("manifest evaluation_script_version mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
    }


def load_frozen_manifest(output_root: Path | str) -> Dict[str, Any]:
    path = Path(output_root) / MODEL_MANIFEST_FILE_NAME
    if not path.is_file():
        raise FileNotFoundError(f"frozen model manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require_frozen_manifest(
    output_root: Path | str,
    *,
    dataset_root: Optional[Path | str] = None,
    check_code: bool = True,
) -> Dict[str, Any]:
    result = validate_model_manifest(
        output_root,
        dataset_root=dataset_root,
        check_code=check_code,
        check_dataset_identity=True,
    )
    if not result["valid"]:
        raise ValueError(
            "frozen model manifest validation failed: " + "; ".join(result["errors"])
        )
    return result
