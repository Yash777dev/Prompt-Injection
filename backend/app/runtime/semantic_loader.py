"""Lazy, hash-verified semantic model runtime loader for Stage 5.

The loader complements the frozen Stage 4 semantic package without modifying
it. It performs *inference-only* verification of the frozen manifest and model
assets:

* the manifest must be a frozen Stage 4 manifest selecting O4 (or the FP32
  fallback); quantized AVX-512 VNNI selection is rejected;
* the selected ONNX model and all frozen tokenizer/config files are verified
  against the Stage 0 size/SHA-256 constants;
* classifier and calibrator artifacts are verified against their manifest
  records and validated against the Stage 4 payload schemas;
* ONNX Runtime/tokenizer imports and model loading happen lazily, only when
  semantic detection is enabled and a caller asks to load the runtime;
* successful loads are cached; missing, invalid, or unsupported assets return
  a structured unavailable status instead of raising;
* :meth:`SemanticRuntimeLoader.shutdown` closes the ONNX-backed embedder and
  releases the cached runtime.

Verification intentionally does not require training embeddings, training
reports, dataset identity, or the sealed test split, and performs no network
access or downloads.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from app.runtime.config import RuntimeConfig
from app.schemas.stage5 import (
    SemanticAvailabilityState,
    SemanticModelAvailability,
    SemanticUnavailableReason,
)
from app.semantic import constants as semantic_constants

_RUNTIME_DEPENDENCIES = ("numpy", "onnxruntime", "tokenizers")

_SAFE_MESSAGES: Dict[SemanticUnavailableReason, str] = {
    SemanticUnavailableReason.DISABLED: "Semantic detection is disabled.",
    SemanticUnavailableReason.DEPENDENCY_MISSING: (
        "Required semantic runtime dependencies are not available."
    ),
    SemanticUnavailableReason.MODEL_ASSETS_NOT_CONFIGURED: (
        "The Stage 4 model asset directory is not configured."
    ),
    SemanticUnavailableReason.MANIFEST_MISSING: (
        "The frozen Stage 4 model manifest was not found."
    ),
    SemanticUnavailableReason.MANIFEST_INVALID: (
        "The frozen Stage 4 model manifest failed validation."
    ),
    SemanticUnavailableReason.UNSUPPORTED_ARTIFACT: (
        "The selected semantic model artifact is not supported."
    ),
    SemanticUnavailableReason.E5_ASSETS_NOT_CONFIGURED: (
        "The E5 tokenizer and model asset directory is not configured."
    ),
    SemanticUnavailableReason.E5_ASSETS_MISSING: (
        "The configured E5 tokenizer and model asset directory was not found."
    ),
    SemanticUnavailableReason.E5_CONFIG_MISSING: (
        "A required E5 tokenizer or configuration file is missing."
    ),
    SemanticUnavailableReason.E5_CONFIG_INVALID: (
        "An E5 tokenizer or configuration file failed verification."
    ),
    SemanticUnavailableReason.MODEL_ARTIFACT_MISSING: (
        "The selected E5 ONNX model artifact is missing."
    ),
    SemanticUnavailableReason.MODEL_ARTIFACT_INVALID: (
        "The selected E5 ONNX model artifact failed verification."
    ),
    SemanticUnavailableReason.CLASSIFIER_MISSING: (
        "The classifier artifact is missing."
    ),
    SemanticUnavailableReason.CLASSIFIER_INVALID: (
        "The classifier artifact failed verification."
    ),
    SemanticUnavailableReason.CALIBRATOR_MISSING: (
        "The calibrator artifact is missing."
    ),
    SemanticUnavailableReason.CALIBRATOR_INVALID: (
        "The calibrator artifact failed verification."
    ),
    SemanticUnavailableReason.LOAD_FAILED: (
        "The semantic model runtime could not be loaded."
    ),
}


class SemanticRuntimeDependencyError(RuntimeError):
    """Raised internally when an optional semantic runtime dependency is absent."""


class _Unavailable(Exception):
    """Internal control-flow exception carrying an API-safe reason code."""

    def __init__(self, reason: SemanticUnavailableReason, detail: str = "") -> None:
        super().__init__(detail or reason.value)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class _ManifestInfo:
    manifest: Dict[str, Any]
    manifest_sha256: str
    artifact_key: str
    artifact_spec: Dict[str, Any]
    classifier: Dict[str, Any]
    calibrator: Dict[str, Any]
    classifier_record: Dict[str, Any]
    calibrator_record: Dict[str, Any]
    selected_config: Dict[str, Any]
    prefix: str
    prefix_value: str
    pooling: str
    max_length: int
    threshold: float


@dataclass(frozen=True)
class LoadedSemanticModel:
    """Verified, loaded semantic runtime ready for later Stage 5 inference."""

    embedder: Any
    classifier: Dict[str, Any]
    calibrator: Dict[str, Any]
    threshold: float
    prefix: str
    prefix_value: str
    pooling: str
    max_length: int
    artifact_key: str
    artifact_filename: str
    artifact_sha256: str
    manifest_sha256: str
    classifier_sha256: str
    calibrator_sha256: str
    manifest: Dict[str, Any]
    loaded_at_utc: datetime
    e5_dir: Path
    model_root: Path


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _unavailable(
    reason: SemanticUnavailableReason,
    detail: str = "",
    *,
    cached: bool = True,
    checked_at: Optional[datetime] = None,
) -> SemanticModelAvailability:
    return SemanticModelAvailability(
        state=SemanticAvailabilityState.UNAVAILABLE,
        available=False,
        enabled=True,
        reason=reason,
        message=_SAFE_MESSAGES[reason],
        cached=cached,
        checked_at_utc=checked_at or _utcnow(),
    )


def _disabled_availability() -> SemanticModelAvailability:
    return SemanticModelAvailability(
        state=SemanticAvailabilityState.DISABLED,
        available=False,
        enabled=False,
        reason=SemanticUnavailableReason.DISABLED,
        message=_SAFE_MESSAGES[SemanticUnavailableReason.DISABLED],
        cached=False,
    )


def _not_loaded_availability(enabled: bool) -> SemanticModelAvailability:
    if not enabled:
        return _disabled_availability()
    return SemanticModelAvailability(
        state=SemanticAvailabilityState.NOT_LOADED,
        available=False,
        enabled=True,
        cached=False,
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _fail(reason: SemanticUnavailableReason, detail: str) -> None:
    raise _Unavailable(reason, detail)


def _import_runtime_stack() -> Tuple[Any, Any]:
    """Import heavy/optional runtime dependencies lazily.

    Raises :class:`SemanticRuntimeDependencyError` rather than leaking an
    ``ImportError`` so the public loader can return a safe status.
    """
    for module_name in _RUNTIME_DEPENDENCIES:
        try:
            importlib.import_module(module_name)
        except (ImportError, ModuleNotFoundError, OSError) as exc:
            raise SemanticRuntimeDependencyError(module_name) from exc
    try:
        semantic_artifacts = importlib.import_module("app.semantic.artifacts")
        semantic_embeddings = importlib.import_module("app.semantic.embeddings")
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        raise SemanticRuntimeDependencyError("semantic_runtime") from exc
    return semantic_artifacts, semantic_embeddings


def _read_manifest(model_root: Path) -> Tuple[Dict[str, Any], str]:
    manifest_path = model_root / semantic_constants.MODEL_MANIFEST_FILE_NAME
    if not manifest_path.is_file():
        _fail(SemanticUnavailableReason.MANIFEST_MISSING, "manifest file missing")
    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail(SemanticUnavailableReason.MANIFEST_INVALID, f"manifest unreadable: {exc}")
    if not isinstance(manifest, dict):
        _fail(SemanticUnavailableReason.MANIFEST_INVALID, "manifest root is not an object")
    return manifest, hashlib.sha256(raw).hexdigest()


def _artifact_record(
    section: Mapping[str, Any],
    *,
    missing_reason: SemanticUnavailableReason,
    invalid_reason: SemanticUnavailableReason,
    label: str,
) -> Dict[str, Any]:
    record = section.get("artifact")
    if record is None:
        _fail(missing_reason, f"{label} artifact record is absent")
    if not isinstance(record, dict):
        _fail(invalid_reason, f"{label} artifact record is malformed")
    relative = record.get("relative_path")
    if not isinstance(relative, str) or not relative:
        _fail(missing_reason, f"{label} artifact relative_path is absent")
    byte_count = record.get("bytes")
    if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count < 0:
        _fail(invalid_reason, f"{label} artifact byte count is invalid")
    if not _is_sha256_hex(record.get("sha256")):
        _fail(invalid_reason, f"{label} artifact SHA-256 is malformed")
    return record


def _validate_runtime_manifest(
    manifest: Dict[str, Any], manifest_sha256: str
) -> _ManifestInfo:
    """Inference-only subset of frozen Stage 4 manifest validation."""
    valid_reason = SemanticUnavailableReason.MANIFEST_INVALID

    if manifest.get("manifest_format_version") != semantic_constants.MANIFEST_FORMAT_VERSION:
        _fail(valid_reason, "manifest_format_version mismatch")
    if manifest.get("stage") != "stage4":
        _fail(valid_reason, "manifest stage mismatch")
    if manifest.get("status") != "frozen" or manifest.get("frozen") is not True:
        _fail(valid_reason, "manifest is not frozen")
    if not manifest.get("frozen_at_utc"):
        _fail(valid_reason, "frozen_at_utc missing")

    model = manifest.get("model")
    classifier = manifest.get("classifier")
    calibrator = manifest.get("calibrator")
    thresholds = manifest.get("thresholds")
    selected = manifest.get("selected_config")
    for label, section in (
        ("model", model),
        ("classifier", classifier),
        ("calibrator", calibrator),
        ("thresholds", thresholds),
        ("selected_config", selected),
    ):
        if not isinstance(section, dict):
            _fail(valid_reason, f"manifest {label} section missing or malformed")

    assert isinstance(model, dict)
    assert isinstance(classifier, dict)
    assert isinstance(calibrator, dict)
    assert isinstance(thresholds, dict)
    assert isinstance(selected, dict)

    if model.get("model_id") != semantic_constants.MODEL_ID:
        _fail(valid_reason, "model_id mismatch")
    if model.get("model_revision") != semantic_constants.MODEL_REVISION:
        _fail(valid_reason, "model_revision mismatch")

    selected_key = model.get("selected_artifact_key")
    selected_cfg_key = selected.get("artifact_key")
    forbidden = set(semantic_constants.FORBIDDEN_DEFAULT_ARTIFACT_KEYS)
    selectable = tuple(semantic_constants.SELECTABLE_ARTIFACT_KEYS)
    known_specs = semantic_constants.E5_ARTIFACT_SPECS

    if selected_key in forbidden or selected_cfg_key in forbidden:
        _fail(
            SemanticUnavailableReason.UNSUPPORTED_ARTIFACT,
            "quantized VNNI artifact is not selectable",
        )
    if selected_key not in selectable or selected_cfg_key not in selectable:
        # Any known non-selectable artifact (for example qint8) is explicitly
        # unsupported; unknown/missing keys make the manifest invalid.
        if selected_key in known_specs or selected_cfg_key in known_specs:
            _fail(
                SemanticUnavailableReason.UNSUPPORTED_ARTIFACT,
                "selected artifact is not selectable",
            )
        _fail(valid_reason, "selected artifact key is missing or unknown")
    if selected_cfg_key != selected_key:
        _fail(valid_reason, "selected_config artifact_key mismatch")

    try:
        spec = semantic_constants.artifact_spec(selected_key)
    except ValueError as exc:  # defensive: selection policy rejected the key
        _fail(SemanticUnavailableReason.UNSUPPORTED_ARTIFACT, str(exc))

    if model.get("selected_artifact") != spec["filename"]:
        _fail(valid_reason, "selected artifact filename mismatch")
    if model.get("artifact_sha256") != spec["sha256"]:
        _fail(valid_reason, "selected artifact SHA-256 mismatch")
    if model.get("artifact_bytes") != spec["bytes"]:
        _fail(valid_reason, "selected artifact byte size mismatch")
    if selected.get("artifact") != spec["filename"]:
        _fail(valid_reason, "selected_config artifact filename mismatch")

    assets_verified = model.get("assets_verified_before_freeze")
    if not isinstance(assets_verified, dict):
        _fail(valid_reason, "pre-freeze asset verification section missing")
    if assets_verified.get("all_verified") is not True:
        _fail(valid_reason, "pre-freeze asset verification is not complete")
    if assets_verified.get("model_revision") != semantic_constants.MODEL_REVISION:
        _fail(valid_reason, "pre-freeze asset model revision mismatch")
    verified_artifacts = assets_verified.get("artifacts")
    selected_verification = (
        verified_artifacts.get(selected_key) if isinstance(verified_artifacts, dict) else None
    )
    if (
        not isinstance(selected_verification, dict)
        or selected_verification.get("verified") is not True
        or selected_verification.get("sha256") != spec["sha256"]
        or selected_verification.get("bytes") != spec["bytes"]
    ):
        _fail(valid_reason, "selected artifact pre-freeze verification mismatch")

    tokenizer = model.get("tokenizer")
    if not isinstance(tokenizer, dict):
        _fail(valid_reason, "model tokenizer section missing")
    if (
        tokenizer.get("pad_id") != semantic_constants.PAD_ID
        or tokenizer.get("pad_token") != semantic_constants.PAD_TOKEN
    ):
        _fail(valid_reason, "tokenizer padding configuration mismatch")
    tokenizer_files = tokenizer.get("tokenizer_and_config_files")
    if not isinstance(tokenizer_files, dict):
        _fail(valid_reason, "tokenizer/config file records missing")
    for relative, config_spec in semantic_constants.E5_CONFIG_FILES.items():
        record = tokenizer_files.get(relative)
        if (
            not isinstance(record, dict)
            or record.get("verified") is not True
            or record.get("sha256") != config_spec["sha256"]
            or record.get("bytes") != config_spec["bytes"]
        ):
            _fail(valid_reason, f"tokenizer/config record mismatch: {relative}")

    prefix_policy = model.get("prefix_convention")
    if not isinstance(prefix_policy, dict):
        _fail(valid_reason, "prefix convention missing")
    prefix_name = prefix_policy.get("name")
    if prefix_name not in semantic_constants.PREFIX_SPECS:
        _fail(valid_reason, "unknown prefix convention")
    prefix_value = semantic_constants.PREFIX_SPECS[prefix_name]
    if prefix_policy.get("value") != prefix_value:
        _fail(valid_reason, "prefix convention value mismatch")
    if prefix_policy.get("applies_to") != "all_input_segments":
        _fail(valid_reason, "prefix convention must apply to all input segments")
    if selected.get("prefix") != prefix_name:
        _fail(valid_reason, "selected_config prefix mismatch")
    if selected.get("prefix_value") not in (None, prefix_value):
        _fail(valid_reason, "selected_config prefix value mismatch")

    pooling_policy = model.get("pooling")
    if not isinstance(pooling_policy, dict):
        _fail(valid_reason, "pooling policy missing")
    pooling_name = pooling_policy.get("method")
    if pooling_name not in semantic_constants.POOLING_METHODS:
        _fail(valid_reason, "unknown pooling method")
    if (
        pooling_policy.get("attention_mask_aware") is not True
        or pooling_policy.get("l2_normalize") is not True
    ):
        _fail(valid_reason, "pooling must be attention-mask-aware and L2-normalized")
    if selected.get("pooling") != pooling_name:
        _fail(valid_reason, "selected_config pooling mismatch")

    tokenization = model.get("tokenization")
    if not isinstance(tokenization, dict):
        _fail(valid_reason, "tokenization section missing")
    if (
        tokenization.get("pad_id") != semantic_constants.PAD_ID
        or tokenization.get("pad_token") != semantic_constants.PAD_TOKEN
    ):
        _fail(valid_reason, "tokenization padding configuration mismatch")
    padding = tokenization.get("padding")
    if not isinstance(padding, dict):
        _fail(valid_reason, "tokenization padding section missing")
    if (
        padding.get("pad_id") != semantic_constants.PAD_ID
        or padding.get("pad_token") != semantic_constants.PAD_TOKEN
    ):
        _fail(valid_reason, "tokenization padding object mismatch")
    if tokenization.get("embedding_dimension") != semantic_constants.EMBEDDING_DIMENSION:
        _fail(valid_reason, "tokenization embedding dimension mismatch")
    truncation = tokenization.get("truncation")
    if not isinstance(truncation, dict) or truncation.get("direction") != "right":
        _fail(valid_reason, "tokenization truncation configuration mismatch")
    max_length = tokenization.get("max_length")
    if (
        not isinstance(max_length, int)
        or isinstance(max_length, bool)
        or max_length < 1
        or max_length > semantic_constants.MAX_LENGTH
    ):
        _fail(valid_reason, "tokenization max_length is invalid")

    if classifier.get("type") != "L2-regularized logistic regression":
        _fail(valid_reason, "classifier manifest type mismatch")
    if classifier.get("penalty") != "l2" or classifier.get("l1_ratio") != 0.0:
        _fail(valid_reason, "classifier manifest regularization mismatch")
    alpha = classifier.get("alpha")
    if not _is_finite_number(alpha) or float(alpha) <= 0.0:
        _fail(valid_reason, "classifier manifest alpha is invalid")
    if selected.get("alpha") != alpha:
        _fail(valid_reason, "selected_config alpha mismatch")
    c_equivalent = classifier.get("C_equivalent")
    if _is_finite_number(c_equivalent):
        if abs(float(c_equivalent) - 1.0 / float(alpha)) > 1e-12:
            _fail(valid_reason, "classifier manifest C_equivalent mismatch")
    selected_c = selected.get("C_equivalent")
    if _is_finite_number(selected_c) and _is_finite_number(c_equivalent):
        if abs(float(selected_c) - float(c_equivalent)) > 1e-12:
            _fail(valid_reason, "selected_config C_equivalent mismatch")

    classifier_record = _artifact_record(
        classifier,
        missing_reason=SemanticUnavailableReason.CLASSIFIER_MISSING,
        invalid_reason=SemanticUnavailableReason.CLASSIFIER_INVALID,
        label="classifier",
    )

    if calibrator.get("type") != "global_platt_scaling":
        _fail(valid_reason, "calibrator manifest type mismatch")
    if calibrator.get("fit_split") != "core_text/validation":
        _fail(valid_reason, "calibrator manifest fit_split mismatch")
    if calibrator.get("language_specific_calibrators") not in (None, False):
        _fail(valid_reason, "language-specific calibrators are not allowed")
    for key in ("slope", "intercept"):
        if not _is_finite_number(calibrator.get(key)):
            _fail(valid_reason, f"calibrator manifest {key} is invalid")
    if float(calibrator["slope"]) < 0.0:
        _fail(valid_reason, "calibrator manifest slope must be non-negative")
    calibrator_record = _artifact_record(
        calibrator,
        missing_reason=SemanticUnavailableReason.CALIBRATOR_MISSING,
        invalid_reason=SemanticUnavailableReason.CALIBRATOR_INVALID,
        label="calibrator",
    )

    primary_threshold = thresholds.get("primary_threshold")
    if not _is_finite_number(primary_threshold):
        _fail(valid_reason, "primary threshold is missing or non-finite")
    threshold = float(primary_threshold)
    if threshold < 0.0 or threshold > 1.0:
        _fail(valid_reason, "primary threshold is outside [0, 1]")
    if thresholds.get("primary_budget") != semantic_constants.PRIMARY_FPR_BUDGET:
        _fail(valid_reason, "primary FPR budget mismatch")
    if thresholds.get("selected_on_split") != "core_text/validation":
        _fail(valid_reason, "thresholds were not selected on core validation")
    if thresholds.get("test_data_used") is not False:
        _fail(valid_reason, "threshold selection must not use test data")
    primary_entry = thresholds.get("primary")
    if isinstance(primary_entry, dict) and primary_entry.get("threshold") != threshold:
        _fail(valid_reason, "primary threshold disagreement in manifest")
    budget_entry = (thresholds.get("budgets") or {}).get("0.05") if isinstance(
        thresholds.get("budgets"), dict
    ) else None
    if isinstance(budget_entry, dict) and budget_entry.get("threshold") != threshold:
        _fail(valid_reason, "0.05 budget threshold disagreement in manifest")

    return _ManifestInfo(
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        artifact_key=selected_key,
        artifact_spec=dict(spec),
        classifier=classifier,
        calibrator=calibrator,
        classifier_record=classifier_record,
        calibrator_record=calibrator_record,
        selected_config=selected,
        prefix=str(prefix_name),
        prefix_value=str(prefix_value),
        pooling=str(pooling_name),
        max_length=int(max_length),
        threshold=threshold,
    )


def _verify_e5_assets(
    e5_dir: Path,
    info: _ManifestInfo,
    semantic_artifacts: Any,
) -> None:
    if not e5_dir.is_dir():
        _fail(SemanticUnavailableReason.E5_ASSETS_MISSING, "E5 directory missing")

    for relative, config_spec in sorted(semantic_constants.E5_CONFIG_FILES.items()):
        record = {
            "relative_path": relative,
            "bytes": config_spec["bytes"],
            "sha256": config_spec["sha256"],
        }
        try:
            errors = semantic_artifacts.verify_file_record(
                e5_dir, record, f"E5 config {relative}"
            )
        except OSError as exc:
            _fail(
                SemanticUnavailableReason.E5_CONFIG_INVALID,
                f"E5 config unreadable: {exc}",
            )
        if errors:
            if any("file missing" in error for error in errors):
                _fail(
                    SemanticUnavailableReason.E5_CONFIG_MISSING,
                    f"required E5 config missing: {relative}",
                )
            _fail(
                SemanticUnavailableReason.E5_CONFIG_INVALID,
                f"E5 config failed verification: {relative}",
            )

    spec = info.artifact_spec
    model_record = {
        "relative_path": spec["relative_path"],
        "bytes": spec["bytes"],
        "sha256": spec["sha256"],
    }
    try:
        errors = semantic_artifacts.verify_file_record(
            e5_dir, model_record, "selected ONNX model artifact"
        )
    except OSError as exc:
        _fail(
            SemanticUnavailableReason.MODEL_ARTIFACT_INVALID,
            f"selected model artifact unreadable: {exc}",
        )
    if errors:
        if any("file missing" in error for error in errors):
            _fail(
                SemanticUnavailableReason.MODEL_ARTIFACT_MISSING,
                "selected ONNX model artifact missing",
            )
        _fail(
            SemanticUnavailableReason.MODEL_ARTIFACT_INVALID,
            "selected ONNX model artifact failed verification",
        )


def _read_verified_json(
    model_root: Path,
    record: Dict[str, Any],
    *,
    label: str,
    missing_reason: SemanticUnavailableReason,
    invalid_reason: SemanticUnavailableReason,
    semantic_artifacts: Any,
) -> Dict[str, Any]:
    try:
        errors = semantic_artifacts.verify_file_record(model_root, record, label)
    except OSError as exc:
        _fail(invalid_reason, f"{label} unreadable: {exc}")
    if errors:
        if any("file missing" in error for error in errors):
            _fail(missing_reason, f"{label} file missing")
        _fail(invalid_reason, f"{label} failed file verification")
    path = model_root / record["relative_path"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail(invalid_reason, f"{label} cannot be parsed: {exc}")
    if not isinstance(payload, dict):
        _fail(invalid_reason, f"{label} root is not an object")
    return payload


def _verify_classifier(
    model_root: Path,
    info: _ManifestInfo,
    semantic_artifacts: Any,
) -> Dict[str, Any]:
    payload = _read_verified_json(
        model_root,
        info.classifier_record,
        label="classifier artifact",
        missing_reason=SemanticUnavailableReason.CLASSIFIER_MISSING,
        invalid_reason=SemanticUnavailableReason.CLASSIFIER_INVALID,
        semantic_artifacts=semantic_artifacts,
    )
    try:
        errors = semantic_artifacts.validate_classifier_artifact_payload(payload)
    except Exception as exc:  # noqa: BLE001 - malformed payload must not crash
        _fail(SemanticUnavailableReason.CLASSIFIER_INVALID, f"classifier schema error: {exc}")
    if errors:
        _fail(
            SemanticUnavailableReason.CLASSIFIER_INVALID,
            "classifier payload failed schema validation",
        )
    if payload.get("alpha") != info.classifier.get("alpha"):
        _fail(
            SemanticUnavailableReason.CLASSIFIER_INVALID,
            "classifier alpha does not match manifest",
        )
    return payload


def _verify_calibrator(
    model_root: Path,
    info: _ManifestInfo,
    semantic_artifacts: Any,
) -> Dict[str, Any]:
    payload = _read_verified_json(
        model_root,
        info.calibrator_record,
        label="calibrator artifact",
        missing_reason=SemanticUnavailableReason.CALIBRATOR_MISSING,
        invalid_reason=SemanticUnavailableReason.CALIBRATOR_INVALID,
        semantic_artifacts=semantic_artifacts,
    )
    try:
        errors = semantic_artifacts.validate_calibrator_artifact_payload(payload)
    except Exception as exc:  # noqa: BLE001 - malformed payload must not crash
        _fail(SemanticUnavailableReason.CALIBRATOR_INVALID, f"calibrator schema error: {exc}")
    if errors:
        _fail(
            SemanticUnavailableReason.CALIBRATOR_INVALID,
            "calibrator payload failed schema validation",
        )
    for key in ("slope", "intercept"):
        try:
            actual = float(payload.get(key))
            expected = float(info.calibrator.get(key))
        except (TypeError, ValueError):
            _fail(
                SemanticUnavailableReason.CALIBRATOR_INVALID,
                f"calibrator {key} is not numeric",
            )
        if abs(actual - expected) > 1e-12:
            _fail(
                SemanticUnavailableReason.CALIBRATOR_INVALID,
                f"calibrator {key} does not match manifest",
            )
    return payload


def _effective_max_length(info: _ManifestInfo, config: RuntimeConfig) -> int:
    """Cap the manifest's frozen max length with the runtime processing limit."""
    return min(info.max_length, config.limits.semantic_max_length)


def _load_embedder(
    semantic_embeddings: Any,
    e5_dir: Path,
    info: _ManifestInfo,
    config: RuntimeConfig,
    max_length: int,
) -> Any:
    try:
        embedder_class = semantic_embeddings.E5Embedder
        return embedder_class(
            e5_dir,
            artifact_key=info.artifact_key,
            pooling=info.pooling,
            max_length=max_length,
            batch_size=config.limits.semantic_batch_size,
            intra_op_num_threads=config.limits.semantic_intra_op_threads,
            inter_op_num_threads=config.limits.semantic_inter_op_threads,
            # Hashes were verified immediately above; skip the duplicate hash
            # pass inside E5Embedder while keeping its tokenizer/session checks.
            verify=False,
        )
    except (ImportError, ModuleNotFoundError, SemanticRuntimeDependencyError) as exc:
        _fail(SemanticUnavailableReason.DEPENDENCY_MISSING, f"embedder dependency error: {exc}")
    except ValueError as exc:
        # Verified configuration/tokenizer contract checks raise ValueError.
        _fail(SemanticUnavailableReason.E5_CONFIG_INVALID, f"embedder configuration error: {exc}")
    except Exception as exc:  # noqa: BLE001 - ONNX/session failures must degrade safely
        _fail(SemanticUnavailableReason.LOAD_FAILED, f"embedder load failed: {exc}")


class SemanticRuntimeLoader:
    """Thread-safe lazy loader/cache for the frozen semantic model runtime."""

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self._config = config or RuntimeConfig()
        self._lock = threading.RLock()
        self._runtime: Optional[LoadedSemanticModel] = None
        self._load_attempted = False
        self._availability: SemanticModelAvailability = _not_loaded_availability(
            self._config.feature_flags.semantic_detection
        )

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    @property
    def runtime(self) -> Optional[LoadedSemanticModel]:
        """Currently cached runtime, if loaded (does not trigger a load)."""
        return self._runtime

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    @property
    def availability(self) -> SemanticModelAvailability:
        """Current cached status without triggering lazy loading."""
        return self.status()

    def status(self) -> SemanticModelAvailability:
        """Return the current immutable availability snapshot."""
        with self._lock:
            return self._availability

    def get_status(self) -> SemanticModelAvailability:
        with self._lock:
            return self._availability

    def is_available(self) -> bool:
        """Lazily ensure loading and report whether the runtime is available."""
        return self.load().available

    def load(self) -> SemanticModelAvailability:
        """Lazily verify/load the runtime once and return its availability.

        Failures never raise; they are cached and exposed as an ``unavailable``
        status with a stable reason code and an API-safe message. Subsequent
        calls return the cached outcome until :meth:`shutdown` or
        :meth:`reload` is called.
        """
        with self._lock:
            if not self._config.feature_flags.semantic_detection:
                self._load_attempted = True
                self._runtime = None
                self._availability = _disabled_availability()
                return self._availability
            if self._load_attempted:
                return self._availability

            try:
                semantic_artifacts, semantic_embeddings = _import_runtime_stack()
                model_root = self._config.semantic_model_root
                if model_root is None:
                    _fail(
                        SemanticUnavailableReason.MODEL_ASSETS_NOT_CONFIGURED,
                        "semantic_model_root is not configured",
                    )
                manifest, manifest_sha256 = _read_manifest(model_root)
                info = _validate_runtime_manifest(manifest, manifest_sha256)

                e5_dir = self._config.semantic_e5_dir
                if e5_dir is None:
                    _fail(
                        SemanticUnavailableReason.E5_ASSETS_NOT_CONFIGURED,
                        "semantic_e5_dir is not configured",
                    )

                _verify_e5_assets(e5_dir, info, semantic_artifacts)
                classifier_payload = _verify_classifier(
                    model_root, info, semantic_artifacts
                )
                calibrator_payload = _verify_calibrator(
                    model_root, info, semantic_artifacts
                )
                effective_max_length = _effective_max_length(info, self._config)
                embedder = _load_embedder(
                    semantic_embeddings,
                    e5_dir,
                    info,
                    self._config,
                    effective_max_length,
                )

                now = _utcnow()
                runtime = LoadedSemanticModel(
                    embedder=embedder,
                    classifier=classifier_payload,
                    calibrator=calibrator_payload,
                    threshold=info.threshold,
                    prefix=info.prefix,
                    prefix_value=info.prefix_value,
                    pooling=info.pooling,
                    max_length=effective_max_length,
                    artifact_key=info.artifact_key,
                    artifact_filename=info.artifact_spec["filename"],
                    artifact_sha256=info.artifact_spec["sha256"],
                    manifest_sha256=info.manifest_sha256,
                    classifier_sha256=info.classifier_record["sha256"],
                    calibrator_sha256=info.calibrator_record["sha256"],
                    manifest=info.manifest,
                    loaded_at_utc=now,
                    e5_dir=e5_dir,
                    model_root=model_root,
                )
                status = SemanticModelAvailability(
                    state=SemanticAvailabilityState.AVAILABLE,
                    available=True,
                    enabled=True,
                    reason=None,
                    message=None,
                    model_id=semantic_constants.MODEL_ID,
                    model_revision=semantic_constants.MODEL_REVISION,
                    artifact_key=info.artifact_key,
                    artifact_filename=info.artifact_spec["filename"],
                    artifact_sha256=info.artifact_spec["sha256"],
                    manifest_sha256=info.manifest_sha256,
                    classifier_sha256=info.classifier_record["sha256"],
                    calibrator_sha256=info.calibrator_record["sha256"],
                    threshold=info.threshold,
                    cached=True,
                    checked_at_utc=now,
                    loaded_at_utc=now,
                )
                self._runtime = runtime
                self._availability = status
                self._load_attempted = True
                return status
            except SemanticRuntimeDependencyError as exc:
                self._runtime = None
                self._availability = _unavailable(
                    SemanticUnavailableReason.DEPENDENCY_MISSING,
                    f"missing runtime dependency: {exc}",
                )
            except _Unavailable as exc:
                self._runtime = None
                self._availability = _unavailable(exc.reason, exc.detail)
            except Exception as exc:  # noqa: BLE001 - never crash on asset/load failures
                self._runtime = None
                self._availability = _unavailable(
                    SemanticUnavailableReason.LOAD_FAILED,
                    f"unexpected runtime load failure: {exc}",
                )
            self._load_attempted = True
            return self._availability

    def ensure_loaded(self) -> SemanticModelAvailability:
        """Alias for :meth:`load`."""
        return self.load()

    def get_runtime(self) -> Optional[LoadedSemanticModel]:
        """Ensure loading has been attempted and return the runtime if available."""
        self.load()
        with self._lock:
            return self._runtime

    def reload(self) -> SemanticModelAvailability:
        """Close any cached runtime, clear cached failures, and load again."""
        with self._lock:
            self._reset_locked()
            return self.load()

    def invalidate_cache(self) -> None:
        """Alias for clearing the cache and closing cached resources."""
        self.shutdown()

    def shutdown(self) -> None:
        """Close ONNX/tokenizer resources and clear cached load state safely."""
        with self._lock:
            self._reset_locked()

    def close(self) -> None:
        """Resource-management alias for :meth:`shutdown`."""
        self.shutdown()

    def _reset_locked(self) -> None:
        runtime = self._runtime
        self._runtime = None
        self._load_attempted = False
        self._availability = _not_loaded_availability(
            self._config.feature_flags.semantic_detection
        )
        if runtime is not None:
            try:
                closer = getattr(runtime.embedder, "close", None)
                if callable(closer):
                    closer()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass

    def __enter__(self) -> "SemanticRuntimeLoader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.shutdown()
