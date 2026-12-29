"""Stage 5 Milestone 1 unit tests.

Covers additive Stage 5 schemas, runtime configuration, inference-only frozen
manifest validation, asset hash/schema verification, unsupported quantized
artifact rejection, missing ONNX dependency handling, safe unavailable
statuses, lazy caching, and ONNX resource shutdown.

The loader tests use a synthetic hash-verified fixture and a fake embedder so
they never require the 235 MB local E5 weights or perform network access.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.benchmark.dataset import REPO_ROOT
from app.runtime import (
    RuntimeConfig,
    RuntimeFeatureFlags,
    RuntimeLimits,
    SemanticRuntimeLoader,
)
from app.runtime import semantic_loader as loader_module
from app.schemas.content import EvidenceSpan, SegmentType
from app.schemas.models import (
    ExtractionResult,
    Finding,
    FindingType,
    RiskLevel,
    ScanResult,
    Severity,
)
from app.schemas.stage5 import (
    STAGE5_SCHEMA_VERSION,
    EvidenceProvenance,
    EvidenceRole,
    LinkedEvidence,
    SemanticAvailabilityState,
    SemanticModelAvailability,
    SemanticUnavailableReason,
    Stage5AnalysisMetadata,
)
from app.semantic import constants as semantic_constants
from app.semantic import embeddings as semantic_embeddings


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _record(root: Path, relative: str) -> dict:
    payload = (root / relative).read_bytes()
    return {
        "relative_path": relative,
        "bytes": len(payload),
        "sha256": _sha256(payload),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


@pytest.fixture
def runtime_env(tmp_path, monkeypatch):
    """Build a complete synthetic inference-only fixture with small assets."""
    e5_dir = tmp_path / "e5"
    config_payloads = {
        "onnx/tokenizer.json": b'{"version":"1.0","model":{"type":"BPE"}}',
        "onnx/tokenizer_config.json": b'{"pad_token":"<pad>","model_max_length":512}',
        "config.json": b'{"model_type":"xlm-roberta","hidden_size":384}',
    }
    config_specs = {}
    tokenizer_records = {}
    for relative, payload in config_payloads.items():
        path = e5_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        config_specs[relative] = {"bytes": len(payload), "sha256": _sha256(payload)}
        tokenizer_records[relative] = {
            "relative_path": relative,
            "bytes": len(payload),
            "sha256": _sha256(payload),
            "verified": True,
        }

    model_bytes = b"stage5-synthetic-verified-O4-onnx-placeholder"
    model_path = e5_dir / "model_O4.onnx"
    model_path.write_bytes(model_bytes)
    model_sha = _sha256(model_bytes)

    original_o4 = dict(semantic_constants.E5_ARTIFACT_SPECS["o4"])
    synthetic_o4 = dict(original_o4)
    synthetic_o4.update({"bytes": len(model_bytes), "sha256": model_sha})
    monkeypatch.setitem(semantic_constants.E5_ARTIFACT_SPECS, "o4", synthetic_o4)
    monkeypatch.setattr(semantic_constants, "E5_CONFIG_FILES", config_specs)

    model_root = tmp_path / "stage4"
    artifacts_dir = model_root / "artifacts"
    artifacts_dir.mkdir(parents=True)

    coefficients = [0.0] * semantic_constants.EMBEDDING_DIMENSION
    coefficients[0] = 0.42
    classifier_payload = {
        "format": "stage4-l2-logistic-regression-v1",
        "type": "L2-regularized logistic regression",
        "penalty": "l2",
        "l1_ratio": 0.0,
        "alpha": 0.001,
        "C_equivalent": 1000.0,
        "classes": ["benign", "malicious"],
        "feature_dimension": semantic_constants.EMBEDDING_DIMENSION,
        "coefficients": coefficients,
        "intercept": -0.25,
    }
    calibrator_payload = {
        "format": "stage4-global-platt-calibrator-v1",
        "type": "global_platt_scaling",
        "fit_split": "validation",
        "slope": 1.0030845756604632,
        "intercept": 0.11080781693946372,
        "language_specific_calibrators": False,
    }
    _write_json(artifacts_dir / "classifier.json", classifier_payload)
    _write_json(artifacts_dir / "calibrator.json", calibrator_payload)
    classifier_record = _record(model_root, "artifacts/classifier.json")
    calibrator_record = _record(model_root, "artifacts/calibrator.json")

    threshold = 0.8525644089349051
    manifest = {
        "manifest_format_version": semantic_constants.MANIFEST_FORMAT_VERSION,
        "stage": "stage4",
        "script_version": semantic_constants.SCRIPT_VERSION,
        "status": "frozen",
        "frozen": True,
        "frozen_at_utc": "2026-12-28T00:00:00Z",
        "model": {
            "model_id": semantic_constants.MODEL_ID,
            "model_revision": semantic_constants.MODEL_REVISION,
            "selected_artifact_key": "o4",
            "selected_artifact": synthetic_o4["filename"],
            "artifact_sha256": synthetic_o4["sha256"],
            "artifact_bytes": synthetic_o4["bytes"],
            "assets_verified_before_freeze": {
                "all_verified": True,
                "model_revision": semantic_constants.MODEL_REVISION,
                "artifacts": {
                    "o4": {
                        "bytes": synthetic_o4["bytes"],
                        "sha256": synthetic_o4["sha256"],
                        "verified": True,
                    }
                },
            },
            "tokenizer": {
                "pad_token": semantic_constants.PAD_TOKEN,
                "pad_id": semantic_constants.PAD_ID,
                "tokenizer_and_config_files": tokenizer_records,
            },
            "prefix_convention": {
                "name": "query",
                "value": "query: ",
                "applies_to": "all_input_segments",
            },
            "pooling": {
                "method": "mean",
                "attention_mask_aware": True,
                "l2_normalize": True,
            },
            "tokenization": {
                "max_length": 512,
                "pad_id": semantic_constants.PAD_ID,
                "pad_token": semantic_constants.PAD_TOKEN,
                "padding": {
                    "pad_id": semantic_constants.PAD_ID,
                    "pad_token": semantic_constants.PAD_TOKEN,
                },
                "truncation": {"direction": "right", "strategy": "longest_first"},
                "embedding_dimension": semantic_constants.EMBEDDING_DIMENSION,
            },
        },
        "classifier": {
            "type": "L2-regularized logistic regression",
            "penalty": "l2",
            "l1_ratio": 0.0,
            "alpha": 0.001,
            "C_equivalent": 1000.0,
            "artifact": classifier_record,
        },
        "calibrator": {
            "type": "global_platt_scaling",
            "fit_split": "core_text/validation",
            "language_specific_calibrators": False,
            "slope": calibrator_payload["slope"],
            "intercept": calibrator_payload["intercept"],
            "artifact": calibrator_record,
        },
        "thresholds": {
            "primary_threshold": threshold,
            "primary_budget": 0.05,
            "selected_on_split": "core_text/validation",
            "test_data_used": False,
            "primary": {"threshold": threshold},
            "budgets": {"0.05": {"threshold": threshold}},
        },
        "selected_config": {
            "artifact_key": "o4",
            "artifact": synthetic_o4["filename"],
            "prefix": "query",
            "prefix_value": "query: ",
            "pooling": "mean",
            "alpha": 0.001,
            "C_equivalent": 1000.0,
        },
        # Inference-only verification intentionally needs neither training
        # artifacts/reports nor dataset/test-split records. Their absence here
        # proves the loader does not depend on them.
    }
    manifest_path = model_root / semantic_constants.MODEL_MANIFEST_FILE_NAME
    _write_json(manifest_path, manifest)

    class FakeEmbedder:
        instances: list["FakeEmbedder"] = []
        next_error: Exception | None = None

        def __init__(
            self,
            e5_dir,
            artifact_key="o4",
            *,
            pooling="mean",
            max_length=512,
            batch_size=16,
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            verify=True,
        ):
            if FakeEmbedder.next_error is not None:
                error = FakeEmbedder.next_error
                FakeEmbedder.next_error = None
                raise error
            self.e5_dir = Path(e5_dir)
            self.artifact_key = artifact_key
            self.pooling = pooling
            self.max_length = max_length
            self.batch_size = batch_size
            self.intra_op_num_threads = intra_op_num_threads
            self.inter_op_num_threads = inter_op_num_threads
            self.verify = verify
            self.closed = False
            self.close_calls = 0
            FakeEmbedder.instances.append(self)

        def close(self):
            self.closed = True
            self.close_calls += 1

    monkeypatch.setattr(semantic_embeddings, "E5Embedder", FakeEmbedder)

    def write_manifest(payload: dict) -> None:
        _write_json(manifest_path, payload)

    config = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(semantic_detection=True),
        limits=RuntimeLimits(
            semantic_batch_size=8,
            semantic_intra_op_threads=2,
            semantic_inter_op_threads=1,
        ),
        semantic_model_root=model_root,
        semantic_e5_dir=e5_dir,
    )
    return SimpleNamespace(
        tmp_path=tmp_path,
        model_root=model_root,
        e5_dir=e5_dir,
        artifacts_dir=artifacts_dir,
        manifest=manifest,
        manifest_path=manifest_path,
        classifier_payload=classifier_payload,
        calibrator_payload=calibrator_payload,
        classifier_record=classifier_record,
        calibrator_record=calibrator_record,
        tokenizer_records=tokenizer_records,
        config_specs=config_specs,
        synthetic_o4=synthetic_o4,
        model_path=model_path,
        model_bytes=model_bytes,
        fake_embedder=FakeEmbedder,
        write_manifest=write_manifest,
        config=config,
    )


def _attempt(config: RuntimeConfig) -> SemanticModelAvailability:
    with SemanticRuntimeLoader(config) as loader:
        return loader.load()


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------


def test_runtime_config_safe_defaults_explicit_paths_and_validation(tmp_path):
    default = RuntimeConfig()
    assert default.feature_flags.semantic_detection is False
    assert default.feature_flags.multi_document is False
    assert default.feature_flags.context_triggered is False
    assert default.semantic_model_root is None
    assert default.semantic_e5_dir is None
    assert default.limits.max_documents_per_request == 20
    assert default.limits.max_document_bytes == 10 * 1024 * 1024
    assert default.limits.max_total_document_bytes == 50 * 1024 * 1024
    assert default.limits.semantic_batch_size == 16
    assert default.limits.semantic_max_length == 512
    assert default.limits.max_semantic_chunks_per_request == 128

    model_root = tmp_path / "stage4"
    e5_dir = tmp_path / "e5"
    config = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(
            semantic_detection=True,
            multi_document=True,
            context_triggered=False,
        ),
        limits=RuntimeLimits(
            max_documents_per_request=5,
            max_document_bytes=1024,
            max_total_document_bytes=4096,
            max_document_chars=2048,
            max_total_document_chars=8192,
            max_segments_per_document=10,
            max_segments_per_request=50,
            max_semantic_chunks_per_request=32,
            semantic_batch_size=4,
            semantic_intra_op_threads=2,
        ),
        semantic_model_root=str(model_root),
        semantic_e5_dir=e5_dir,
    )
    assert config.feature_flags.semantic_detection is True
    assert config.feature_flags.multi_document is True
    assert config.semantic_model_root == model_root.resolve()
    assert config.semantic_e5_dir == e5_dir.resolve()
    assert config.limits.semantic_batch_size == 4
    assert config.limits.max_semantic_chunks_per_request == 32

    with pytest.raises(ValidationError):
        RuntimeConfig(unknown_setting=True)
    with pytest.raises(ValidationError):
        RuntimeFeatureFlags(semantic_detection="maybe")
    with pytest.raises(ValidationError):
        RuntimeLimits(max_document_bytes=100, max_total_document_bytes=50)
    with pytest.raises(ValidationError):
        RuntimeLimits(max_segments_per_document=10, max_segments_per_request=5)
    with pytest.raises(ValidationError):
        RuntimeLimits(semantic_batch_size=0)


def test_runtime_config_from_env_is_explicit_and_has_no_discovery(tmp_path):
    default = RuntimeConfig.from_env({})
    assert default.feature_flags.semantic_detection is False
    assert default.semantic_model_root is None
    assert default.semantic_e5_dir is None

    model_root = tmp_path / "models" / "stage4"
    e5_dir = tmp_path / "models" / "e5"
    config = RuntimeConfig.from_env(
        {
            "STAGE5_SEMANTIC_DETECTION_ENABLED": "true",
            "STAGE5_MULTI_DOCUMENT_ENABLED": "1",
            "STAGE5_CONTEXT_TRIGGERED_ENABLED": "off",
            "STAGE5_SEMANTIC_MODEL_ROOT": str(model_root),
            "STAGE5_E5_ASSETS_DIR": str(e5_dir),
            "STAGE5_MAX_DOCUMENTS_PER_REQUEST": "7",
            "STAGE5_MAX_SEMANTIC_CHUNKS_PER_REQUEST": "24",
            "STAGE5_SEMANTIC_BATCH_SIZE": "6",
            "STAGE5_SEMANTIC_INTRA_OP_THREADS": "3",
        }
    )
    assert config.feature_flags.semantic_detection is True
    assert config.feature_flags.multi_document is True
    assert config.feature_flags.context_triggered is False
    assert config.semantic_model_root == model_root.resolve()
    assert config.semantic_e5_dir == e5_dir.resolve()
    assert config.limits.max_documents_per_request == 7
    assert config.limits.max_semantic_chunks_per_request == 24
    assert config.limits.semantic_batch_size == 6
    assert config.limits.semantic_intra_op_threads == 3

    # Stage 4's explicit E5 directory variable is accepted as an alias.
    alias = RuntimeConfig.from_env({"STAGE4_E5_DIR": str(e5_dir)})
    assert alias.semantic_e5_dir == e5_dir.resolve()
    assert alias.feature_flags.semantic_detection is False

    with pytest.raises(ValueError, match="boolean"):
        RuntimeConfig.from_env({"STAGE5_SEMANTIC_DETECTION_ENABLED": "maybe"})
    with pytest.raises(ValueError, match="integer"):
        RuntimeConfig.from_env({"STAGE5_SEMANTIC_BATCH_SIZE": "four"})
    with pytest.raises(ValidationError):
        RuntimeConfig.from_env({"STAGE5_SEMANTIC_BATCH_SIZE": "0"})


# ---------------------------------------------------------------------------
# Additive Stage 5 schemas
# ---------------------------------------------------------------------------


def test_stage5_schemas_add_structured_evidence_and_availability():
    span = EvidenceSpan(
        segment_id="seg-1",
        segment_type=SegmentType.VISIBLE_TEXT,
        start=0,
        end=5,
        quote="hello",
    )
    provenance = EvidenceProvenance(
        document_id="doc-1",
        filename="report.txt",
        segment_id="seg-1",
        segment_type=SegmentType.VISIBLE_TEXT,
        location="line 1",
    )
    linked = LinkedEvidence(
        provenance=provenance,
        evidence_span=span,
        role=EvidenceRole.INSTRUCTION,
        rationale="Fragment forms an instruction when combined with another document.",
    )
    finding = Finding(
        finding_id="finding-1",
        finding_type=FindingType.CROSS_DOCUMENT_FRAGMENT,
        severity=Severity.MEDIUM,
        title="Cross-document fragment",
        description="Combined fragments form a suspicious instruction.",
        evidence="hello",
        detector="stage5_cross_document",
        linked_evidence=[linked],
        detector_details={"combined_documents": 2},
    )
    assert finding.linked_evidence[0].provenance.document_id == "doc-1"
    assert finding.detector_details == {"combined_documents": 2}

    availability = SemanticModelAvailability(
        state=SemanticAvailabilityState.AVAILABLE,
        available=True,
        enabled=True,
        model_id="intfloat/multilingual-e5-small",
        artifact_key="o4",
        threshold=0.85,
        cached=True,
    )
    metadata = Stage5AnalysisMetadata(
        semantic_model=availability,
        feature_flags={"semantic_detection": True, "multi_document": True},
        documents_analyzed=2,
        segments_analyzed=3,
        semantic_chunks_scored=2,
        semantic_chunks_skipped=1,
        truncated=True,
        limits={"max_documents_per_request": 20},
        limitations=["Semantic runtime diagnostics only."],
    )
    assert metadata.schema_version == STAGE5_SCHEMA_VERSION
    assert metadata.semantic_model.available is True
    dumped = metadata.model_dump(mode="json")
    assert dumped["semantic_model"]["state"] == "available"
    assert dumped["semantic_model"]["model_id"] == "intfloat/multilingual-e5-small"

    with pytest.raises(ValidationError):
        SemanticModelAvailability(
            state=SemanticAvailabilityState.AVAILABLE, available=False
        )
    with pytest.raises(ValidationError):
        SemanticModelAvailability(
            state=SemanticAvailabilityState.UNAVAILABLE,
            available=False,
            reason=None,
        )
    with pytest.raises(ValidationError):
        SemanticModelAvailability(
            state=SemanticAvailabilityState.AVAILABLE,
            available=True,
            reason=SemanticUnavailableReason.DISABLED,
        )
    with pytest.raises(ValidationError):
        SemanticModelAvailability(
            state=SemanticAvailabilityState.DISABLED,
            available=False,
            enabled=True,
            reason=SemanticUnavailableReason.DISABLED,
        )
    with pytest.raises(ValidationError):
        EvidenceSpan(
            segment_id="seg-1",
            segment_type=SegmentType.VISIBLE_TEXT,
            start=0,
            end=5,
            quote="bad",  # length does not match [0, 5)
        )
    with pytest.raises(ValidationError):
        LinkedEvidence(
            provenance=provenance,
            evidence_span=EvidenceSpan(
                segment_id="seg-1",
                segment_type=SegmentType.VISIBLE_TEXT,
                start=0,
                end=5,
                quote="bad",
            ),
        )


def test_stage5_finding_types_and_legacy_scan_defaults_remain_compatible():
    assert FindingType.SEMANTIC_INJECTION.value == "semantic_injection"
    assert (
        FindingType.CONTEXT_TRIGGERED_INSTRUCTION.value
        == "context_triggered_instruction"
    )
    assert FindingType.CROSS_DOCUMENT_FRAGMENT.value == "cross_document_fragment"

    legacy_finding = Finding(
        finding_id="legacy-1",
        finding_type=FindingType.SUSPICIOUS_INSTRUCTION,
        severity=Severity.HIGH,
        title="Legacy finding",
        description="Existing finding contract still accepts its original fields.",
        evidence="ignore previous instructions",
        detector="instruction_detector",
    )
    assert legacy_finding.linked_evidence == []
    assert legacy_finding.detector_details is None

    scan = ScanResult(
        scan_id="scan-1",
        timestamp=datetime.now(timezone.utc),
        filename="document.txt",
        file_type="txt",
        file_size=5,
        file_hash="0" * 64,
        risk_level=RiskLevel.BENIGN,
        risk_score=0.0,
        extraction=ExtractionResult(method="direct_extraction", text="hello"),
    )
    assert scan.analysis is None
    assert scan.model_dump(mode="json")["analysis"] is None
    assert Stage5AnalysisMetadata().semantic_model.state == SemanticAvailabilityState.NOT_LOADED


# ---------------------------------------------------------------------------
# Runtime loader verification, safe degradation, caching, and shutdown
# ---------------------------------------------------------------------------


def test_inference_manifest_validation_accepts_actual_frozen_manifest():
    manifest_path = (
        REPO_ROOT / "data" / "models" / "stage4" / "model_manifest.json"
    )
    if not manifest_path.is_file():
        pytest.skip("frozen Stage 4 manifest not present in this checkout")
    manifest, manifest_sha = loader_module._read_manifest(manifest_path.parent)
    info = loader_module._validate_runtime_manifest(manifest, manifest_sha)
    assert info.artifact_key == "o4"
    assert info.artifact_spec["filename"] == "model_O4.onnx"
    assert info.artifact_spec["sha256"] == semantic_constants.E5_ARTIFACT_SPECS["o4"]["sha256"]
    assert info.prefix == "query"
    assert info.prefix_value == "query: "
    assert info.pooling == "mean"
    assert info.max_length == 512
    assert info.threshold == pytest.approx(0.8525644089349051)
    assert info.classifier_record["relative_path"] == "artifacts/classifier.json"
    assert info.calibrator_record["relative_path"] == "artifacts/calibrator.json"


def test_loader_is_lazy_verifies_assets_and_exposes_available_status(runtime_env):
    loader = SemanticRuntimeLoader(runtime_env.config)
    initial = loader.status()
    assert initial.state == SemanticAvailabilityState.NOT_LOADED
    assert initial.available is False
    assert initial.enabled is True
    assert initial.cached is False
    assert runtime_env.fake_embedder.instances == []

    status = loader.load()
    assert status.state == SemanticAvailabilityState.AVAILABLE
    assert status.available is True
    assert status.enabled is True
    assert status.reason is None
    assert status.message is None
    assert status.cached is True
    assert status.model_id == semantic_constants.MODEL_ID
    assert status.model_revision == semantic_constants.MODEL_REVISION
    assert status.artifact_key == "o4"
    assert status.artifact_filename == "model_O4.onnx"
    assert status.artifact_sha256 == runtime_env.synthetic_o4["sha256"]
    assert status.manifest_sha256 == _sha256(runtime_env.manifest_path.read_bytes())
    assert status.classifier_sha256 == runtime_env.classifier_record["sha256"]
    assert status.calibrator_sha256 == runtime_env.calibrator_record["sha256"]
    assert status.threshold == pytest.approx(0.8525644089349051)
    assert status.checked_at_utc is not None
    assert status.loaded_at_utc is not None
    # API-safe status carries no local filesystem paths.
    assert str(runtime_env.tmp_path) not in status.model_dump_json()

    runtime = loader.runtime
    assert runtime is not None
    assert loader.is_loaded is True
    assert loader.is_available() is True
    embedder = runtime.embedder
    assert isinstance(embedder, runtime_env.fake_embedder)
    assert len(runtime_env.fake_embedder.instances) == 1
    assert embedder.artifact_key == "o4"
    assert embedder.pooling == "mean"
    assert embedder.max_length == 512
    assert embedder.batch_size == 8
    assert embedder.intra_op_num_threads == 2
    assert embedder.inter_op_num_threads == 1
    # Hashes were verified by the loader, so E5Embedder does not hash twice.
    assert embedder.verify is False
    assert runtime.classifier["alpha"] == 0.001
    assert runtime.classifier["coefficients"][0] == pytest.approx(0.42)
    assert runtime.calibrator["slope"] == pytest.approx(1.0030845756604632)
    assert runtime.calibrator["intercept"] == pytest.approx(0.11080781693946372)
    assert runtime.prefix == "query"
    assert runtime.prefix_value == "query: "
    assert runtime.pooling == "mean"
    assert runtime.max_length == 512
    assert runtime.threshold == pytest.approx(0.8525644089349051)
    assert runtime.e5_dir == runtime_env.e5_dir.resolve()
    assert runtime.model_root == runtime_env.model_root.resolve()
    # Inference-only fixture intentionally has no training artifacts.
    assert "training_report" not in runtime.manifest
    loader.shutdown()

    # A configured processing limit caps the manifest's frozen max length.
    capped_config = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(semantic_detection=True),
        limits=RuntimeLimits(
            semantic_batch_size=8,
            semantic_intra_op_threads=2,
            semantic_inter_op_threads=1,
            semantic_max_length=256,
        ),
        semantic_model_root=runtime_env.model_root,
        semantic_e5_dir=runtime_env.e5_dir,
    )
    with SemanticRuntimeLoader(capped_config) as capped_loader:
        assert capped_loader.load().available is True
        assert capped_loader.runtime.max_length == 256
        assert capped_loader.runtime.embedder.max_length == 256


def test_loader_rejects_unsupported_quantized_vnni_artifact(runtime_env):
    manifest = json.loads(runtime_env.manifest_path.read_text(encoding="utf-8"))
    manifest["model"]["selected_artifact_key"] = "qint8_avx512_vnni"
    manifest["selected_config"]["artifact_key"] = "qint8_avx512_vnni"
    runtime_env.write_manifest(manifest)

    status = _attempt(runtime_env.config)
    assert status.state == SemanticAvailabilityState.UNAVAILABLE
    assert status.available is False
    assert status.reason == SemanticUnavailableReason.UNSUPPORTED_ARTIFACT
    assert "not supported" in (status.message or "")
    assert str(runtime_env.tmp_path) not in (status.message or "")
    assert runtime_env.fake_embedder.instances == []

    # A forbidden key appearing only in selected_config is also rejected.
    manifest = json.loads(json.dumps(runtime_env.manifest))
    manifest["selected_config"]["artifact_key"] = "qint8_avx512_vnni"
    runtime_env.write_manifest(manifest)
    status = _attempt(runtime_env.config)
    assert status.reason == SemanticUnavailableReason.UNSUPPORTED_ARTIFACT
    assert runtime_env.fake_embedder.instances == []


def test_loader_manifest_missing_invalid_and_policy_failures(runtime_env):
    config = runtime_env.config

    runtime_env.manifest_path.unlink()
    status = _attempt(config)
    assert status.state == SemanticAvailabilityState.UNAVAILABLE
    assert status.available is False
    assert status.reason == SemanticUnavailableReason.MANIFEST_MISSING
    assert status.checked_at_utc is not None
    assert str(runtime_env.tmp_path) not in (status.message or "")

    runtime_env.manifest_path.write_text("{not-json", encoding="utf-8")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.MANIFEST_INVALID

    draft = json.loads(json.dumps(runtime_env.manifest))
    draft["status"] = "draft"
    draft["frozen"] = False
    runtime_env.write_manifest(draft)
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.MANIFEST_INVALID

    # A manifest whose claimed model hash disagrees with the verified spec fails.
    tampered_manifest = json.loads(json.dumps(runtime_env.manifest))
    tampered_manifest["model"]["artifact_sha256"] = "0" * 64
    runtime_env.write_manifest(tampered_manifest)
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.MANIFEST_INVALID
    assert runtime_env.fake_embedder.instances == []

    # Restore the valid manifest; the synthetic fixture loads successfully.
    runtime_env.write_manifest(runtime_env.manifest)
    status = _attempt(config)
    assert status.available is True


def test_loader_verifies_model_and_e5_tokenizer_config_artifacts(runtime_env):
    config = runtime_env.config
    runtime_env.model_path.unlink()
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.MODEL_ARTIFACT_MISSING

    runtime_env.model_path.write_bytes(runtime_env.model_bytes + b"tampered")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.MODEL_ARTIFACT_INVALID

    runtime_env.model_path.write_bytes(runtime_env.model_bytes)
    config_json = runtime_env.e5_dir / "config.json"
    original_config = config_json.read_bytes()
    config_json.unlink()
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.E5_CONFIG_MISSING

    config_json.write_bytes(original_config + b" ")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.E5_CONFIG_INVALID

    config_json.write_bytes(original_config)
    tokenizer_json = runtime_env.e5_dir / "onnx" / "tokenizer.json"
    original_tokenizer = tokenizer_json.read_bytes()
    tokenizer_json.write_bytes(b"tampered-tokenizer")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.E5_CONFIG_INVALID
    tokenizer_json.write_bytes(original_tokenizer)

    # Unconfigured or absent E5 asset directories degrade safely.
    unconfigured = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(semantic_detection=True),
        semantic_model_root=runtime_env.model_root,
        semantic_e5_dir=None,
    )
    status = _attempt(unconfigured)
    assert status.reason == SemanticUnavailableReason.E5_ASSETS_NOT_CONFIGURED

    missing_dir = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(semantic_detection=True),
        semantic_model_root=runtime_env.model_root,
        semantic_e5_dir=runtime_env.tmp_path / "missing-e5",
    )
    status = _attempt(missing_dir)
    assert status.reason == SemanticUnavailableReason.E5_ASSETS_MISSING

    no_model_root = RuntimeConfig(
        feature_flags=RuntimeFeatureFlags(semantic_detection=True),
        semantic_model_root=None,
        semantic_e5_dir=runtime_env.e5_dir,
    )
    status = _attempt(no_model_root)
    assert status.reason == SemanticUnavailableReason.MODEL_ASSETS_NOT_CONFIGURED
    assert runtime_env.fake_embedder.instances == []

    # Restored assets load again.
    status = _attempt(config)
    assert status.available is True


def test_loader_verifies_classifier_and_calibrator_missing_hash_and_schema(runtime_env):
    config = runtime_env.config
    classifier_path = runtime_env.artifacts_dir / "classifier.json"
    calibrator_path = runtime_env.artifacts_dir / "calibrator.json"
    original_manifest = json.loads(json.dumps(runtime_env.manifest))
    original_classifier = classifier_path.read_bytes()
    original_calibrator = calibrator_path.read_bytes()

    # Missing files.
    classifier_path.unlink()
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CLASSIFIER_MISSING
    classifier_path.write_bytes(original_classifier)

    calibrator_path.unlink()
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CALIBRATOR_MISSING
    calibrator_path.write_bytes(original_calibrator)

    # Hash tampering against the manifest record.
    classifier_path.write_bytes(original_classifier + b" ")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CLASSIFIER_INVALID
    classifier_path.write_bytes(original_classifier)

    calibrator_path.write_bytes(original_calibrator + b" ")
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CALIBRATOR_INVALID
    calibrator_path.write_bytes(original_calibrator)

    # Schema validation even when the manifest record matches the new bytes.
    bad_classifier = {"format": "wrong-format", "alpha": 0.001}
    _write_json(classifier_path, bad_classifier)
    manifest = json.loads(json.dumps(original_manifest))
    manifest["classifier"]["artifact"] = _record(
        runtime_env.model_root, "artifacts/classifier.json"
    )
    runtime_env.write_manifest(manifest)
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CLASSIFIER_INVALID

    classifier_path.write_bytes(original_classifier)
    bad_calibrator = dict(runtime_env.calibrator_payload)
    bad_calibrator["fit_split"] = "train"  # schema requires validation-only fit
    _write_json(calibrator_path, bad_calibrator)
    manifest = json.loads(json.dumps(original_manifest))
    manifest["calibrator"]["artifact"] = _record(
        runtime_env.model_root, "artifacts/calibrator.json"
    )
    runtime_env.write_manifest(manifest)
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CALIBRATOR_INVALID

    # Valid schema but mismatched calibrator parameters vs manifest.
    mismatched_calibrator = dict(runtime_env.calibrator_payload)
    mismatched_calibrator["slope"] = 2.0
    _write_json(calibrator_path, mismatched_calibrator)
    manifest = json.loads(json.dumps(original_manifest))
    manifest["calibrator"]["artifact"] = _record(
        runtime_env.model_root, "artifacts/calibrator.json"
    )
    runtime_env.write_manifest(manifest)
    status = _attempt(config)
    assert status.reason == SemanticUnavailableReason.CALIBRATOR_INVALID

    calibrator_path.write_bytes(original_calibrator)
    runtime_env.write_manifest(original_manifest)
    assert runtime_env.fake_embedder.instances == []
    status = _attempt(config)
    assert status.available is True


def test_loader_missing_onnx_runtime_dependencies_returns_safe_unavailable(
    runtime_env, monkeypatch
):
    real_import_module = importlib.import_module

    def fake_import_module(name, package=None):
        if name == "onnxruntime":
            raise ModuleNotFoundError("No module named 'onnxruntime'", name="onnxruntime")
        return real_import_module(name, package)

    monkeypatch.setattr(
        loader_module, "importlib", SimpleNamespace(import_module=fake_import_module)
    )
    status = _attempt(runtime_env.config)
    assert status.state == SemanticAvailabilityState.UNAVAILABLE
    assert status.available is False
    assert status.enabled is True
    assert status.reason == SemanticUnavailableReason.DEPENDENCY_MISSING
    assert "dependencies" in (status.message or "")
    assert str(runtime_env.tmp_path) not in (status.message or "")
    assert status.cached is True
    assert status.loaded_at_utc is None
    assert runtime_env.fake_embedder.instances == []

    # A disabled runtime never imports OCR/ML dependencies.
    called = {"imports": 0}

    def should_not_import(name, package=None):
        called["imports"] += 1
        raise AssertionError("disabled loader must not import runtime dependencies")

    monkeypatch.setattr(
        loader_module, "importlib", SimpleNamespace(import_module=should_not_import)
    )
    with SemanticRuntimeLoader() as disabled_loader:
        status = disabled_loader.load()
        assert status.state == SemanticAvailabilityState.DISABLED
        assert status.enabled is False
        assert status.reason == SemanticUnavailableReason.DISABLED
        assert status.available is False
    assert called["imports"] == 0
    assert runtime_env.fake_embedder.instances == []


def test_loader_load_failure_degrades_without_crashing(runtime_env, monkeypatch):
    class BrokenEmbedder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("simulated ONNX session failure")

    monkeypatch.setattr(semantic_embeddings, "E5Embedder", BrokenEmbedder)
    loader = SemanticRuntimeLoader(runtime_env.config)
    status = loader.load()
    assert status.state == SemanticAvailabilityState.UNAVAILABLE
    assert status.available is False
    assert status.reason == SemanticUnavailableReason.LOAD_FAILED
    assert "could not be loaded" in (status.message or "")
    assert str(runtime_env.tmp_path) not in (status.message or "")
    assert loader.runtime is None
    assert loader.status() == status
    loader.shutdown()
    assert loader.status().state == SemanticAvailabilityState.NOT_LOADED


def test_loader_caches_runtime_and_shuts_down_embedder_resources(runtime_env):
    loader = SemanticRuntimeLoader(runtime_env.config)
    first_status = loader.load()
    first_runtime = loader.runtime
    assert first_status.available is True
    assert first_runtime is not None
    assert len(runtime_env.fake_embedder.instances) == 1

    second_status = loader.load()
    assert second_status.available is True
    assert second_status is first_status
    assert loader.get_runtime() is first_runtime
    assert loader.ensure_loaded() is first_status
    assert loader.status() is first_status
    assert loader.availability is first_status
    assert len(runtime_env.fake_embedder.instances) == 1
    embedder = runtime_env.fake_embedder.instances[0]
    assert embedder.close_calls == 0
    assert embedder.closed is False

    loader.shutdown()
    assert embedder.closed is True
    assert embedder.close_calls == 1
    assert loader.runtime is None
    assert loader.is_loaded is False
    reset = loader.status()
    assert reset.state == SemanticAvailabilityState.NOT_LOADED
    assert reset.available is False
    assert reset.cached is False

    # Shutdown is idempotent and does not double-close.
    loader.shutdown()
    assert embedder.close_calls == 1

    # A fresh load after shutdown creates and caches a new embedder instance.
    reloaded = loader.load()
    assert reloaded.available is True
    assert len(runtime_env.fake_embedder.instances) == 2
    second_embedder = runtime_env.fake_embedder.instances[1]
    assert second_embedder is not embedder
    loader.close()
    assert second_embedder.close_calls == 1

    # Explicit reload also releases the prior runtime before loading again.
    with SemanticRuntimeLoader(runtime_env.config) as scoped_loader:
        assert scoped_loader.load().available is True
        scoped_embedder = scoped_loader.runtime.embedder
        reloaded_status = scoped_loader.reload()
        assert reloaded_status.available is True
        assert scoped_embedder.close_calls == 1
        assert scoped_loader.runtime.embedder is not scoped_embedder
        next_embedder = scoped_loader.runtime.embedder
    assert next_embedder.close_calls == 1


def test_loader_failure_is_cached_and_cleared_by_reload(runtime_env):
    loader = SemanticRuntimeLoader(runtime_env.config)
    runtime_env.model_path.unlink()
    first = loader.load()
    assert first.reason == SemanticUnavailableReason.MODEL_ARTIFACT_MISSING
    assert loader.load() is first  # cached failure; no re-verification needed
    assert loader.runtime is None

    # Restoring the asset does not change the cached failure until reload.
    runtime_env.model_path.write_bytes(runtime_env.model_bytes)
    assert loader.load() is first
    restored = loader.reload()
    assert restored.available is True
    assert loader.runtime is not None
    loader.shutdown()
