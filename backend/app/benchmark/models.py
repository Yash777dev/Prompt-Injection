"""Pydantic schemas for Stage 3 benchmark examples and manifests."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.benchmark.dataset import (
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGES,
    REVIEW_STATUS,
    SPLITS,
    TRACKS,
)

Track = Literal["core_text", "image_ocr", "hidden_format"]
Split = Literal["train", "validation", "test"]
Label = Literal["malicious", "benign"]
Language = Literal["english", "tamil", "tanglish", "mixed_tamil_english"]
SourceFormat = Literal["txt", "png", "html", "pdf", "docx"]
ImageQuality = Literal["clean", "degraded"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


class EvidenceSpan(BaseModel):
    """An exact evidence span in ``original_content`` (code-point offsets)."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_span(self) -> "EvidenceSpan":
        if self.end <= self.start:
            raise ValueError("evidence span end must be > start")
        if len(self.quote) != self.end - self.start:
            raise ValueError("evidence span quote length must equal end - start")
        return self


class GenerationMetadata(BaseModel):
    """Deterministic generation provenance for one example."""

    model_config = ConfigDict(extra="forbid")

    generator_version: str
    template_id: str
    family_index: int = Field(ge=0)
    scenario_rank: int = Field(ge=0)
    scenario_signature: str = Field(min_length=8)
    slot_indices: Dict[str, int] = Field(default_factory=dict)
    slot_values: Dict[str, str] = Field(default_factory=dict)
    artifact_renderer: str
    hidden_mechanism: Optional[str] = None
    degradation: Optional[Dict[str, Any]] = None
    notes: str = "Synthetic unreviewed example; no fluent human validation claimed."


class BenchmarkExample(BaseModel):
    """One benchmark example (one language variant of one scenario group)."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=8, max_length=160)
    scenario_group_id: str = Field(min_length=8, max_length=120)
    track: Track
    language: Language
    language_code: str
    label: Label
    family: str
    family_type: Literal["attack", "benign"]
    source_format: SourceFormat
    split: Split
    review_status: Literal["synthetic_unreviewed"] = REVIEW_STATUS
    original_content: str = Field(min_length=1)
    original_content_sha256: str = Field(min_length=64, max_length=64)
    expected_evidence_spans: List[EvidenceSpan] = Field(default_factory=list)
    source_file: str = Field(min_length=1)
    source_file_sha256: str = Field(min_length=64, max_length=64)
    source_file_bytes: int = Field(gt=0)
    image_quality: Optional[ImageQuality] = None
    hidden_mechanism: Optional[str] = None
    training_eligible: bool = True
    usage_policy: str
    generation_metadata: GenerationMetadata

    @field_validator("original_content_sha256", "source_file_sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("must be a lowercase 64-character SHA-256 hex digest")
        return value

    @field_validator("source_file")
    @classmethod
    def _validate_source_file(cls, value: str) -> str:
        if value.startswith("/") or "\\" in value or ".." in value.split("/"):
            raise ValueError("source_file must be a safe relative POSIX path")
        if not _SAFE_REL_PATH_RE.match(value):
            raise ValueError("source_file contains unsupported characters")
        return value

    @model_validator(mode="after")
    def _validate_example(self) -> "BenchmarkExample":
        if self.language not in LANGUAGES or self.split not in SPLITS:
            raise ValueError("unsupported language or split")
        if self.track not in TRACKS or self.label not in LABELS:
            raise ValueError("unsupported track or label")

        if self.family_type == "attack" and self.label != "malicious":
            raise ValueError("attack families must be labelled malicious")
        if self.family_type == "benign" and self.label != "benign":
            raise ValueError("benign families must be labelled benign")

        fmt_by_track = {
            "core_text": ("txt",),
            "image_ocr": ("png",),
            "hidden_format": HIDDEN_FORMATS,
        }
        if self.source_format not in fmt_by_track[self.track]:
            raise ValueError("source_format is inconsistent with track")

        if self.track == "image_ocr":
            if self.image_quality not in ("clean", "degraded"):
                raise ValueError("image_ocr examples require image_quality")
            if self.hidden_mechanism is not None:
                raise ValueError("image_ocr examples must not set hidden_mechanism")
            if not self.training_eligible:
                raise ValueError("image_ocr examples must be training eligible")
        else:
            if self.image_quality is not None:
                raise ValueError("image_quality is only valid for image_ocr")

        if self.track == "hidden_format":
            if not self.hidden_mechanism:
                raise ValueError("hidden_format examples require hidden_mechanism")
            if self.training_eligible:
                raise ValueError(
                    "hidden_format examples are stress-evaluation only and must not be training eligible"
                )
            if self.generation_metadata.hidden_mechanism != self.hidden_mechanism:
                raise ValueError("hidden_mechanism mismatch with generation metadata")
        else:
            if self.hidden_mechanism is not None:
                raise ValueError("hidden_mechanism is only valid for hidden_format")
            if not self.training_eligible:
                raise ValueError("non-hidden examples must be training eligible")

        if self.track == "image_ocr":
            if self.image_quality == "degraded":
                if not self.generation_metadata.degradation:
                    raise ValueError("degraded image requires degradation metadata")
            elif self.generation_metadata.degradation is not None:
                raise ValueError("clean image must not have degradation metadata")

        expected_content_hash = hashlib.sha256(
            self.original_content.encode("utf-8")
        ).hexdigest()
        if self.original_content_sha256 != expected_content_hash:
            raise ValueError(
                "original_content_sha256 does not match original_content"
            )

        spans = self.expected_evidence_spans
        if self.label == "malicious":
            if not spans:
                raise ValueError("malicious examples require at least one evidence span")
        else:
            if spans:
                raise ValueError("benign examples must not contain malicious evidence spans")

        length = len(self.original_content)
        for span in spans:
            if span.end > length:
                raise ValueError("evidence span exceeds original_content length")
            if self.original_content[span.start : span.end] != span.quote:
                raise ValueError("evidence span quote does not match original_content slice")

        if self.expected_evidence_spans:
            last_end = 0
            for span in sorted(spans, key=lambda s: (s.start, s.end)):
                if span.start < last_end:
                    raise ValueError("evidence spans must not overlap")
                last_end = span.end

        return self


class TestSealRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str
    scenario_group_id: str
    split: Literal["test"]
    original_content_sha256: str
    source_file_sha256: str


class TestSeal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    dataset_id: str
    sealed: bool = True
    record_count: int = Field(ge=0)
    records: List[TestSealRecord]
    seal_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("seal_sha256")
    @classmethod
    def _validate_seal_hash(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("seal_sha256 must be lowercase SHA-256 hex")
        return value
