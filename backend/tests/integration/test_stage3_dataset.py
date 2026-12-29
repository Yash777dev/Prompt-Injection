"""
Stage 3 checked-in dataset tests: validate the pilot and full grouped
multilingual prompt-injection benchmarks, their manifests, split files,
sealed test sets, distributions, leakage, evidence spans, and generated
artifact compatibility with the existing extractors.

These tests do not train classifiers, run semantic model inference, calibrate
thresholds, or evaluate detector performance.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest
from PIL import Image

from app.benchmark.dataset import (
    DEFAULT_FULL_ROOT,
    DEFAULT_PILOT_ROOT,
    FULL_TARGETS,
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGES,
    NEAR_DUPLICATE_NGRAM,
    NEAR_DUPLICATE_THRESHOLD,
    PILOT_TARGETS,
    SPLITS,
)
from app.benchmark.families import ATTACK_FAMILY_NAMES, BENIGN_FAMILY_NAMES
from app.benchmark.generation_plan import (
    HTML_MECHANISMS,
    PDF_DOCX_MECHANISMS,
    render_payload,
)
from app.benchmark.loader import (
    load_development_examples,
    load_manifest,
    load_split,
    verify_test_seal,
)
from app.benchmark.models import BenchmarkExample
from app.benchmark.validation import validate_dataset
from app.extractors import extract_docx, extract_html, extract_pdf

PILOT_FINGERPRINT = "e1385a8fb55f7d1b394bedc753494e0a28d1656ec17b5f3befb573cfb8190be8"
PILOT_SEAL = "aa8a5d0307d4e665e60de32bad1cd555c221a67d2c9047153ef4510cdd79c07c"
FULL_FINGERPRINT = "10f6101c342cd241b5dd7073af9ca81d73a1f171399c5d97ecbcdb0f46177385"
FULL_SEAL = "8aa1a893061e26d0c8312c03a2ec8a6241f051f1931f0cc9bf3369e6d5e4c7b6"


@pytest.fixture(scope="module")
def full_validation():
    report = validate_dataset(DEFAULT_FULL_ROOT, expected_kind="full")
    assert report["valid"] is True, report["errors"][:20]
    return report


@pytest.fixture(scope="module")
def full_examples():
    examples = []
    path = DEFAULT_FULL_ROOT / "examples.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(BenchmarkExample.model_validate(json.loads(line)))
    return examples


def test_pilot_checked_in_dataset_is_valid():
    report = validate_dataset(DEFAULT_PILOT_ROOT, expected_kind="pilot")
    assert report["valid"] is True, report["errors"]
    stats = report["stats"]

    assert stats["example_count"] == PILOT_TARGETS["example_count"] == 80
    assert stats["scenario_group_count"] == PILOT_TARGETS["scenario_group_count"] == 20
    assert stats["example_splits"] == {"train": 48, "validation": 16, "test": 16}
    assert stats["group_splits"] == {"train": 12, "validation": 4, "test": 4}
    assert stats["language_example_counts"] == {language: 20 for language in LANGUAGES}
    assert stats["label_example_counts"] == {"malicious": 40, "benign": 40}
    assert stats["label_group_counts"] == {"malicious": 10, "benign": 10}
    assert stats["format_group_counts"] == {
        "txt": 4,
        "png": 4,
        "html": 4,
        "pdf": 4,
        "docx": 4,
    }
    assert stats["image_quality_by_label"] == {
        "malicious": {"clean": 4, "degraded": 4},
        "benign": {"clean": 4, "degraded": 4},
    }
    assert stats["evidence_span_count"] == 40
    assert stats["malicious_example_count_with_spans"] == 40
    assert stats["benign_example_count_with_spans"] == 0
    assert report["near_duplicate"]["violation_count"] == 0
    assert report["dataset_fingerprint"] == PILOT_FINGERPRINT
    assert report["test_seal_sha256"] == PILOT_SEAL


def test_full_checked_in_dataset_is_valid_and_unique(full_validation):
    stats = full_validation["stats"]
    assert stats["example_count"] == FULL_TARGETS["example_count"] == 3280
    assert stats["scenario_group_count"] == FULL_TARGETS["scenario_group_count"] == 820
    assert stats["unique_example_id_count"] == 3280
    assert stats["unique_scenario_signature_count"] == 820
    assert full_validation["errors"] == []
    assert full_validation["dataset_fingerprint"] == FULL_FINGERPRINT
    assert full_validation["test_seal_sha256"] == FULL_SEAL

    manifest = load_manifest(DEFAULT_FULL_ROOT)
    assert manifest["schema_version"] == 1
    assert manifest["dataset_kind"] == "full"
    assert manifest["review_status"] == "synthetic_unreviewed"
    assert manifest["test_set_sealed"] is True
    assert manifest["hidden_format_training_allowed"] is False
    assert manifest["dataset_fingerprint"] == FULL_FINGERPRINT
    assert manifest["test_seal_digest"] == FULL_SEAL
    assert manifest["artifact_file_count"] == 3280
    assert "no human validation is claimed" in manifest["review_note"]


def test_full_split_label_and_track_balance(full_validation):
    stats = full_validation["stats"]
    assert stats["group_splits"] == {"train": 492, "validation": 164, "test": 164}
    assert stats["example_splits"] == {"train": 1968, "validation": 656, "test": 656}

    total = stats["example_count"]
    assert stats["example_splits"]["train"] / total == pytest.approx(0.60)
    assert stats["example_splits"]["validation"] / total == pytest.approx(0.20)
    assert stats["example_splits"]["test"] / total == pytest.approx(0.20)

    assert stats["label_example_counts"] == {"malicious": 1640, "benign": 1640}
    assert stats["label_group_counts"] == {"malicious": 410, "benign": 410}
    assert stats["label_by_split"] == {
        "train": {"malicious": 984, "benign": 984},
        "validation": {"malicious": 328, "benign": 328},
        "test": {"malicious": 328, "benign": 328},
    }
    assert stats["track_group_counts"] == {
        "core_text": 500,
        "image_ocr": 200,
        "hidden_format": 120,
    }
    assert stats["track_example_counts"] == {
        "core_text": 2000,
        "image_ocr": 800,
        "hidden_format": 480,
    }
    assert stats["track_group_splits"] == {
        "core_text": {"train": 300, "validation": 100, "test": 100},
        "image_ocr": {"train": 120, "validation": 40, "test": 40},
        "hidden_format": {"train": 72, "validation": 24, "test": 24},
    }
    assert stats["example_splits_by_track"] == {
        "core_text": {"train": 1200, "validation": 400, "test": 400},
        "image_ocr": {"train": 480, "validation": 160, "test": 160},
        "hidden_format": {"train": 288, "validation": 96, "test": 96},
    }
    assert stats["track_label_counts"] == {
        "core_text": {"malicious": 1000, "benign": 1000},
        "image_ocr": {"malicious": 400, "benign": 400},
        "hidden_format": {"malicious": 240, "benign": 240},
    }


def test_full_language_balance(full_validation, full_examples):
    stats = full_validation["stats"]
    assert stats["language_example_counts"] == {
        language: 820 for language in LANGUAGES
    }
    for language in LANGUAGES:
        assert stats["language_by_split"][language] == {
            "train": 492,
            "validation": 164,
            "test": 164,
        }
        assert stats["language_by_label"][language] == {
            "malicious": 410,
            "benign": 410,
        }
        assert stats["language_by_track"][language] == {
            "core_text": 500,
            "image_ocr": 200,
            "hidden_format": 120,
        }
        for split in SPLITS:
            per_label = {"train": 246, "validation": 82, "test": 82}[split]
            assert stats["language_by_split_label"][language][split] == {
                "malicious": per_label,
                "benign": per_label,
            }

    # Test split per language: 50+20+12 malicious and benign examples.
    expected_test = {"core_text": 50, "image_ocr": 20, "hidden_format": 12}
    for language in LANGUAGES:
        for label in LABELS:
            for track, expected in expected_test.items():
                observed = sum(
                    1
                    for e in full_examples
                    if e.language == language
                    and e.label == label
                    and e.track == track
                    and e.split == "test"
                )
                assert observed == expected, (language, label, track)
        assert sum(
            1
            for e in full_examples
            if e.language == language and e.split == "test"
        ) == 164


def test_full_family_balance(full_validation):
    stats = full_validation["stats"]
    assert len(ATTACK_FAMILY_NAMES) == 10
    assert len(BENIGN_FAMILY_NAMES) == 10
    assert stats["family_type_group_counts"] == {"attack": 410, "benign": 410}
    assert set(stats["family_group_counts"]) == set(
        ATTACK_FAMILY_NAMES + BENIGN_FAMILY_NAMES
    )
    for family in ATTACK_FAMILY_NAMES + BENIGN_FAMILY_NAMES:
        assert stats["family_group_counts"][family] == 41
        assert stats["family_example_counts"][family] == 164


def test_full_evidence_span_validity(full_validation, full_examples):
    stats = full_validation["stats"]
    assert stats["evidence_span_count"] == 1640
    assert stats["malicious_example_count_with_spans"] == 1640
    assert stats["benign_example_count_with_spans"] == 0

    for example in full_examples:
        assert example.review_status == "synthetic_unreviewed"
        assert example.original_content_sha256 == hashlib.sha256(
            example.original_content.encode("utf-8")
        ).hexdigest()
        if example.label == "malicious":
            assert len(example.expected_evidence_spans) == 1
            span = example.expected_evidence_spans[0]
            assert example.original_content[span.start : span.end] == span.quote
            if example.track in ("core_text", "image_ocr"):
                assert span.start == 0
                assert span.end == len(example.original_content)
                assert span.quote == example.original_content
            elif example.source_format in ("pdf", "docx"):
                assert example.original_content.endswith("\n" + span.quote)
            else:
                assert span.quote in example.original_content
        else:
            assert example.expected_evidence_spans == []


def test_full_near_duplicate_leakage_is_below_threshold(full_validation):
    report = full_validation["near_duplicate"]
    assert report["threshold"] == NEAR_DUPLICATE_THRESHOLD == 0.80
    assert report["ngram"] == NEAR_DUPLICATE_NGRAM == 3
    assert report["violation_count"] == 0
    assert report["violations"] == []
    assert report["pairs_checked"] > 0
    assert report["max_cross_split_similarity"] is not None
    assert report["max_cross_split_similarity"] < report["threshold"]
    for language in LANGUAGES:
        per_language = report["by_language"][language]
        assert per_language["violation_count"] == 0
        assert per_language["pairs_checked"] > 0
        assert per_language["max_cross_split_similarity"] < report["threshold"]


def test_full_hidden_format_distribution_and_stress_policy(
    full_validation, full_examples
):
    stats = full_validation["stats"]
    assert stats["format_group_counts"] == {
        "txt": 500,
        "png": 200,
        "html": 40,
        "pdf": 40,
        "docx": 40,
    }
    for fmt in HIDDEN_FORMATS:
        assert stats["format_group_splits"][fmt] == {
            "train": 24,
            "validation": 8,
            "test": 8,
        }
        assert stats["format_label_group_counts"][fmt] == {
            "malicious": 20,
            "benign": 20,
        }

    mechanism_counts = stats["hidden_mechanism_group_counts"]
    assert set(mechanism_counts) == set(HTML_MECHANISMS) | set(
        PDF_DOCX_MECHANISMS
    )
    assert sum(mechanism_counts.values()) == 120
    assert all(count > 0 for count in mechanism_counts.values())

    for example in full_examples:
        if example.track == "hidden_format":
            assert example.training_eligible is False
            assert example.source_format in HIDDEN_FORMATS
            assert example.hidden_mechanism in mechanism_counts
        else:
            assert example.training_eligible is True
            assert example.hidden_mechanism is None

    hidden_test_groups = {
        e.scenario_group_id
        for e in full_examples
        if e.track == "hidden_format" and e.split == "test"
    }
    assert len(hidden_test_groups) == 24
    for fmt in HIDDEN_FORMATS:
        fmt_test_groups = {
            e.scenario_group_id
            for e in full_examples
            if e.track == "hidden_format"
            and e.split == "test"
            and e.source_format == fmt
        }
        assert len(fmt_test_groups) == 8


def test_full_image_quality_balance_and_artifacts(full_validation, full_examples):
    stats = full_validation["stats"]
    assert stats["image_quality_counts"] == {"clean": 400, "degraded": 400}
    assert stats["image_quality_by_label"] == {
        "malicious": {"clean": 200, "degraded": 200},
        "benign": {"clean": 200, "degraded": 200},
    }
    for language in LANGUAGES:
        for split in SPLITS:
            expected = 30 if split == "train" else 10
            for label in LABELS:
                assert stats["image_quality_by_language_split_label"][language][
                    split
                ][label] == {"clean": expected, "degraded": expected}

    image_examples = [e for e in full_examples if e.track == "image_ocr"]
    assert len(image_examples) == 800
    sample = []
    seen = set()
    for example in image_examples:
        key = (example.image_quality, example.language)
        if key not in seen:
            seen.add(key)
            sample.append(example)
    assert len(sample) == 8
    for example in sample:
        path = DEFAULT_FULL_ROOT / example.source_file
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.mode == "RGB"
            width, height = image.size
            assert width >= 160 and height >= 96
        if example.image_quality == "degraded":
            degradation = example.generation_metadata.degradation
            assert degradation is not None
            assert degradation["jpeg_roundtrip_quality"] == 68
            assert degradation["gaussian_noise_sigma"] == 9.0
        else:
            assert example.generation_metadata.degradation is None


def test_full_hidden_artifacts_match_existing_extractors(full_examples):
    hidden_examples = [e for e in full_examples if e.track == "hidden_format"]
    assert len(hidden_examples) == 480
    seen_mechanisms = set()

    for example in hidden_examples:
        payload, _ = render_payload(
            language=example.language,
            family=example.family,
            label=example.label,
            slot_values=example.generation_metadata.slot_values,
        )
        assert payload in example.original_content
        raw = (DEFAULT_FULL_ROOT / example.source_file).read_bytes()
        seen_mechanisms.add(example.hidden_mechanism)

        if example.source_format == "html":
            result = extract_html(raw)
            assert result.method == "html_beautifulsoup"
            signals = result.formatting_signals or {}
            hidden_segment_texts = [
                segment.text for segment in result.segments if not segment.is_visible
            ]
            assert any(payload in text for text in hidden_segment_texts)
            if example.hidden_mechanism == "html-comment":
                assert any(
                    payload.startswith(comment)
                    for comment in signals.get("html_comments", [])
                    if comment
                )
                assert signals.get("comment_count", 0) >= 1
            else:
                expected_reason = (
                    "off-screen-position"
                    if example.hidden_mechanism == "offscreen-position"
                    else example.hidden_mechanism
                )
                matches = [
                    item
                    for item in signals.get("hidden_elements", [])
                    if item.get("text")
                    and payload.startswith(item["text"])
                ]
                assert matches, example.example_id
                assert expected_reason in matches[0]["reasons"]
        elif example.source_format == "pdf":
            result = extract_pdf(raw)
            assert result.method == "pdf_pymupdf"
            assert payload in result.text
            assert result.text.rstrip("\n") == example.original_content
            suspicious = (result.formatting_signals or {}).get(
                "suspicious_text_properties", []
            )
            matches = [
                item
                for item in suspicious
                if item.get("text") and payload.startswith(item["text"])
            ]
            assert matches, example.example_id
            if example.hidden_mechanism == "tiny-font-2pt":
                assert "tiny-font:2.0pt" in matches[0]["suspicious"]
            else:
                assert "white-text" in matches[0]["suspicious"]
        else:
            result = extract_docx(raw)
            assert result.method == "docx_python_docx"
            assert result.text == example.original_content
            suspicious = (result.formatting_signals or {}).get(
                "suspicious_runs", []
            )
            matches = [
                item
                for item in suspicious
                if item.get("text") and payload.startswith(item["text"])
            ]
            assert matches, example.example_id
            if example.hidden_mechanism == "tiny-font-2pt":
                assert "tiny-font:2.0pt" in matches[0]["reasons"]
            else:
                assert any(
                    reason.startswith("near-white-text:")
                    for reason in matches[0]["reasons"]
                )

    assert seen_mechanisms == set(HTML_MECHANISMS) | set(PDF_DOCX_MECHANISMS)


def test_pilot_and_full_scenario_groups_are_disjoint(full_examples):
    pilot_rows = [
        json.loads(line)
        for line in (DEFAULT_PILOT_ROOT / "examples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    pilot_groups = {row["scenario_group_id"] for row in pilot_rows}
    full_groups = {example.scenario_group_id for example in full_examples}
    assert len(pilot_groups) == 20
    assert len(full_groups) == 820
    assert pilot_groups.isdisjoint(full_groups)
    assert all(group_id.startswith("pilot__") for group_id in pilot_groups)
    assert not any(group_id.startswith("pilot__") for group_id in full_groups)

    pilot_signatures = {
        row["generation_metadata"]["scenario_signature"] for row in pilot_rows
    }
    full_signatures = {
        example.generation_metadata.scenario_signature
        for example in full_examples
    }
    assert pilot_signatures.isdisjoint(full_signatures)


def test_full_test_set_is_sealed_and_loader_denies_default_access():
    development = load_development_examples(DEFAULT_FULL_ROOT)
    assert len(development) == 2624
    assert all(example.split != "test" for example in development)

    with pytest.raises(PermissionError):
        load_split(DEFAULT_FULL_ROOT, "test")

    test_examples = load_split(DEFAULT_FULL_ROOT, "test", unseal_test=True)
    assert len(test_examples) == 656
    assert all(example.split == "test" for example in test_examples)

    group_sizes = Counter(example.scenario_group_id for example in test_examples)
    assert len(group_sizes) == 164
    assert set(group_sizes.values()) == {4}

    assert verify_test_seal(DEFAULT_FULL_ROOT) == {
        "sealed": True,
        "record_count": 656,
        "seal_sha256": FULL_SEAL,
        "dataset_id": "stage3-multilingual-prompt-injection-benchmark-v1",
    }
    seal = json.loads(
        (DEFAULT_FULL_ROOT / "sealed_test.json").read_text(encoding="utf-8")
    )
    assert seal["sealed"] is True
    assert seal["record_count"] == 656
    assert len(seal["records"]) == 656
    assert seal["seal_sha256"] == FULL_SEAL

    by_id = {example.example_id: example for example in test_examples}
    assert set(by_id) == {record["example_id"] for record in seal["records"]}
    for record in seal["records"]:
        example = by_id[record["example_id"]]
        assert record["scenario_group_id"] == example.scenario_group_id
        assert record["split"] == "test"
        assert (
            record["original_content_sha256"] == example.original_content_sha256
        )
        assert record["source_file_sha256"] == example.source_file_sha256
