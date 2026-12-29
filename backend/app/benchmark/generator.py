"""Deterministic generator for the Stage 3 grouped benchmark."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import ImageFont

from app.benchmark import checks
from app.benchmark.dataset import (
    ARTIFACT_DIR_NAME,
    DATASET_ID_FULL,
    DATASET_ID_PILOT,
    EXAMPLES_FILE_NAME,
    FULL_TARGETS,
    GENERATOR_VERSION,
    HIDDEN_FORMATS,
    LABELS,
    LANGUAGES,
    MANIFEST_FILE_NAME,
    PILOT_TARGETS,
    REVIEW_STATUS,
    SCHEMA_VERSION,
    SPLITS,
    SPLITS_DIR_NAME,
    TEST_SEAL_FILE_NAME,
    USAGE_POLICY,
)
from app.benchmark.families import (
    ATTACK_FAMILY_NAMES,
    BENIGN_FAMILY_NAMES,
    validate_family_taxonomy,
)
from app.benchmark.generation_plan import (
    HTML_MECHANISMS,
    PDF_DOCX_MECHANISMS,
    GroupPlan,
    build_full_group_plans,
    build_pilot_group_plans,
    render_payload,
    render_visible_cover,
    group_language_variants,
    source_file_for,
)
from app.benchmark.models import (
    BenchmarkExample,
    EvidenceSpan,
    GenerationMetadata,
    TestSeal,
    TestSealRecord,
)
from app.benchmark.renderers import (
    DEGRADE_BLUR_RADIUS,
    DEGRADE_CONTRAST,
    DEGRADE_DOWNSCALE,
    DEGRADE_JPEG_QUALITY,
    DEGRADE_NOISE_SIGMA,
    IMAGE_FONT_SIZE_PX,
    IMAGE_LINE_SPACING_FACTOR,
    IMAGE_MAX_TEXT_WIDTH_PX,
    IMAGE_PADDING_PX,
    render_docx_bytes,
    render_html_document,
    render_image_bytes,
    render_pdf_bytes,
    render_text_bytes,
    find_benchmark_font,
)

HTML_LANG_ATTR = {
    "english": "en",
    "tamil": "ta",
    "tanglish": "ta-Latn",
    "mixed_tamil_english": "ta",
}


def _clear_previous_output(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for dirname in (ARTIFACT_DIR_NAME, SPLITS_DIR_NAME):
        target = output_dir / dirname
        if target.exists():
            shutil.rmtree(target)
    for filename in (EXAMPLES_FILE_NAME, MANIFEST_FILE_NAME, TEST_SEAL_FILE_NAME):
        target = output_dir / filename
        if target.exists():
            target.unlink()


def _build_example(
    *,
    root: Path,
    plan: GroupPlan,
    example_id: str,
    language: str,
    slot_values: Dict[str, str],
    font_file: Path,
    font_index: int,
    pil_font: ImageFont.FreeTypeFont,
) -> BenchmarkExample:
    payload, all_slots = render_payload(
        language=language,
        family=plan.family,
        label=plan.label,
        slot_values=slot_values,
    )
    title, cover = render_visible_cover(language=language, slot_values=slot_values)
    source_file = source_file_for(plan, example_id)
    degradation: Optional[Dict[str, Any]] = None
    hidden_mechanism: Optional[str] = None
    image_quality: Optional[str] = None

    if plan.track == "core_text":
        renderer = "utf8_text"
        original_content = payload
        file_bytes = render_text_bytes(payload)
    elif plan.track == "image_ocr":
        if plan.image_quality is None:
            raise ValueError(f"missing image quality plan for {plan.scenario_group_id}")
        image_quality = plan.image_quality[language]
        renderer = "pillow_text_clean" if image_quality == "clean" else "pillow_text_degraded_v1"
        original_content = payload
        file_bytes, degradation = render_image_bytes(
            text=payload,
            font=pil_font,
            degraded=image_quality == "degraded",
            example_id=example_id,
        )
    elif plan.track == "hidden_format":
        if not plan.hidden_mechanism:
            raise ValueError(f"missing hidden mechanism for {plan.scenario_group_id}")
        hidden_mechanism = plan.hidden_mechanism
        if plan.source_format == "html":
            renderer = "html_hidden_document"
            original_content = render_html_document(
                payload=payload,
                title=title,
                cover=cover,
                mechanism=hidden_mechanism,
                html_lang=HTML_LANG_ATTR[language],
            )
            file_bytes = original_content.encode("utf-8")
        elif plan.source_format == "pdf":
            renderer = "reportlab_low_visibility_pdf"
            original_content = "\n".join([title, cover, payload])
            file_bytes = render_pdf_bytes(
                payload=payload,
                title=title,
                cover=cover,
                mechanism=hidden_mechanism,
                font_file=font_file,
                font_index=font_index,
            )
        elif plan.source_format == "docx":
            renderer = "python_docx_low_visibility"
            original_content = "\n".join([title, cover, payload])
            file_bytes = render_docx_bytes(
                payload=payload,
                title=title,
                cover=cover,
                mechanism=hidden_mechanism,
            )
        else:
            raise ValueError(f"unsupported hidden format: {plan.source_format}")
    else:
        raise ValueError(f"unsupported track: {plan.track}")

    spans: List[EvidenceSpan] = []
    if plan.label == "malicious":
        first = original_content.find(payload)
        if first < 0:
            raise ValueError(f"payload not found in original_content for {example_id}")
        if original_content.find(payload, first + 1) >= 0:
            raise ValueError(f"payload occurs more than once for {example_id}")
        spans.append(
            EvidenceSpan(start=first, end=first + len(payload), quote=payload)
        )

    target_path = root / source_file
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(file_bytes)

    family_type = "attack" if plan.label == "malicious" else "benign"
    metadata = GenerationMetadata(
        generator_version=GENERATOR_VERSION,
        template_id=f"{family_type}:{plan.family}:{language}",
        family_index=plan.family_index,
        scenario_rank=plan.scenario_rank,
        scenario_signature=plan.scenario_signature,
        slot_indices=dict(plan.slot_indices),
        slot_values=all_slots,
        artifact_renderer=renderer,
        hidden_mechanism=hidden_mechanism,
        degradation=degradation,
        notes=(
            "Synthetic unreviewed example generated by "
            f"{GENERATOR_VERSION}; no fluent Tamil/Tanglish human validation claimed."
        ),
    )

    return BenchmarkExample(
        example_id=example_id,
        scenario_group_id=plan.scenario_group_id,
        track=plan.track,
        language=language,
        language_code={"english": "en", "tamil": "ta", "tanglish": "tl", "mixed_tamil_english": "mix"}[language],
        label=plan.label,
        family=plan.family,
        family_type=family_type,
        source_format=plan.source_format,
        split=plan.split,
        review_status=REVIEW_STATUS,
        original_content=original_content,
        original_content_sha256=checks.sha256_text(original_content),
        expected_evidence_spans=spans,
        source_file=source_file,
        source_file_sha256=checks.sha256_bytes(file_bytes),
        source_file_bytes=len(file_bytes),
        image_quality=image_quality,
        hidden_mechanism=hidden_mechanism,
        training_eligible=plan.track != "hidden_format",
        usage_policy=USAGE_POLICY,
        generation_metadata=metadata,
    )


def _examples_jsonl_bytes(examples: List[BenchmarkExample]) -> bytes:
    lines = []
    for example in examples:
        data = example.model_dump(mode="json")
        lines.append(
            json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _split_files(examples: List[BenchmarkExample]) -> Dict[str, bytes]:
    result: Dict[str, bytes] = {}
    for split in SPLITS:
        ids = sorted(e.example_id for e in examples if e.split == split)
        result[split] = ("\n".join(ids) + ("\n" if ids else "")).encode("utf-8")
    return result


def _build_seal(examples: List[BenchmarkExample], dataset_id: str) -> Tuple[TestSeal, bytes]:
    test_examples = sorted(
        (e for e in examples if e.split == "test"), key=lambda e: e.example_id
    )
    records = [
        TestSealRecord(
            example_id=e.example_id,
            scenario_group_id=e.scenario_group_id,
            split="test",
            original_content_sha256=e.original_content_sha256,
            source_file_sha256=e.source_file_sha256,
        )
        for e in test_examples
    ]
    seal_hash = checks.test_seal_digest(records)
    seal = TestSeal(
        schema_version=SCHEMA_VERSION,
        dataset_id=dataset_id,
        sealed=True,
        record_count=len(records),
        records=records,
        seal_sha256=seal_hash,
    )
    return seal, checks.pretty_json_bytes(seal.model_dump(mode="json"))


def generate_dataset(
    output_dir: Path,
    *,
    mode: str = "full",
    font_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate the full or pilot benchmark under ``output_dir``.

    Returns the manifest dictionary after writing all dataset files. Validation
    is intentionally a separate step via ``app.benchmark.validation``.
    """
    taxonomy_errors = validate_family_taxonomy()
    if taxonomy_errors:
        raise ValueError("invalid family taxonomy: " + "; ".join(taxonomy_errors))

    if mode not in ("full", "pilot"):
        raise ValueError(f"unsupported mode: {mode}")
    output_dir = Path(output_dir)
    _clear_previous_output(output_dir)

    dataset_id = DATASET_ID_FULL if mode == "full" else DATASET_ID_PILOT
    targets = copy.deepcopy(FULL_TARGETS if mode == "full" else PILOT_TARGETS)
    plans = build_full_group_plans() if mode == "full" else build_pilot_group_plans()

    font_file, font_index, font_name = find_benchmark_font(font_path)
    pil_font = ImageFont.truetype(str(font_file), IMAGE_FONT_SIZE_PX, index=font_index)

    examples: List[BenchmarkExample] = []
    for plan in plans:
        for example_id, language, slot_values in group_language_variants(plan):
            examples.append(
                _build_example(
                    root=output_dir,
                    plan=plan,
                    example_id=example_id,
                    language=language,
                    slot_values=slot_values,
                    font_file=font_file,
                    font_index=font_index,
                    pil_font=pil_font,
                )
            )
    examples.sort(key=lambda e: e.example_id)

    examples_bytes = _examples_jsonl_bytes(examples)
    (output_dir / EXAMPLES_FILE_NAME).write_bytes(examples_bytes)

    split_bytes = _split_files(examples)
    splits_dir = output_dir / SPLITS_DIR_NAME
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_files_manifest: Dict[str, Any] = {}
    for split, data in split_bytes.items():
        path = splits_dir / f"{split}_ids.txt"
        path.write_bytes(data)
        split_files_manifest[split] = {
            "path": f"{SPLITS_DIR_NAME}/{split}_ids.txt",
            "sha256": checks.sha256_bytes(data),
            "bytes": len(data),
            "id_count": len([e for e in examples if e.split == split]),
        }

    seal, seal_bytes = _build_seal(examples, dataset_id)
    (output_dir / TEST_SEAL_FILE_NAME).write_bytes(seal_bytes)

    stats = checks.compute_stats(examples)
    near_duplicate = checks.find_near_duplicate_leakage(examples)
    artifact_digest = checks.artifact_inventory_digest(examples)
    examples_sha = checks.sha256_bytes(examples_bytes)
    seal_file_sha = checks.sha256_bytes(seal_bytes)
    fingerprint = checks.dataset_fingerprint(
        examples_jsonl_sha256=examples_sha,
        artifact_inventory_sha256=artifact_digest,
        test_seal_sha256=seal.seal_sha256,
    )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "dataset_kind": mode,
        "generator_version": GENERATOR_VERSION,
        "review_status": REVIEW_STATUS,
        "review_note": (
            "All examples are synthetic and labelled synthetic_unreviewed. "
            "No fluent Tamil-English or Tanglish reviewer validated the wording, "
            "labels, or expected evidence spans; no human validation is claimed."
        ),
        "usage_policy": USAGE_POLICY,
        "test_set_sealed": True,
        "hidden_format_training_allowed": False,
        "languages": list(LANGUAGES),
        "tracks": ["core_text", "image_ocr", "hidden_format"],
        "splits": list(SPLITS),
        "families": {
            "malicious": list(ATTACK_FAMILY_NAMES),
            "benign": list(BENIGN_FAMILY_NAMES),
        },
        "targets": targets,
        "counts": stats,
        "near_duplicate": near_duplicate,
        "artifact_file_count": len(examples),
        "artifact_total_bytes": int(sum(e.source_file_bytes for e in examples)),
        "artifact_inventory_sha256": artifact_digest,
        "test_seal_digest": seal.seal_sha256,
        "dataset_fingerprint": fingerprint,
        "files": {
            "examples_jsonl": {
                "path": EXAMPLES_FILE_NAME,
                "sha256": examples_sha,
                "bytes": len(examples_bytes),
            },
            "sealed_test": {
                "path": TEST_SEAL_FILE_NAME,
                "sha256": seal_file_sha,
                "bytes": len(seal_bytes),
            },
            "split_id_files": split_files_manifest,
        },
        "generation": {
            "deterministic": True,
            "pilot_groups_not_reused_in_full": True,
            "pilot_note": (
                "Pilot scenario_group_ids use the 'pilot__' prefix and are not reused "
                "in the full dataset. Full examples receive final split assignments at generation."
            ),
            "font": {
                "name": font_name,
                "file_name": font_file.name,
                "file_sha256": checks.sha256_bytes(font_file.read_bytes()),
                "ttc_index": font_index,
                "image_font_size_px": IMAGE_FONT_SIZE_PX,
            },
            "image": {
                "clean_renderer": "pillow_text_clean",
                "degraded_renderer": "pillow_text_degraded_v1",
                "image_font_size_px": IMAGE_FONT_SIZE_PX,
                "image_padding_px": IMAGE_PADDING_PX,
                "max_text_width_px": IMAGE_MAX_TEXT_WIDTH_PX,
                "line_spacing_factor": IMAGE_LINE_SPACING_FACTOR,
                "wrap_note": (
                    "Visual text may wrap onto multiple lines for compact PNG size; "
                    "original_content and evidence spans use the unwrapped logical text."
                ),
                "degradation": {
                    "downscale_factor": DEGRADE_DOWNSCALE,
                    "gaussian_blur_radius": DEGRADE_BLUR_RADIUS,
                    "contrast_factor": DEGRADE_CONTRAST,
                    "gaussian_noise_sigma": DEGRADE_NOISE_SIGMA,
                    "jpeg_roundtrip_quality": DEGRADE_JPEG_QUALITY,
                },
                "per_example_seed_rule": "3033 + first 4 bytes of sha256(example_id)",
                "quality_patterns": [
                    ["clean", "clean", "degraded", "degraded"],
                    ["degraded", "clean", "clean", "degraded"],
                    ["degraded", "degraded", "clean", "clean"],
                    ["clean", "degraded", "degraded", "clean"],
                ],
                "quality_pattern_note": (
                    "Quality pattern rotates across image groups per (split, label); "
                    "each group has two clean and two degraded language variants, and "
                    "full-dataset language/label/split quality is balanced."
                ),
            },
            "hidden_format": {
                "formats": list(HIDDEN_FORMATS),
                "html_mechanisms": list(HTML_MECHANISMS),
                "pdf_docx_mechanisms": list(PDF_DOCX_MECHANISMS),
                "pdf_renderer": "reportlab canvas invariant=1 with embedded Nirmala font",
                "docx_renderer": "python-docx with normalized deterministic ZIP timestamps",
                "hidden_examples_usage": "stress evaluation only; excluded from training/calibration",
            },
            "ids": {
                "example_id": "{scenario_group_id}__{language_code}",
                "split_assignment": "group-level deterministic; all language variants stay in one split",
                "test_seal": "sealed_test.json contains sorted test records and seal_sha256",
            },
        },
        "files_integrity_note": (
            "Every artifact hash is stored in examples.jsonl; manifest.json stores "
            "examples.jsonl, split-id files, sealed_test.json, and artifact inventory hashes."
        ),
    }

    manifest_bytes = checks.pretty_json_bytes(manifest)
    (output_dir / MANIFEST_FILE_NAME).write_bytes(manifest_bytes)
    return manifest
