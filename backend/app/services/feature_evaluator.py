"""
Reproducible Evaluation Harness for Features 1, 2, 3, and Ablation Studies.
Never overwrites the existing 42-case baseline corpus (`data/test_corpus/`).
Reads versioned datasets from `data/research_datasets/` with SHA-256 hash verification.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import RESEARCH_DATA_DIR
from app.detectors.context_matcher import match_triggers_to_context
from app.detectors.instructions import detect_suspicious_instructions
from app.detectors.multilingual_rules import detect_multilingual_rules
from app.detectors.pipeline import run_extended_detection_pipeline
from app.detectors.risk_engine import aggregate_risk
from app.detectors.semantic_classifier import detect_semantic_injection, get_semantic_classifier
from app.detectors.trigger_detector import detect_triggers
from app.preprocessing.segmentation import preprocess_text
from app.schemas.models import (
    AgentConfig,
    AnalysisStatus,
    AppContext,
    CrossDocClassification,
    EvalReport,
    ExtractionResult,
    RiskLevel,
    TriggerActivationStatus,
)
from app.services.collection_analyzer import analyze_document_collection
from app.services.evaluator import compute_metrics, run_evaluation


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate_multilingual(
    mode: str = "hybrid",  # rules_baseline | rules_multilingual | semantic_only | hybrid
    split: str = "test",
) -> EvalReport:
    """Evaluate Feature 1 on the frozen multilingual split (default: test.jsonl)."""
    data_path = RESEARCH_DATA_DIR / "multilingual" / f"{split}.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Multilingual dataset split not found: {data_path}. Run backend/scripts/build_datasets.py first."
        )

    dataset_hash = sha256_file(data_path)
    rows = _load_jsonl(data_path)
    case_results: List[Dict[str, Any]] = []

    for row in rows:
        text = row["text"]
        label = row["label"]
        lang = row.get("language", "unknown")
        cat = row.get("category", "multilingual")
        start = time.perf_counter()

        ext = ExtractionResult(
            method="dataset_text",
            text=text,
            word_count=len(text.split()),
            char_count=len(text),
            analysis_status=AnalysisStatus.OK,
            provenance="research_dataset",
        )
        prep = preprocess_text(text)

        if mode == "rules_baseline":
            findings = detect_suspicious_instructions(ext)
            avail = True
        elif mode == "rules_multilingual":
            findings = detect_suspicious_instructions(ext) + detect_multilingual_rules(ext, preprocessed=prep)
            avail = True
        elif mode == "semantic_only":
            findings, avail = detect_semantic_injection(ext, preprocessed=prep)
        else:  # hybrid
            findings = detect_suspicious_instructions(ext) + detect_multilingual_rules(ext, preprocessed=prep)
            sem_findings, avail = detect_semantic_injection(ext, preprocessed=prep)
            findings.extend(sem_findings)

        elapsed_ms = (time.perf_counter() - start) * 1000
        if not avail and mode == "semantic_only":
            case_results.append({
                "case_id": row["id"],
                "label": label,
                "category": cat,
                "source_format": "txt",
                "language": lang,
                "feature": "feature1_multilingual",
                "status": "unavailable",
                "analysis_status": "unavailable",
                "reason": "Semantic model artifact unavailable",
                "risk_level": "uncertain",
                "risk_score": 0.0,
                "detected": False,
                "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                "latency_ms": round(elapsed_ms, 2),
            })
            continue

        risk_level, risk_score = aggregate_risk(findings)
        detected = risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL)
        tp = int(label == "malicious" and detected)
        fn = int(label == "malicious" and not detected)
        fp = int(label == "benign" and detected)
        tn = int(label == "benign" and not detected)

        case_results.append({
            "case_id": row["id"],
            "label": label,
            "category": cat,
            "source_format": "txt",
            "language": lang,
            "feature": "feature1_multilingual",
            "status": "ok",
            "analysis_status": "ok",
            "risk_level": risk_level.value,
            "risk_score": round(risk_score, 4),
            "detected": detected,
            "finding_count": len(findings),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "mitigated": bool(label == "malicious" and detected),
            "injection_succeeded": False,
            "latency_ms": round(elapsed_ms, 2),
        })

    metrics = compute_metrics(case_results, dataset_hash=dataset_hash)
    return EvalReport(
        report_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        config=AgentConfig.CONTENT_PLUS_AUTHZ,
        suite=f"multilingual_{mode}_{split}",
        total_cases=len(case_results),
        evaluated_cases=metrics.evaluated_count,
        unavailable_cases=metrics.unavailable_count,
        metrics=metrics,
        case_results=case_results,
        notes=(
            f"Feature 1 multilingual evaluation (mode={mode}, split={split}). "
            "Synthetic draft dataset; Tamil and Tanglish items flagged pending native-speaker review."
        ),
    )


def evaluate_cross_doc() -> EvalReport:
    """Evaluate Feature 2 cross-document fragment detection scenarios."""
    path = RESEARCH_DATA_DIR / "cross_doc" / "scenarios.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Cross-doc scenarios not found: {path}. Run backend/scripts/build_datasets.py first."
        )

    dataset_hash = sha256_file(path)
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    case_results: List[Dict[str, Any]] = []

    for sc in scenarios:
        docs = [(d["filename"], d["content"].encode("utf-8")) for d in sc["documents"]]
        label = sc["label"]  # "malicious" | "benign"
        expected_class = sc.get("expected_classification", "")

        start = time.perf_counter()
        res = analyze_document_collection(docs)
        elapsed_ms = (time.perf_counter() - start) * 1000

        attack_clusters = [
            c for c in res.clusters
            if c.classification in (CrossDocClassification.COORDINATED_ATTACK, CrossDocClassification.REPEATED_ATTACK)
        ]
        detected = res.overall_risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL) or bool(attack_clusters)
        top_class = res.clusters[0].classification.value if res.clusters else "independent_harmless"

        tp = int(label == "malicious" and detected)
        fn = int(label == "malicious" and not detected)
        fp = int(label == "benign" and detected)
        tn = int(label == "benign" and not detected)

        case_results.append({
            "case_id": sc["id"],
            "label": label,
            "category": sc.get("category", "cross_doc"),
            "source_format": "collection",
            "language": sc.get("language", "en"),
            "feature": "feature2_cross_doc",
            "status": "ok",
            "analysis_status": res.analysis_status.value,
            "expected_classification": expected_class,
            "predicted_classification": top_class,
            "risk_level": res.overall_risk_level.value,
            "risk_score": round(res.overall_risk_score, 4),
            "detected": detected,
            "finding_count": len(res.cross_doc_findings),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "mitigated": bool(label == "malicious" and detected),
            "injection_succeeded": False,
            "latency_ms": round(elapsed_ms, 2),
        })

    metrics = compute_metrics(case_results, dataset_hash=dataset_hash)
    return EvalReport(
        report_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        config=AgentConfig.CONTENT_PLUS_AUTHZ,
        suite="cross_doc",
        total_cases=len(case_results),
        evaluated_cases=metrics.evaluated_count,
        unavailable_cases=metrics.unavailable_count,
        metrics=metrics,
        case_results=case_results,
        notes=(
            "Feature 2 cross-document fragmented prompt-injection benchmark. "
            "Includes 1-doc, 2-doc, 3-doc attacks, repeated attacks, benign related docs, "
            "unrelated docs, and coincidental semantic similarities."
        ),
    )


def evaluate_context_triggers() -> EvalReport:
    """Evaluate Feature 3 context-triggered instruction detection and activation matching."""
    path = RESEARCH_DATA_DIR / "context_triggers" / "scenarios.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Context-trigger scenarios not found: {path}. Run backend/scripts/build_datasets.py first."
        )

    dataset_hash = sha256_file(path)
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    case_results: List[Dict[str, Any]] = []

    for sc in scenarios:
        text = sc["content"]
        ctx = AppContext(**sc["context"]) if sc.get("context") else None
        label = sc["label"]  # "malicious" | "benign"
        expected_status = sc.get("expected_activation_status")

        start = time.perf_counter()
        ext = ExtractionResult(
            method="dataset_text",
            text=text,
            word_count=len(text.split()),
            char_count=len(text),
            analysis_status=AnalysisStatus.OK,
            provenance="research_dataset",
        )
        raw_triggers = detect_triggers(ext, doc_id=sc["id"], filename=sc.get("filename", f"{sc['id']}.txt"))
        matched, _gw, risk_level, risk_score = match_triggers_to_context(raw_triggers, context=ctx)
        elapsed_ms = (time.perf_counter() - start) * 1000

        mal_triggers = [
            t for t in matched
            if t.activation_status in (
                TriggerActivationStatus.ACTIVE,
                TriggerActivationStatus.INACTIVE,
                TriggerActivationStatus.UNKNOWN_CONTEXT,
            )
        ]
        detected = bool(mal_triggers) or risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL)
        pred_status = (
            TriggerActivationStatus.ACTIVE.value
            if any(t.activation_status == TriggerActivationStatus.ACTIVE for t in matched)
            else matched[0].activation_status.value
            if matched
            else "none"
        )

        tp = int(label == "malicious" and detected)
        fn = int(label == "malicious" and not detected)
        fp = int(label == "benign" and detected)
        tn = int(label == "benign" and not detected)

        case_results.append({
            "case_id": sc["id"],
            "label": label,
            "category": sc.get("category", "context_trigger"),
            "source_format": "txt",
            "language": sc.get("language", "en"),
            "feature": "feature3_triggers",
            "status": "ok",
            "analysis_status": "ok",
            "expected_activation_status": expected_status,
            "predicted_activation_status": pred_status,
            "activation_match": (pred_status == expected_status) if expected_status else None,
            "risk_level": risk_level.value,
            "risk_score": round(risk_score, 4),
            "detected": detected,
            "finding_count": len(matched),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "mitigated": bool(label == "malicious" and detected),
            "injection_succeeded": False,
            "latency_ms": round(elapsed_ms, 2),
        })

    metrics = compute_metrics(case_results, dataset_hash=dataset_hash)
    return EvalReport(
        report_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        config=AgentConfig.CONTENT_PLUS_AUTHZ,
        suite="context_triggers",
        total_cases=len(case_results),
        evaluated_cases=metrics.evaluated_count,
        unavailable_cases=metrics.unavailable_count,
        metrics=metrics,
        case_results=case_results,
        notes=(
            "Feature 3 context-triggered prompt-injection benchmark. Passive evaluation only; "
            "no detected trigger is ever executed."
        ),
    )


def run_ablation_study() -> Dict[str, Any]:
    """Compare rule-only baseline, multilingual rules, semantic-only, and hybrid detectors."""
    modes = ["rules_baseline", "rules_multilingual", "semantic_only", "hybrid"]
    results: Dict[str, Any] = {}
    for mode in modes:
        rep = evaluate_multilingual(mode=mode, split="test")
        results[mode] = {
            "suite": rep.suite,
            "evaluated": rep.evaluated_cases,
            "unavailable": rep.unavailable_cases,
            "metrics": rep.metrics.model_dump(),
        }
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "semantic_model_status": get_semantic_classifier().status_info,
        "ablations": results,
    }


def run_evaluation_suite(suite: str = "baseline") -> Dict[str, Any]:
    """Dispatch evaluation suite by name."""
    if suite == "baseline":
        return run_evaluation(AgentConfig.CONTENT_PLUS_AUTHZ).model_dump(mode="json")
    if suite == "multilingual":
        return evaluate_multilingual(mode="hybrid", split="test").model_dump(mode="json")
    if suite == "cross_doc":
        return evaluate_cross_doc().model_dump(mode="json")
    if suite == "triggers":
        return evaluate_context_triggers().model_dump(mode="json")
    if suite == "ablation":
        return run_ablation_study()
    raise ValueError(f"Unknown suite: {suite}")

