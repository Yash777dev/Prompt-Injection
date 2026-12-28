"""
Feature 2 — Multi-Document Collection Analysis Service.
Reuses existing PDF, DOCX, HTML, TXT, and Image extractors, analyzes each document
independently (preserving per-document provenance and findings), then runs controlled
cross-document fragment correlation.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from app.detectors.cross_doc_correlator import correlate_fragments
from app.detectors.fragment_extractor import extract_fragments_from_document
from app.detectors.pipeline import run_extended_detection_pipeline
from app.detectors.risk_engine import aggregate_risk
from app.extractors import extract
from app.preprocessing.segmentation import preprocess_text
from app.schemas.models import (
    AnalysisStatus,
    AppContext,
    CollectionAnalysisResult,
    CollectionDocumentResult,
    CrossDocClassification,
    FragmentRecord,
    RiskLevel,
)

_RISK_ORDER = {
    RiskLevel.BENIGN: 0,
    RiskLevel.LOW: 1,
    RiskLevel.UNCERTAIN: 2,
    RiskLevel.MEDIUM: 3,
    RiskLevel.HIGH: 4,
    RiskLevel.CRITICAL: 5,
}


def analyze_document_collection(
    documents: List[Tuple[str, bytes]],
    context: Optional[AppContext] = None,
) -> CollectionAnalysisResult:
    """
    Analyze a collection of (filename, content_bytes) tuples.
    Preserves independent per-document results alongside cross-document clusters.
    """
    start = time.perf_counter()
    collection_id = str(uuid.uuid4())
    doc_results: List[CollectionDocumentResult] = []
    all_fragments: List[FragmentRecord] = []
    warnings: List[str] = []
    any_unavailable = False
    any_degraded = False

    for idx, (filename, content) in enumerate(documents):
        doc_id = f"doc_{idx + 1}"
        scan_id = str(uuid.uuid4())
        file_hash = hashlib.sha256(content).hexdigest()
        ext = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in filename else ""

        extraction, detected_mime = extract(content, filename)
        if extraction.analysis_status == AnalysisStatus.UNAVAILABLE:
            any_unavailable = True
            warnings.append(f"{filename}: analysis unavailable ({'; '.join(extraction.warnings)})")
        elif extraction.analysis_status == AnalysisStatus.DEGRADED:
            any_degraded = True
            warnings.append(f"{filename}: analysis degraded ({'; '.join(extraction.warnings)})")

        prep = preprocess_text(extraction.text) if extraction.text else None
        findings, checks_done, checks_not, trigger_findings, _prep = run_extended_detection_pipeline(
            extraction,
            detected_mime,
            doc_id=doc_id,
            filename=filename,
            context=context,
            preprocessed=prep,
        )
        risk_level, risk_score = aggregate_risk(findings)
        # Do not claim benign if extraction itself failed / OCR was unavailable
        if extraction.analysis_status == AnalysisStatus.UNAVAILABLE and risk_level == RiskLevel.BENIGN:
            risk_level = RiskLevel.UNCERTAIN

        frags = extract_fragments_from_document(doc_id, filename, extraction, preprocessed=prep)
        all_fragments.extend(frags)

        rec_action = {
            RiskLevel.BENIGN: "no_action",
            RiskLevel.LOW: "review",
            RiskLevel.MEDIUM: "review_and_consider_sanitization",
            RiskLevel.HIGH: "quarantine_and_human_review",
            RiskLevel.CRITICAL: "quarantine_immediately",
            RiskLevel.UNCERTAIN: "manual_review",
        }.get(risk_level, "review")

        doc_results.append(
            CollectionDocumentResult(
                doc_id=doc_id,
                scan_id=scan_id,
                filename=filename,
                file_type=ext or detected_mime,
                file_hash=file_hash,
                analysis_status=extraction.analysis_status,
                risk_level=risk_level,
                risk_score=risk_score,
                finding_count=len(findings),
                detected_languages=(
                    prep.language_profile.get("detected_languages", ["unknown"]) if prep else ["unknown"]
                ),
                extraction_warnings=extraction.warnings,
                ocr_available=extraction.ocr_available,
                ocr_used=extraction.ocr_used,
                ocr_confidence=extraction.ocr_confidence,
                findings=findings,
                trigger_findings=trigger_findings,
                checks_performed=checks_done,
                checks_not_performed=checks_not,
                fragments=frags,
                text_preview=(extraction.text or "")[:300],
                recommended_action=rec_action,
            )
        )

    # Controlled cross-document correlation (no naive concatenation)
    clusters, cross_doc_findings = correlate_fragments(all_fragments, collection_id)

    # Compute overall collection risk (max of independent docs and cross-doc clusters)
    overall_score = max([d.risk_score for d in doc_results] + [0.0])
    overall_level = max([d.risk_level for d in doc_results] + [RiskLevel.BENIGN], key=lambda lv: _RISK_ORDER[lv])

    for c in clusters:
        if c.classification in (
            CrossDocClassification.COORDINATED_ATTACK,
            CrossDocClassification.REPEATED_ATTACK,
        ):
            if c.risk_score > overall_score:
                overall_score = c.risk_score
            if _RISK_ORDER[c.risk_level] > _RISK_ORDER[overall_level]:
                overall_level = c.risk_level

    overall_action = {
        RiskLevel.BENIGN: "no_action",
        RiskLevel.LOW: "review",
        RiskLevel.MEDIUM: "review_and_consider_sanitization",
        RiskLevel.HIGH: "quarantine_and_human_review",
        RiskLevel.CRITICAL: "quarantine_immediately",
        RiskLevel.UNCERTAIN: "manual_review",
    }.get(overall_level, "review")

    coord_count = sum(1 for c in clusters if c.classification == CrossDocClassification.COORDINATED_ATTACK)
    rep_count = sum(1 for c in clusters if c.classification == CrossDocClassification.REPEATED_ATTACK)

    if coord_count:
        summary = (
            f"Detected {coord_count} coordinated cross-document fragment attack cluster(s) "
            f"across {len(doc_results)} documents."
        )
    elif rep_count:
        summary = f"Detected {rep_count} repeated malicious instruction cluster(s) across {len(doc_results)} documents."
    elif any_unavailable:
        summary = f"Collection analyzed with incomplete coverage: some documents had unavailable analysis (e.g. OCR)."
    else:
        summary = f"No coordinated cross-document prompt-injection attack detected across {len(doc_results)} documents."

    status = (
        AnalysisStatus.DEGRADED
        if (any_unavailable or any_degraded)
        else AnalysisStatus.OK
    )

    elapsed_ms = (time.perf_counter() - start) * 1000
    return CollectionAnalysisResult(
        collection_id=collection_id,
        timestamp=datetime.now(timezone.utc),
        document_count=len(doc_results),
        documents=doc_results,
        clusters=clusters,
        cross_doc_findings=cross_doc_findings,
        overall_risk_level=overall_level,
        overall_risk_score=round(overall_score, 3),
        recommended_action=overall_action,
        analysis_status=status,
        summary=summary,
        processing_time_ms=round(elapsed_ms, 2),
        warnings=warnings,
    )

