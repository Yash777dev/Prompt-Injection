"""
Hybrid finding deduplication and correlation helper.
Combines rule-based and semantic findings without losing detector provenance.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from app.schemas.models import Finding


def deduplicate_findings(findings: List[Finding]) -> List[Finding]:
    """
    Remove redundant exact-same-span findings from overlapping detectors while
    preserving distinct attack types, cross-document clusters, triggers, and provenance.
    """
    if len(findings) <= 1:
        return findings

    deduped: List[Finding] = []
    seen_index: Dict[Tuple[str, str, int], int] = {}

    severity_rank = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}

    for f in findings:
        # Never collapse distinct cross-doc or trigger findings
        if f.finding_type.value in ("cross_doc_fragment", "context_trigger"):
            deduped.append(f)
            continue

        # Semantic + rule findings stay separate so ablation/provenance stays visible,
        # but exact duplicate hits from the same detector family at the same offset collapse.
        family = f.detector.split(":")[0]
        offset_bucket = (
            (f.evidence_span.char_start // 80)
            if (f.evidence_span and f.evidence_span.char_start is not None)
            else 0
        )
        key = (family, f.finding_type.value, offset_bucket)

        if key in seen_index:
            idx = seen_index[key]
            existing = deduped[idx]
            if severity_rank.get(f.severity.value, 0) > severity_rank.get(existing.severity.value, 0):
                deduped[idx] = f
            continue

        seen_index[key] = len(deduped)
        deduped.append(f)

    return deduped

