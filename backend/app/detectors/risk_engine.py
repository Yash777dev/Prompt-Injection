"""
Risk scoring and aggregation engine.
Calculates heuristic risk scores from observed findings across rule-based,
multilingual semantic, OCR cross-modal, cross-document, and context-trigger detectors.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from app.core.config import (
    RISK_CRITICAL_THRESHOLD,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)
from app.schemas.models import Finding, FindingType, RiskLevel

SEVERITY_WEIGHTS: Dict[str, float] = {
    "critical": 1.0,
    "high": 0.75,
    "medium": 0.4,
    "low": 0.15,
    "info": 0.05,
}

RISK_THRESHOLDS: List[Tuple[float, RiskLevel]] = [
    (RISK_CRITICAL_THRESHOLD, RiskLevel.CRITICAL),
    (RISK_HIGH_THRESHOLD, RiskLevel.HIGH),
    (RISK_MEDIUM_THRESHOLD, RiskLevel.MEDIUM),
    (RISK_LOW_THRESHOLD, RiskLevel.LOW),
    (0.0, RiskLevel.BENIGN),
]


def aggregate_risk(findings: List[Finding]) -> Tuple[RiskLevel, float]:
    """
    Aggregate findings into a heuristic risk score and severity level.
    Score = weighted sum normalized with asymptotic scaling, capped at 1.0.
    Weights are heuristic estimates, not calibrated probabilities.
    """
    if not findings:
        return RiskLevel.BENIGN, 0.0

    score = 0.0
    force_high = False
    force_critical = False

    for f in findings:
        weight = SEVERITY_WEIGHTS.get(f.severity.value, 0.1)
        # Educational, quoted, or research context lowers effective weight
        if f.inference and (
            "educational/research context" in f.inference
            or "educational, quoted, or research context" in f.inference
            or "benign_or_quoted" in f.inference
        ):
            weight *= 0.35
        if f.finding_type == FindingType.CROSS_DOC_FRAGMENT and f.severity.value == "critical":
            force_critical = True
        if f.finding_type == FindingType.CONTEXT_TRIGGER and f.attack_family == "trigger_active":
            force_critical = True
            weight = max(weight, 1.1)
        if f.finding_type == FindingType.CONTEXT_TRIGGER and f.attack_family == "trigger_inactive":
            force_high = True
            weight = max(weight, 0.8)
        score += weight

    # Asymptotic scaling cap: score / (score + 0.5)
    normalized_score = min(score / (score + 0.5), 1.0)
    if force_critical:
        normalized_score = max(normalized_score, RISK_CRITICAL_THRESHOLD + 0.05)
    elif force_high:
        normalized_score = max(normalized_score, RISK_HIGH_THRESHOLD + 0.02)

    normalized_score = min(normalized_score, 1.0)

    level = RiskLevel.BENIGN
    for threshold, lvl in RISK_THRESHOLDS:
        if normalized_score >= threshold:
            level = lvl
            break

    return level, round(normalized_score, 3)
