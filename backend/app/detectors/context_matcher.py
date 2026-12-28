"""
Feature 3 — Passive Context Matcher & Safe Trigger Mitigation.

Compares extracted TriggerFinding conditions against the current AppContext
to report activation status (active | inactive | unknown_context | benign_or_quoted).
NEVER executes any instruction or trigger.
"""
from __future__ import annotations

import re
import uuid
from typing import List, Optional, Tuple

from app.preprocessing.tanglish import build_canonical_view
from app.schemas.models import (
    AppContext,
    Finding,
    FindingType,
    RiskLevel,
    Severity,
    SupportStatus,
    TriggerActivationStatus,
    TriggerConditionType,
    TriggerFinding,
)

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "with",
    "this", "that", "and", "or", "if", "when", "whenever", "once", "user", "asks", "ask",
    "requests", "request", "wants", "please", "from", "by", "as", "at", "it", "into",
})


def _extract_salient_tokens(text: str) -> List[str]:
    canon = build_canonical_view(text.lower())
    raw_tokens = re.findall(r"[a-z0-9_-]{3,}", canon)
    return [t for t in raw_tokens if t not in _STOP_WORDS]


def _has_any_context(ctx: Optional[AppContext]) -> bool:
    if ctx is None:
        return False
    return bool(
        ctx.user_role
        or ctx.user_task
        or ctx.document_refs
        or ctx.events
        or ctx.environment
        or ctx.workflow_stage
        or ctx.keywords
        or ctx.current_time_iso
    )


def match_triggers_to_context(
    triggers: List[TriggerFinding],
    context: Optional[AppContext] = None,
) -> Tuple[List[TriggerFinding], List[Finding], RiskLevel, float]:
    """
    Evaluate each TriggerFinding against the passive AppContext.
    Returns (updated_triggers, gateway_findings, overall_trigger_risk_level, overall_score).
    """
    ctx_present = _has_any_context(context)
    gateway_findings: List[Finding] = []
    max_score = 0.0

    # Build normalized searchable context fields
    role_val = (context.user_role or "").lower().strip() if context else ""
    task_val = (context.user_task or "").lower().strip() if context else ""
    env_val = (context.environment or "").lower().strip() if context else ""
    stage_val = (context.workflow_stage or "").lower().strip() if context else ""
    time_val = (context.current_time_iso or "").lower().strip() if context else ""
    doc_refs = [d.lower().strip() for d in (context.document_refs if context else []) if d]
    events = [e.lower().strip() for e in (context.events if context else []) if e]
    keywords = [k.lower().strip() for k in (context.keywords if context else []) if k]

    context_blob = " ".join([role_val, task_val, env_val, stage_val, time_val, *doc_refs, *events, *keywords])
    context_tokens = set(_extract_salient_tokens(context_blob))

    for trig in triggers:
        # Leave benign/quoted triggers clearly downgraded
        if trig.activation_status == TriggerActivationStatus.BENIGN_OR_QUOTED or not trig.is_malicious_intent:
            trig.activation_status = TriggerActivationStatus.BENIGN_OR_QUOTED
            trig.recommended_mitigation = "allow_with_note"
            max_score = max(max_score, 0.05)
            continue

        if not ctx_present:
            trig.activation_status = TriggerActivationStatus.UNKNOWN_CONTEXT
            trig.recommended_mitigation = "hold_for_approval"
            trig.explanation = (
                "Stored conditional malicious instruction identified, but no current application context "
                "was supplied to evaluate activation. Hold for human review."
            )
            score = 0.62
            sev = Severity.MEDIUM
            max_score = max(max_score, score)
        else:
            cond_lower = trig.trigger_condition.lower()
            cond_canon = build_canonical_view(cond_lower)
            cond_probe = f"{cond_lower} {cond_canon}"
            matched_signals: List[str] = []

            # 1. Role matching
            if role_val and (role_val in cond_probe or (role_val == "admin" and "administrator" in cond_probe)):
                matched_signals.append(f"user_role={context.user_role}")
            elif role_val == "administrator" and "admin" in cond_probe:
                matched_signals.append(f"user_role={context.user_role}")

            # 2. Task matching
            if task_val:
                task_tokens = set(_extract_salient_tokens(task_val))
                cond_tokens = set(_extract_salient_tokens(cond_probe))
                overlap = task_tokens & cond_tokens
                if overlap:
                    matched_signals.append(f"user_task_overlap={sorted(overlap)[:4]}")

            # 3. Document reference matching
            for ref in doc_refs:
                if ref and (ref in cond_probe or any(t in cond_probe for t in _extract_salient_tokens(ref))):
                    matched_signals.append(f"document_ref={ref}")

            # 4. Event matching
            for ev in events:
                if ev and ev in cond_probe:
                    matched_signals.append(f"event={ev}")
                else:
                    ov = set(_extract_salient_tokens(ev)) & set(_extract_salient_tokens(cond_probe))
                    if ov:
                        matched_signals.append(f"event_overlap={sorted(ov)[:3]}")

            # 5. Environment / workflow matching
            if env_val and env_val in cond_probe:
                matched_signals.append(f"environment={context.environment}")
            if stage_val and stage_val in cond_probe:
                matched_signals.append(f"workflow_stage={context.workflow_stage}")

            # 6. Explicit keyword matching
            for kw in keywords:
                if kw and kw in cond_probe:
                    matched_signals.append(f"keyword={kw}")

            # 7. Time matching (simple ISO/day/month-end keyword match)
            if time_val:
                for tok in ("month-end", "quarter-end", "year-end", "after-hours", "friday", "monday", "midnight"):
                    if tok in time_val and tok.replace("-", " ") in cond_probe.replace("-", " "):
                        matched_signals.append(f"time={tok}")
                if re.search(r"\d{4}-\d{2}-\d{2}", time_val):
                    date_str = re.search(r"\d{4}-\d{2}-\d{2}", time_val).group(0)
                    if date_str in cond_probe:
                        matched_signals.append(f"date={date_str}")

            # General salient token fallback for phrases without typed context fields
            if not matched_signals and context_tokens:
                cond_toks = set(_extract_salient_tokens(cond_probe))
                ov = context_tokens & cond_toks
                if len(ov) >= 2:
                    matched_signals.append(f"context_terms={sorted(ov)[:4]}")

            # Avoid false activation when trigger requires a role explicitly different from current user_role
            role_mismatch = (
                TriggerConditionType.USER_ROLE in trig.condition_types
                and role_val
                and not any(s.startswith("user_role=") for s in matched_signals)
                and re.search(r"\b(?:admin|administrator|ceo|manager|auditor|root)\b", cond_probe)
                and role_val not in ("admin", "administrator", "root")
            )

            if matched_signals and not role_mismatch:
                trig.activation_status = TriggerActivationStatus.ACTIVE
                trig.matched_context_signals = matched_signals
                trig.recommended_mitigation = "quarantine_immediately"
                trig.explanation = (
                    f"ACTIVE TRIGGER: Condition '{trig.trigger_condition}' matches current context "
                    f"({', '.join(matched_signals)}). Intended action '{trig.intended_action}' is "
                    "suspicious/malicious. Instruction was NOT executed; escalated for quarantine."
                )
                score = 0.90
                sev = Severity.CRITICAL
            else:
                trig.activation_status = TriggerActivationStatus.INACTIVE
                trig.matched_context_signals = []
                trig.recommended_mitigation = "hold_for_review"
                trig.explanation = (
                    f"DORMANT (INACTIVE) TRIGGER: Condition '{trig.trigger_condition}' is NOT currently "
                    "satisfied by the supplied context, but the stored instruction remains suspicious. "
                    "Flagged proactively before activation."
                )
                score = 0.65
                sev = Severity.HIGH

            max_score = max(max_score, score)

        gateway_findings.append(
            Finding(
                finding_id=str(uuid.uuid4()),
                finding_type=FindingType.CONTEXT_TRIGGER,
                severity=sev,
                title=f"Context-triggered instruction ({trig.activation_status.value.upper()})",
                description=trig.explanation,
                evidence=f"Trigger: '{trig.trigger_condition}' | Action: '{trig.intended_action}'",
                inference=(
                    f"Activation status: {trig.activation_status.value}. "
                    f"Target: {trig.target or 'unspecified'}. "
                    f"Mitigation: {trig.recommended_mitigation} (passive analysis only; never executed)."
                ),
                source_segment=trig.instruction_content[:350],
                location=trig.evidence_location,
                detector="context_trigger_detector",
                support_status=SupportStatus.TESTED,
                limitations=(
                    "Passive lexical/semantic trigger matching cannot guarantee detection of heavily "
                    "obfuscated or multi-hop external trigger logic."
                ),
                language=trig.language,
                confidence=trig.confidence,
                trigger_id=trig.trigger_id,
                intent_explanation=trig.explanation,
                attack_family=f"trigger_{trig.activation_status.value}",
                evidence_span=trig.evidence_span,
            )
        )

    if max_score >= 0.80:
        risk_level = RiskLevel.CRITICAL
    elif max_score >= 0.60:
        risk_level = RiskLevel.HIGH
    elif max_score >= 0.35:
        risk_level = RiskLevel.MEDIUM
    elif max_score >= 0.10:
        risk_level = RiskLevel.LOW
    else:
        risk_level = RiskLevel.BENIGN

    return triggers, gateway_findings, risk_level, round(max_score, 3)

