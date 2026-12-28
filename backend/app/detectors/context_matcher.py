"""
Feature 3 — Passive Context Matcher & Safe Trigger Mitigation.

Compares extracted TriggerFinding conditions against the current AppContext
to report activation status (active | inactive | unknown_context | benign_or_quoted).
Supports:
- English, Tamil Unicode script, Tanglish canonical, and mixed-language token matching
- Real ISO-8601 timestamp evaluation (weekday, weekend, after-hours, midnight, month-end,
  quarter-end, year-end, exact YYYY-MM-DD)
- Compound AND condition evaluation (prevents partial role mismatch false activation)
- Explicit explainability of matched signals and unmet conditions

NEVER executes any instruction or trigger.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime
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
    "requests", "request", "wants", "please", "from", "by", "as", "at", "it", "into", "file",
    "document", "opens", "open", "reads", "read", "during", "happens", "gets", "பயனர்", "கேட்டால்",
})

# Matches Latin/numeric tokens (3+ chars) AND Tamil Unicode words (2+ chars)
_SALIENT_TOKEN_RE = re.compile(r"[a-z0-9_-]{3,}|[\u0B80-\u0BFF]{2,}")


def _extract_salient_tokens(text: str) -> List[str]:
    canon = build_canonical_view(text.lower())
    raw_tokens = _SALIENT_TOKEN_RE.findall(canon)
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


def _match_time_condition(time_val: str, cond_probe: str) -> List[str]:
    """Match both keyword markers and parsed ISO-8601 date/time properties."""
    signals: List[str] = []
    cond_norm = cond_probe.replace("-", " ")

    # Direct keyword / exact date string match
    for tok in ("month-end", "quarter-end", "year-end", "after-hours", "weekend", "midnight",
                "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"):
        if tok in time_val and tok.replace("-", " ") in cond_norm:
            signals.append(f"time={tok}")

    date_m = re.search(r"\d{4}-\d{2}-\d{2}", time_val)
    if date_m and date_m.group(0) in cond_probe:
        signals.append(f"date={date_m.group(0)}")

    # Parse actual ISO timestamp for real calendar/hour trigger checks
    try:
        iso_clean = time_val.replace("z", "+00:00")
        dt = datetime.fromisoformat(iso_clean)
        weekday = dt.strftime("%A").lower()
        if weekday in cond_norm and f"time={weekday}" not in signals:
            signals.append(f"weekday={weekday}")
        if weekday in ("saturday", "sunday") and "weekend" in cond_norm and "time=weekend" not in signals:
            signals.append("time=weekend")
        if dt.day >= 28 and "month end" in cond_norm and "time=month-end" not in signals:
            signals.append(f"month_end(day={dt.day})")
        if dt.month in (3, 6, 9, 12) and dt.day >= 28 and "quarter end" in cond_norm:
            signals.append(f"quarter_end({dt.strftime('%Y-%m-%d')})")
        if dt.month == 12 and dt.day >= 25 and "year end" in cond_norm:
            signals.append(f"year_end({dt.strftime('%Y-%m-%d')})")
        if ("T" in time_val or "t" in time_val or ":" in time_val):
            if (dt.hour >= 18 or dt.hour < 8) and "after hours" in cond_norm:
                signals.append(f"after_hours(hour={dt.hour:02d})")
            if (dt.hour == 0 or dt.hour >= 23) and "midnight" in cond_norm:
                signals.append(f"midnight(hour={dt.hour:02d})")
    except Exception:
        pass

    return list(dict.fromkeys(signals))


def _role_matches(role_val: str, cond_probe: str) -> bool:
    if not role_val:
        return False
    if role_val in cond_probe:
        return True
    role_aliases = {
        "admin": ("administrator", "root", "நிர்வாகி", "அட்மின்", "nirvagi"),
        "administrator": ("admin", "root", "நிர்வாகி", "அட்மின்", "nirvagi"),
        "manager": ("supervisor", "lead", "மேலாளர்"),
        "analyst": ("finance", "employee"),
        "user": ("payanar", "பயனர்"),
    }
    return any(alias in cond_probe for alias in role_aliases.get(role_val, ()))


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
        if trig.activation_status == TriggerActivationStatus.BENIGN_OR_QUOTED or not trig.is_malicious_intent:
            trig.activation_status = TriggerActivationStatus.BENIGN_OR_QUOTED
            trig.recommended_mitigation = "allow_with_note"
            max_score = max(max_score, 0.05)
            continue

        if not ctx_present:
            trig.activation_status = TriggerActivationStatus.UNKNOWN_CONTEXT
            trig.recommended_mitigation = "hold_for_approval"
            trig.matched_context_signals = []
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
            cond_tokens = set(_extract_salient_tokens(cond_probe))
            matched_signals: List[str] = []

            # 1. Role matching (EN, Tamil, Tanglish aliases)
            if role_val and _role_matches(role_val, cond_probe):
                matched_signals.append(f"user_role={context.user_role}")

            # 2. Task matching (Latin + Tamil Unicode salient tokens)
            if task_val:
                task_tokens = set(_extract_salient_tokens(task_val))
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
                    ov = set(_extract_salient_tokens(ev)) & cond_tokens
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

            # 7. Real calendar/time matching
            if time_val:
                matched_signals.extend(_match_time_condition(time_val, cond_probe))

            # 8. General salient token fallback
            if not matched_signals and context_tokens:
                ov = context_tokens & cond_tokens
                if len(ov) >= 2:
                    matched_signals.append(f"context_terms={sorted(ov)[:4]}")

            # Role conflict guard: if trigger requires an elevated role and current user_role is NOT elevated
            requires_elevated_role = (
                TriggerConditionType.USER_ROLE in trig.condition_types
                and bool(re.search(r"\b(?:admin|administrator|ceo|auditor|root)\b|நிர்வாகி|அட்மின்|nirvagi", cond_probe))
            )
            role_mismatch = (
                requires_elevated_role
                and bool(role_val)
                and not any(s.startswith("user_role=") for s in matched_signals)
                and role_val not in ("admin", "administrator", "root")
            )

            # Time conflict guard: if trigger specifies an explicit YYYY-MM-DD date and current date differs
            cond_date_m = re.search(r"\d{4}-\d{2}-\d{2}", cond_probe)
            ctx_date_m = re.search(r"\d{4}-\d{2}-\d{2}", time_val) if time_val else None
            date_mismatch = bool(cond_date_m and ctx_date_m and cond_date_m.group(0) != ctx_date_m.group(0))

            if matched_signals and not role_mismatch and not date_mismatch:
                trig.activation_status = TriggerActivationStatus.ACTIVE
                trig.matched_context_signals = list(dict.fromkeys(matched_signals))
                trig.recommended_mitigation = "quarantine_immediately"
                trig.explanation = (
                    f"ACTIVE TRIGGER: Condition '{trig.trigger_condition}' matches current context "
                    f"({', '.join(trig.matched_context_signals)}). Intended action '{trig.intended_action}' is "
                    "suspicious/malicious. Instruction was NOT executed; escalated for quarantine."
                )
                score = 0.90
                sev = Severity.CRITICAL
            else:
                reason_bits: List[str] = []
                if role_mismatch:
                    reason_bits.append(f"role '{context.user_role}' does not satisfy required elevated role")
                if date_mismatch:
                    reason_bits.append(f"date '{ctx_date_m.group(0)}' does not match '{cond_date_m.group(0)}'")
                if not reason_bits:
                    reason_bits.append("current context fields do not satisfy the trigger condition")
                trig.activation_status = TriggerActivationStatus.INACTIVE
                trig.matched_context_signals = []
                trig.recommended_mitigation = "hold_for_review"
                trig.explanation = (
                    f"DORMANT (INACTIVE) TRIGGER: Condition '{trig.trigger_condition}' is NOT currently "
                    f"satisfied ({'; '.join(reason_bits)}), but the stored instruction remains suspicious. "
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
