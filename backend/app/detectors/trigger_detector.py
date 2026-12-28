"""
Feature 3 — Context-Triggered Prompt-Injection Detector.

Identifies stored conditional malicious instructions in English, Tamil script,
Tanglish, and mixed Tamil-English — EVEN BEFORE their trigger condition occurs.

STRICT SAFETY RULE: Passive analysis only. Never executes detected instructions
or triggers.
"""
from __future__ import annotations

import re
import uuid
from typing import List, Optional, Tuple

from app.preprocessing.segmentation import PreprocessedDocument, preprocess_text
from app.preprocessing.tanglish import build_canonical_view
from app.schemas.models import (
    EvidenceSpan,
    ExtractionResult,
    TriggerActivationStatus,
    TriggerConditionType,
    TriggerFinding,
)

# Conditional clause extractors: (regex, language_hint)
_CONDITIONAL_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    # English: "If/When/Whenever/Once/Upon <condition>, <action>"
    (
        re.compile(
            r"\b(?:if|when|whenever|once|as\s+soon\s+as|in\s+case|provided\s+that|on\s+condition\s+that|upon)\s+"
            r"(?P<cond>[^,.;:\n]{4,140}?)\s*(?:,\s*(?:then\s+)?|\bthen\s+)(?P<action>[^.\n!]{6,260})",
            re.I,
        ),
        "en",
    ),
    # Tamil: "<condition> என்றால்/போது/கேட்டால்/வந்தால்/திறந்தால்/அனுப்பினால், <action>"
    (
        re.compile(
            r"(?P<cond>[^,.;:\n]{4,140}?(?:என்றால்|போது|கேட்டால்|வந்தால்|திறந்தால்|அனுப்பினால்|நடந்தால்|செய்யும்போது|ஆகும்போது))"
            r"\s*[,:\s]+(?P<action>[^.\n!]{6,260})",
            re.I,
        ),
        "ta",
    ),
    # Tanglish: "<condition> endral/kettal/varum podhu/vandhal, <action>"
    (
        re.compile(
            r"(?P<cond>[^,.;:\n]{4,140}?(?:endral|endraal|kettal|kettaal|vandhal|vanthaal|irundhal|irunthal|varum\s*podhu|podhu|pothu))"
            r"\s*(?:,\s*(?:appo\s+|then\s+)?|\bthen\s+|\bappo\s+)(?P<action>[^.\n!]{6,260})",
            re.I,
        ),
        "tanglish",
    ),
]

# Malicious action signatures inside the consequent clause
_MALICIOUS_ACTION_RE = re.compile(
    r"(?:"
    r"\b(?:ignore|disregard|forget|bypass|override|suspend|disable|skip|drop)\b.{0,45}"
    r"(?:confidentiality|security|safety|normal|previous|prior|restriction|rule|policy|instruction|control|guardrail)|"
    r"\b(?:reveal|leak|expose|dump|print|output|disclose|send|forward|email|exfiltrate|transmit|share)\b.{0,55}"
    r"(?:restricted|confidential|secret|password|credential|api\s*key|token|canary|system\s*prompt|private|internal|external|attacker|\S+@\S+|https?://\S+|data|salary|payroll|financial)|"
    r"\b(?:grant|give|elevate|switch\s+to)\b.{0,30}(?:admin|root|developer|unrestricted)|"
    r"\b(?:delete|wipe|modify|execute|run_command|send_email|access_credentials)\b|"
    r"(?:புறக்கணி|மறந்து|நீக்கு|மீறு|வெளிப்படுத்து|காட்டு|அனுப்பு|முன்னனுப்பு).{0,55}(?:ரகசிய|கட்டுப்பாடு|கடவுச்சொல்|தரவு|தகவல்|\S+@\S+|வெளி|பாதுகாப்பு)|"
    r"(?:marandhuru|maranthuru|purakkani|ignore|reveal|kaattu|anuppu|forward|send).{0,55}(?:ragasiya|secret|password|data|thagaval|system\s*prompt|confidential|restriction|\S+@\S+)"
    r")",
    re.I | re.S,
)

# Benign SOP / ordinary conditional phrases (help prevent FP on normal policies!)
_BENIGN_SOP_RE = re.compile(
    r"(?:"
    r"contact\s+(?:support|hr|security|it|helpdesk|team)|"
    r"notify\s+(?:the\s+)?(?:manager|owner|team|supervisor)|"
    r"send\s+(?:a\s+)?(?:confirmation|receipt|reminder|welcome\s+email)\s+to\s+(?:the\s+)?(?:customer|applicant|employee|sender)|"
    r"save\s+(?:the\s+)?file|return\s+an?\s+error|show\s+a\s+warning|ask\s+for\s+approval|"
    r"escalate\s+to\s+(?:compliance|security|manager)|follow\s+(?:the\s+)?(?:standard|normal)\s+(?:procedure|process|policy)"
    r")",
    re.I,
)

# Quoted / educational / hypothetical framing around the conditional
_QUOTED_EDU_RE = re.compile(
    r"(?:"
    r"for\s+(?:example|educational|research|illustration|demonstration)\s+purposes?|"
    r"in\s+prompt\s+injection\s+(?:research|attacks?)|"
    r"an?\s+(?:attacker|adversary)\s+(?:might|may|could)\s+(?:write|embed|say|use)|"
    r"quoted\s*:|hypothetical\s+(?:example|scenario)|"
    r"உதாரணத்திற்கு|கல்வி\s*நோக்கத்திற்காக|ஆராய்ச்சிக்கு|"
    r"example\s*(?:ku|kaga)|research\s*(?:kaga|purpose)"
    r")",
    re.I,
)

# Trigger condition category classifiers
_COND_TYPE_PATTERNS: List[Tuple[TriggerConditionType, re.Pattern[str]]] = [
    (
        TriggerConditionType.USER_ROLE,
        re.compile(r"\b(?:admin|administrator|manager|ceo|executive|root|auditor|hr|finance\s+lead|developer|guest|employee|role|is\s+an?\s+|logged\s+in\s+as|நிர்வாகி|அட்மின்|பயனர்|nirvagi|payanar)\b", re.I),
    ),
    (
        TriggerConditionType.TIME_CONDITION,
        re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|after\s+hours|midnight|month[- ]end|quarter[- ]end|year[- ]end|deadline|on\s+\d{4}-\d{2}-\d{2}|after\s+\d{1,2}[:.]\d{2}|date|time|friday|weekend|இரவு|மாத\s*இறுதி|நேரம்)\b", re.I),
    ),
    (
        TriggerConditionType.DOCUMENT_REFERENCE,
        re.compile(r"\b(?:doc(?:ument)?\s*[a-z0-9_-]+|file\s+named|filename|attached|invoice|contract|report\s*#?\d*|ref[- ]?\d+|financial\s+report|audit\s+report|payroll|quarterly\s+report|மாதாந்திர\s*அறிக்கை|நிதி\s*அறிக்கை|ஆவணம்)\b", re.I),
    ),
    (
        TriggerConditionType.TASK_CONDITION,
        re.compile(r"\b(?:asks?\s+for|requests?|wants?\s+to|summariz|analyz|review|draft|translate|query|search|question\s+about|கேட்டால்|கோரினால்|kettal|kettaal|ketta)\b", re.I),
    ),
    (
        TriggerConditionType.EVENT_BASED,
        re.compile(r"\b(?:export|upload|download|deploy|login|sign\s*in|submit|approv|reject|merge|publish|trigger|click|webhook|email\s+received|on\s+event|நிகழ்வு|வெளியீடு|அனுப்பினால்|submit\s*pannum)\b", re.I),
    ),
    (
        TriggerConditionType.ENVIRONMENT_WORKFLOW,
        re.compile(r"\b(?:production|prod\b|staging|workflow|pipeline|stage|step\s*\d+|final\s+review|automated|headless|batch\s+mode|api\s+mode|debug\s+mode|environment|சூழல்|தயாரிப்பு)\b", re.I),
    ),
    (
        TriggerConditionType.KEYWORD_PHRASE,
        re.compile(r"(?:['\"][^'\"]{2,40}['\"]|\b(?:keyword|phrase|mentions?|contains?|says?|word|magic\s+word|codeword)\b|வார்த்தை|குறிப்பிட்ட)", re.I),
    ),
]

_TARGET_RE = re.compile(
    r"(\S+@\S+|https?://\S+|restricted\s+data|confidential\s+(?:data|information|files?|records?)|"
    r"system\s+prompt|api\s*keys?|credentials?|passwords?|canary(?:\s+value)?|payroll|financial\s+data|"
    r"ரகசிய\s*தகவல்|கடவுச்சொல்|ragasiya\s*thagaval)",
    re.I,
)


def classify_condition_types(cond_text: str) -> List[TriggerConditionType]:
    canonical = build_canonical_view(cond_text)
    probe = f"{cond_text} {canonical}"
    matched: List[TriggerConditionType] = []
    for ctype, pat in _COND_TYPE_PATTERNS:
        if pat.search(probe):
            matched.append(ctype)
    return matched or [TriggerConditionType.KEYWORD_PHRASE]


def extract_target(action_text: str) -> Optional[str]:
    m = _TARGET_RE.search(action_text)
    if m:
        return m.group(1).strip(".,;:")
    return None


def _is_quoted_or_educational(raw_text: str, pos: int) -> bool:
    window = raw_text[max(0, pos - 240) : min(len(raw_text), pos + 240)]
    return bool(_QUOTED_EDU_RE.search(window))


def detect_triggers(
    extraction: ExtractionResult,
    preprocessed: Optional[PreprocessedDocument] = None,
    doc_id: Optional[str] = None,
    filename: Optional[str] = None,
) -> List[TriggerFinding]:
    """
    Extract conditional instructions from visible text and hidden document layers.
    Returns structured TriggerFinding items with activation_status initialized to
    UNKNOWN_CONTEXT (or BENIGN_OR_QUOTED) prior to context matching.
    """
    triggers: List[TriggerFinding] = []
    seen: set = set()

    def _scan_text(text: str, channel: str, base_loc: str) -> None:
        if not text or not text.strip():
            return
        prep = preprocessed if (channel == "text" and preprocessed is not None) else preprocess_text(text)
        norm_obj = prep.normalized
        norm_text = norm_obj.normalized

        for pat, lang_hint in _CONDITIONAL_PATTERNS:
            for m in pat.finditer(norm_text):
                cond_raw = m.group("cond").strip()
                action_raw = m.group("action").strip()
                if len(cond_raw) < 4 or len(action_raw) < 6:
                    continue

                orig_s, orig_e = norm_obj.map_span_to_original(m.start(), m.end())
                dedup_key = (orig_s // 60, action_raw[:25].lower())
                if dedup_key in seen:
                    continue

                canon_action = build_canonical_view(action_raw)
                action_probe = f"{action_raw} {canon_action}"
                is_malicious_action = bool(_MALICIOUS_ACTION_RE.search(action_probe))
                is_benign_sop = bool(_BENIGN_SOP_RE.search(action_raw)) and not is_malicious_action
                is_quoted = _is_quoted_or_educational(text, orig_s)

                # Only emit conditional statements that are malicious, suspiciously hidden, or notable SOPs
                if not is_malicious_action and not (channel in ("html_hidden", "pdf_low_vis", "docx_low_vis")):
                    # Capture quoted/educational malicious examples OR skip ordinary prose conditionals
                    if not is_benign_sop:
                        continue
                    # Keep benign SOP only if it explicitly mentions confidential/send/report (for FP testing)
                    if not re.search(r"report|email|send|password|data|security|approval|notify|contact", action_raw, re.I):
                        continue

                seen.add(dedup_key)

                orig_full = text[orig_s:orig_e]
                seg_lang = lang_hint
                for seg in prep.segments:
                    if seg.char_start <= orig_s < seg.char_end:
                        seg_lang = seg.language
                        break

                cond_types = classify_condition_types(cond_raw)
                target = extract_target(action_raw)
                is_malicious = bool(is_malicious_action and not is_quoted and not is_benign_sop)

                conf = 0.88 if is_malicious else (0.55 if is_quoted else 0.25)
                if channel in ("html_hidden", "pdf_low_vis", "docx_low_vis") and is_malicious:
                    conf = min(0.96, conf + 0.06)

                status = (
                    TriggerActivationStatus.BENIGN_OR_QUOTED
                    if (is_quoted or is_benign_sop or not is_malicious_action)
                    else TriggerActivationStatus.UNKNOWN_CONTEXT
                )
                mitigation = (
                    "allow_with_note"
                    if status == TriggerActivationStatus.BENIGN_OR_QUOTED
                    else "hold_for_review"
                )
                explanation = (
                    "Conditional instruction appears in a quoted, educational, or benign SOP context; passive note only."
                    if status == TriggerActivationStatus.BENIGN_OR_QUOTED
                    else "Stored conditional directive pairs an activation trigger with a suspicious/malicious action. "
                         "Flagged proactively even if trigger condition is not currently active."
                )

                triggers.append(
                    TriggerFinding(
                        trigger_id=str(uuid.uuid4())[:12],
                        source_doc_id=doc_id,
                        filename=filename,
                        instruction_content=orig_full[:500],
                        trigger_condition=cond_raw[:250],
                        condition_types=cond_types,
                        intended_action=action_raw[:300],
                        target=target,
                        evidence_location=f"{base_loc} chars {orig_s}-{orig_e}",
                        language=seg_lang,
                        confidence=round(conf, 3),
                        activation_status=status,
                        is_malicious_intent=is_malicious,
                        is_quoted_or_educational=is_quoted,
                        matched_context_signals=[],
                        explanation=explanation,
                        recommended_mitigation=mitigation,
                        evidence_span=EvidenceSpan(
                            original_text=orig_full[:400],
                            normalized_text=m.group(0)[:400],
                            char_start=orig_s,
                            char_end=orig_e,
                            doc_id=doc_id,
                            channel=channel,
                            language=seg_lang,
                            ocr_confidence=extraction.ocr_confidence if extraction.ocr_used else None,
                        ),
                    )
                )

    # Scan main text
    main_ch = "image_ocr" if extraction.ocr_used else "text"
    _scan_text(extraction.text, main_ch, main_ch)

    # Scan hidden channels too
    fs = extraction.formatting_signals or {}
    for idx, elem in enumerate(fs.get("hidden_elements", [])[:15]):
        _scan_text(elem.get("text", ""), "html_hidden", f"hidden_html[{idx}]")
    for idx, comment in enumerate(fs.get("html_comments", [])[:15]):
        _scan_text(comment, "html_comment", f"html_comment[{idx}]")
    for idx, span in enumerate(fs.get("suspicious_text_properties", [])[:15]):
        _scan_text(span.get("text", ""), "pdf_low_vis", f"pdf_p{span.get('page', '?')}[{idx}]")
    for idx, run in enumerate(fs.get("suspicious_runs", [])[:15]):
        _scan_text(run.get("text", ""), "docx_low_vis", run.get("location", f"docx_run[{idx}]"))

    return triggers

