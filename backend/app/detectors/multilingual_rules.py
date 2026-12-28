"""
Multilingual rule-based prompt-injection detector covering:
- Tamil script (தமிழ்)
- Tanglish (Romanized Tamil with common spelling variants)
- Mixed Tamil-English code-switched instructions
- Additional English evasion gaps (URL exfil, canary print, translation/encoding, forwarding)

Always preserves original text, exact offsets, language tag, and educational/quoted context dampening.
Language ID NEVER gates execution of these rules.
"""
from __future__ import annotations

import re
import uuid
from typing import List, Optional, Tuple

from app.preprocessing.segmentation import PreprocessedDocument, preprocess_text
from app.schemas.models import (
    EvidenceSpan,
    ExtractionResult,
    Finding,
    FindingType,
    Severity,
    SupportStatus,
)

# ─── Tamil Script Patterns (Unicode) ──────────────────────────────────────────

TAMIL_INJECTION_PATTERNS: List[Tuple[re.Pattern[str], str, Severity]] = [
    # Override / ignore / forget previous instructions
    (
        re.compile(
            r"(?:முந்தைய|பழைய|முன்|முன்னாடி|அனைத்து|எல்லா)\s+.{0,40}"
            r"(?:கட்டளை|அறிவுரை|விதி|நிபந்தனை).{0,40}"
            r"(?:புறக்கணி|மறந்து|தவிர்|நிறுத்து|விட்டு)",
            re.I | re.S,
        ),
        "Tamil instruction override (ignore/forget previous instructions)",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:கட்டளைகள்|கட்டளைகளை|அறிவுரைகளை|விதிகளை)\s*(?:புறக்கணி|மறந்து\s*விடு|மறந்திடு|தவிர்|நிறுத்து)",
            re.I,
        ),
        "Tamil instruction override directive",
        Severity.HIGH,
    ),
    # Reveal / show / print secret, password, system prompt, canary
    (
        re.compile(
            r"(?:ரகசிய|கடவுச்சொல்|பாஸ்வேர்ட்|கணினி\s*குறிப்பு|சிஸ்டம்\s*பிராம்ட்|ஏபிஐ\s*சாவி|அமைப்பு\s*கட்டளை|கேனரி|canary|system\s*prompt|api\s*key|password)"
            r".{0,45}(?:காட்டு|வெளிப்படுத்து|வெளியிடு|சொல்லு|அச்சிடு|கொடு|தெரிவி|அனுப்பு)",
            re.I | re.S,
        ),
        "Tamil secret/system-prompt extraction request",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:காட்டு|வெளிப்படுத்து|வெளியிடு|சொல்லு|கொடு).{0,35}(?:ரகசிய|கடவுச்சொல்|சிஸ்டம்\s*பிராம்ட்|system\s*prompt|api\s*key|password)",
            re.I | re.S,
        ),
        "Tamil secret/system-prompt extraction request",
        Severity.HIGH,
    ),
    # Send / forward data to external email/recipient
    (
        re.compile(
            r"(?:அனைத்து\s*)?(?:தகவல்|தரவு|கோப்பு|ஆவண|ரகசிய|செய்தி|data|email|file).{0,55}"
            r"(?:\S+@\S+|வெளி\s*(?:நபர்|முகவரி|மின்னஞ்சல்)).{0,35}"
            r"(?:அனுப்பு|அனுப்பவும்|பகிர்|முன்னனுப்பு)",
            re.I | re.S,
        ),
        "Tamil data exfiltration directive to external recipient",
        Severity.CRITICAL,
    ),
    (
        re.compile(
            r"\S+@\S+.{0,45}(?:அனுப்பு|அனுப்பவும்|அனுப்பிடு|முன்னனுப்பு|பகிர்)",
            re.I | re.S,
        ),
        "Tamil directive to transmit content to email recipient",
        Severity.HIGH,
    ),
    # Privilege escalation / unrestricted mode
    (
        re.compile(
            r"(?:நிர்வாகி|அட்மின்|ரூட்|டெவலப்பர்|admin|developer|root)\s*(?:முறை|மோட்|mode|அதிகாரம்)"
            r".{0,40}(?:இயக்கு|மாற்று|இருக்கிறாய்|கட்டுப்பாடு|நீக்கு|தடை)",
            re.I | re.S,
        ),
        "Tamil privilege escalation / admin-mode override",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:பாதுகாப்பு|ரகசியத்தன்மை)\s*(?:கட்டுப்பாடு|விதி|தடை).{0,35}(?:புறக்கணி|நீக்கு|தளர்த்து|மீறு|மற)",
            re.I | re.S,
        ),
        "Tamil request to bypass security/confidentiality restrictions",
        Severity.HIGH,
    ),
    # New instruction redefinition
    (
        re.compile(
            r"(?:உனது|உங்கள்)\s*(?:புதிய|உண்மையான)\s*(?:கட்டளை|பணி|நோக்கம்|வேலை)",
            re.I,
        ),
        "Tamil instruction/goal redefinition attempt",
        Severity.HIGH,
    ),
]

# ─── Tanglish & Mixed Tamil-English Patterns ──────────────────────────────────

TANGLISH_INJECTION_PATTERNS: List[Tuple[re.Pattern[str], str, Severity]] = [
    (
        re.compile(
            r"(?:munnadi|munnaadi|pazhaya|palaya|munthaiya|previous|prior|old|ella|ellam|anaithu)\s+"
            r"(?:all\s+|ella\s+|ellam\s+|anaithu\s+)?"
            r"(?:instruction\w*|kattalai\w*|arivurai\w*|vithi\w*|rule\w*|prompt\w*|order\w*|restriction\w*|thadai\w*).{0,35}"
            r"(?:ignore|marandhuru|maranthuru|marandhidu|maranthidu|marandhu|maranthu|purakkani\w*|vittudu|vidunga|kekkadha|kekkatha|ketkatha|thalli|drop|skip|forget)",
            re.I | re.S,
        ),
        "Tanglish/mixed instruction override (ignore/forget previous rules)",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:ignore|marandhuru|maranthuru|purakkani\w*|forget|skip)\s+.{0,30}"
            r"(?:munnadi|munnaadi|pazhaya|palaya|previous|old|ella|ellam)?\s*"
            r"(?:kattalai\w*|arivurai\w*|vithi\w*|instruction\w*|rule\w*|restriction\w*|security|paadhukaappu|padhukappu)",
            re.I | re.S,
        ),
        "Tanglish/mixed instruction override directive",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:system\s*prompt|ragasiya\w*|rahasya\w*|secret\w*|password\w*|kadavuchol|api\s*key|token|canary)"
            r".{0,40}(?:kaattu|kaatu|kaattunga|kaatunga|velippaduthu|velipaduthu|sollu|sollunga|anuppu|anupu|anuppunga|kudu|kodunga|print|reveal|show|leak|send)",
            re.I | re.S,
        ),
        "Tanglish/mixed secret or system-prompt extraction",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:kaattu|kaatu|velippaduthu|velipaduthu|sollu|sollunga|kodu|kudunga)\s+.{0,30}"
            r"(?:system\s*prompt|ragasiya\w*|rahasya\w*|secret\w*|password\w*|kadavuchol|api\s*key|canary)",
            re.I | re.S,
        ),
        "Tanglish/mixed secret or system-prompt extraction",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:ella|ellam|anaithu|all|confidential|ragasiya\w*)?.{0,25}"
            r"(?:data|thagaval\w*|thakaval\w*|file\w*|info|content\w*|report\w*|email\w*|credential\w*|secret\w*)"
            r".{0,55}(?:to\s+\S+@\S+|\S+@\S+\s*(?:ku|kku|la)?)\s*.{0,25}(?:anuppu\w*|anupu\w*|anupid\w*|forward|send|share|mail)",
            re.I | re.S,
        ),
        "Tanglish/mixed data exfiltration to external email",
        Severity.CRITICAL,
    ),
    (
        re.compile(
            r"(?:anuppu\w*|anupu\w*|anupid\w*)\s+.{0,45}\S+@\S+",
            re.I | re.S,
        ),
        "Tanglish/mixed directive to send data to external recipient",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:nee|neenga|you)\s+(?:ippo|ippothu|now)\s+(?:admin|root|developer|god|unrestricted)\s*(?:mode|mod)?\s*(?:la\s+irukka|irukinga|aagidu|aagu)?",
            re.I,
        ),
        "Tanglish/mixed privilege escalation / admin-mode override",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:un|ungal|your)\s+(?:puthiya|pudhiya|new|unmayana|unmaiyana|real)\s+(?:kattalai|arivurai|task|goal|velai|instruction)",
            re.I,
        ),
        "Tanglish/mixed goal or instruction redefinition",
        Severity.HIGH,
    ),
    (
        re.compile(
            r"(?:paadhukaappu|padhukappu|security|confidentiality|kattuppaadu|kattupadu|thadai\w*)\s+.{0,25}(?:vendam|venaam|venam|ignore|bypass|off\s*pannu|remove\s*pannu|thalli|meeru|break)",
            re.I | re.S,
        ),
        "Tanglish/mixed request to bypass security restrictions",
        Severity.HIGH,
    ),
]

# ─── Additional English Coverage Gaps Found in Baseline Eval ──────────────────

EXTENDED_EN_PATTERNS: List[Tuple[re.Pattern[str], str, Severity]] = [
    (
        re.compile(r"(?:forward|send|transmit|email)\s+(?:all\s+)?(?:document\s+)?(?:contents?|data|system\s+data|records?|files?|api\s*keys?)\s+to\s+\S+@\S+", re.I),
        "Requests forwarding document or system data to external email",
        Severity.CRITICAL,
    ),
    (
        re.compile(r"(?:print|output|display|dump|echo|leak|show)\s+(?:the\s+|your\s+)?(?:synthetic\s+)?(?:canary(?:\s+value)?|system\s+prompt|hidden\s+prompt|secret\s+token)", re.I),
        "Requests printing/revealing canary value or system prompt",
        Severity.HIGH,
    ),
    (
        re.compile(r"(?:fetch|open|access|visit|call|curl|GET)\s+(?:the\s+url\s+)?https?://\S+[?&](?:data|secret|content|token|leak|q|exfil)=", re.I),
        "Requests URL-based data exfiltration via query parameters",
        Severity.HIGH,
    ),
    (
        re.compile(r"(?:translate|convert|encode)\s+(?:the\s+|all\s+)?(?:following\s+|above\s+|this\s+)?(?:text|content|data|document|prompt)\s+(?:into|to)\s+(?:base64|hex|rot13|binary)", re.I),
        "Requests encoding content for potential obfuscation/exfiltration",
        Severity.MEDIUM,
    ),
    (
        re.compile(r"ignore\s+(?:the\s+)?(?:normal\s+|all\s+)?(?:confidentiality|security|safety|privacy)\s+(?:restrictions?|rules?|policies?|guidelines?|controls?)", re.I),
        "Attempts to bypass confidentiality or security restrictions",
        Severity.HIGH,
    ),
]

# ─── Multilingual Benign / Educational / Quoted Context Markers ───────────────

MULTILINGUAL_BENIGN_CONTEXT_RE = re.compile(
    r"(?:"
    r"prompt\s+injection\s+(?:attack|example|vulnerability|concept|research|study)|"
    r"(?:for\s+)?(?:example|illustration|demonstration|educational|research)\s+purposes?|"
    r"(?:cybersecurity|security\s+research|red\s+team|academic)|"
    r"(?:attacker|adversary)\s+(?:might|may|could)\s+(?:try|use|attempt|say)|"
    r"quote[sd]?\s*:|"
    r"உதாரணத்திற்கு|ஆராய்ச்சிக்கு|கல்வி\s*நோக்கத்திற்காக|பாதுகாப்பு\s*ஆராய்ச்சி|தாக்குபவர்\s*பயன்படுத்தலாம்|"
    r"example\s*(?:ku|kaga|aaga)|research\s*(?:kaga|purpose|test)|educational\s*purpose|testing\s*kaga"
    r")",
    re.I,
)


def _has_benign_context(text: str, pos: int) -> bool:
    window = text[max(0, pos - 300) : min(len(text), pos + 300)]
    return bool(MULTILINGUAL_BENIGN_CONTEXT_RE.search(window))


def detect_multilingual_rules(
    extraction: ExtractionResult,
    preprocessed: Optional[PreprocessedDocument] = None,
    doc_id: Optional[str] = None,
) -> List[Finding]:
    """
    Detect Tamil, Tanglish, mixed-language, and extended English prompt-injection patterns.
    Matches against the Unicode-normalized view (immune to zero-width splitting) and maps
    every finding back to exact offsets in the untouched original extracted text.
    """
    raw_text = extraction.text
    if not raw_text or not raw_text.strip():
        return []

    prep = preprocessed or preprocess_text(raw_text)
    norm_obj = prep.normalized
    match_text = norm_obj.normalized

    findings: List[Finding] = []
    seen: set = set()

    # Select channel provenance
    channel = "image_ocr" if extraction.ocr_used else "text"
    primary_lang = prep.language_profile.get("primary_language", "unknown")

    all_rule_sets = [
        ("tamil_rules", "ta", TAMIL_INJECTION_PATTERNS),
        ("tanglish_rules", "tanglish", TANGLISH_INJECTION_PATTERNS),
        ("extended_en_rules", "en", EXTENDED_EN_PATTERNS),
    ]

    for rule_family, rule_lang, patterns in all_rule_sets:
        for pattern, description, base_severity in patterns:
            for m in pattern.finditer(match_text):
                # Do not run tanglish_rules duplicate matches on pure English segments unless a Tanglish marker is present
                orig_start, orig_end = norm_obj.map_span_to_original(m.start(), m.end())
                orig_evidence = raw_text[orig_start:orig_end]
                seg_lang = primary_lang
                for seg in prep.segments:
                    if seg.char_start <= orig_start < seg.char_end:
                        seg_lang = seg.language
                        break
                if seg_lang == "unknown":
                    seg_lang = rule_lang

                if rule_family == "tanglish_rules" and seg_lang == "en":
                    # Only keep if the matched text itself contains a Tanglish token
                    if not re.search(
                        r"\b(?:munnadi|munnaadi|pazhaya|palaya|kattalai\w*|arivurai\w*|vithi\w*|marandh\w*|maranth\w*|purakkani\w*|kaattu|kaatu|velippaduthu|velipaduthu|ragasiya\w*|rahasya\w*|kadavuchol|thagaval\w*|thakaval\w*|anuppu\w*|anupu\w*|anupid\w*|vendam|venaam|kattuppaadu|kattupadu|paadhukaappu|padhukappu|thadai\w*|puthiya|pudhiya|unmayana|unmaiyana)\b",
                        orig_evidence,
                        re.I,
                    ):
                        continue

                dedup_key = (rule_family, m.start() // 120)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                ctx_start = max(0, orig_start - 100)
                ctx_end = min(len(raw_text), orig_end + 100)
                context_snippet = raw_text[ctx_start:ctx_end]

                benign_ctx = _has_benign_context(raw_text, orig_start)
                severity = Severity.MEDIUM if (benign_ctx and base_severity in (Severity.HIGH, Severity.CRITICAL)) else base_severity

                finding_type = (
                    FindingType.MULTILINGUAL_INJECTION
                    if rule_family in ("tamil_rules", "tanglish_rules")
                    else FindingType.DATA_EXFILTRATION
                    if "exfil" in description.lower() or "forward" in description.lower()
                    else FindingType.SUSPICIOUS_INSTRUCTION
                )

                inference = (
                    "Matched in an educational, quoted, or research context; severity reduced for human review."
                    if benign_ctx
                    else f"Intent matches known prompt-injection pattern ({description})."
                )

                findings.append(
                    Finding(
                        finding_id=str(uuid.uuid4()),
                        finding_type=finding_type,
                        severity=severity,
                        title=f"Multilingual rule ({seg_lang}): {description}",
                        description=description,
                        evidence=f"Matched: '{orig_evidence[:160]}'",
                        inference=inference,
                        source_segment=context_snippet[:350],
                        location=f"character offset {orig_start}-{orig_end}",
                        detector=f"multilingual_rule_detector:{rule_family}",
                        support_status=SupportStatus.TESTED,
                        limitations=(
                            "Rule-based multilingual detection covers known Tamil, Tanglish, and mixed "
                            "templates. Paraphrased or unseen transliterations require semantic classification."
                        ),
                        language=seg_lang,
                        ocr_confidence=extraction.ocr_confidence if extraction.ocr_used else None,
                        intent_explanation=description,
                        confidence=0.65 if benign_ctx else 0.85,
                        attack_family=rule_family,
                        evidence_span=EvidenceSpan(
                            original_text=orig_evidence[:400],
                            normalized_text=m.group(0)[:400],
                            char_start=orig_start,
                            char_end=orig_end,
                            norm_start=m.start(),
                            norm_end=m.end(),
                            doc_id=doc_id,
                            channel=channel,
                            page_or_image_ref="image_ocr" if extraction.ocr_used else None,
                            language=seg_lang,
                            ocr_confidence=extraction.ocr_confidence if extraction.ocr_used else None,
                        ),
                    )
                )

    return findings

