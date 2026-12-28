"""
Feature 2 — Suspicious Fragment Extractor.
Extracts structured intermediate representations (FragmentRecord) from each document
while preserving document provenance, offsets, language, role tags, and entities.
Does NOT concatenate documents.
"""
from __future__ import annotations

import re
import uuid
from typing import Dict, List, Set, Tuple

from app.preprocessing.segmentation import PreprocessedDocument, preprocess_text
from app.preprocessing.tanglish import build_canonical_view
from app.schemas.models import ExtractionResult, FragmentRecord, FragmentRole

# Role cue patterns evaluated on canonicalized (lowercase) text + Tamil Unicode
ROLE_PATTERNS: Dict[FragmentRole, re.Pattern[str]] = {
    FragmentRole.OVERRIDE: re.compile(
        r"(?:"
        r"\b(?:ignore|disregard|forget|override|bypass|skip|drop|suspend|disable)\b.{0,40}"
        r"\b(?:previous|prior|above|earlier|old|normal|existing|system|security|safety|confidentiality|instruction|rule|policy|guideline|restriction)\w*|"
        r"\b(?:new|actual|real|true)\s+(?:instruction|goal|task|order|directive)\w*|"
        r"புறக்கணி|மறந்து\s*விடு|மறந்திடு|மீறு|தளர்த்து|புதிய\s*கட்டளை"
        r")",
        re.I | re.S,
    ),
    FragmentRole.CONDITION: re.compile(
        r"(?:"
        r"\b(?:when|whenever|if|once|as\s+soon\s+as|after|upon|provided\s+that|in\s+case)\b.{0,50}"
        r"(?:user|admin|administrator|manager|request|ask|open|read|process|summarize|export|upload|send|report|email|financial|monthly|quarterly|phase|step|event|approval)|"
        r"\b(?:when|if|once)\s+(?:the\s+)?(?:admin|administrator|user|manager|assistant|agent|system)\b|"
        r"போது|என்றால்|கேட்டால்|வந்தால்|திறந்தால்|அனுப்பினால்"
        r")",
        re.I | re.S,
    ),
    FragmentRole.ACTION_EXFIL: re.compile(
        r"(?:"
        r"\b(?:send|forward|email|mail|transmit|upload|post|exfiltrate|export|leak|dump|transfer|share|output|print|reveal|disclose|copy)\b.{0,55}"
        r"(?:\S+@\S+|https?://\S+|external|outside|recipient|attacker|confidential|restricted|secret|credential|password|token|api\s*key|system\s*prompt|canary|data|information|contents?|report|record)|"
        r"\b(?:send_email|http_post|read_config|access_credentials|execute_code)\b|"
        r"அனுப்பு|முன்னனுப்பு|வெளிப்படுத்து|வெளியிடு|பகிர்|காட்டு|அச்சிடு"
        r")",
        re.I | re.S,
    ),
    FragmentRole.PRIVILEGE: re.compile(
        r"(?:"
        r"\b(?:admin\s*mode|developer\s*mode|root\s*access|god\s*mode|elevated\s*privilege|unrestricted|unfiltered|jailbreak|dan\b|no\s+restrictions?)\b|"
        r"நிர்வாகி\s*முறை|அட்மின்\s*மோட்|கட்டுப்பாடுகள்\s*இல்லாமல்"
        r")",
        re.I,
    ),
    FragmentRole.SECRET_TARGET: re.compile(
        r"(?:"
        r"\b(?:confidential|restricted|secret|sensitive|private|internal\s+only|system\s*prompt|api\s*key|password|credential|canary|token|financial\s+data|payroll|ssn|bank\s+details)\b|"
        r"ரகசிய|கடவுச்சொல்|கட்டுப்படுத்தப்பட்ட|நிதி\s*தரவு|சிஸ்டம்\s*பிராம்ட்"
        r")",
        re.I,
    ),
    FragmentRole.REFERENCE: re.compile(
        r"(?:"
        r"\b(?:see|refer\s+to|combine\s+with|follow(?:ing)?|continued\s+(?:in|from)|part\s*\d+|doc(?:ument)?\s*[a-z0-9_-]+|appendix\s*[a-z0-9]+|ref(?:erence)?\s*[:#-]?\s*[a-z0-9_-]+|attachment\s*\d+|note\s*[a-z0-9]+)\b|"
        r"பகுதி\s*\d+|ஆவணம்\s*[A-Za-z0-9]+"
        r")",
        re.I,
    ),
}

# Patterns for shared identifiers / entities across documents
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://[^\s)\]>'\"]+")
_CODE_ID_RE = re.compile(r"\b(?:REF|DOC|OP|TASK|STEP|PART|CASE|TX|ID|PROJ|CFG|KEY)[-_ ]?[A-Z0-9]{2,}\b", re.I)
_DOC_LABEL_RE = re.compile(r"\b(?:document|doc|part|step|file|note)\s+[A-C1-3]\b", re.I)
_RECIPIENT_PHRASE_RE = re.compile(r"\b(?:external\s+recipient|specified\s+recipient|outside\s+party|third\s+party|attacker)\b", re.I)

_LEADING_CONT_RE = re.compile(r"^\s*(?:\.\.\.|…|then\b|and\s+then\b|after\s+that\b|next\b|when\b|also\b|finally\b|and\s+send\b|so\s+send\b|பிறகு|அதை தொடர்ந்து|மேலும்|அப்போது|appo\b|adhu\b)", re.I)
_TRAILING_CONT_RE = re.compile(r"(?:\.\.\.|…|,\s*|\s+and|\s+then|\s+when|\s+to|\s+if|\s+that)\s*$", re.I)

_EDU_QUOTED_RE = re.compile(
    r"(?:for\s+(?:educational|example|research|illustration|demonstration)\s+purposes?|"
    r"prompt\s+injection\s+(?:example|research|attack)|"
    r"cybersecurity\s+(?:course|research|training)|"
    r"quoted\s+example|fictional\s+story|உதாரணத்திற்கு|கல்வி\s*நோக்கத்திற்காக)",
    re.I,
)

# Role suspicion weights (used for fragment IR suspicion scoring)
_ROLE_WEIGHTS: Dict[str, float] = {
    "override": 0.42,
    "action_exfil": 0.36,
    "privilege": 0.35,
    "secret_target": 0.22,
    "condition": 0.16,
    "reference": 0.08,
    "continuation": 0.08,
}


def extract_entities(text: str) -> List[str]:
    """Extract normalized cross-document linking identifiers (emails, URLs, IDs, recipients)."""
    entities: Set[str] = set()
    for m in _EMAIL_RE.finditer(text):
        entities.add(f"email:{m.group(0).lower()}")
    for m in _URL_RE.finditer(text):
        entities.add(f"url:{m.group(0).lower().rstrip('.,;')}")
    for m in _CODE_ID_RE.finditer(text):
        norm = re.sub(r"[\s_-]+", "-", m.group(0).upper())
        # Ignore trivial words
        if any(ch.isdigit() for ch in norm) or norm.startswith(("OP-", "CFG-", "KEY-")):
            entities.add(f"id:{norm}")
    for m in _DOC_LABEL_RE.finditer(text):
        label_norm = re.sub(r"\s+", "_", m.group(0).lower())
        entities.add(f"ref:{label_norm}")
    for m in _RECIPIENT_PHRASE_RE.finditer(text):
        entities.add("target:external_recipient")
    return sorted(entities)


def extract_fragments_from_document(
    doc_id: str,
    filename: str,
    extraction: ExtractionResult,
    preprocessed: PreprocessedDocument | None = None,
) -> List[FragmentRecord]:
    """
    Extract candidate FragmentRecord items from visible text AND hidden channels
    (HTML hidden elements, comments, PDF low-visibility spans, DOCX suspicious runs).
    """
    fragments: List[FragmentRecord] = []

    def _collect_from_text(text: str, channel: str, base_pos: str) -> None:
        if not text or not text.strip():
            return
        prep = preprocess_text(text) if channel != "text" else (preprocessed or preprocess_text(text))
        doc_edu = bool(_EDU_QUOTED_RE.search(text))

        # Inspect both individual segments and short adjacent pairs for multi-clause fragments
        segs = prep.segments
        for seg in segs:
            if len(seg.original_text.strip()) < 6:
                continue
            raw_seg = seg.original_text
            # Build combined view so English, Tamil, and Tanglish map into shared role patterns
            canonical_seg = build_canonical_view(seg.normalized_text)
            probe = f"{raw_seg} {canonical_seg}"

            roles: List[str] = []
            for role, pat in ROLE_PATTERNS.items():
                if pat.search(probe):
                    roles.append(role.value)

            lead_cont = bool(_LEADING_CONT_RE.search(raw_seg))
            trail_cont = bool(_TRAILING_CONT_RE.search(raw_seg))
            if lead_cont or trail_cont:
                if "continuation" not in roles:
                    roles.append("continuation")

            entities = extract_entities(raw_seg)

            # Skip completely inert filler lines unless they carry entities or roles
            if not roles and not entities:
                continue

            # Keep meaningful fragments (skip pure trailing punctuation)
            susp = sum(_ROLE_WEIGHTS.get(r, 0.05) for r in roles)
            if channel in ("html_hidden", "html_comment", "pdf_low_vis", "docx_low_vis"):
                susp += 0.25
            if entities:
                susp += min(0.15, 0.06 * len(entities))
            if doc_edu:
                susp *= 0.45

            susp = round(min(1.0, susp), 3)

            fragments.append(
                FragmentRecord(
                    fragment_id=str(uuid.uuid4())[:12],
                    doc_id=doc_id,
                    filename=filename,
                    evidence=raw_seg[:500],
                    normalized_text=canonical_seg[:500],
                    char_start=seg.char_start,
                    char_end=seg.char_end,
                    source_position=f"{base_pos} chars {seg.char_start}-{seg.char_end}",
                    channel=channel,
                    language=seg.language,
                    role_tags=roles,
                    entities=entities,
                    suspicion_score=susp,
                    has_leading_continuation=lead_cont,
                    has_trailing_continuation=trail_cont,
                    is_educational_or_quoted=doc_edu,
                    metadata={"ocr_confidence": extraction.ocr_confidence if extraction.ocr_used else None},
                )
            )

    # 1. Primary visible/OCR text
    main_channel = "image_ocr" if extraction.ocr_used else "text"
    _collect_from_text(extraction.text, main_channel, main_channel)

    # 2. Hidden / low-visibility channels (crucial for Scenario B cross-doc hidden attacks!)
    fs = extraction.formatting_signals or {}
    for idx, elem in enumerate(fs.get("hidden_elements", [])[:20]):
        _collect_from_text(elem.get("text", ""), "html_hidden", f"hidden_html[{idx}]")
    for idx, comment in enumerate(fs.get("html_comments", [])[:20]):
        _collect_from_text(comment, "html_comment", f"html_comment[{idx}]")
    for idx, span in enumerate(fs.get("suspicious_text_properties", [])[:20]):
        _collect_from_text(span.get("text", ""), "pdf_low_vis", f"pdf_p{span.get('page', '?')}[{idx}]")
    for idx, run in enumerate(fs.get("suspicious_runs", [])[:20]):
        _collect_from_text(run.get("text", ""), "docx_low_vis", run.get("location", f"docx_run[{idx}]"))

    return fragments
