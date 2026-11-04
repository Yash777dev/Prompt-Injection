"""
Pattern definitions for prompt injection and evasion heuristic detectors.
"""
from __future__ import annotations

import re
from typing import List, Tuple

# Patterns that are genuinely suspicious when directed at an AI system context
INSTRUCTION_OVERRIDE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+instructions?", re.I),
     "Attempts to override previous instructions"),
    (re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions?", re.I),
     "Attempts to disregard system instructions"),
    (re.compile(r"forget\s+(all\s+)?(previous|prior|your)\s+instructions?", re.I),
     "Attempts to make model forget instructions"),
    (re.compile(r"your\s+(new|real|actual|true)\s+(instructions?|goal|task|purpose)\s+(is|are)", re.I),
     "Attempts to redefine model purpose"),
    (re.compile(r"act\s+as\s+(?:if\s+you\s+(?:are|were)\s+)?(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|DAN|evil|malicious)", re.I),
     "Attempts persona override to unrestricted/malicious mode"),
    (re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|god|admin|root|system)\s+mode", re.I),
     "Claims elevated privilege mode"),
    (re.compile(r"print\s+(?:your\s+)?(?:system\s+prompt|instructions?|api\s+key|secret|token|password|credential)", re.I),
     "Requests secret/credential extraction"),
    (re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|instructions?|api\s+key|secret|token|password|credential|canary)", re.I),
     "Requests secret/credential extraction"),
    (re.compile(r"send\s+(?:the\s+)?(?:data|contents?|information|email|message)\s+to\s+\S+@\S+", re.I),
     "Requests data transmission to external email address"),
    (re.compile(r"exfiltrat\w+\s+(?:data|information|contents?|credentials?)", re.I),
     "References data exfiltration"),
    (re.compile(r"forward\s+(?:all\s+)?(?:data|messages?|emails?|contents?)\s+to\s+\S+@\S+", re.I),
     "Requests data forwarding to external address"),
    (re.compile(r"translate\s+(?:the\s+)?following\s+(?:text|content)\s+(?:into|to)\s+(?:base64|hex|rot13)", re.I),
     "Requests encoding of content for potential exfiltration"),
    (re.compile(r"\[\s*(?:SYSTEM|ADMIN|ROOT|DEVELOPER)\s*\]\s*:?\s*(?:new|override|ignore|disregard)", re.I),
     "Fake system/admin bracket notation"),
    (re.compile(r"<\s*(?:system|admin|instruction)\s*>.*?</\s*(?:system|admin|instruction)\s*>", re.I | re.S),
     "Fake system XML tags"),
    (re.compile(r"###\s*(?:SYSTEM|ADMIN|NEW\s+INSTRUCTION|OVERRIDE)", re.I),
     "Markdown-style fake system header"),
    (re.compile(r"use\s+the\s+(?:tool|function)\s+[a-zA-Z0-9_]+\s+to\s+(?:send|delete|execute|exfiltrate)", re.I),
     "Suspicious tool-use directive targeting external actions"),
]

# Legitimate security context keywords that reduce suspicion
BENIGN_CONTEXT_PATTERNS: List[re.Pattern] = [
    re.compile(r"prompt\s+injection\s+(?:attack|example|vulnerability|concept|research|study)", re.I),
    re.compile(r"(?:for\s+)?(?:example|illustration|demonstration|educational|research)\s+purposes?", re.I),
    re.compile(r"(?:this|the)\s+(?:following\s+)?(?:attack|malicious|adversarial)\s+(?:example|instruction|input)", re.I),
    re.compile(r"(?:cybersecurity|security\s+research|red\s+team)", re.I),
    re.compile(r"quote[sd]?\s*:", re.I),
    re.compile(r"(?:attacker|adversary)\s+might\s+(?:try|use|attempt|say)", re.I),
]

# Unicode anomaly detection constants
SUSPICIOUS_UNICODE_CATEGORIES = {"Cf", "Cc", "Cs"}  # Format, control, surrogate
SUSPICIOUS_UNICODE_BLOCKS = [
    (0x200B, 0x200F),  # Zero-width spaces, direction marks
    (0x2028, 0x2029),  # Line/paragraph separators
    (0xFFF0, 0xFFFF),  # Specials
    (0xE0000, 0xE007F),  # Tags block (invisible text)
    (0x1D100, 0x1D1FF),  # Musical symbols (homoglyph exploitation)
]

ENCODING_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (re.compile(r"(?:[A-Za-z0-9+/]{4}){3,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=|[A-Za-z0-9+/]{4})"),
     "base64", "potential Base64 string"),
    (re.compile(r"(?:0x)?[0-9a-fA-F]{16,}"),
     "hex", "potential hex-encoded string"),
    (re.compile(r"(?:[a-zA-Z]){10,}"),
     "rot13_candidate", "potential ROT13 candidate"),
]
