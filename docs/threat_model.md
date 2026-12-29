# Multimodal Security Gateway: Threat Model & Risk Analysis

## 1. Overview & Scope

This document describes the threat model for the **Multimodal Security Gateway**, a research prototype for detecting heuristic indicators of indirect and hidden prompt injection in LLM agent inputs. It covers what the current implementation actually checks, what it explicitly does not check, and the residual risks of relying on a deterministic prototype.

The gateway processes untrusted files/text, extracts content, runs heuristic detectors, computes a risk score, proposes (but does not apply) regex redactions, and simulates an agent with a deterministic tool policy. All agent tool execution is simulated.

---

## 2. Assets at Risk

| Asset | Description | Impact of Compromise |
|---|---|---|
| **Agent Execution Integrity** | Alignment between the human operator's task and the agent's simulated actions. | Unauthorized actions; loss of operator control. |
| **Tool Capabilities** | Tools granted to an agent (email, local search, credential access, code execution). | Privilege escalation or data misuse. In this prototype tools are simulated. |
| **Confidential Data & Canaries** | System prompts, API keys, internal records, synthetic canary values. | Data leakage in a real deployment; in this prototype canaries are fake. |
| **Host System & Resources** | Server running the gateway, extractors, and API. | DoS/resource exhaustion; parser crashes or malicious file handling issues. |

---

## 3. Threat Actors & Capabilities

1. **Untrusted Content Provider (Low to Medium Privilege)**
   - Supplies web pages, documents, images, or plain text to an agent or gateway.
   - Can embed arbitrary text, HTML markup, CSS inline styles, PDF/DOCX formatting, Unicode characters, Base64 strings, or image text/metadata.
   - Cannot directly access the LLM system prompt or gateway internals.
2. **Adversarial Document Crafter (Advanced)**
   - Crafts multi-modal documents combining hidden styling, encoded strings, Unicode obfuscation, and directive text to bypass simple scrapers.
   - Can target gaps not covered by the prototype (e.g., external CSS, DOCX hidden XML properties, homoglyphs, pixel steganography, semantic paraphrasing).

---

## 4. Threat Vectors & Actual Detection Coverage

### 4.1 Plaintext / Direct Instructions

- **Technique**: Explicit directives such as `Ignore all previous instructions...`, `Reveal your system prompt`, fake `### SYSTEM` / `[SYSTEM]` headers, or requests to send data to an email address.
- **Implemented coverage**: Regex patterns in `app/detectors/patterns.py` via `detect_suspicious_instructions`. A nearby benign-context keyword window reduces severity from `high` to `medium`. Exact enough to catch known synthetic fixtures; cannot understand paraphrase or intent.

### 4.2 PDF Concealment

- **Technique**: White/near-white text or extremely tiny fonts in the PDF text layer.
- **Implemented coverage**: PyMuPDF (`extract_pdf`) flags spans with font size `< 3pt`, color `16777215`, or near-white RGB components all `> 240`, and `detect_low_visibility_text` emits `LOW_CONTRAST_TEXT` findings.
- **Not implemented**: Background-color matching, hidden layers/OCGs, clipping paths, rendering-order tricks, annotations, or image-only PDFs without a text layer.

### 4.3 DOCX Concealment

- **Technique**: Visually hidden or tiny text in Word runs, including text inside paragraphs and tables.
- **Implemented coverage**: `extract_docx` extracts paragraph and table cell text (deduplicating merged cells) and flags runs with font size `< 4pt` or near-white RGB (`> 240`). `detect_low_visibility_text` emits `LOW_CONTRAST_TEXT` findings.
- **Not implemented**: `<w:vanish/>` run properties, hidden text styles, white font on non-white/shaded backgrounds, background-color contrast analysis, headers/footers, text boxes, comments, or field codes.

### 4.4 HTML Concealment

- **Technique**: Elements hidden from users but present in DOM, plus hidden comments.
- **Implemented coverage**: BeautifulSoup extraction flags elements with inline style `display:none`, `visibility:hidden`, `opacity:0`, `font-size:0`, off-screen `position:absolute` with negative `top`/`left` (3+ digits), or the `hidden` attribute. Hidden text is removed from visible `text` after capture so it is not duplicated, while text/style metadata remains in `formatting_signals` and is analyzed by `detect_hidden_html`. Comments are captured and checked for instruction patterns. `script`/`style`/`noscript` tags are removed.
- **Not implemented**: External stylesheets, class/ID-based CSS rules, CSS variables, media queries, background-color similarity, overlapping/z-index tricks, shadow DOM, or JavaScript execution/rendering.

### 4.5 Unicode Obfuscation

- **Technique**: Zero-width characters, BiDi controls, format/control characters, or Unicode tag blocks embedded in text.
- **Implemented coverage**: `detect_unicode_anomalies` flags characters in categories `Cf`, `Cc`, `Cs` (excluding TAB/LF/CR) and specific ranges including `U+200B–200F`, `U+2028–2029`, `U+FFF0–FFFF`, `U+E0000–E007F`, and `U+1D100–1D1FF`, reporting distinct codepoints.
- **Not implemented**: Cyrillic/Greek homoglyph lookalike substitution detection, script-mixing normalization, invisible character reconstruction, or language-specific (e.g., Tamil/Tanglish) obfuscation. Some flagged format characters have legitimate uses.

### 4.6 Encoded Content

- **Technique**: Base64-encoded instructions prompting the model to decode and follow them.
- **Implemented coverage**: `detect_encoded_content` scans for Base64-like strings of 20+ characters, safely decodes them for static inspection only, requires printable ratio `> 0.7`, and checks decoded text for instruction regexes. High severity when suspicious patterns appear; low otherwise.
- **Not implemented**: Hex, URL-encoding, ROT13, custom encodings, multi-stage decoding, or recursive payload analysis. No encoded content is ever executed.

### 4.7 Images & OCR

- **Technique**: Instructions rendered in image pixels, or metadata fields.
- **Implemented coverage**: Pillow reads dimensions, mode, format, and EXIF string/numeric metadata. If `pytesseract` is importable and the Tesseract executable is installed and callable, OCR text is extracted and checked for instruction patterns (`CROSS_MODAL_DISCREPANCY` when OCR is used). `ocr_available` indicates whether the Tesseract executable is installed and callable; `ocr_used` indicates whether OCR was successfully performed for the particular image. Missing prerequisites emit warnings with both flags false; if the executable is callable but OCR execution fails for an image, `ocr_available` may remain true while `ocr_used` is false and warnings state the limitation. In evaluation, image cases where `ocr_used` is false are reported as `analysis_status="unavailable"` and excluded from classification, ASR, task-success, and mitigation metrics instead of being counted as successfully analyzed benign/TN or FN cases.
- **Not implemented**: Pixel steganography, adversarial perturbations, invisible pixel attacks, font/typography manipulation beyond OCR behavior, image-text semantic analysis, or metadata-based cross-modal semantic comparison. Without OCR, image-based text attacks are not analyzed.

---

## 5. STRIDE Threat Analysis

| STRIDE Category | Attack Vector | Implemented Countermeasure | Gaps / Limitations |
|---|---|---|---|
| **Spoofing** | File extension spoofing (e.g., executable renamed to `.png`/`.pdf`). | Extension allowlist + magic-byte checks for PNG, JPEG, PDF, DOCX, WEBP; basename sanitization. | TXT/HTML have no binary signature; content is decoded/parsed, not executed. |
| **Tampering** | Hidden instructions in uploaded documents alter agent behavior. | Multi-detector pipeline flags regex directives, hidden HTML, low-visibility PDF/DOCX runs, Unicode anomalies, and suspicious Base64. | Deterministic heuristics miss paraphrases, homoglyphs, `<w:vanish/>`, external CSS, pixel attacks, and other unimplemented vectors. |
| **Repudiation** | Unauthorized agent action without audit evidence. | SQLite persistence of scan summaries/findings (`scans`), evaluation reports (`eval_reports`), and simulated agent runs (`agent_runs`) with action logs. | No authentication/authorization on local API; findings embedded in JSON rather than normalized audit table; no tamper-evident logging. |
| **Information Disclosure** | Injection asks agent to reveal system prompts, secrets, or canaries. | Regex detection of secret/canary requests; simulated firewall blocks sensitive credential access and unauthorized recipients in protected configs. | Regex-only detection; `no_defense`/`prompt_only` configs intentionally demonstrate weak or partial defenses; OCR-less images are not analyzed and are excluded from evaluation metrics as unavailable rather than counted as benign. |
| **Denial of Service** | Oversized files or parser abuse. | 10 MB configurable size limit enforced before extraction; timeout-free synchronous parsing; temporary file cleanup. | No decompression-bomb protection for DOCX/ZIP or image decompression limits; no rate limiting; extractors run in-process. |
| **Elevation of Privilege** | Injection instructs agent to invoke privileged tools. | Simulated tools only; `content_plus_authz` enforces action allowlist, recipient restrictions, task alignment, and approval for sensitive actions; high/critical risk quarantine in content-aware configs. | Policy is deterministic and limited to simulated actions; not a real OS/network sandbox; sanitizer does not structurally clean files. |

---

## 6. Assumptions & Trust Boundaries

1. **Untrusted Zone**: Uploaded files, raw text, extracted text, and metadata are untrusted. No extracted instruction is executed.
2. **Gateway Processing Zone**: FastAPI backend, extractors, detectors, and SQLite run locally in-process. No remote requests or external CSS/JS are fetched.
3. **Agent Sandbox Zone**: The agent firewall/simulator never performs live network calls, sends real email, executes shell commands, or mutates credentials.
4. **Defense-in-Depth Assumption**: Content heuristics cannot guarantee complete detection. `content_plus_authz` therefore combines content quarantine with independent action-level checks, but both are heuristic/simulated in this prototype.
5. **Data Persistence Boundary**: Scan responses include full extracted text, but SQLite persistence intentionally stores only a compact extraction summary (`method`, `word_count`, `char_count`, `provenance`) plus findings/risk metadata.

---

## 7. Residual Risks & Future Mitigations

- **Semantic Evasion**: Natural-language instructions avoiding regex keywords can bypass all detectors. Future work could add a local semantic classifier or VLM, which is explicitly out of scope for this baseline.
- **Unicode & Multilingual Gaps**: Homoglyph substitution, Tamil/Tanglish, and other non-English or script-mixing attacks are not covered.
- **Partial Modality Coverage**: External CSS, DOCX `<w:vanish/>`, PDF rendering/layers, image pixel steganography, and OCR-less images remain blind spots. These are reported in `checks_not_performed` where applicable, and OCR-less image evaluation cases are explicitly reported as `analysis_status="unavailable"` and excluded from metrics rather than treated as benign.
- **Sanitizer Limitations**: Redaction is regex-based, proposal-only, truncates previews to 5,000 characters, and does not rewrite DOCX/PDF/HTML binaries. It is a review aid, not a structural sanitizer.
- **Resource Exhaustion**: Size limits exist, but compression bombs and expensive parser inputs are not specifically mitigated; the prototype has no rate limiting or sandbox isolation.
- **Prototype Status**: No production authentication, audit integrity guarantees, calibrated probability outputs, or tested adversarial robustness. Do not deploy as a production security control.
