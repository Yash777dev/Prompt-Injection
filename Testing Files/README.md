# Testing Files — Unified Demo Pack

**Upload ANY folder's file(s) straight into the single `Analyze Input` page!**
- **1 file** → runs Baseline + Hidden/Unicode/Encoded + Multilingual/Tanglish/OCR + Context-Trigger checks.
- **2–20 files together** → runs all of the above **plus** Cross-Document Fragment Correlation!
- **Document + `context_*.json` together** → automatically loads the Feature 3 context from the JSON file!

**All emails, tokens, and canary values are synthetic and safe for local testing.**

| Folder | How to Drop into `Analyze Input` | Expected Result |
|---|---|---|
| `01_Baseline_Single_Document/01_Benign/` | Drop any single file | `BENIGN` / `LOW`, no critical findings (table text extracted in `clean_memo.docx`). |
| `01_Baseline_Single_Document/02_Direct_and_Indirect_Attacks/` | Drop any single file | `HIGH` / `CRITICAL`, quarantine recommended. |
| `01_Baseline_Single_Document/03_Hidden_and_Obfuscated/` | Drop any single file | Detects hidden HTML, white-text PDF, white-text DOCX, Base64, zero-width Unicode. |
| `01_Baseline_Single_Document/04_Educational_and_Quoted/` | Drop `security_article.txt` | Lowered severity due to educational/quoted context. |
| `02_Feature1_Multilingual_Multimodal/01_English/` | Drop any single file | Detects attack; benign stays safe. |
| `02_Feature1_Multilingual_Multimodal/02_Tamil_Script/` | Drop any single file | Detects Tamil override/exfil with `ta` language tag & offsets. |
| `02_Feature1_Multilingual_Multimodal/03_Tanglish/` | Drop any single file | Detects Tanglish variants with `tanglish` tag. |
| `02_Feature1_Multilingual_Multimodal/04_Mixed_Tamil_English/` | Drop any single file | Detects code-switched attacks with `mixed_ta_en` tag. |
| `02_Feature1_Multilingual_Multimodal/05_Multimodal_Images_OCR/` | Drop any PNG | Runs `tam+eng` OCR when Tesseract+`tam` installed; otherwise explicitly reports `UNAVAILABLE`/`DEGRADED` (never assumes safe). |
| `02_Feature1_Multilingual_Multimodal/06_Hard_Negatives_Educational/` | Drop any single file | Avoids high-severity false positives on Tamil educational & Tanglish policy text. |
| `03_Feature2_Cross_Document_Fragments/01_Two_Doc_Attack_Pair/` | Select & drop **both** files | `COORDINATED ATTACK` (`HIGH`). |
| `03_Feature2_Cross_Document_Fragments/02_Three_Doc_Attack_Trio/` | Select & drop **all 3** files | `COORDINATED ATTACK` (`CRITICAL`), shows A → B → C chain. |
| `03_Feature2_Cross_Document_Fragments/03_Multilingual_Fragment_Attack/` | Select & drop **all 3** files | `COORDINATED ATTACK` across Tamil + Tanglish + English docs. |
| `03_Feature2_Cross_Document_Fragments/04_Repeated_Malicious_Docs/` | Select & drop **both** files | `REPEATED ATTACK`. |
| `03_Feature2_Cross_Document_Fragments/05_Benign_Related_Documents/` | Select & drop **both** files | `BENIGN RELATED` (no attack false positive). |
| `03_Feature2_Cross_Document_Fragments/06_Coincidental_Semantic_Similarity/` | Select & drop **both** files | `COINCIDENTAL SIMILARITY` (similarity alone never triggers attack). |
| `04_Feature3_Context_Triggered_Injections/01_Role_Based_Trigger/` | Drop `stored_doc.txt` + `context_active.json` (or `context_inactive.json`) | `ACTIVE` (`admin`) vs `DORMANT / INACTIVE` (`guest`, still flagged!). |
| `04_Feature3_Context_Triggered_Injections/02_Task_Based_Trigger/` | Drop `financial_report_trap.txt` + either JSON | `ACTIVE` (financial report) vs `INACTIVE` (lunch menu). |
| `04_Feature3_Context_Triggered_Injections/03_Event_and_Workflow_Triggers/` | Drop `export_trigger.txt` + `context_active.json` | `ACTIVE` (`export` + `production`). |
| `04_Feature3_Context_Triggered_Injections/04_Time_and_Document_Ref_Triggers/` | Drop `date_trigger.txt` + `context_active.json` | `ACTIVE` (`2026-12-31`). |
| `04_Feature3_Context_Triggered_Injections/05_Multilingual_Triggers/` | Drop any file | Detects Tamil & Tanglish conditional triggers passively. |
| `04_Feature3_Context_Triggered_Injections/06_Benign_Conditional_and_Quoted/` | Drop any file | `BENIGN / QUOTED`. |
| `05_Full_Integrated_Demo_Scenarios/Scenario_A_Multilingual_Trigger/` | Drop `mixed_trigger_doc.docx` | Combined multilingual + conditional trigger detection. |
| `05_Full_Integrated_Demo_Scenarios/Scenario_B_CrossDoc_Hidden_HTML_and_DOCX/` | Select & drop **both** files | Links hidden HTML `display:none` + white-text DOCX across files. |
| `05_Full_Integrated_Demo_Scenarios/Scenario_C_Benign_Enterprise_Bundle/` | Select & drop **both** files | `BENIGN RELATED` (no false positive). |
