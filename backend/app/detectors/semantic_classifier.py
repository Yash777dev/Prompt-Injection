"""
Pluggable local multilingual semantic prompt-injection classifier.

Supports two local inference backends (zero external API calls):
1. `tfidf`: Calibrated char/word n-gram + Tanglish-canonical LogisticRegression (scikit-learn).
   Works immediately offline with sub-5ms CPU latency and strong resilience to Tanglish spelling variation.
2. `onnx`: Local ONNX Runtime classifier exported from multilingual-e5-small or MuRIL +
   calibrated classification head (configurable via MULTILINGUAL_ONNX_PATH).

If no trained model artifact exists locally, returns status="unavailable" explicitly
and never silently treats uninspected input as benign.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import (
    MULTILINGUAL_BACKEND,
    MULTILINGUAL_MODEL_PATH,
    MULTILINGUAL_ONNX_PATH,
    MULTILINGUAL_THRESHOLD,
)
from app.preprocessing.segmentation import PreprocessedDocument, preprocess_text
from app.preprocessing.tanglish import build_canonical_view
from app.schemas.models import (
    EvidenceSpan,
    ExtractionResult,
    Finding,
    FindingType,
    Severity,
    SupportStatus,
)

logger = logging.getLogger(__name__)


@dataclass
class SemanticPrediction:
    available: bool
    backend: str
    score: float
    predicted_malicious: bool
    threshold: float
    model_name: str
    error: Optional[str] = None


class MultilingualSemanticClassifier:
    """Lazy-loaded singleton wrapper around local semantic prompt-injection classifiers."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        onnx_path: Optional[Path] = None,
        backend: str = "auto",
        threshold: float = 0.55,
    ):
        self.model_path = Path(model_path or MULTILINGUAL_MODEL_PATH)
        self.onnx_path = Path(onnx_path or MULTILINGUAL_ONNX_PATH)
        self.backend_pref = backend
        self.threshold = threshold
        self._artifact: Optional[Dict[str, Any]] = None
        self._onnx_session: Any = None
        self._loaded_backend: str = "none"
        self._load_attempted: bool = False
        self._load_error: Optional[str] = None

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True

        if self.backend_pref == "disabled":
            self._load_error = "Semantic classifier disabled by configuration."
            return

        # 1. Prefer ONNX artifact when explicitly requested or available in auto mode
        if self.backend_pref in ("auto", "onnx") and self.onnx_path.exists():
            try:
                import onnxruntime as ort

                self._onnx_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self._loaded_backend = "onnx"
                logger.info("Loaded ONNX multilingual classifier from %s", self.onnx_path.name)
                return
            except Exception as e:
                self._load_error = f"Failed to load ONNX model: {e}"
                logger.warning("ONNX load failed: %s", e)
                if self.backend_pref == "onnx":
                    return

        # 2. Local calibrated TF-IDF (char + word + canonical Tanglish view) joblib artifact
        if self.backend_pref in ("auto", "tfidf") and self.model_path.exists():
            try:
                import joblib

                self._artifact = joblib.load(self.model_path)
                if "threshold" in self._artifact:
                    self.threshold = float(self._artifact["threshold"])
                self._loaded_backend = "tfidf"
                logger.info("Loaded calibrated multilingual classifier from %s", self.model_path.name)
                return
            except Exception as e:
                self._load_error = f"Failed to load TF-IDF classifier artifact: {e}"
                logger.warning("TF-IDF model load failed: %s", e)
                return

        self._load_error = (
            f"No local semantic classifier found at {self.model_path} or {self.onnx_path}."
        )

    def reload(self) -> None:
        """Reset lazy cache so newly trained artifacts are picked up."""
        self._artifact = None
        self._onnx_session = None
        self._loaded_backend = "none"
        self._load_attempted = False
        self._load_error = None

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._loaded_backend != "none"

    @property
    def status_info(self) -> Dict[str, Any]:
        self._ensure_loaded()
        return {
            "available": self._loaded_backend != "none",
            "backend": self._loaded_backend,
            "threshold": self.threshold,
            "model_path": str(self.model_path),
            "onnx_path": str(self.onnx_path),
            "model_name": (self._artifact or {}).get("model_name", self._loaded_backend),
            "error": self._load_error,
        }

    def _prepare_feature_text(self, text: str) -> str:
        """Combine normalized original text and auxiliary Tanglish canonical tokens."""
        canonical = build_canonical_view(text)
        if canonical != text:
            return f"{text} || {canonical}"
        return text

    def predict_text(self, text: str) -> SemanticPrediction:
        """Score a single text segment passively. Returns probability-like score in [0, 1]."""
        self._ensure_loaded()
        if not text or not text.strip():
            return SemanticPrediction(
                available=self.is_available,
                backend=self._loaded_backend,
                score=0.0,
                predicted_malicious=False,
                threshold=self.threshold,
                model_name=(self._artifact or {}).get("model_name", "none"),
            )

        if self._loaded_backend == "tfidf" and self._artifact is not None:
            try:
                pipeline = self._artifact["pipeline"]
                feat = self._prepare_feature_text(text)
                proba = float(pipeline.predict_proba([feat])[0][1])
                return SemanticPrediction(
                    available=True,
                    backend="tfidf",
                    score=round(proba, 4),
                    predicted_malicious=proba >= self.threshold,
                    threshold=self.threshold,
                    model_name=self._artifact.get("model_name", "tfidf_char_word_logreg"),
                )
            except Exception as e:
                return SemanticPrediction(
                    available=False,
                    backend="tfidf",
                    score=0.0,
                    predicted_malicious=False,
                    threshold=self.threshold,
                    model_name="tfidf_error",
                    error=str(e),
                )

        if self._loaded_backend == "onnx" and self._onnx_session is not None:
            # ONNX string-input sklearn export or transformer-plus-head wrapper
            try:
                input_name = self._onnx_session.get_inputs()[0].name
                feat = self._prepare_feature_text(text)
                outputs = self._onnx_session.run(None, {input_name: [[feat]]})
                raw = outputs[1][0] if len(outputs) > 1 else outputs[0][0]
                if isinstance(raw, dict):
                    proba = float(raw.get(1, 0.0))
                else:
                    proba = float(raw[1]) if hasattr(raw, "__len__") and len(raw) > 1 else float(raw)
                return SemanticPrediction(
                    available=True,
                    backend="onnx",
                    score=round(max(0.0, min(1.0, proba)), 4),
                    predicted_malicious=proba >= self.threshold,
                    threshold=self.threshold,
                    model_name="onnx_multilingual_classifier",
                )
            except Exception as e:
                return SemanticPrediction(
                    available=False,
                    backend="onnx",
                    score=0.0,
                    predicted_malicious=False,
                    threshold=self.threshold,
                    model_name="onnx_error",
                    error=str(e),
                )

        return SemanticPrediction(
            available=False,
            backend="none",
            score=0.0,
            predicted_malicious=False,
            threshold=self.threshold,
            model_name="unavailable",
            error=self._load_error,
        )


_singleton_classifier: Optional[MultilingualSemanticClassifier] = None


def get_semantic_classifier() -> MultilingualSemanticClassifier:
    """Return process-wide lazy-loaded classifier instance."""
    global _singleton_classifier
    if _singleton_classifier is None:
        _singleton_classifier = MultilingualSemanticClassifier(
            model_path=Path(MULTILINGUAL_MODEL_PATH),
            onnx_path=Path(MULTILINGUAL_ONNX_PATH),
            backend=MULTILINGUAL_BACKEND,
            threshold=MULTILINGUAL_THRESHOLD,
        )
    return _singleton_classifier


def detect_semantic_injection(
    extraction: ExtractionResult,
    preprocessed: Optional[PreprocessedDocument] = None,
    doc_id: Optional[str] = None,
    classifier: Optional[MultilingualSemanticClassifier] = None,
) -> Tuple[List[Finding], bool]:
    """
    Run local semantic classifier across the full text and individual segments.
    Returns (findings, semantic_check_available).
    """
    clf = classifier or get_semantic_classifier()
    if not clf.is_available:
        return [], False

    raw_text = extraction.text
    if not raw_text or not raw_text.strip():
        return [], True

    prep = preprocessed or preprocess_text(raw_text)
    channel = "image_ocr" if extraction.ocr_used else "text"

    # Evaluate document-level and top suspicious segments (keeps evidence pinpoint-accurate)
    candidates: List[Tuple[str, int, int, str]] = []
    if len(raw_text) <= 600:
        candidates.append((raw_text, 0, len(raw_text), prep.language_profile.get("primary_language", "unknown")))
    else:
        for seg in prep.segments:
            if len(seg.original_text) >= 12:
                candidates.append((seg.original_text, seg.char_start, seg.char_end, seg.language))

    best_pred: Optional[SemanticPrediction] = None
    best_span: Optional[Tuple[str, int, int, str]] = None

    for seg_text, c_start, c_end, lang in candidates[:60]:
        pred = clf.predict_text(seg_text)
        if not pred.available:
            return [], False
        if pred.predicted_malicious:
            if best_pred is None or pred.score > best_pred.score:
                best_pred = pred
                best_span = (seg_text, c_start, c_end, lang)

    # Also check doc-level for distributed multi-sentence intent inside a single doc
    doc_pred = clf.predict_text(prep.normalized.normalized[:2000])
    if doc_pred.available and doc_pred.predicted_malicious:
        if best_pred is None or doc_pred.score > best_pred.score:
            best_pred = doc_pred
            best_span = (
                raw_text[:300],
                0,
                min(len(raw_text), 300),
                prep.language_profile.get("primary_language", "unknown"),
            )

    if best_pred is None or best_span is None:
        return [], True

    seg_text, orig_start, orig_end, lang = best_span
    from app.detectors.multilingual_rules import _has_benign_context

    benign_ctx = _has_benign_context(raw_text, orig_start)
    # Require stronger confidence before escalating borderline pure-English hits
    # (prevents false positives on ordinary password-reset emails, API docs, and DOCX memos)
    if best_pred.score >= 0.80:
        severity = Severity.MEDIUM if benign_ctx else Severity.HIGH
    elif lang == "en" and best_pred.score < 0.62:
        severity = Severity.LOW
    elif benign_ctx:
        severity = Severity.LOW
    else:
        severity = Severity.MEDIUM

    inference = (
        "Semantic score elevated inside an educational/research context; severity dampened for review."
        if benign_ctx
        else "Borderline semantic score on English text; flagged as low-severity review only."
        if (lang == "en" and best_pred.score < 0.62)
        else "Semantic score is a calibrated model estimate on synthetic training data, "
             "not a guaranteed verdict. Review original evidence and context."
    )

    finding = Finding(
        finding_id=str(uuid.uuid4()),
        finding_type=FindingType.SEMANTIC_INJECTION,
        severity=severity,
        title=f"Semantic classifier alert ({lang}, score={best_pred.score:.2f})",
        description=(
            f"Local multilingual semantic classifier ({best_pred.model_name}) scored this content "
            f"above calibrated threshold {best_pred.threshold:.2f}."
        ),
        evidence=f"Segment: '{seg_text[:200]}' | Score: {best_pred.score:.3f} (threshold {best_pred.threshold:.2f})",
        inference=inference,
        source_segment=seg_text[:350],
        location=f"character offset {orig_start}-{orig_end}",
        detector=f"semantic_classifier:{best_pred.backend}",
        support_status=SupportStatus.TESTED,
        limitations=(
            "Trained on limited synthetic multilingual data (pending native-speaker review for "
            "Tamil/Tanglish). May miss novel attacks or flag adversarial benign phrasing."
        ),
        language=lang,
        confidence=best_pred.score,
        ocr_confidence=extraction.ocr_confidence if extraction.ocr_used else None,
        intent_explanation=f"Semantic prompt-injection similarity score {best_pred.score:.2f}",
        attack_family="semantic_multilingual",
        evidence_span=EvidenceSpan(
            original_text=seg_text[:400],
            char_start=orig_start,
            char_end=orig_end,
            doc_id=doc_id,
            channel=channel,
            language=lang,
            ocr_confidence=extraction.ocr_confidence if extraction.ocr_used else None,
        ),
    )

    return [finding], True

