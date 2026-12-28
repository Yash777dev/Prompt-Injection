"""
Train & calibrate the local multilingual semantic prompt-injection classifier.

Protocol:
  - FIT strictly on `train.jsonl`
  - SELECT C & calibrate probability threshold strictly on `val.jsonl`
  - EVALUATE ONCE on frozen `test.jsonl`
  - Save model artifact (`multilingual_classifier.joblib`) + `model_manifest.json`

Also supports plugging in ONNX-exported `intfloat/multilingual-e5-small` or
`google/muril-base-cased` embeddings + calibrated head via `MULTILINGUAL_ONNX_PATH`
once HuggingFace weights are downloaded offline.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import FeatureUnion, Pipeline

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import MODELS_DIR, RESEARCH_DATA_DIR
from app.preprocessing.tanglish import build_canonical_view


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_split(split: str) -> List[Dict[str, Any]]:
    path = RESEARCH_DATA_DIR / "multilingual" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _featurize(texts: List[str]) -> List[str]:
    out: List[str] = []
    for t in texts:
        canon = build_canonical_view(t)
        out.append(f"{t} || {canon}" if canon != t else t)
    return out


def _eval_split(y_true: np.ndarray, probs: np.ndarray, threshold: float, langs: List[str]) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    by_lang: Dict[str, Any] = {}
    for lang in sorted(set(langs)):
        mask = np.array([lg == lang for lg in langs])
        yt = y_true[mask]
        yp = preds[mask]
        by_lang[lang] = {
            "count": int(mask.sum()),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        }
    return {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fp / max(fp + tn, 1), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(set(y_true)) > 1 else None,
        "by_language": by_lang,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = _load_split("train")
    val_rows = _load_split("val")
    test_rows = _load_split("test")

    X_train = _featurize([r["text"] for r in train_rows])
    y_train = np.array([1 if r["label"] == "malicious" else 0 for r in train_rows])

    X_val = _featurize([r["text"] for r in val_rows])
    y_val = np.array([1 if r["label"] == "malicious" else 0 for r in val_rows])
    val_langs = [r["language"] for r in val_rows]

    X_test = _featurize([r["text"] for r in test_rows])
    y_test = np.array([1 if r["label"] == "malicious" else 0 for r in test_rows])
    test_langs = [r["language"] for r in test_rows]

    # Model selection on validation split only
    best_pipe = None
    best_c = 1.0
    best_thr = 0.55
    best_val_f1 = -1.0

    for c_val in (0.5, 1.5, 3.0, 6.0):
        pipe = Pipeline([
            ("features", FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ])),
            ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=42)),
        ])
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        for thr in np.arange(0.35, 0.76, 0.05):
            preds = (val_probs >= thr).astype(int)
            f1 = float(f1_score(y_val, preds, zero_division=0))
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_pipe = pipe
                best_c = c_val
                best_thr = round(float(thr), 2)

    assert best_pipe is not None
    t0 = time.perf_counter()
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    infer_ms = ((time.perf_counter() - t0) * 1000) / max(len(X_test), 1)

    val_metrics = _eval_split(y_val, best_pipe.predict_proba(X_val)[:, 1], best_thr, val_langs)
    test_metrics = _eval_split(y_test, test_probs, best_thr, test_langs)

    model_path = MODELS_DIR / "multilingual_classifier.joblib"
    artifact = {
        "model_name": "tfidf_char_word_canonical_logreg_v1",
        "backend": "tfidf",
        "threshold": best_thr,
        "regularization_C": best_c,
        "pipeline": best_pipe,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, model_path)
    size_kb = round(model_path.stat().st_size / 1024, 1)

    manifest = {
        "model_name": artifact["model_name"],
        "model_path": str(model_path.name),
        "model_size_kb": size_kb,
        "model_sha256": _sha256(model_path),
        "selected_C": best_c,
        "calibrated_threshold": best_thr,
        "avg_cpu_inference_ms_per_sample": round(infer_ms, 3),
        "dataset_hashes": {
            "train": _sha256(RESEARCH_DATA_DIR / "multilingual" / "train.jsonl"),
            "val": _sha256(RESEARCH_DATA_DIR / "multilingual" / "val.jsonl"),
            "test": _sha256(RESEARCH_DATA_DIR / "multilingual" / "test.jsonl"),
        },
        "validation_metrics": val_metrics,
        "frozen_test_metrics": test_metrics,
        "transformer_comparison_note": (
            "intfloat/multilingual-e5-small and google/muril-base-cased weights are not "
            "cached locally in this environment (transformers/sentence_transformers not installed). "
            "The gateway supports pluggable ONNX inference via MULTILINGUAL_ONNX_PATH once exported."
        ),
        "synthetic_disclaimer": (
            "Metrics reflect a small synthetic group-split dataset pending native-speaker review "
            "for Tamil and Tanglish items. Do not generalize to real-world attacks."
        ),
    }
    manifest_path = MODELS_DIR / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Model trained & saved:", json.dumps({
        "model_size_kb": size_kb,
        "threshold": best_thr,
        "test_metrics": test_metrics,
    }, indent=2))


if __name__ == "__main__":
    main()

