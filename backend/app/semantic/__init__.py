"""Stage 4 multilingual semantic prompt-injection model training and evaluation.

This package is intentionally offline and separate from the API request path.
It trains an L2-regularized logistic regression classifier on frozen
``intfloat/multilingual-e5-small`` ONNX embeddings using only the Stage 3
core-text training split, calibrates globally on the core-text validation
split, freezes a reproducibility manifest, and only then permits one final
evaluation on the sealed core-text test split.
"""
from __future__ import annotations

__all__ = ["__version__"]

__version__ = "stage4-semantic-train-eval-v1"
