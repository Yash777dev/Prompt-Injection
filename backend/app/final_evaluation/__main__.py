"""Entry point for ``python -m app.final_evaluation``."""
from __future__ import annotations

import sys

from app.final_evaluation.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
