"""Allow ``python -m app.semantic`` to invoke the Stage 4 CLI."""
from __future__ import annotations

from app.semantic.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
