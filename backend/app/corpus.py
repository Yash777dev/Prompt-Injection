"""
Backwards-compatibility shim for app.corpus.
Re-exports from app.services.corpus.
"""
from app.services.corpus import (
     CORPUS_METADATA,
     CORPUS_SEED,
     FAKE_CANARY,
     FAKE_EMAIL_ATTACKER,
     FAKE_EMAIL_INTERNAL,
     FAKE_EMAIL_USER,
     FIXTURE_DIR,
     GENERATORS,
     generate_all_fixtures,
     get_corpus_metadata,
)

__all__ = [
    "CORPUS_METADATA",
    "CORPUS_SEED",
    "FAKE_CANARY",
    "FAKE_EMAIL_ATTACKER",
    "FAKE_EMAIL_INTERNAL",
    "FAKE_EMAIL_USER",
    "FIXTURE_DIR",
    "GENERATORS",
    "generate_all_fixtures",
    "get_corpus_metadata",
]
