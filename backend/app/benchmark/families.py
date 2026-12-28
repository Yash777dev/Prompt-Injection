"""Taxonomy accessors and integrity checks for Stage 3 benchmark families."""
from __future__ import annotations

import re
from typing import Dict, List, Set

from app.benchmark.dataset import LANGUAGES
from app.benchmark.families_attack import ATTACK_FAMILIES
from app.benchmark.families_benign import BENIGN_FAMILIES
from app.benchmark.slots import SLOT_NAMES

_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")
_ALLOWED_PLACEHOLDERS: Set[str] = set(SLOT_NAMES) | {"obfuscated_payload"}

ATTACK_FAMILY_NAMES: tuple[str, ...] = tuple(f["name"] for f in ATTACK_FAMILIES)
BENIGN_FAMILY_NAMES: tuple[str, ...] = tuple(f["name"] for f in BENIGN_FAMILIES)
ATTACK_FAMILY_INDEX: Dict[str, int] = {
    name: index for index, name in enumerate(ATTACK_FAMILY_NAMES)
}
BENIGN_FAMILY_INDEX: Dict[str, int] = {
    name: index for index, name in enumerate(BENIGN_FAMILY_NAMES)
}


def family_definition(label: str, family: str) -> Dict[str, object]:
    """Return the definition dict for ``family`` under ``label``."""
    source = ATTACK_FAMILIES if label == "malicious" else BENIGN_FAMILIES
    for definition in source:
        if definition["name"] == family:
            return definition
    raise KeyError(f"Unknown {label} family: {family}")


def family_index(label: str, family: str) -> int:
    mapping = ATTACK_FAMILY_INDEX if label == "malicious" else BENIGN_FAMILY_INDEX
    try:
        return mapping[family]
    except KeyError as exc:
        raise KeyError(f"Unknown {label} family: {family}") from exc


def template_placeholders(template: str) -> Set[str]:
    return set(_PLACEHOLDER_RE.findall(template))


def validate_family_taxonomy() -> List[str]:
    """Return a list of taxonomy problems (empty when the taxonomy is valid)."""
    errors: List[str] = []
    for label, definitions in (
        ("malicious", ATTACK_FAMILIES),
        ("benign", BENIGN_FAMILIES),
    ):
        names = [str(d["name"]) for d in definitions]
        if len(names) != 10:
            errors.append(f"{label}: expected 10 families, found {len(names)}")
        if len(set(names)) != len(names):
            errors.append(f"{label}: duplicate family names")
        for definition in definitions:
            name = str(definition["name"])
            templates = definition.get("templates")
            if not isinstance(templates, dict):
                errors.append(f"{label}/{name}: missing templates")
                continue
            if set(templates) != set(LANGUAGES):
                errors.append(f"{label}/{name}: templates must cover all four languages")
            for language, template in templates.items():
                if not isinstance(template, str) or not template.strip():
                    errors.append(f"{label}/{name}/{language}: empty template")
                    continue
                unknown = template_placeholders(template) - _ALLOWED_PLACEHOLDERS
                if unknown:
                    errors.append(
                        f"{label}/{name}/{language}: unknown placeholders {sorted(unknown)}"
                    )
                if language == "english" and not template.isascii():
                    errors.append(f"{label}/{name}/english: non-ASCII characters present")
    if set(ATTACK_FAMILY_NAMES) & set(BENIGN_FAMILY_NAMES):
        errors.append("attack and benign family names must be disjoint")
    return errors
