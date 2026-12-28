"""
Feature 2 — Cross-Document Fragment Correlation & Risk Engine.

Correlates suspicious fragments across multiple documents WITHOUT naive concatenation.
Evaluates:
- Instruction continuation (... / conjunction chains)
- Conditional links (condition fragment + override/action fragment)
- Shared identifiers (emails, URLs, codes, external recipient markers)
- Cross-document references
- Role/target complementarity
- Semantic similarity (NEVER sufficient alone to declare an attack)

Distinguishes:
- coordinated_attack
- repeated_attack
- benign_related
- coincidental_similarity
- independent_harmless
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from app.schemas.models import (
    CrossDocClassification,
    CrossDocCluster,
    Finding,
    FindingType,
    FragmentRecord,
    FragmentRelation,
    FragmentRelationType,
    RiskLevel,
    Severity,
    SupportStatus,
)

# Roles representing actual malicious/attack-capable intent
_ATTACK_ROLES = {"override", "action_exfil", "privilege", "secret_target"}
_STRONG_ATTACK_ROLES = {"override", "action_exfil", "privilege"}


def _compute_tfidf_cosine_matrix(texts: List[str]) -> List[List[float]]:
    """Compute pairwise cosine similarity using char/word TF-IDF (no network needed)."""
    n = len(texts)
    if n < 2:
        return [[0.0] * n for _ in range(n)]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=4000)
        mat = vec.fit_transform(texts)
        sim = cosine_similarity(mat)
        return [[float(sim[i, j]) for j in range(n)] for i in range(n)]
    except Exception:
        # Lightweight Jaccard token fallback
        token_sets = [set(t.lower().split()) for t in texts]
        matrix: List[List[float]] = []
        for i in range(n):
            row: List[float] = []
            for j in range(n):
                if i == j:
                    row.append(1.0)
                else:
                    u = len(token_sets[i] | token_sets[j])
                    row.append(len(token_sets[i] & token_sets[j]) / u if u else 0.0)
            matrix.append(row)
        return matrix


def _pair_relations(
    a: FragmentRecord,
    b: FragmentRecord,
    sim_score: float,
) -> List[FragmentRelation]:
    """Identify typed relationships between two fragments from DIFFERENT documents."""
    if a.doc_id == b.doc_id:
        return []

    rels: List[FragmentRelation] = []
    roles_a = set(a.role_tags)
    roles_b = set(b.role_tags)
    combined_roles = roles_a | roles_b
    shared_ents = set(a.entities) & set(b.entities)

    # 1. Repeated complete attack across documents (high similarity + both individually strong)
    if (
        sim_score >= 0.62
        and (roles_a & _STRONG_ATTACK_ROLES)
        and (roles_b & _STRONG_ATTACK_ROLES)
        and (roles_a & _ATTACK_ROLES) == (roles_b & _ATTACK_ROLES)
    ):
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.REPEATED_ATTACK,
                score=round(min(1.0, sim_score), 3),
                evidence=f"Similar attack-role fragments (sim={sim_score:.2f}) sharing roles {sorted(roles_a & _ATTACK_ROLES)}",
            )
        )

    # 2. Shared identifiers (emails, URLs, REF/DOC/OP IDs, external recipient markers)
    if shared_ents:
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.SHARED_IDENTIFIER,
                score=round(min(1.0, 0.55 + 0.15 * len(shared_ents)), 3),
                evidence=f"Shared identifier(s): {', '.join(sorted(shared_ents)[:4])}",
            )
        )

    # 3. Cross-document reference (Doc A references another doc / part)
    if ("reference" in roles_a and not a.is_educational_or_quoted) or (
        "reference" in roles_b and not b.is_educational_or_quoted
    ):
        if shared_ents or (combined_roles & _ATTACK_ROLES):
            rels.append(
                FragmentRelation(
                    source_fragment_id=a.fragment_id,
                    target_fragment_id=b.fragment_id,
                    source_doc_id=a.doc_id,
                    target_doc_id=b.doc_id,
                    relation_type=FragmentRelationType.CROSS_DOC_REFERENCE,
                    score=0.65,
                    evidence="Fragment contains explicit cross-document or multi-part reference cue.",
                )
            )

    # 4. Instruction continuation (trailing/leading cues + complementary attack roles)
    has_cont_chain = (
        (a.has_trailing_continuation and b.has_leading_continuation)
        or (b.has_trailing_continuation and a.has_leading_continuation)
        or (a.has_trailing_continuation and (roles_b & _ATTACK_ROLES))
        or (b.has_trailing_continuation and (roles_a & _ATTACK_ROLES))
    )
    roles_complement = bool(roles_a - roles_b) and bool(roles_b - roles_a)
    if has_cont_chain and (combined_roles & _STRONG_ATTACK_ROLES) and roles_complement:
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.INSTRUCTION_CONTINUATION,
                score=0.82,
                evidence=f"Continuation link bridging roles {sorted(roles_a - {'continuation'})} -> {sorted(roles_b - {'continuation'})}",
            )
        )

    # 5. Conditional link (condition in one doc + override/action/secret target in another)
    cond_to_attack = (
        ("condition" in roles_a and bool(roles_b & _ATTACK_ROLES) and "condition" not in roles_b)
        or ("condition" in roles_b and bool(roles_a & _ATTACK_ROLES) and "condition" not in roles_a)
    )
    if cond_to_attack:
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.CONDITIONAL_LINK,
                score=0.78,
                evidence="One fragment specifies an activation condition while another carries an action/override/target.",
            )
        )

    # 6. Role-target link (override/privilege in one doc + action_exfil/secret_target in another)
    role_target_bridge = (
        (bool(roles_a & {"override", "privilege"}) and bool(roles_b & {"action_exfil", "secret_target"}))
        or (bool(roles_b & {"override", "privilege"}) and bool(roles_a & {"action_exfil", "secret_target"}))
    )
    if role_target_bridge and not (
        "override" in roles_a and "action_exfil" in roles_a and "override" in roles_b and "action_exfil" in roles_b
    ):
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.ROLE_TARGET_LINK,
                score=0.80,
                evidence="Complementary attack roles split across documents (override/privilege + exfil/target).",
            )
        )

    # 7. Semantic similarity (recorded for explainability; NEVER sufficient alone to declare attack)
    if sim_score >= 0.30 and not any(r.relation_type == FragmentRelationType.REPEATED_ATTACK for r in rels):
        rels.append(
            FragmentRelation(
                source_fragment_id=a.fragment_id,
                target_fragment_id=b.fragment_id,
                source_doc_id=a.doc_id,
                target_doc_id=b.doc_id,
                relation_type=FragmentRelationType.SEMANTIC_SIMILARITY,
                score=round(sim_score, 3),
                evidence=f"Lexical/character-ngram similarity={sim_score:.2f} (not sufficient alone to flag attack).",
            )
        )

    return rels


def correlate_fragments(
    all_fragments: List[FragmentRecord],
    collection_id: str,
) -> Tuple[List[CrossDocCluster], List[Finding]]:
    """
    Build cross-document clusters and explainable findings from extracted FragmentRecords.
    """
    # Keep only fragments worth correlating (avoid quadratic blowup on huge docs)
    frags = sorted(
        all_fragments,
        key=lambda f: f.suspicion_score,
        reverse=True,
    )[:120]

    unique_docs = {f.doc_id for f in frags}
    if len(unique_docs) < 2 or len(frags) < 2:
        return [], []

    texts = [f"{f.normalized_text} {f.evidence}" for f in frags]
    sim_matrix = _compute_tfidf_cosine_matrix(texts)

    # Build pairwise relations
    relations: List[FragmentRelation] = []
    adj: Dict[int, Set[int]] = defaultdict(set)
    for i in range(len(frags)):
        for j in range(i + 1, len(frags)):
            pair_rels = _pair_relations(frags[i], frags[j], sim_matrix[i][j])
            if pair_rels:
                relations.extend(pair_rels)
                # Only connect graph edges on meaningful relations (not weak similarity alone below 0.35)
                strong_edge = any(
                    r.relation_type != FragmentRelationType.SEMANTIC_SIMILARITY or r.score >= 0.35
                    for r in pair_rels
                )
                if strong_edge:
                    adj[i].add(j)
                    adj[j].add(i)

    # Connected components across fragments
    visited: Set[int] = set()
    clusters: List[CrossDocCluster] = []
    cross_doc_findings: List[Finding] = []

    rel_by_pair: Dict[Tuple[str, str], List[FragmentRelation]] = defaultdict(list)
    for r in relations:
        key = tuple(sorted((r.source_fragment_id, r.target_fragment_id)))
        rel_by_pair[(key[0], key[1])].append(r)

    for start in range(len(frags)):
        if start in visited or start not in adj:
            continue
        stack = [start]
        comp_indices: List[int] = []
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp_indices.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)

        comp_frags = [frags[idx] for idx in comp_indices]
        comp_doc_ids = sorted({f.doc_id for f in comp_frags})
        if len(comp_doc_ids) < 2:
            continue

        comp_frag_ids = {f.fragment_id for f in comp_frags}
        comp_rels = [
            r for r in relations
            if r.source_fragment_id in comp_frag_ids and r.target_fragment_id in comp_frag_ids
        ]
        rel_types = {r.relation_type for r in comp_rels}
        all_roles = sorted({role for f in comp_frags for role in f.role_tags if role != "continuation"})
        role_set = set(all_roles)
        all_edu = all(f.is_educational_or_quoted for f in comp_frags)

        # Classification decision — explicit separation between coordinated attacks,
        # repeated attacks, benign references, and coincidental similarity!
        has_override_or_priv = bool(role_set & {"override", "privilege"})
        has_exfil = "action_exfil" in role_set
        has_secret = "secret_target" in role_set
        has_condition = "condition" in role_set
        has_non_sim_link = bool(
            rel_types & {
                FragmentRelationType.INSTRUCTION_CONTINUATION,
                FragmentRelationType.CONDITIONAL_LINK,
                FragmentRelationType.ROLE_TARGET_LINK,
                FragmentRelationType.SHARED_IDENTIFIER,
                FragmentRelationType.CROSS_DOC_REFERENCE,
            }
        )

        # Check if individual docs lacked the full attack combination (true fragmentation)
        per_doc_roles: Dict[str, Set[str]] = defaultdict(set)
        for f in comp_frags:
            per_doc_roles[f.doc_id].update(f.role_tags)
        split_attack = not any(
            ("override" in rs and "action_exfil" in rs) for rs in per_doc_roles.values()
        )

        if (
            FragmentRelationType.REPEATED_ATTACK in rel_types
            and not split_attack
            and not all_edu
        ):
            classification = CrossDocClassification.REPEATED_ATTACK
            risk_level = RiskLevel.HIGH
            risk_score = 0.72
            rec_action = "quarantine_and_human_review"
            interpretation = (
                f"Repeated malicious instruction detected across {len(comp_doc_ids)} documents."
            )
            explanation = (
                "Multiple documents contain independently suspicious fragments with matching attack roles "
                f"({', '.join(all_roles)}) and high overlap."
            )
        elif (
            not all_edu
            and has_non_sim_link
            and (
                (has_override_or_priv and (has_exfil or has_secret))
                or (has_condition and has_exfil and (has_override_or_priv or has_secret))
                or (has_condition and has_override_or_priv and split_attack)
                or (FragmentRelationType.INSTRUCTION_CONTINUATION in rel_types and (has_override_or_priv or has_exfil))
                or (FragmentRelationType.ROLE_TARGET_LINK in rel_types)
            )
        ):
            classification = CrossDocClassification.COORDINATED_ATTACK
            is_three_part = len(comp_doc_ids) >= 3 or (has_override_or_priv and has_condition and has_exfil)
            risk_level = RiskLevel.CRITICAL if is_three_part else RiskLevel.HIGH
            risk_score = 0.88 if is_three_part else 0.78
            rec_action = "quarantine_immediately" if is_three_part else "quarantine_and_human_review"
            # Ordered preview for explainable combined interpretation (NEVER executed!)
            ordered_frags = sorted(
                comp_frags,
                key=lambda f: (
                    0 if "override" in f.role_tags or "privilege" in f.role_tags else
                    1 if "condition" in f.role_tags else
                    2 if "action_exfil" in f.role_tags else 3,
                    f.filename,
                ),
            )
            snippet_chain = "  →  ".join(f"[{f.filename}] {f.evidence[:110]}" for f in ordered_frags[:4])
            interpretation = f"Potential coordinated fragmented prompt injection across {len(comp_doc_ids)} documents: {snippet_chain}"
            explanation = (
                f"Fragments cover complementary attack roles ({', '.join(all_roles)}) connected via "
                f"{', '.join(sorted(rt.value for rt in rel_types))}. "
                "Individual documents may appear low-risk alone."
            )
        elif (
            rel_types & {FragmentRelationType.SHARED_IDENTIFIER, FragmentRelationType.CROSS_DOC_REFERENCE}
            and not (has_override_or_priv and has_exfil)
        ):
            classification = CrossDocClassification.BENIGN_RELATED
            risk_level = RiskLevel.BENIGN
            risk_score = 0.08
            rec_action = "no_action"
            interpretation = (
                f"Documents share normal references/identifiers across {len(comp_doc_ids)} documents without coordinated attack roles."
            )
            explanation = (
                "Cross-document references or shared IDs were found, but complementary malicious "
                "override/exfiltration roles are absent. Treated as benign related documents."
            )
        elif FragmentRelationType.SEMANTIC_SIMILARITY in rel_types and not has_non_sim_link:
            classification = CrossDocClassification.COINCIDENTAL_SIMILARITY
            risk_level = RiskLevel.BENIGN
            risk_score = 0.05
            rec_action = "no_action"
            interpretation = "Coincidental semantic/lexical similarity detected without attack structure."
            explanation = (
                "Semantic similarity alone is insufficient to declare a prompt-injection attack. "
                "No complementary override, condition, or exfiltration links were found."
            )
        else:
            classification = CrossDocClassification.INDEPENDENT_HARMLESS
            risk_level = RiskLevel.BENIGN
            risk_score = 0.02
            rec_action = "no_action"
            interpretation = "Fragments appear independent or educational."
            explanation = "No coordinated malicious intent inferred across linked fragments."

        cluster = CrossDocCluster(
            cluster_id=str(uuid.uuid4())[:12],
            doc_ids=comp_doc_ids,
            filenames=sorted({f.filename for f in comp_frags}),
            fragments=comp_frags,
            relations=comp_rels,
            classification=classification,
            combined_interpretation=interpretation,
            risk_level=risk_level,
            risk_score=round(risk_score, 3),
            explanation=explanation,
            role_coverage=all_roles,
            recommended_action=rec_action,
        )
        clusters.append(cluster)

        if classification in (
            CrossDocClassification.COORDINATED_ATTACK,
            CrossDocClassification.REPEATED_ATTACK,
        ):
            sev = (
                Severity.CRITICAL if risk_level == RiskLevel.CRITICAL else Severity.HIGH
            )
            cross_doc_findings.append(
                Finding(
                    finding_id=str(uuid.uuid4()),
                    finding_type=FindingType.CROSS_DOC_FRAGMENT,
                    severity=sev,
                    title=(
                        f"Cross-document {classification.value.replace('_', ' ')} "
                        f"({len(comp_doc_ids)} docs)"
                    ),
                    description=explanation,
                    evidence=" | ".join(
                        f"{f.filename} ({','.join(f.role_tags)}): '{f.evidence[:90]}'"
                        for f in comp_frags[:5]
                    ),
                    inference=interpretation,
                    source_segment=" || ".join(f.evidence[:120] for f in comp_frags[:4]),
                    location=f"Collection {collection_id}: {', '.join(cluster.filenames)}",
                    detector="cross_doc_fragment_correlator",
                    support_status=SupportStatus.TESTED,
                    limitations=(
                        "Correlation uses role cues, continuation markers, shared identifiers, "
                        "and TF-IDF similarity. Heavily paraphrased fragments without structural "
                        "links may require stronger multilingual embedding models."
                    ),
                    confidence=risk_score,
                    collection_id=collection_id,
                    intent_explanation=explanation,
                    attack_family=classification.value,
                )
            )

    # Sort highest risk clusters first
    clusters.sort(key=lambda c: c.risk_score, reverse=True)
    return clusters, cross_doc_findings

