from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .chunking import tokenize
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from retrievers.common import parse_metadata


SECTION_HINTS = {
    "risk": ["risk", "risks", "risk factors", "item 1a"],
    "management discussion": ["md&a", "management discussion", "item 7"],
    "financial statements": ["financial statements", "item 8"],
    "method": ["method", "methodology", "approach"],
    "experiment": ["experiment", "evaluation", "benchmark"],
    "introduction": ["introduction", "background"],
}


PLANNER_MODES = {
    "catalog_only",
    "generated_catalog",
    "no_concept_hints",
    "no_query_anchors",
    "oracle_concept_hints",
}

CONCEPT_HINT_MODES = {"generated_catalog", "no_query_anchors", "oracle_concept_hints"}
QUERY_ANCHOR_MODES = {"no_concept_hints", "oracle_concept_hints"}


MULTI_DOC_MARKERS = [
    "compare",
    "which two",
    "which papers",
    "one from each",
    "one evidence point from",
    "and which paper",
    "find evidence from",
    "retrieve evidence from",
    "both",
    "across",
    "literature review",
]


ConceptHints = dict[str, list[str]]


DOC_QUERY_ANCHORS = {
    "RAPTOR": [
        "recursive abstractive processing",
        "tree-organized retrieval",
        "recursively embedding clustering summarizing chunks",
        "constructing a tree levels summarization",
        "tree construction process",
        "parent summaries",
        "linear token scaling",
    ],
    "TRACE": [
        "transparent RAG",
        "evidence traceability",
        "generator attribution",
        "retrieval results off-the-shelf retriever remain fixed",
        "citation accuracy",
        "reinforcement learning",
    ],
    "SQuAI": [
        "scientific question answering",
        "multi-agent retrieval augmented generation",
        "sparse-dense retrieval",
        "arXiv.org full-text papers",
        "question-answer-evidence triplets",
    ],
    "A-RAG": [
        "hierarchical retrieval interfaces",
    ],
    "FANNS": [
        "filtered approximate nearest neighbor",
        "vector databases metadata constraints",
        "FAISS Milvus pgvector",
        "filtering strategies vector databases",
        "algorithmic adaptations within the engine",
        "cost-based query optimizer",
    ],
}


FACET_QUERY_ANCHORS = {
    "A-RAG": [
        {
            "triggers": [
                "tool",
                "tools",
                "keyword",
                "semantic",
                "chunk",
                "chunk_read",
                "keyword_search",
                "semantic_search",
                "exact",
                "runtime",
            ],
            "anchors": [
                "keyword_search semantic_search chunk_read",
                "keyword search semantic search chunk read",
                "runtime text search",
                "sentence-level search complete chunk contexts",
            ],
        },
        {
            "triggers": [
                "adapt",
                "adaptive",
                "adapting",
                "adaptively",
                "complex",
                "decompose",
                "decomposing",
                "granularities",
                "multi",
                "multiple",
            ],
            "anchors": [
                "adaptively search retrieve information across multiple granularities",
                "adaptively search and retrieve information across multiple granularities",
                "multiple granularities",
            ],
        },
        {
            "triggers": [
                "cost",
                "index",
                "indexing",
                "offline",
                "lightweight",
            ],
            "anchors": [
                "lightweight indexing procedure",
                "indexing procedure is lightweight",
            ],
        },
    ],
}


QUERY_STOPWORDS = {
    "and",
    "about",
    "after",
    "both",
    "cite",
    "compare",
    "directly",
    "discuss",
    "does",
    "each",
    "evidence",
    "find",
    "for",
    "from",
    "give",
    "group",
    "here",
    "how",
    "into",
    "locate",
    "one",
    "other",
    "paper",
    "papers",
    "point",
    "quote",
    "retrieval",
    "retrieve",
    "showing",
    "statement",
    "that",
    "their",
    "they",
    "this",
    "uses",
    "using",
    "what",
    "which",
    "while",
    "with",
}


CATALOG_QUERY_EXPANSIONS = {
    "agentic": ["agent", "agents", "autonomous", "tool", "tools", "interfaces"],
    "attribution": ["citation", "citations", "evidence", "traceability", "grounding"],
    "benchmark": ["evaluation", "experiments", "datasets", "metrics", "framework"],
    "citation": ["citations", "cite", "citing", "claim", "claims", "evidence", "verifiable"],
    "citations": ["citation", "cite", "claim", "claims", "evidence", "verifiable"],
    "claim": ["claims", "citation", "citations", "evidence", "generated"],
    "claims": ["claim", "citation", "citations", "evidence", "generated"],
    "decompose": ["decomposition", "sub-question", "sub-questions", "adaptive"],
    "decomposing": ["decomposition", "sub-question", "sub-questions", "adaptive"],
    "efficiency": ["scale", "scaling", "tokens", "latency", "cost"],
    "filter": ["filtering", "filters", "constraints", "metadata"],
    "filtering": ["filter", "filters", "constraints", "metadata"],
    "hierarchy": ["hierarchical", "tree", "trees", "levels", "granularity", "granularities"],
    "hierarchical": ["hierarchy", "tree", "trees", "levels", "granularity", "granularities"],
    "metadata": ["filter", "filters", "filtering", "constraints"],
    "routing": ["router", "planner", "retrieval", "navigation", "interfaces"],
    "traceability": ["transparent", "citation", "citations", "evidence", "attribution"],
    "transparent": ["traceability", "citation", "citations", "evidence", "verifiable"],
    "verifiable": ["verification", "citation", "citations", "evidence", "faithfulness"],
}


@dataclass
class QueryPlan:
    doc_ids: list[str]
    section_terms: list[str]
    years: list[str]
    retrieval_modes: list[str]
    doc_scope: str
    subqueries: list[dict[str, Any]]
    planner_mode: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_ids": self.doc_ids,
            "section_terms": self.section_terms,
            "years": self.years,
            "retrieval_modes": self.retrieval_modes,
            "doc_scope": self.doc_scope,
            "subqueries": self.subqueries,
            "planner_mode": self.planner_mode,
            "reason": self.reason,
        }


def _doc_text(row: pd.Series) -> str:
    metadata = parse_metadata(row.get("metadata"))
    return " ".join(
        [
            str(row.get("filename") or ""),
            str(row.get("title") or ""),
            str(row.get("path") or ""),
            json.dumps(metadata, ensure_ascii=False),
        ]
    ).lower()


def validate_planner_mode(planner_mode: str) -> str:
    if planner_mode not in PLANNER_MODES:
        raise ValueError(f"Unknown planner_mode={planner_mode}; choices={sorted(PLANNER_MODES)}")
    return planner_mode


def load_concept_hints(path: Path | None) -> ConceptHints:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Concept hints file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_hints = payload.get("concept_hints", payload)
    if not isinstance(raw_hints, dict):
        raise ValueError(f"Concept hints file must contain a mapping: {path}")
    hints: ConceptHints = {}
    for alias, values in raw_hints.items():
        if not isinstance(values, list):
            continue
        hints[str(alias)] = dedupe_text_parts([str(value) for value in values if str(value).strip()])
    return hints


def document_alias_candidates(row: pd.Series) -> list[str]:
    """Return human-facing names that can route to a document.

    The first experiments used arXiv-style metadata aliases (RAPTOR, FANNS,
    etc.). Cross-domain corpora often lack those curated aliases, so we also
    expose stable filename/title forms. This keeps the planner general without
    adding dataset-specific rules.
    """
    metadata = parse_metadata(row.get("metadata"))
    candidates: list[str] = []
    candidates.extend(str(alias) for alias in metadata.get("aliases", []) or [])
    candidates.extend(str(arxiv_id) for arxiv_id in metadata.get("arxiv_ids", []) or [])
    filename = str(row.get("filename") or "")
    if filename:
        candidates.append(filename)
        candidates.append(Path(filename).stem)
    title = str(row.get("title") or "")
    if title:
        candidates.append(title)
    path = str(row.get("path") or "")
    if path:
        candidates.append(Path(path).name)
    return dedupe_text_parts([candidate for candidate in candidates if candidate.strip()])


def document_aliases(documents: pd.DataFrame) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()
    for _, row in documents.iterrows():
        for alias in document_alias_candidates(row):
            normalized = alias.lower()
            if normalized in seen:
                continue
            aliases.append(str(alias))
            seen.add(normalized)
    return aliases


def classify_doc_scope(question: str, documents: pd.DataFrame) -> str:
    q = question.lower()
    alias_hits = sum(1 for alias in document_aliases(documents) if alias.lower() in q)
    arxiv_id_hits = len(set(re.findall(r"\b\d{4}\.\d{4,5}\b", question)))
    if arxiv_id_hits >= 2:
        return "multi_doc"
    if alias_hits >= 2:
        return "multi_doc"
    if any(marker in q for marker in MULTI_DOC_MARKERS):
        return "multi_doc"
    if re.search(r"\b(and|versus|vs\.?)\b.*\b(paper|method|framework|retrieval|citation|metadata)\b", q):
        return "multi_doc"
    return "single_doc"


def alias_to_doc_ids(documents: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for _, row in documents.iterrows():
        for alias in document_alias_candidates(row):
            mapping[alias] = str(row["doc_id"])
    return mapping


def explicit_doc_matches(question: str, documents: pd.DataFrame) -> list[tuple[str, str, str]]:
    q = question.lower()
    q_norm = normalize_for_hint_match(question)
    matches: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for _, row in documents.iterrows():
        doc_id = str(row["doc_id"])
        metadata = parse_metadata(row.get("metadata"))
        aliases = document_alias_candidates(row)
        label = str(aliases[0]) if aliases else str(row.get("filename") or doc_id)
        for alias in aliases:
            alias_norm = normalize_for_hint_match(alias)
            if alias.lower() in q or (alias_norm and alias_norm in q_norm):
                key = f"{doc_id}:alias:{alias}"
                if key not in seen:
                    matches.append((doc_id, label, f"alias={alias}"))
                    seen.add(key)
        for arxiv_id in metadata.get("arxiv_ids", []) or []:
            arxiv_id = str(arxiv_id)
            arxiv_base = re.sub(r"v\d+$", "", arxiv_id)
            if normalize_for_hint_match(arxiv_id) in q_norm or normalize_for_hint_match(arxiv_base) in q_norm:
                key = f"{doc_id}:arxiv:{arxiv_base}"
                if key not in seen:
                    matches.append((doc_id, label, f"arxiv_id={arxiv_base}"))
                    seen.add(key)
    return matches


def concept_doc_matches(
    question: str,
    documents: pd.DataFrame,
    planner_mode: str = "oracle_concept_hints",
    concept_hints: ConceptHints | None = None,
) -> list[tuple[str, str]]:
    if planner_mode not in CONCEPT_HINT_MODES:
        return []
    concept_hints = concept_hints or {}
    q = normalize_for_hint_match(question)
    q_expanded_terms = expanded_question_terms(question)
    alias_map = alias_to_doc_ids(documents)
    matches: list[tuple[str, str]] = []
    for alias, hints in concept_hints.items():
        doc_id = alias_map.get(alias)
        if not doc_id:
            continue
        if any(normalize_for_hint_match(hint) in q for hint in hints):
            matches.append((doc_id, f"concept={alias}"))
            continue
        overlap = best_hint_token_overlap(question, hints)
        if overlap >= 2:
            matches.append((doc_id, f"concept_overlap={alias}:{overlap}"))
            continue
        if planner_mode == "generated_catalog":
            aggregate_overlap = aggregate_hint_token_overlap(q_expanded_terms, hints)
            if aggregate_overlap >= 2:
                matches.append((doc_id, f"catalog_aggregate={alias}:{aggregate_overlap}"))
    return matches


def concept_subquery_text(
    alias: str,
    question: str,
    planner_mode: str = "oracle_concept_hints",
    concept_hints: ConceptHints | None = None,
) -> str:
    concept_hints = concept_hints or {}
    hints = concept_hints.get(alias, [])
    alias_norm = normalize_for_hint_match(alias)
    q_norm = normalize_for_hint_match(question)
    matched_hints = [
        hint
        for hint in hints
        if normalize_for_hint_match(hint) in q_norm and normalize_for_hint_match(hint) != alias_norm
    ] if planner_mode in CONCEPT_HINT_MODES else []
    if planner_mode in CONCEPT_HINT_MODES:
        matched_hints = dedupe_text_parts(
            [
                *matched_hints,
                *top_overlapping_hints(
                    question,
                    hints,
                    limit=8 if planner_mode == "generated_catalog" else 5,
                    min_overlap=1 if planner_mode == "generated_catalog" else 2,
                    use_expansions=planner_mode == "generated_catalog",
                ),
            ]
        )
    if planner_mode == "generated_catalog":
        matched_hints = dedupe_text_parts(
            [
                *matched_hints,
                *generated_catalog_prior_hints(alias, question, hints),
            ]
        )
    keyword_terms = question_keywords(question)
    query_anchors = DOC_QUERY_ANCHORS.get(alias, []) if planner_mode in QUERY_ANCHOR_MODES else []
    facet_anchors = facet_query_anchors(alias, question) if planner_mode in QUERY_ANCHOR_MODES else []
    query = " ".join(
        dedupe_text_parts(
            [
                alias,
                *matched_hints[:8],
                *query_anchors,
                *facet_anchors,
                *keyword_terms[:14],
            ]
        )
    )
    # Avoid very long subqueries from swamping exact terms while keeping enough anchors.
    tokens = query.split()
    max_tokens = 120 if planner_mode == "generated_catalog" else 80
    return " ".join(tokens[:max_tokens])


def normalize_for_hint_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def best_hint_token_overlap(question: str, hints: list[str]) -> int:
    query_terms = {
        token
        for token in question_keywords(question)
        if len(token) >= 4
    }
    best = 0
    for hint in hints:
        hint_terms = {
            token
            for token in tokenize(hint)
            if len(token) >= 4 and token not in QUERY_STOPWORDS
        }
        if not hint_terms:
            continue
        best = max(best, len(query_terms & hint_terms))
    return best


def expanded_question_terms(question: str) -> set[str]:
    terms = {
        token
        for token in question_keywords(question)
        if len(token) >= 3 and token not in QUERY_STOPWORDS
    }
    expanded = set(terms)
    for term in list(terms):
        expanded.update(CATALOG_QUERY_EXPANSIONS.get(term, []))
        if term.endswith("s") and len(term) > 4:
            expanded.add(term[:-1])
        if term.endswith("ing") and len(term) > 6:
            expanded.add(term[:-3])
        if term.endswith("ity") and len(term) > 6:
            expanded.add(term[:-3])
    return expanded


def aggregate_hint_token_overlap(query_terms: set[str], hints: list[str]) -> int:
    hint_terms: set[str] = set()
    for hint in hints:
        hint_terms.update(
            token
            for token in tokenize(hint)
            if len(token) >= 4 and token not in QUERY_STOPWORDS
        )
    return len(query_terms & hint_terms)


def top_overlapping_hints(
    question: str,
    hints: list[str],
    limit: int = 5,
    min_overlap: int = 2,
    use_expansions: bool = False,
) -> list[str]:
    query_terms = (
        expanded_question_terms(question)
        if use_expansions
        else {token for token in question_keywords(question) if len(token) >= 4}
    )
    scored: list[tuple[int, str]] = []
    for hint in hints:
        hint_terms = {
            token
            for token in tokenize(hint)
            if len(token) >= 4 and token not in QUERY_STOPWORDS
        }
        if not hint_terms:
            continue
        overlap = len(query_terms & hint_terms)
        if overlap >= min_overlap:
            scored.append((overlap, hint))
    scored.sort(key=lambda item: (-item[0], len(item[1])))
    return dedupe_text_parts([hint for _overlap, hint in scored[:limit]])


def generated_catalog_prior_hints(alias: str, question: str, hints: list[str]) -> list[str]:
    if not hints:
        return []
    q_terms = expanded_question_terms(question)
    alias_norm = normalize_for_hint_match(alias)
    scored: list[tuple[int, int, str]] = []
    for idx, hint in enumerate(hints):
        hint_norm = normalize_for_hint_match(hint)
        if not hint_norm or hint_norm == alias_norm:
            continue
        hint_terms = {
            token
            for token in tokenize(hint)
            if len(token) >= 4 and token not in QUERY_STOPWORDS
        }
        overlap = len(q_terms & hint_terms)
        score = overlap
        if overlap:
            score += 2
        if any(term in hint_terms for term in ("citation", "citations", "evidence", "traceability")):
            score += 1
        if any(term in hint_terms for term in ("hierarchical", "tree", "recursive", "summarization")):
            score += 1
        if any(term in hint_terms for term in ("filtering", "metadata", "constraints", "vector")):
            score += 1
        if any(term in hint_terms for term in ("dataset", "datasets", "benchmark", "evaluation")):
            score += 1
        if score > 0:
            scored.append((score, -idx, hint))
    if not scored:
        scored = [(1, -idx, hint) for idx, hint in enumerate(hints[:8]) if normalize_for_hint_match(hint) != alias_norm]
    scored.sort(key=lambda item: (-item[0], -item[1], len(item[2])))
    return dedupe_text_parts([hint for _score, _idx, hint in scored[:10]])


def dedupe_text_parts(parts: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for part in parts:
        normalized = normalize_for_hint_match(part)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(part)
    return unique


def facet_query_anchors(alias: str, question: str) -> list[str]:
    q_tokens = set(tokenize(question))
    alias_facets = FACET_QUERY_ANCHORS.get(alias) or []
    anchors: list[str] = []
    for facet in alias_facets:
        trigger_tokens = set(facet.get("triggers") or [])
        if q_tokens & trigger_tokens:
            anchors.extend(facet.get("anchors") or [])
    return anchors


def question_keywords(question: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for token in tokenize(question):
        if len(token) < 3 or token in QUERY_STOPWORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def build_subqueries(
    question: str,
    documents: pd.DataFrame,
    planner_mode: str = "oracle_concept_hints",
    concept_hints: ConceptHints | None = None,
) -> list[dict[str, Any]]:
    concept_hints = concept_hints or {}
    alias_map = alias_to_doc_ids(documents)
    q_norm = normalize_for_hint_match(question)
    subqueries: list[dict[str, Any]] = []
    seen_doc_ids: set[str] = set()

    for doc_id, label, _reason in explicit_doc_matches(question, documents):
        if doc_id in seen_doc_ids:
            continue
        subqueries.append(
            {
                "label": label,
                "doc_id": doc_id,
                "query": concept_subquery_text(label, question, planner_mode, concept_hints),
                "retrieval_modes": ["vector", "bm25"],
            }
        )
        seen_doc_ids.add(doc_id)

    if planner_mode not in CONCEPT_HINT_MODES:
        return subqueries

    for alias, hints in concept_hints.items():
        doc_id = alias_map.get(alias)
        if not doc_id:
            continue
        if doc_id in seen_doc_ids:
            continue
        has_exact_hint = any(normalize_for_hint_match(hint) in q_norm for hint in hints)
        has_overlap_hint = best_hint_token_overlap(question, hints) >= 2
        if has_exact_hint or has_overlap_hint:
            subqueries.append(
                {
                    "label": alias,
                    "doc_id": doc_id,
                    "query": concept_subquery_text(alias, question, planner_mode, concept_hints),
                    "retrieval_modes": ["vector", "bm25"],
                }
            )
            seen_doc_ids.add(doc_id)
    return subqueries


def doc_label_for_id(documents: pd.DataFrame, doc_id: str) -> str | None:
    matched = documents[documents["doc_id"].astype(str) == str(doc_id)]
    if matched.empty:
        return None
    row = matched.iloc[0]
    aliases = document_alias_candidates(row)
    if aliases:
        return str(aliases[0])
    return str(row.get("filename") or doc_id)


def build_legacy_subqueries(
    question: str,
    documents: pd.DataFrame,
    planner_mode: str = "oracle_concept_hints",
    concept_hints: ConceptHints | None = None,
) -> list[dict[str, Any]]:
    """Kept for comparison in notebooks; production uses concept_doc_matches."""
    concept_hints = concept_hints or {}
    alias_map = alias_to_doc_ids(documents)
    q_norm = normalize_for_hint_match(question)
    subqueries: list[dict[str, Any]] = []
    seen_doc_ids: set[str] = set()
    for alias, hints in concept_hints.items():
        doc_id = alias_map.get(alias)
        if not doc_id:
            continue
        if doc_id in seen_doc_ids:
            continue
        has_exact_hint = any(normalize_for_hint_match(hint) in q_norm for hint in hints)
        has_overlap_hint = best_hint_token_overlap(question, hints) >= 2
        if has_exact_hint or has_overlap_hint:
            subqueries.append(
                {
                    "label": alias,
                    "doc_id": doc_id,
                    "query": concept_subquery_text(alias, question, planner_mode, concept_hints),
                    "retrieval_modes": ["vector", "bm25"],
                }
            )
            seen_doc_ids.add(doc_id)
    return subqueries


def append_unique_doc(doc_ids: list[str], doc_id: str) -> None:
    if doc_id not in doc_ids:
        doc_ids.append(doc_id)


def plan_query(
    question: str,
    documents: pd.DataFrame,
    max_docs: int = 3,
    planner_mode: str = "oracle_concept_hints",
    concept_hints: ConceptHints | None = None,
) -> QueryPlan:
    planner_mode = validate_planner_mode(planner_mode)
    concept_hints = concept_hints or {}
    q = question.lower()
    q_tokens = set(tokenize(question))
    q_signal_tokens = {
        token
        for token in q_tokens
        if len(token) >= 4 and token not in QUERY_STOPWORDS
    }
    years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    arxiv_ids = sorted(set(re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", question)))
    doc_scope = classify_doc_scope(question, documents)
    doc_scores: list[tuple[str, float, list[str]]] = []
    explicit_matches = explicit_doc_matches(question, documents)
    concept_matches = concept_doc_matches(question, documents, planner_mode, concept_hints)
    subqueries = (
        build_subqueries(question, documents, planner_mode, concept_hints)
        if doc_scope == "multi_doc"
        else []
    )

    for _, row in documents.iterrows():
        doc_id = str(row["doc_id"])
        text = _doc_text(row)
        metadata = parse_metadata(row.get("metadata"))
        score = 0.0
        reasons: list[str] = []
        filename = str(row.get("filename") or "").lower()
        stem_tokens = set(tokenize(filename))
        title_tokens = set(tokenize(str(row.get("title") or "")))
        overlap = len(q_signal_tokens & (stem_tokens | title_tokens))
        if overlap:
            score += overlap
            reasons.append(f"title/filename token overlap={overlap}")
        for year in years:
            if year in text:
                score += 4.0
                reasons.append(f"year={year}")
        metadata_arxiv_ids = [str(item) for item in metadata.get("arxiv_ids", []) or []]
        for query_arxiv in arxiv_ids:
            query_base = re.sub(r"v\d+$", "", query_arxiv)
            if any(re.sub(r"v\d+$", "", arxiv_id) == query_base for arxiv_id in metadata_arxiv_ids):
                score += 6.0
                reasons.append(f"arxiv_id={query_base}")
        for token in q_signal_tokens:
            if token in text:
                score += 0.35
        for alias in metadata.get("aliases", []) or []:
            if alias.lower() in q:
                score += 6.0
                reasons.append(f"alias={alias}")
        for matched_doc_id, concept_reason in concept_matches:
            if matched_doc_id == doc_id:
                score += 4.0
                reasons.append(concept_reason)
        if score > 0:
            doc_scores.append((doc_id, score, reasons))

    doc_scores.sort(key=lambda x: x[1], reverse=True)
    doc_ids: list[str] = []
    for doc_id, score, _ in doc_scores[:max_docs]:
        if score >= 1.0:
            append_unique_doc(doc_ids, doc_id)
    if doc_scope == "multi_doc":
        for doc_id, _label, _explicit_reason in explicit_matches:
            append_unique_doc(doc_ids, doc_id)
        for doc_id, _concept_reason in concept_matches:
            append_unique_doc(doc_ids, doc_id)
    if doc_scope == "multi_doc" and len(doc_ids) < 2 and not concept_matches:
        for doc_id, score, _ in doc_scores:
            if score >= 0.5:
                append_unique_doc(doc_ids, doc_id)
            if len(doc_ids) >= 2:
                break

    section_terms: list[str] = []
    for canonical, hints in SECTION_HINTS.items():
        if any(h in q for h in hints):
            section_terms.append(canonical)
            section_terms.extend(hints)

    entity_like = re.findall(r"\b[A-Z][A-Za-z0-9&.-]{2,}\b", question)
    retrieval_modes = ["vector", "bm25"] if entity_like or section_terms else ["vector"]
    reason = "; ".join(
        reason for _doc_id, _score, reasons in doc_scores[:max_docs] for reason in reasons[:3]
    )
    concept_reasons = [reason for _doc_id, reason in concept_matches]
    if concept_reasons:
        reason = "; ".join([reason, *concept_reasons]).strip("; ")
    if not reason:
        reason = "no strong metadata clue; using broad retrieval"
    return QueryPlan(
        doc_ids=doc_ids,
        section_terms=section_terms,
        years=years,
        retrieval_modes=retrieval_modes,
        doc_scope=doc_scope,
        subqueries=subqueries,
        planner_mode=planner_mode,
        reason=reason,
    )


def load_documents(artifacts_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(artifacts_dir / "documents.parquet")
