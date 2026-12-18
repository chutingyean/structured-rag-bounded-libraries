from __future__ import annotations

import re
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    from ..query_planner import load_concept_hints, plan_query, validate_planner_mode
    from .common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
except ImportError:  # pragma: no cover
    from query_planner import load_concept_hints, plan_query, validate_planner_mode
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse


ALLOCATION_MODES = {
    "default",
    "no_subquery",
    "no_doc_cap",
    "subquery_weight_1",
    "subquery_weight_2",
    "subquery_weight_3",
    "subquery_weight_4",
    "subquery_weight_5",
    "clause_alloc",
    "graph_clause_alloc",
}


def validate_allocation_mode(allocation_mode: str) -> str:
    if allocation_mode not in ALLOCATION_MODES and not docmap_top_limit(allocation_mode):
        raise ValueError(
            f"Unknown allocation_mode={allocation_mode}; choices={sorted(ALLOCATION_MODES)} or docmap_top_N"
        )
    return allocation_mode


def docmap_top_limit(allocation_mode: str) -> int | None:
    match = re.fullmatch(r"docmap_top_(\d+)(?:_neighbor_\d+|_rerank_\d+)?", allocation_mode or "")
    if not match:
        return None
    return max(1, int(match.group(1)))


def docmap_neighbor_window(allocation_mode: str) -> int:
    match = re.fullmatch(r"docmap_top_\d+_neighbor_(\d+)", allocation_mode or "")
    if not match:
        return 0
    return max(0, int(match.group(1)))


def docmap_rerank_pool(allocation_mode: str) -> int:
    match = re.fullmatch(r"docmap_top_\d+_rerank_(\d+)", allocation_mode or "")
    if not match:
        return 0
    return max(0, int(match.group(1)))


class TreeRoutedRetriever:
    name = "tree_routed"

    def __init__(
        self,
        artifacts_dir: Path,
        diversify: bool = False,
        planner_mode: str = "oracle_concept_hints",
        concept_hints_path: Path | None = None,
        allocation_mode: str = "default",
        fallback_k: int = 0,
        snippet_tokens: int = 0,
    ):
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.diversify = diversify
        self.planner_mode = validate_planner_mode(planner_mode)
        if concept_hints_path is None:
            concept_hints_path = self._default_concept_hints_path(artifacts_dir)
        self.concept_hints = load_concept_hints(concept_hints_path)
        self.concept_hints_path = str(concept_hints_path) if concept_hints_path else None
        self.allocation_mode = validate_allocation_mode(allocation_mode)
        self.fallback_k = max(0, int(fallback_k))
        self.snippet_tokens = max(0, int(snippet_tokens))
        self.all_chunk_map = make_chunk_map(self.chunks)
        self.all_ids = self.chunks["chunk_id"].tolist()
        self.all_texts = self.chunks["text"].fillna("").tolist()
        self.all_bm25 = BM25Index(self.all_ids, self.all_texts)
        self.all_tfidf = TfidfIndex(self.all_ids, self.all_texts)
        self.doc_ids, self.doc_texts, self.doc_sources = self._build_docmap_rows()
        self.doc_index = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.doc_norms = {
            doc_id: normalize_source(text)
            for doc_id, text in zip(self.doc_ids, self.doc_texts)
        }
        self.doc_terms = {
            doc_id: content_terms(self.doc_norms.get(doc_id, ""))
            for doc_id in self.doc_ids
        }
        self.term_to_docs = self._build_term_to_docs()
        self.doc_records = self.documents.set_index("doc_id").to_dict(orient="index")
        self.doc_bm25 = BM25Index(self.doc_ids, self.doc_texts)
        self.doc_tfidf = TfidfIndex(self.doc_ids, self.doc_texts)
        self.neighbor_chunk_ids = self._build_neighbor_chunk_ids()
        self.doc_cache: dict[str, dict[str, Any]] = {}
        for doc_id, doc_df in self.chunks.groupby("doc_id", sort=False):
            ids = doc_df["chunk_id"].tolist()
            texts = doc_df["text"].fillna("").tolist()
            self.doc_cache[str(doc_id)] = {
                "df": doc_df.copy(),
                "ids": ids,
                "texts": texts,
                "bm25": BM25Index(ids, texts),
                "tfidf": TfidfIndex(ids, texts),
            }

    def _build_docmap_rows(self) -> tuple[list[str], list[str], dict[str, str]]:
        section_summaries = (
            self.sections.groupby("doc_id", sort=False)["summary"]
            .apply(lambda values: " ".join(str(value) for value in values if str(value).strip()))
            .to_dict()
        )
        chunk_texts = (
            self.chunks.groupby("doc_id", sort=False)["text"]
            .apply(lambda values: " ".join(str(value) for value in values if str(value).strip()))
            .to_dict()
        )
        doc_ids: list[str] = []
        texts: list[str] = []
        sources: dict[str, str] = {}
        for _, row in self.documents.iterrows():
            doc_id = str(row["doc_id"])
            metadata = parse_metadata(row.get("metadata"))
            source = str(metadata.get("source") or "")
            category = str(metadata.get("category") or "")
            primary_category = str(metadata.get("primary_category") or "")
            categories = " ".join(str(item) for item in metadata.get("categories", []) or [])
            published_at = str(metadata.get("published_at") or "")
            updated_at = str(metadata.get("updated_at") or "")
            aliases = " ".join(str(alias) for alias in metadata.get("aliases", []) or [])
            authors = " ".join(str(author) for author in metadata.get("authors", []) or [])
            arxiv_id = str(metadata.get("arxiv_id") or "")
            source_pointer = metadata.get("source_pointer") or {}
            title = str(row.get("title") or "")
            filename = str(row.get("filename") or "")
            path = str(row.get("path") or "")
            source_uri = str(row.get("source_uri") or "")
            summary = str(section_summaries.get(doc_id) or "")
            chunk_preview = str(chunk_texts.get(doc_id) or "")[:2500]
            doc_text = " ".join(
                [
                    title,
                    title,
                    source,
                    source,
                    category,
                    primary_category,
                    categories,
                    published_at[:10],
                    updated_at[:10],
                    arxiv_id,
                    aliases,
                    authors,
                    filename,
                    path,
                    source_uri,
                    str(source_pointer.get("source_id") or ""),
                    summary,
                    chunk_preview,
                ]
            )
            doc_ids.append(doc_id)
            texts.append(doc_text)
            sources[doc_id] = source
        return doc_ids, texts, sources

    def _build_term_to_docs(self) -> dict[str, set[str]]:
        term_to_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, terms in self.doc_terms.items():
            for term in terms:
                term_to_docs[term].add(doc_id)
        return term_to_docs

    def _build_neighbor_chunk_ids(self) -> dict[str, list[str]]:
        neighbors: dict[str, list[str]] = {}
        for _doc_id, doc_df in self.chunks.groupby("doc_id", sort=False):
            ordered = doc_df.sort_values("chunk_index")
            ids = [str(chunk_id) for chunk_id in ordered["chunk_id"].tolist()]
            for idx, chunk_id in enumerate(ids):
                chunk_neighbors: list[str] = []
                if idx > 0:
                    chunk_neighbors.append(ids[idx - 1])
                if idx + 1 < len(ids):
                    chunk_neighbors.append(ids[idx + 1])
                neighbors[chunk_id] = chunk_neighbors
        return neighbors

    @staticmethod
    def _default_concept_hints_path(artifacts_dir: Path) -> Path | None:
        for filename in ("concept_hints.generated.json", "concept_hints.codex.json"):
            path = artifacts_dir / filename
            if path.exists():
                return path
        return None

    def _filter_chunks(self, question: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        plan = plan_query(
            question,
            self.documents,
            planner_mode=self.planner_mode,
            concept_hints=self.concept_hints,
        )
        plan_dict = plan.to_dict()
        if self.allocation_mode == "graph_clause_alloc":
            selected_doc_ids, graph_debug = self._select_graph_catalog_doc_ids(question, plan_dict, limit=24)
            if selected_doc_ids:
                candidates = self.chunks[self.chunks["doc_id"].isin(selected_doc_ids)]
                plan_dict["planner_doc_ids"] = plan_dict.get("doc_ids") or []
                plan_dict["doc_ids"] = selected_doc_ids
                plan_dict["graph_catalog"] = graph_debug
                plan_dict["subqueries"] = [
                    subquery
                    for subquery in plan_dict.get("subqueries") or []
                    if str(subquery.get("doc_id")) in set(selected_doc_ids)
                ]
                if candidates.empty:
                    candidates = self.chunks
                return candidates.reset_index(drop=True), plan_dict

        docmap_limit = docmap_top_limit(self.allocation_mode)
        if docmap_limit:
            selected_doc_ids, docmap_debug = self._select_docmap_doc_ids(question, plan_dict, docmap_limit)
            if selected_doc_ids:
                candidates = self.chunks[self.chunks["doc_id"].isin(selected_doc_ids)]
                plan_dict["planner_doc_ids"] = plan_dict.get("doc_ids") or []
                plan_dict["doc_ids"] = selected_doc_ids
                plan_dict["docmap"] = docmap_debug
                plan_dict["subqueries"] = [
                    subquery
                    for subquery in plan_dict.get("subqueries") or []
                    if str(subquery.get("doc_id")) in set(selected_doc_ids)
                ]
                if candidates.empty:
                    candidates = self.chunks
                return candidates.reset_index(drop=True), plan_dict

        candidates = self.chunks
        if plan.doc_ids:
            candidates = candidates[candidates["doc_id"].isin(plan.doc_ids)]
        if plan.section_terms:
            mask = candidates["path"].fillna("").str.lower().apply(
                lambda p: any(term.lower() in p for term in plan.section_terms)
            )
            if mask.any():
                candidates = candidates[mask]
        if candidates.empty:
            candidates = self.chunks
        return candidates.reset_index(drop=True), plan_dict

    def _select_graph_catalog_doc_ids(
        self,
        question: str,
        plan: dict[str, Any],
        limit: int,
    ) -> tuple[list[str], dict[str, Any]]:
        clauses = parse_paperlib_clauses(question)
        selected: list[str] = []
        clause_debug: list[dict[str, Any]] = []

        def append_doc(doc_id: str) -> None:
            if doc_id not in selected:
                selected.append(doc_id)

        if len(clauses) >= 2:
            per_clause_doc_budget = max(2, min(4, math.ceil(limit / max(1, len(clauses)))))
            for clause in clauses:
                doc_ranking = self._rank_docs_for_clause_graph(clause, candidate_doc_ids=set(), limit=max(8, per_clause_doc_budget * 3))
                clause_doc_ids = [doc_id for doc_id, _score in doc_ranking[:per_clause_doc_budget]]
                for doc_id in clause_doc_ids:
                    append_doc(doc_id)
                clause_debug.append(
                    {
                        "clause": clause,
                        "selected_doc_ids": clause_doc_ids,
                        "doc_ranking": doc_ranking[:6],
                    }
                )
        else:
            doc_ranking = self._rank_docs_for_clause_graph(question, candidate_doc_ids=set(), limit=limit)
            for doc_id, _score in doc_ranking[:limit]:
                append_doc(doc_id)
            clause_debug.append(
                {
                    "clause": question,
                    "selected_doc_ids": selected[:limit],
                    "doc_ranking": doc_ranking[: min(12, len(doc_ranking))],
                }
            )

        if not selected:
            for doc_id, _score in rrf_fuse(
                [
                    self.doc_tfidf.search(question, min(len(self.doc_ids), max(limit * 6, 50))),
                    self.doc_bm25.search(question, min(len(self.doc_ids), max(limit * 6, 50))),
                ]
            )[:limit]:
                append_doc(doc_id)

        selected = selected[:limit]
        debug = {
            "mode": "graph_clause_alloc",
            "limit": limit,
            "selected_doc_ids": selected,
            "planner_doc_ids": plan.get("doc_ids") or [],
            "planner_doc_count": len(plan.get("doc_ids") or []),
            "clause_count": len(clauses),
            "clauses": clause_debug,
            "graph_node_count": len(self.term_to_docs) + len(self.doc_ids),
        }
        return selected, debug

    def _select_docmap_doc_ids(
        self,
        question: str,
        plan: dict[str, Any],
        limit: int,
    ) -> tuple[list[str], dict[str, Any]]:
        pool_size = min(len(self.doc_ids), max(limit * 12, 80))
        global_ranking = rrf_fuse(
            [
                self.doc_tfidf.search(question, pool_size),
                self.doc_bm25.search(question, pool_size),
            ]
        )
        global_ids = [doc_id for doc_id, _score in global_ranking]
        mentioned_sources = self._mentioned_sources(question)
        selected: list[str] = []
        reasons: dict[str, str] = {}

        def append_doc(doc_id: str, reason: str) -> None:
            if doc_id not in selected:
                selected.append(doc_id)
                reasons[doc_id] = reason

        # If the query explicitly names sources, keep a few top documents per
        # source. MultiHop-RAG questions often say "the TechCrunch article"
        # without giving the title, so source-aware doc-map search is the key
        # triage signal.
        if mentioned_sources:
            source_clauses = dict(self._source_clauses(question))
            per_source_quota = max(2, min(6, limit // max(1, len(mentioned_sources)) + 1))
            for source in mentioned_sources:
                source_ids = [
                    doc_id
                    for doc_id in self.doc_ids
                    if normalize_source(self.doc_sources.get(doc_id, "")) == source
                ]
                if not source_ids:
                    continue
                source_texts = [self.doc_texts[self.doc_ids.index(doc_id)] for doc_id in source_ids]
                source_query = focused_source_query(source_clauses.get(source) or question)
                source_ranking = rrf_fuse(
                    [
                        TfidfIndex(source_ids, source_texts).search(source_query, per_source_quota * 8),
                        BM25Index(source_ids, source_texts).search(source_query, per_source_quota * 8),
                    ]
                )
                for doc_id, _score in source_ranking[:per_source_quota]:
                    append_doc(doc_id, f"source={source}")

        # Preserve very strong explicit planner hits, but cap them through the
        # doc-map ranking so broad source/concept overlaps cannot flood scope.
        planned = [str(doc_id) for doc_id in plan.get("doc_ids") or []]
        planned_set = set(planned)
        for doc_id in global_ids:
            if doc_id in planned_set:
                append_doc(doc_id, "planned_docmap_ranked")
            if len(selected) >= limit:
                break

        for doc_id in global_ids:
            append_doc(doc_id, "global_docmap_ranked")
            if len(selected) >= limit:
                break

        selected = selected[:limit]
        debug = {
            "mode": self.allocation_mode,
            "limit": limit,
            "mentioned_sources": sorted(mentioned_sources),
            "selected_doc_ids": selected,
            "selected_reasons": reasons,
            "global_top_doc_ids": global_ids[: min(20, len(global_ids))],
            "planner_doc_count": len(planned),
        }
        return selected, debug

    def _mentioned_sources(self, question: str) -> set[str]:
        q_norm = normalize_source(question)
        sources = {
            normalize_source(source)
            for source in self.doc_sources.values()
            if normalize_source(source)
        }
        mentioned: set[str] = set()
        for source in sources:
            if len(source) < 4:
                continue
            if source in q_norm:
                mentioned.add(source)
        return mentioned

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        candidates, plan = self._filter_chunks(question)
        plan["allocation_mode"] = self.allocation_mode
        plan["fallback_k"] = min(self.fallback_k, top_k)
        plan["fallback_mode"] = "global_hybrid" if self.fallback_k else "none"
        chunk_map = make_chunk_map(candidates)
        ids = candidates["chunk_id"].tolist()
        texts = candidates["text"].fillna("").tolist()
        bm25 = BM25Index(ids, texts)
        pool_size = max(top_k * 6, 50)
        vector_ranking = TfidfIndex(ids, texts).search(question, pool_size)
        bm25_ranking = bm25.search(question, pool_size)
        global_ranking = rrf_fuse([vector_ranking, bm25_ranking])
        ranking = self._retrieve_subqueries(question, plan, candidates, top_k, global_ranking)
        if not ranking:
            ranking = global_ranking
        if docmap_top_limit(self.allocation_mode) and len(plan.get("doc_ids", [])) > 1:
            rerank_pool = docmap_rerank_pool(self.allocation_mode)
            ranking = self._allocate_docmap_source_clauses(
                question,
                plan,
                candidates,
                global_ranking,
                max(top_k, rerank_pool or top_k),
            )
            if rerank_pool:
                ranking = self._rerank_docmap_candidates(question, plan, candidates, ranking, top_k)
            neighbor_window = docmap_neighbor_window(self.allocation_mode)
            if neighbor_window:
                ranking = self._expand_with_neighbors(ranking, candidates, top_k, neighbor_window)
        elif self.diversify and len(plan.get("doc_ids", [])) > 1:
            ranking = self._diversify_by_doc(ranking, chunk_map, top_k)
        else:
            ranking = ranking[:top_k]
        fallback_k = min(self.fallback_k, top_k)
        fallback_candidate_count = 0
        if fallback_k:
            scoped_slots = max(top_k - fallback_k, 0)
            fallback_candidate_count = int(len(self.chunks))
            ranking = self._append_global_fallback(question, ranking[:scoped_slots], top_k, fallback_k)
            chunk_map = self.all_chunk_map
            plan["fallback_used"] = True
        else:
            plan["fallback_used"] = False

        rows = attach_chunks(ranking, chunk_map)
        for row in rows:
            if self.snippet_tokens:
                row["full_text"] = row.get("text") or ""
                row["text"] = self._snippet_text(row["full_text"], question, self.snippet_tokens)
            row["query_plan"] = plan
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = fallback_candidate_count
            row["search_candidate_count"] = int(len(candidates)) + fallback_candidate_count
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = fallback_k
        return rows

    @staticmethod
    def _snippet_text(text: str, question: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return text
        tokens = str(text or "").split()
        if len(tokens) <= max_tokens:
            return text
        query_terms = {
            term
            for term in question.lower().replace("-", " ").split()
            if len(term) >= 4
        }
        best_index = 0
        best_score = -1
        window = max_tokens
        stride = max(1, window // 3)
        lowered = [token.lower().strip(".,;:()[]{}\"'") for token in tokens]
        for start in range(0, len(tokens), stride):
            chunk_terms = set(lowered[start : start + window])
            score = len(query_terms & chunk_terms)
            if score > best_score:
                best_score = score
                best_index = start
            if start + window >= len(tokens):
                break
        start = max(0, min(best_index, len(tokens) - window))
        return " ".join(tokens[start : start + window])

    def _append_global_fallback(
        self,
        question: str,
        scoped_ranking: list[tuple[str, float]],
        top_k: int,
        fallback_k: int,
    ) -> list[tuple[str, float]]:
        fallback_pool = self._global_hybrid_rank(question, max(top_k * 6, 50))
        selected = list(scoped_ranking)
        seen = {chunk_id for chunk_id, _score in selected}
        fallback_added = 0
        for chunk_id, score in fallback_pool:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            fallback_added += 1
            if len(selected) >= top_k or fallback_added >= fallback_k:
                break
        if len(selected) < top_k:
            for chunk_id, score in fallback_pool:
                if chunk_id in seen:
                    continue
                selected.append((chunk_id, score))
                seen.add(chunk_id)
                if len(selected) >= top_k:
                    break
        return selected[:top_k]

    def _global_hybrid_rank(self, question: str, pool_size: int) -> list[tuple[str, float]]:
        vector_ranking = self.all_tfidf.search(question, pool_size)
        bm25_ranking = self.all_bm25.search(question, pool_size)
        return rrf_fuse([vector_ranking, bm25_ranking])

    def _expand_with_neighbors(
        self,
        ranking: list[tuple[str, float]],
        candidates: pd.DataFrame,
        top_k: int,
        neighbor_window: int,
    ) -> list[tuple[str, float]]:
        candidate_ids = {str(chunk_id) for chunk_id in candidates["chunk_id"].tolist()}
        expanded: list[tuple[str, float]] = []
        seen: set[str] = set()
        for chunk_id, score in ranking:
            chunk_id = str(chunk_id)
            if chunk_id not in seen:
                expanded.append((chunk_id, score))
                seen.add(chunk_id)
            frontier = [chunk_id]
            for distance in range(1, neighbor_window + 1):
                next_frontier: list[str] = []
                for current_id in frontier:
                    for neighbor_id in self.neighbor_chunk_ids.get(current_id, []):
                        if neighbor_id not in candidate_ids or neighbor_id in seen:
                            continue
                        expanded.append((neighbor_id, score - 0.0001 * distance))
                        seen.add(neighbor_id)
                        next_frontier.append(neighbor_id)
                frontier = next_frontier
        return expanded[:top_k]

    def _rerank_docmap_candidates(
        self,
        question: str,
        plan: dict[str, Any],
        candidates: pd.DataFrame,
        ranking: list[tuple[str, float]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not ranking:
            return ranking
        chunk_map = make_chunk_map(candidates)
        source_clause_map = dict(self._source_clauses(question))
        question_terms = content_terms(focused_source_query(question))
        scored: list[tuple[str, float]] = []
        for rank, (chunk_id, base_score) in enumerate(ranking, start=1):
            row = chunk_map.get(chunk_id)
            if not row:
                continue
            text = str(row.get("text") or "")
            doc_id = str(row.get("doc_id") or "")
            source = normalize_source(self.doc_sources.get(doc_id, ""))
            source_terms = content_terms(focused_source_query(source_clause_map.get(source) or question))
            text_terms = content_terms(text)
            overlap = len(text_terms & source_terms)
            q_overlap = len(text_terms & question_terms)
            score = (overlap * 2.0) + (q_overlap * 0.5) + (1.0 / (rank + 5)) + float(base_score)
            scored.append((chunk_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def _allocate_docmap_source_clauses(
        self,
        question: str,
        plan: dict[str, Any],
        candidates: pd.DataFrame,
        global_ranking: list[tuple[str, float]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        clauses = self._source_clauses(question)
        if len(clauses) < 2:
            return global_ranking[:top_k]

        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        candidate_chunk_ids = set(candidates["chunk_id"].tolist())
        chunk_map = make_chunk_map(candidates)
        source_debug: list[dict[str, Any]] = []
        quota = max(1, top_k // len(clauses))
        for source, clause in clauses:
            source_doc_ids = [
                doc_id
                for doc_id in (plan.get("doc_ids") or [])
                if normalize_source(self.doc_sources.get(str(doc_id), "")) == source
            ]
            if not source_doc_ids:
                continue
            source_chunk_ids: list[str] = []
            source_texts: list[str] = []
            for doc_id in source_doc_ids:
                cached = self.doc_cache.get(str(doc_id))
                if not cached:
                    continue
                for chunk_id, text in zip(cached["ids"], cached["texts"]):
                    if chunk_id not in candidate_chunk_ids:
                        continue
                    source_chunk_ids.append(chunk_id)
                    source_texts.append(text)
            if not source_chunk_ids:
                continue
            source_ranking = rrf_fuse(
                [
                    TfidfIndex(source_chunk_ids, source_texts).search(focused_source_query(clause), min(len(source_chunk_ids), max(quota * 8, 20))),
                    BM25Index(source_chunk_ids, source_texts).search(focused_source_query(clause), min(len(source_chunk_ids), max(quota * 8, 20))),
                ]
            )
            added = 0
            for chunk_id, score in source_ranking:
                if chunk_id in seen:
                    continue
                selected.append((chunk_id, score + 1.0))
                seen.add(chunk_id)
                added += 1
                if added >= quota or len(selected) >= top_k:
                    break
            source_debug.append(
                {
                    "source": source,
                    "clause": clause,
                    "doc_count": len(source_doc_ids),
                    "chunk_count": len(source_chunk_ids),
                    "added": added,
                }
            )

        for chunk_id, score in global_ranking:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                plan["docmap_source_allocation"] = source_debug
                return selected
        plan["docmap_source_allocation"] = source_debug
        return selected[:top_k]

    def _source_clauses(self, question: str) -> list[tuple[str, str]]:
        sources = sorted(self._mentioned_sources(question), key=len, reverse=True)
        if not sources:
            return []
        norm_q = normalize_source(question)
        split_parts = split_source_clause_parts(norm_q)
        clauses: list[tuple[str, str]] = []
        for source in sources:
            source_words = source.split()
            pattern = r"\b" + r"\s+".join(re.escape(word) for word in source_words) + r"\b"
            matching_part = ""
            for part in split_parts:
                if re.search(pattern, part):
                    matching_part = part
                    break
            search_text = matching_part or norm_q
            match = re.search(pattern, search_text)
            if not match:
                clauses.append((source, question))
                continue
            # Work on normalized text for robust source-span splitting; lexical
            # retrieval benefits from the same content words even if punctuation
            # is normalized away.
            start = max(0, match.start() - 180)
            end = min(len(search_text), match.end() + 260)
            clause = search_text[start:end]
            clauses.append((source, clause))
        return clauses

    def _retrieve_subqueries(
        self,
        question: str,
        plan: dict[str, Any],
        candidates: pd.DataFrame,
        top_k: int,
        global_ranking: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        if self.allocation_mode in {"clause_alloc", "graph_clause_alloc"}:
            clause_ranking = self._retrieve_clause_allocated(question, plan, candidates, top_k, global_ranking)
            if clause_ranking:
                return clause_ranking
            if self.allocation_mode == "graph_clause_alloc":
                graph_ranking = self._retrieve_graph_catalog_allocated(question, plan, candidates, top_k)
                if graph_ranking:
                    return graph_ranking
        if self.allocation_mode == "no_subquery":
            return []
        subqueries = plan.get("subqueries") or []
        if len(subqueries) < 2:
            return []

        sub_rankings: list[list[tuple[str, float]]] = []
        for subquery in subqueries:
            doc_id = subquery.get("doc_id")
            cached = self.doc_cache.get(str(doc_id))
            if not cached:
                sub_rankings.append([])
                continue
            candidate_ids = set(candidates["chunk_id"].tolist())
            cached_ids = cached["ids"]
            cached_texts = cached["texts"]
            if len(candidate_ids) == len(self.chunks) or set(cached_ids).issubset(candidate_ids):
                sub_ids = cached_ids
                sub_texts = cached_texts
                sub_bm25 = cached["bm25"]
                sub_tfidf = cached["tfidf"]
            else:
                sub_df = cached["df"][cached["df"]["chunk_id"].isin(candidate_ids)]
                if sub_df.empty:
                    sub_rankings.append([])
                    continue
                sub_ids = sub_df["chunk_id"].tolist()
                sub_texts = sub_df["text"].fillna("").tolist()
                sub_bm25 = BM25Index(sub_ids, sub_texts)
                sub_tfidf = TfidfIndex(sub_ids, sub_texts)
            sub_top = max(top_k * 8, 50)
            sub_vector = sub_tfidf.search(subquery.get("query") or question, sub_top)
            sub_sparse = sub_bm25.search(subquery.get("query") or question, sub_top)
            sub_rankings.append(rrf_fuse([sub_vector, sub_sparse]))

        # Treat each doc-specific subquery as a human-like scoped search pass, then
        # fuse it with the broad query ranking. A light document cap keeps one
        # routed evidence group from crowding out the others in the final context.
        subquery_weight = self._subquery_weight()
        weights = [1.0, *([subquery_weight] * len(sub_rankings))]
        fused = self._weighted_rrf([global_ranking, *sub_rankings], weights)
        if self.allocation_mode == "no_doc_cap":
            return fused
        return self._cap_by_doc(fused, candidates, top_k, max_per_doc=max(1, top_k // 2))

    def _retrieve_clause_allocated(
        self,
        question: str,
        plan: dict[str, Any],
        candidates: pd.DataFrame,
        top_k: int,
        global_ranking: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        clauses = parse_paperlib_clauses(question)
        if len(clauses) < 2:
            return []
        candidate_doc_ids = {
            str(doc_id)
            for doc_id in candidates["doc_id"].dropna().astype(str).tolist()
        }
        clause_debug: list[dict[str, Any]] = []
        clause_rankings: list[list[tuple[str, float]]] = []
        selected_doc_ids: list[str] = []
        for clause in clauses:
            if self.allocation_mode == "graph_clause_alloc":
                doc_ranking = self._rank_docs_for_clause_graph(clause, candidate_doc_ids, limit=12)
                per_clause_doc_budget = max(2, min(4, math.ceil(24 / max(1, len(clauses)))))
                doc_ids = [doc_id for doc_id, _score in doc_ranking[:per_clause_doc_budget]]
            else:
                doc_ranking = self._rank_docs_for_clause(clause, candidate_doc_ids, limit=6)
                doc_ids = [doc_id for doc_id, _score in doc_ranking[:2]]
            selected_doc_ids.extend(doc_id for doc_id in doc_ids if doc_id not in selected_doc_ids)
            ranking = self._rank_chunks_for_clause(
                clause,
                doc_ids,
                candidates,
                pool_size=max(top_k * 4, 30),
                use_doc_prior=self.allocation_mode == "graph_clause_alloc",
            )
            clause_rankings.append(ranking)
            clause_debug.append(
                {
                    "clause": clause,
                    "doc_ranking": doc_ranking[:6],
                    "selected_doc_ids": doc_ids,
                    "chunk_results": len(ranking),
                }
            )
        if not any(clause_rankings):
            return []

        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        quota = max(1, min(4, top_k // len(clause_rankings)))
        for ranking in clause_rankings:
            added = 0
            for chunk_id, score in ranking:
                if chunk_id in seen:
                    continue
                selected.append((chunk_id, score + 2.0))
                seen.add(chunk_id)
                added += 1
                if added >= quota or len(selected) >= top_k:
                    break

        # Use the remaining slots for the best clause/global results while
        # keeping documents diverse. This is the evidence-group safety net.
        fused = self._weighted_rrf([global_ranking, *clause_rankings], [0.5, *([5.0] * len(clause_rankings))])
        chunk_docs = dict(zip(candidates["chunk_id"], candidates["doc_id"]))
        doc_counts: dict[str, int] = defaultdict(int)
        for chunk_id, _score in selected:
            doc_counts[str(chunk_docs.get(chunk_id, ""))] += 1
        max_per_doc = max(1, top_k // max(2, len(clause_rankings)))
        for chunk_id, score in fused:
            if chunk_id in seen:
                continue
            doc_id = str(chunk_docs.get(chunk_id, ""))
            if doc_counts[doc_id] >= max_per_doc and len(selected) < top_k - 1:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            doc_counts[doc_id] += 1
            if len(selected) >= top_k:
                break
        for chunk_id, score in fused:
            if len(selected) >= top_k:
                break
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)

        plan["clause_allocation"] = {
            "mode": self.allocation_mode,
            "clauses": clause_debug,
            "selected_doc_ids": selected_doc_ids,
            "quota": quota,
        }
        return selected[:top_k]

    def _retrieve_graph_catalog_allocated(
        self,
        question: str,
        plan: dict[str, Any],
        candidates: pd.DataFrame,
        top_k: int,
    ) -> list[tuple[str, float]]:
        selected_doc_ids = [
            str(doc_id)
            for doc_id in ((plan.get("graph_catalog") or {}).get("selected_doc_ids") or plan.get("doc_ids") or [])
        ]
        if not selected_doc_ids:
            return []
        ranking = self._rank_chunks_for_catalog_docs(
            question,
            selected_doc_ids,
            candidates,
            pool_size=max(top_k * 8, 60),
        )
        allocated = self._allocate_graph_catalog_chunks(ranking, selected_doc_ids, candidates, top_k)
        if allocated:
            plan["graph_catalog_allocation"] = {
                "mode": self.allocation_mode,
                "selected_doc_ids": selected_doc_ids,
                "chunk_results": len(ranking),
                "top_doc_preserve_count": max(2, min(4, len(selected_doc_ids))),
                "chunks_per_preserved_doc": 2,
            }
        return allocated

    def _rank_docs_for_clause(
        self,
        clause: str,
        candidate_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[str, float]]:
        clause_norm = normalize_source(clause)
        clause_terms = content_terms(clause_norm)
        quoted = [normalize_source(value) for value in re.findall(r"`([^`]+)`", clause)]
        author_last_names = {
            normalize_source(match).split()[-1]
            for match in re.findall(r"first author\s+([^,;]+)", clause, flags=re.IGNORECASE)
            if normalize_source(match)
        }
        scored: list[tuple[str, float]] = []
        for doc_id in self.doc_ids:
            if candidate_doc_ids and doc_id not in candidate_doc_ids:
                continue
            doc_text = self.doc_texts[self.doc_ids.index(doc_id)]
            doc_norm = normalize_source(doc_text)
            doc_terms = content_terms(doc_norm)
            score = 0.0
            for phrase in quoted:
                if phrase and phrase in doc_norm:
                    score += 12.0
                else:
                    phrase_terms = content_terms(phrase)
                    if phrase_terms:
                        score += 2.0 * len(phrase_terms & doc_terms) / max(1, len(phrase_terms))
            for last_name in author_last_names:
                if last_name and last_name in doc_norm:
                    score += 4.0
            shelf_match = re.search(r"/paper_library/arxiv/([^` ;]+)/(\d{4})/", clause)
            if shelf_match:
                category = normalize_source(shelf_match.group(1))
                year = shelf_match.group(2)
                if category and category in doc_norm:
                    score += 2.0
                if year and year in doc_norm:
                    score += 1.0
            overlap = len(clause_terms & doc_terms)
            score += min(5.0, overlap * 0.25)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _rank_docs_for_clause_graph(
        self,
        clause: str,
        candidate_doc_ids: set[str],
        limit: int,
    ) -> list[tuple[str, float]]:
        query_norm = normalize_source(clause)
        query_terms = content_terms(query_norm)
        phrase_anchors = [normalize_source(value) for value in re.findall(r"`([^`]+)`", clause)]
        author_cues = [
            normalize_source(value)
            for value in re.findall(r"first author\s+([^,;]+)", clause, flags=re.IGNORECASE)
            if normalize_source(value)
        ]
        path_cues = [
            normalize_source(value)
            for value in re.findall(r"(/paper_library/arxiv/[^` ;]+/\d{4}/)", clause)
        ]

        searchable_doc_ids = [
            doc_id
            for doc_id in self.doc_ids
            if not candidate_doc_ids or doc_id in candidate_doc_ids
        ]
        if not searchable_doc_ids:
            return []

        sparse_scores: dict[str, float] = defaultdict(float)
        pool_size = min(len(searchable_doc_ids), max(limit * 6, 50))
        if len(searchable_doc_ids) == len(self.doc_ids):
            tfidf_ranking = self.doc_tfidf.search(clause, pool_size)
            bm25_ranking = self.doc_bm25.search(clause, pool_size)
        else:
            texts = [self.doc_texts[self.doc_index[doc_id]] for doc_id in searchable_doc_ids]
            tfidf_ranking = TfidfIndex(searchable_doc_ids, texts).search(clause, pool_size)
            bm25_ranking = BM25Index(searchable_doc_ids, texts).search(clause, pool_size)
        for rank, (doc_id, _score) in enumerate(tfidf_ranking, start=1):
            sparse_scores[doc_id] += 1.0 / (rank + 8)
        for rank, (doc_id, _score) in enumerate(bm25_ranking, start=1):
            sparse_scores[doc_id] += 1.0 / (rank + 8)

        expansion_scores: dict[str, float] = defaultdict(float)
        n_docs = max(1, len(self.doc_ids))
        candidate_doc_set = set(searchable_doc_ids)
        for term in query_terms:
            docs = self.term_to_docs.get(term) or set()
            if not docs:
                continue
            idf = math.log(1.0 + n_docs / (1.0 + len(docs)))
            for doc_id in docs:
                if doc_id in candidate_doc_set:
                    expansion_scores[doc_id] += idf

        scored: list[tuple[str, float]] = []
        for doc_id in searchable_doc_ids:
            doc_norm = self.doc_norms.get(doc_id, "")
            doc_terms = self.doc_terms.get(doc_id, set())
            score = sparse_scores.get(doc_id, 0.0) * 10.0 + expansion_scores.get(doc_id, 0.0)
            for phrase in phrase_anchors:
                phrase_terms = content_terms(phrase)
                if not phrase_terms:
                    continue
                if phrase and phrase in doc_norm:
                    score += 14.0
                else:
                    overlap = len(phrase_terms & doc_terms)
                    if overlap:
                        score += 7.0 * overlap / max(1, len(phrase_terms))
            for cue in path_cues:
                cue_terms = content_terms(cue)
                if cue and cue in doc_norm:
                    score += 6.0
                elif cue_terms:
                    score += 2.0 * len(cue_terms & doc_terms) / max(1, len(cue_terms))
            for author in author_cues:
                author_terms = content_terms(author)
                last_name = author.split()[-1] if author.split() else ""
                if author and author in doc_norm:
                    score += 8.0
                elif last_name and last_name in doc_terms:
                    score += 5.0
                elif author_terms:
                    score += 2.0 * len(author_terms & doc_terms)
            score += min(4.0, 0.2 * len(query_terms & doc_terms))
            if score > 0:
                scored.append((doc_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _rank_chunks_for_clause(
        self,
        clause: str,
        doc_ids: list[str],
        candidates: pd.DataFrame,
        pool_size: int,
        use_doc_prior: bool = False,
    ) -> list[tuple[str, float]]:
        candidate_ids = set(candidates["chunk_id"].tolist())
        rankings: list[list[tuple[str, float]]] = []
        query = clause_query_text(clause)
        chunk_doc_lookup: dict[str, str] = {}
        for doc_id in doc_ids:
            cached = self.doc_cache.get(str(doc_id))
            if not cached:
                continue
            doc_df = cached["df"][cached["df"]["chunk_id"].isin(candidate_ids)]
            if doc_df.empty:
                continue
            ids = doc_df["chunk_id"].tolist()
            texts = doc_df["text"].fillna("").tolist()
            chunk_doc_lookup.update({str(chunk_id): str(doc_id) for chunk_id in ids})
            bm25 = BM25Index(ids, texts)
            tfidf = TfidfIndex(ids, texts)
            top = min(len(ids), pool_size)
            rankings.append(rrf_fuse([tfidf.search(query, top), bm25.search(query, top)]))
        if not rankings:
            return []
        fused = self._weighted_rrf(rankings, [1.0] * len(rankings))
        if not use_doc_prior:
            return fused
        doc_prior = {
            doc_id: 1.0 / (rank + 4)
            for rank, doc_id in enumerate(doc_ids, start=1)
        }
        rescored = [
            (chunk_id, score + doc_prior.get(chunk_doc_lookup.get(str(chunk_id), ""), 0.0))
            for chunk_id, score in fused
        ]
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored

    def _rank_chunks_for_catalog_docs(
        self,
        query: str,
        doc_ids: list[str],
        candidates: pd.DataFrame,
        pool_size: int,
    ) -> list[tuple[str, float]]:
        candidate_ids = set(candidates["chunk_id"].tolist())
        chunk_ids: list[str] = []
        chunk_texts: list[str] = []
        for doc_id in doc_ids:
            cached = self.doc_cache.get(str(doc_id))
            if not cached:
                continue
            doc_df = cached["df"][cached["df"]["chunk_id"].isin(candidate_ids)]
            if doc_df.empty:
                continue
            chunk_ids.extend(str(chunk_id) for chunk_id in doc_df["chunk_id"].tolist())
            chunk_texts.extend(doc_df["text"].fillna("").tolist())
        if not chunk_ids:
            return []
        top = min(len(chunk_ids), pool_size)
        fused = rrf_fuse(
            [
                TfidfIndex(chunk_ids, chunk_texts).search(query, top),
                BM25Index(chunk_ids, chunk_texts).search(query, top),
            ]
        )
        doc_prior = {
            doc_id: 1.0 / (rank + 4)
            for rank, doc_id in enumerate(doc_ids, start=1)
        }
        chunk_docs = {
            str(row["chunk_id"]): str(row["doc_id"])
            for row in candidates.to_dict(orient="records")
        }
        rescored = [
            (chunk_id, score + doc_prior.get(chunk_docs.get(str(chunk_id), ""), 0.0))
            for chunk_id, score in fused
        ]
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored

    def _allocate_graph_catalog_chunks(
        self,
        ranking: list[tuple[str, float]],
        selected_doc_ids: list[str],
        candidates: pd.DataFrame,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not ranking:
            return []
        chunk_docs = {
            str(row["chunk_id"]): str(row["doc_id"])
            for row in candidates.to_dict(orient="records")
        }
        by_doc: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for chunk_id, score in ranking:
            doc_id = chunk_docs.get(str(chunk_id), "")
            if doc_id:
                by_doc[doc_id].append((chunk_id, score))

        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        for doc_id in selected_doc_ids[: max(2, min(4, len(selected_doc_ids)))]:
            added = 0
            for chunk_id, score in by_doc.get(doc_id, []):
                if chunk_id in seen:
                    continue
                selected.append((chunk_id, score + 1.0))
                seen.add(chunk_id)
                added += 1
                if added >= 2 or len(selected) >= top_k:
                    break
            if len(selected) >= top_k:
                return selected[:top_k]

        for chunk_id, score in ranking:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break
        return selected[:top_k]

    def _subquery_weight(self) -> float:
        if self.allocation_mode.startswith("subquery_weight_"):
            return float(self.allocation_mode.rsplit("_", 1)[-1])
        return 4.0

    @staticmethod
    def _weighted_rrf(
        rankings: Iterable[list[tuple[str, float]]],
        weights: Iterable[float],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for ranking, weight in zip(rankings, weights):
            for rank, (chunk_id, _score) in enumerate(ranking, start=1):
                scores[chunk_id] += weight / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    @staticmethod
    def _cap_by_doc(
        ranking: list[tuple[str, float]],
        candidates: pd.DataFrame,
        top_k: int,
        max_per_doc: int,
    ) -> list[tuple[str, float]]:
        chunk_docs = dict(zip(candidates["chunk_id"], candidates["doc_id"]))
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        doc_counts: dict[str, int] = defaultdict(int)
        for chunk_id, score in ranking:
            doc_id = str(chunk_docs.get(chunk_id, ""))
            if doc_counts[doc_id] >= max_per_doc:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            doc_counts[doc_id] += 1
            if len(selected) >= top_k:
                return selected

        for chunk_id, score in ranking:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            if len(selected) >= top_k:
                break
        return selected

    @staticmethod
    def _diversify_by_doc(
        ranking: list[tuple[str, float]],
        chunk_map: dict[str, dict[str, Any]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        """Round-robin chunks across documents for multi-doc questions."""
        by_doc: dict[str, list[tuple[str, float]]] = {}
        doc_order: list[str] = []
        for chunk_id, score in ranking:
            doc_id = str(chunk_map[chunk_id].get("doc_id"))
            if doc_id not in by_doc:
                by_doc[doc_id] = []
                doc_order.append(doc_id)
            by_doc[doc_id].append((chunk_id, score))

        selected: list[tuple[str, float]] = []
        seen = set()
        while len(selected) < top_k:
            progressed = False
            for doc_id in doc_order:
                queue = by_doc.get(doc_id) or []
                while queue and queue[0][0] in seen:
                    queue.pop(0)
                if not queue:
                    continue
                item = queue.pop(0)
                selected.append(item)
                seen.add(item[0])
                progressed = True
                if len(selected) >= top_k:
                    break
            if not progressed:
                break

        if len(selected) < top_k:
            for item in ranking:
                if item[0] not in seen:
                    selected.append(item)
                    seen.add(item[0])
                    if len(selected) >= top_k:
                        break
        return selected


def normalize_source(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def focused_source_query(clause: str) -> str:
    """Keep source-local discriminative terms while dropping question glue."""
    raw = clause or ""
    quoted = re.findall(r"'([^']{3,120})'|\"([^\"]{3,120})\"", raw)
    quoted_terms = [a or b for a, b in quoted]
    normalized = normalize_source(raw)
    stopwords = {
        "article",
        "suggest",
        "suggests",
        "indicate",
        "indicates",
        "while",
        "does",
        "did",
        "both",
        "from",
        "that",
        "with",
        "about",
        "claim",
        "claims",
        "report",
        "reports",
        "according",
        "whether",
        "same",
        "different",
        "source",
        "news",
    }
    tokens = [
        token
        for token in normalized.split()
        if len(token) >= 3 and token not in stopwords
    ]
    # De-duplicate while preserving order; repeated terms from article titles
    # are useful once, not as broad source noise.
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique_tokens.append(token)
    query = " ".join([*quoted_terms, *unique_tokens[:36]])
    return query or raw


def split_source_clause_parts(norm_question: str) -> list[str]:
    parts = [
        part.strip()
        for part in re.split(
            r"\b(?:while|whereas|and while|but while|however|meanwhile)\b",
            norm_question or "",
        )
        if part.strip()
    ]
    if len(parts) >= 2:
        return parts
    return [norm_question]


def parse_paperlib_clauses(question: str) -> list[str]:
    lowered_question = question.lower()
    body = question
    marker = "Retrieve the abstract-level"
    if marker in body:
        body = body.split(marker, 1)[0]
    for marker in [
        "For each paper,",
        "Return one abstract-level",
        "Return the abstract-level",
    ]:
        if marker in body:
            body = body.split(marker, 1)[0]
    clause_patterns = [
        (
            r"(?:One|another|a third|the other)\s+should\s+come\s+from\s+"
            r".+?(?=;\s+(?:another|a third|the other)\s+should\s+come\s+from|\.?\s*$)"
        ),
        (
            r"(?:and\s+)?for\s+the\s+(?:first|second|third|other)\s+(?:paper|document|source),\s+use\s+"
            r".+?(?=(?:[.;]\s+)(?:and\s+)?for\s+the\s+(?:first|second|third|other)\s+"
            r"(?:paper|document|source),\s+use|(?:[.;]\s+)?do\s+not\s+answer\b|\.?\s*$)"
        ),
        (
            r"(?:and\s+)?for\s+the\s+(?:paper|research material|non-paper material|material|source|document),\s+use\s+"
            r".+?(?=(?:[.;]\s+)(?:and\s+)?for\s+the\s+"
            r"(?:paper|research material|non-paper material|material|source|document),\s+use|"
            r"(?:[.;]\s+)?do\s+not\s+answer\b|\.?\s*$)"
        ),
    ]
    clauses: list[str] = []
    for pattern in clause_patterns:
        matches = list(re.finditer(pattern, body, flags=re.IGNORECASE | re.DOTALL))
        clauses = []
        for match in matches:
            clause = match.group(0)
            clause = re.sub(r"\s+", " ", clause).strip(" ;.")
            clause = re.sub(r"\s+Do\s+not\s+answer\b.*$", "", clause, flags=re.IGNORECASE).strip(" ;.")
            if clause:
                clauses.append(clause)
        if len(clauses) >= 2:
            return clauses[:4]
    if "should come from" in lowered_question:
        parts = [
            part.strip(" ;.")
            for part in re.split(r";\s*(?:another|a third|the other) should come from", body, flags=re.IGNORECASE)
            if part.strip()
        ]
        if len(parts) >= 2:
            first = parts[0]
            if "one should come from" in first.lower():
                clauses.append(first)
            for part in parts[1:]:
                clauses.append("another should come from " + part)
    return clauses[:4]


def clause_query_text(clause: str) -> str:
    quoted = re.findall(r"`([^`]+)`", clause)
    author_bits = re.findall(r"first author\s+([^,;]+)", clause, flags=re.IGNORECASE)
    topic_match = re.search(r"around\s+(.+?)(?:;|\.|$)", clause, flags=re.IGNORECASE)
    topic = topic_match.group(1) if topic_match else ""
    normalized = normalize_source(clause)
    stopwords = {
        "using",
        "folder",
        "style",
        "paper",
        "library",
        "metadata",
        "compare",
        "distinct",
        "should",
        "come",
        "from",
        "associated",
        "first",
        "author",
        "have",
        "title",
        "cues",
        "around",
        "broad",
        "topic",
        "retrieve",
        "abstract",
        "level",
        "claim",
        "result",
        "evidence",
        "other",
        "one",
        "the",
        "and",
        "with",
    }
    tokens = [
        token
        for token in normalized.split()
        if len(token) >= 3 and token not in stopwords and not token.isdigit()
    ]
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique_tokens.append(token)
    return " ".join([*quoted, *author_bits, topic, *unique_tokens[:24]]).strip() or clause


def content_terms(text: str) -> set[str]:
    stopwords = {
        "article",
        "suggest",
        "suggests",
        "indicate",
        "indicates",
        "while",
        "does",
        "did",
        "both",
        "from",
        "that",
        "with",
        "about",
        "claim",
        "claims",
        "report",
        "reports",
        "according",
        "whether",
        "same",
        "different",
        "source",
        "news",
        "this",
        "their",
        "they",
        "have",
        "were",
        "was",
        "are",
        "and",
        "the",
        "for",
        "into",
    }
    return {
        token
        for token in normalize_source(text).split()
        if len(token) >= 3 and token not in stopwords
    }
