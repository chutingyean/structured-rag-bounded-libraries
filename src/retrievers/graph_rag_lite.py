from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .common import BM25Index, TfidfIndex, attach_chunks, dataframe_records, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from .tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses
except ImportError:  # pragma: no cover
    from common import BM25Index, TfidfIndex, attach_chunks, dataframe_records, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses


class GraphRAGLiteRetriever:
    """Lightweight GraphRAG-style retriever.

    This is not Microsoft GraphRAG. It is a deterministic baseline that builds a
    small entity/document graph from available document metadata, titles,
    aliases, paths, and section summaries, then expands query anchors through
    graph terms to select documents before local chunk retrieval.
    """

    name = "graph_rag_lite"

    def __init__(
        self,
        artifacts_dir: Path,
        doc_budget: int = 24,
        chunks_per_doc: int = 2,
        clause_aware: bool = False,
    ):
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.doc_budget = max(2, int(doc_budget))
        self.chunks_per_doc = max(1, int(chunks_per_doc))
        self.clause_aware = clause_aware
        self.chunk_map = make_chunk_map(self.chunks)
        self.doc_records = self.documents.set_index("doc_id").to_dict(orient="index")
        self.doc_ids, self.doc_texts, self.doc_terms, self.doc_norms = self._build_doc_graph_rows()
        self.doc_index = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.term_to_docs = self._build_term_to_docs()
        self.doc_bm25 = BM25Index(self.doc_ids, self.doc_texts)
        self.doc_tfidf = TfidfIndex(self.doc_ids, self.doc_texts)
        self.doc_cache = self._build_doc_cache()

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        clauses = parse_paperlib_clauses(question) if self.clause_aware else []
        if len(clauses) >= 2:
            ranking, selected_doc_ids, plan = self._retrieve_clause_graph(question, clauses, top_k)
        else:
            ranking, selected_doc_ids, plan = self._retrieve_graph(question, top_k)

        if not ranking:
            return []

        selected_doc_set = set(selected_doc_ids)
        candidates = self.chunks[self.chunks["doc_id"].astype(str).isin(selected_doc_set)].copy()
        if candidates.empty:
            candidates = self.chunks.copy()
        rows = attach_chunks(ranking[:top_k], self.chunk_map)
        for row in rows:
            row["query_plan"] = plan
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(candidates))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return rows

    def _build_doc_graph_rows(self) -> tuple[list[str], list[str], dict[str, set[str]], dict[str, str]]:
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
        doc_texts: list[str] = []
        doc_terms: dict[str, set[str]] = {}
        doc_norms: dict[str, str] = {}
        for row in dataframe_records(self.documents):
            doc_id = str(row["doc_id"])
            metadata = parse_metadata(row.get("metadata"))
            aliases = metadata.get("aliases") or []
            authors = metadata.get("authors") or []
            categories = metadata.get("categories") or []
            source_pointer = metadata.get("source_pointer") or {}
            fields = [
                str(row.get("title") or ""),
                str(row.get("title") or ""),
                str(row.get("filename") or ""),
                str(row.get("path") or ""),
                str(row.get("source_uri") or ""),
                str(metadata.get("arxiv_id") or ""),
                " ".join(str(item) for item in aliases),
                " ".join(str(item) for item in authors),
                str(metadata.get("primary_category") or ""),
                " ".join(str(item) for item in categories),
                str(metadata.get("published_at") or "")[:10],
                str(metadata.get("updated_at") or "")[:10],
                str(source_pointer.get("source_id") or ""),
                str(section_summaries.get(doc_id) or ""),
                str(chunk_texts.get(doc_id) or "")[:2500],
            ]
            text = " ".join(field for field in fields if field)
            norm = normalize_source(text)
            doc_ids.append(doc_id)
            doc_texts.append(text)
            doc_terms[doc_id] = content_terms(norm)
            doc_norms[doc_id] = norm
        return doc_ids, doc_texts, doc_terms, doc_norms

    def _build_term_to_docs(self) -> dict[str, set[str]]:
        term_to_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, terms in self.doc_terms.items():
            for term in terms:
                term_to_docs[term].add(doc_id)
        return term_to_docs

    def _build_doc_cache(self) -> dict[str, dict[str, Any]]:
        cache: dict[str, dict[str, Any]] = {}
        for doc_id, doc_df in self.chunks.groupby("doc_id", sort=False):
            ids = [str(value) for value in doc_df["chunk_id"].tolist()]
            texts = doc_df["text"].fillna("").tolist()
            cache[str(doc_id)] = {
                "df": doc_df.copy(),
                "ids": ids,
                "texts": texts,
                "bm25": BM25Index(ids, texts),
                "tfidf": TfidfIndex(ids, texts),
            }
        return cache

    def _retrieve_graph(self, question: str, top_k: int) -> tuple[list[tuple[str, float]], list[str], dict[str, Any]]:
        doc_ranking = self._rank_docs_by_graph(question, self.doc_budget)
        selected_doc_ids = [doc_id for doc_id, _score in doc_ranking[: self.doc_budget]]
        if not selected_doc_ids:
            selected_doc_ids = self.doc_ids[: self.doc_budget]
        chunk_ranking = self._rank_chunks_for_docs(question, selected_doc_ids, pool_size=max(top_k * 8, 60))
        ranking = self._allocate_graph_chunks(chunk_ranking, selected_doc_ids, top_k)
        plan = {
            "planner_mode": "graph_rag_lite",
            "clause_aware": False,
            "doc_budget": self.doc_budget,
            "selected_doc_ids": selected_doc_ids,
            "doc_ranking": doc_ranking[: min(12, len(doc_ranking))],
            "graph_node_count": len(self.term_to_docs) + len(self.doc_ids),
        }
        return ranking, selected_doc_ids, plan

    def _retrieve_clause_graph(
        self,
        question: str,
        clauses: list[str],
        top_k: int,
    ) -> tuple[list[tuple[str, float]], list[str], dict[str, Any]]:
        clause_rankings: list[list[tuple[str, float]]] = []
        selected_doc_ids: list[str] = []
        clause_debug: list[dict[str, Any]] = []
        per_clause_doc_budget = max(2, min(4, math.ceil(self.doc_budget / max(1, len(clauses)))))

        for clause in clauses:
            doc_ranking = self._rank_docs_by_graph(clause, limit=max(8, per_clause_doc_budget * 3))
            clause_doc_ids = [doc_id for doc_id, _score in doc_ranking[:per_clause_doc_budget]]
            for doc_id in clause_doc_ids:
                if doc_id not in selected_doc_ids:
                    selected_doc_ids.append(doc_id)
            query = clause_query_text(clause)
            chunk_ranking = self._rank_chunks_for_docs(query, clause_doc_ids, pool_size=max(top_k * 4, 30))
            clause_rankings.append(chunk_ranking)
            clause_debug.append(
                {
                    "clause": clause,
                    "query": query,
                    "doc_ranking": doc_ranking[:6],
                    "selected_doc_ids": clause_doc_ids,
                    "chunk_results": len(chunk_ranking),
                }
            )

        if not selected_doc_ids:
            return self._retrieve_graph(question, top_k)

        global_ranking = self._rank_chunks_for_docs(question, selected_doc_ids, pool_size=max(top_k * 8, 60))
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        quota = max(1, min(4, top_k // max(1, len(clause_rankings))))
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

        fused = self._weighted_rrf([global_ranking, *clause_rankings], [0.5, *([4.0] * len(clause_rankings))])
        selected_doc_set = set(selected_doc_ids)
        chunk_docs = {
            str(row["chunk_id"]): str(row["doc_id"])
            for row in dataframe_records(self.chunks[self.chunks["doc_id"].astype(str).isin(selected_doc_set)])
        }
        doc_counts: dict[str, int] = defaultdict(int)
        max_per_doc = max(1, top_k // max(2, len(clause_rankings)))
        for chunk_id, _score in selected:
            doc_counts[chunk_docs.get(str(chunk_id), "")] += 1
        for chunk_id, score in fused:
            if chunk_id in seen:
                continue
            doc_id = chunk_docs.get(str(chunk_id), "")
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

        plan = {
            "planner_mode": "graph_rag_lite",
            "clause_aware": True,
            "doc_budget": self.doc_budget,
            "selected_doc_ids": selected_doc_ids,
            "clause_allocation": {
                "quota": quota,
                "clauses": clause_debug,
            },
            "graph_node_count": len(self.term_to_docs) + len(self.doc_ids),
        }
        return selected[:top_k], selected_doc_ids, plan

    def _rank_docs_by_graph(self, query: str, limit: int) -> list[tuple[str, float]]:
        query_norm = normalize_source(query)
        query_terms = content_terms(query_norm)
        phrase_anchors = [normalize_source(value) for value in re.findall(r"`([^`]+)`", query)]
        author_cues = [
            normalize_source(value)
            for value in re.findall(r"first author\s+([^,;]+)", query, flags=re.IGNORECASE)
            if normalize_source(value)
        ]
        path_cues = [normalize_source(value) for value in re.findall(r"(/paper_library/arxiv/[^` ;]+/\d{4}/)", query)]

        sparse_scores: dict[str, float] = {}
        doc_pool = max(limit * 6, 50)
        for rank, (doc_id, _score) in enumerate(self.doc_tfidf.search(query, doc_pool), start=1):
            sparse_scores[doc_id] = sparse_scores.get(doc_id, 0.0) + 1.0 / (rank + 8)
        for rank, (doc_id, _score) in enumerate(self.doc_bm25.search(query, doc_pool), start=1):
            sparse_scores[doc_id] = sparse_scores.get(doc_id, 0.0) + 1.0 / (rank + 8)

        expansion_scores: dict[str, float] = defaultdict(float)
        n_docs = max(1, len(self.doc_ids))
        for term in query_terms:
            docs = self.term_to_docs.get(term) or set()
            if not docs:
                continue
            # Very broad graph terms behave like weak community labels; keep them
            # but downweight them so a frequent topic cannot drown title/author
            # anchors.
            idf = math.log(1.0 + n_docs / (1.0 + len(docs)))
            for doc_id in docs:
                expansion_scores[doc_id] += idf

        scored: list[tuple[str, float]] = []
        for doc_id in self.doc_ids:
            doc_norm = self.doc_norms.get(doc_id, "")
            doc_terms = self.doc_terms.get(doc_id, set())
            score = sparse_scores.get(doc_id, 0.0) * 10.0 + expansion_scores.get(doc_id, 0.0)
            for phrase in phrase_anchors:
                phrase_terms = content_terms(phrase)
                if not phrase_terms:
                    continue
                if phrase in doc_norm:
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

    def _rank_chunks_for_docs(
        self,
        query: str,
        doc_ids: list[str],
        pool_size: int,
    ) -> list[tuple[str, float]]:
        chunk_ids: list[str] = []
        chunk_texts: list[str] = []
        for doc_id in doc_ids:
            cached = self.doc_cache.get(str(doc_id))
            if not cached:
                continue
            chunk_ids.extend(cached["ids"])
            chunk_texts.extend(cached["texts"])
        if not chunk_ids:
            return []
        top = min(len(chunk_ids), pool_size)
        rankings = [
            TfidfIndex(chunk_ids, chunk_texts).search(query, top),
            BM25Index(chunk_ids, chunk_texts).search(query, top),
        ]
        fused = rrf_fuse(rankings)
        doc_prior = {doc_id: 1.0 / (rank + 4) for rank, doc_id in enumerate(doc_ids, start=1)}
        chunk_docs = {
            chunk_id: str((self.chunk_map.get(chunk_id) or {}).get("doc_id") or "")
            for chunk_id in chunk_ids
        }
        rescored = [
            (chunk_id, score + doc_prior.get(chunk_docs.get(chunk_id, ""), 0.0))
            for chunk_id, score in fused
        ]
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored

    def _allocate_graph_chunks(
        self,
        ranking: list[tuple[str, float]],
        selected_doc_ids: list[str],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not ranking:
            return []
        selected_doc_set = set(selected_doc_ids)
        chunk_docs = {
            str(row["chunk_id"]): str(row["doc_id"])
            for row in dataframe_records(self.chunks[self.chunks["doc_id"].astype(str).isin(selected_doc_set)])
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
                if added >= self.chunks_per_doc or len(selected) >= top_k:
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

    @staticmethod
    def _weighted_rrf(
        rankings: list[list[tuple[str, float]]],
        weights: list[float],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for ranking, weight in zip(rankings, weights):
            for rank, (chunk_id, _score) in enumerate(ranking, start=1):
                scores[chunk_id] += weight / (k + rank)
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class GraphRAGLiteClauseRetriever(GraphRAGLiteRetriever):
    name = "graph_rag_lite_clause"

    def __init__(self, artifacts_dir: Path):
        super().__init__(artifacts_dir, doc_budget=24, chunks_per_doc=2, clause_aware=True)
