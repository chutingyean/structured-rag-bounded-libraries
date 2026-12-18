from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .common import BM25Index, TfidfIndex, dataframe_records, parse_metadata, rrf_fuse
    from .dense import DenseChunkIndex, build_chunk_index_texts
    from .semble_search import SembleDirectRetriever
    from .tree_routed import content_terms, normalize_source
except ImportError:  # pragma: no cover
    from common import BM25Index, TfidfIndex, dataframe_records, parse_metadata, rrf_fuse
    from dense import DenseChunkIndex, build_chunk_index_texts
    from semble_search import SembleDirectRetriever
    from tree_routed import content_terms, normalize_source


class OrganizedLitSearchRetriever(SembleDirectRetriever):
    name = "organized_litsearch_soft"

    mode = "soft_rerank"

    def __init__(self, artifacts_dir: Path):
        super().__init__(artifacts_dir)
        self.paper_catalog = self._load_jsonl(artifacts_dir / "paper_catalog.jsonl")
        self.catalog_by_doc = {str(row.get("doc_id")): row for row in self.paper_catalog}
        self.topic_catalog = self._load_topic_catalog(artifacts_dir / "topic_catalog.json")
        self.citation_graph = self._load_citation_graph(artifacts_dir / "citation_graph.json")
        self.doc_to_chunks = self._build_doc_to_chunks()
        self.doc_ids, self.doc_texts = self._build_catalog_index_rows()
        self.doc_bm25 = BM25Index(self.doc_ids, self.doc_texts)
        self.doc_tfidf = TfidfIndex(self.doc_ids, self.doc_texts)
        self.topic_ids, self.topic_texts, self.topic_doc_ids = self._build_topic_index_rows()
        self.topic_bm25 = BM25Index(self.topic_ids, self.topic_texts)
        self.topic_tfidf = TfidfIndex(self.topic_ids, self.topic_texts)

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        rows = []
        if not path.exists():
            return rows
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    @staticmethod
    def _load_topic_catalog(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("topics") or []

    @staticmethod
    def _load_citation_graph(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"incoming": {}, "outgoing": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def _build_doc_to_chunks(self) -> dict[str, list[str]]:
        doc_to_chunks: dict[str, list[str]] = defaultdict(list)
        ordered = self.chunks.copy()
        ordered["_chunk_index_sort"] = ordered["chunk_index"].fillna(0).astype(int)
        ordered = ordered.sort_values(["doc_id", "_chunk_index_sort"], kind="stable")
        for row in dataframe_records(ordered):
            doc_to_chunks[str(row["doc_id"])].append(str(row["chunk_id"]))
        return dict(doc_to_chunks)

    def _build_catalog_index_rows(self) -> tuple[list[str], list[str]]:
        doc_ids: list[str] = []
        texts: list[str] = []
        for row in self.paper_catalog:
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            fields = [
                str(row.get("title") or ""),
                str(row.get("topic_label") or ""),
                " ".join(str(item) for item in row.get("core_problem") or []),
                " ".join(str(item) for item in row.get("methods") or []),
                " ".join(str(item) for item in row.get("datasets") or []),
                " ".join(str(item) for item in row.get("entities") or []),
                " ".join(str(item) for item in row.get("routing_phrases") or []),
                " ".join(str(item) for item in row.get("key_terms") or []),
            ]
            doc_ids.append(doc_id)
            texts.append(" ".join(field for field in fields if field))
        return doc_ids, texts

    def _build_topic_index_rows(self) -> tuple[list[str], list[str], dict[str, list[str]]]:
        topic_ids: list[str] = []
        topic_texts: list[str] = []
        topic_doc_ids: dict[str, list[str]] = {}
        for row in self.topic_catalog:
            topic_id = str(row.get("topic_id"))
            terms = row.get("terms") or []
            text = " ".join([str(row.get("label") or ""), *[str(term) for term in terms]])
            topic_ids.append(topic_id)
            topic_texts.append(text)
            topic_doc_ids[topic_id] = [str(doc_id) for doc_id in row.get("doc_ids") or []]
        return topic_ids, topic_texts, topic_doc_ids

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        candidate_pool = max(top_k * 8, 160)
        direct_rows = self._direct_rows(question, candidate_pool)
        if self.mode == "adaptive" and self._should_hard_route(question):
            return self._hard_route(question, direct_rows, top_k)

        catalog_scores = self._catalog_doc_scores(question, limit=max(candidate_pool, 240))
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=8)
        citation_scores = self._citation_scores(direct_rows, catalog_scores, topic_docs)

        if self.mode == "citation_expand":
            candidate_doc_ids = self._candidate_docs_with_citations(direct_rows, catalog_scores, topic_docs)
        else:
            candidate_doc_ids = self._candidate_docs(direct_rows, catalog_scores, topic_docs)

        rows = self._rank_candidate_docs(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_rows=direct_rows,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
            top_k=top_k,
        )
        plan = {
            "planner_mode": self.name,
            "mode": self.mode,
            "candidate_pool": candidate_pool,
            "candidate_doc_count": len(candidate_doc_ids),
            "top_topics": topic_scores[:8],
            "uses_gold_labels": False,
        }
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = len(candidate_doc_ids)
            row["scoped_candidate_count"] = len(candidate_doc_ids)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return rows

    def _direct_rows(self, question: str, top_k: int) -> list[dict[str, Any]]:
        results = self.index.search(question, top_k=top_k, mode="hybrid")
        return self._rows_from_results(results, top_k)

    def _catalog_doc_scores(self, question: str, limit: int) -> dict[str, float]:
        bm25 = self.doc_bm25.search(question, top_k=limit)
        tfidf = self.doc_tfidf.search(question, top_k=limit)
        scores: dict[str, float] = defaultdict(float)
        for weight, ranking in [(1.0, bm25), (1.0, tfidf)]:
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                scores[str(doc_id)] += weight * (1.0 / (60 + rank)) + 0.002 * float(score)
        return dict(scores)

    def _topic_doc_scores(self, question: str, limit: int) -> tuple[list[tuple[str, float]], dict[str, float]]:
        bm25 = self.topic_bm25.search(question, top_k=limit)
        tfidf = self.topic_tfidf.search(question, top_k=limit)
        topic_scores: dict[str, float] = defaultdict(float)
        for weight, ranking in [(1.0, bm25), (1.0, tfidf)]:
            for rank, (topic_id, score) in enumerate(ranking, start=1):
                topic_scores[str(topic_id)] += weight * (1.0 / (60 + rank)) + 0.002 * float(score)
        ranked_topics = sorted(topic_scores.items(), key=lambda item: item[1], reverse=True)
        doc_scores: dict[str, float] = defaultdict(float)
        for topic_rank, (topic_id, topic_score) in enumerate(ranked_topics[:limit], start=1):
            docs = self.topic_doc_ids.get(str(topic_id)) or []
            boost = float(topic_score) / max(1.0, math.log2(2 + len(docs)))
            for doc_id in docs:
                doc_scores[str(doc_id)] += boost
        return ranked_topics, dict(doc_scores)

    def _citation_scores(
        self,
        direct_rows: list[dict[str, Any]],
        catalog_scores: dict[str, float],
        topic_docs: dict[str, float],
    ) -> dict[str, float]:
        seeds: list[str] = []
        for row in direct_rows[:40]:
            doc_id = str(row.get("doc_id") or "")
            if doc_id and doc_id not in seeds:
                seeds.append(doc_id)
        for doc_id, _score in sorted(catalog_scores.items(), key=lambda item: item[1], reverse=True)[:40]:
            if doc_id not in seeds:
                seeds.append(doc_id)
        for doc_id, _score in sorted(topic_docs.items(), key=lambda item: item[1], reverse=True)[:40]:
            if doc_id not in seeds:
                seeds.append(doc_id)
        incoming = self.citation_graph.get("incoming") or {}
        outgoing = self.citation_graph.get("outgoing") or {}
        scores: dict[str, float] = defaultdict(float)
        for rank, doc_id in enumerate(seeds, start=1):
            base = 1.0 / (60 + rank)
            for neighbor in (incoming.get(doc_id) or [])[:20]:
                scores[str(neighbor)] += base
            for neighbor in (outgoing.get(doc_id) or [])[:20]:
                scores[str(neighbor)] += base * 0.8
        return dict(scores)

    def _candidate_docs(
        self,
        direct_rows: list[dict[str, Any]],
        catalog_scores: dict[str, float],
        topic_docs: dict[str, float],
    ) -> list[str]:
        doc_ids: list[str] = []
        for row in direct_rows:
            doc_id = str(row.get("doc_id") or "")
            if doc_id and doc_id not in doc_ids:
                doc_ids.append(doc_id)
        for source in (catalog_scores, topic_docs):
            for doc_id, _score in sorted(source.items(), key=lambda item: item[1], reverse=True)[:240]:
                if doc_id not in doc_ids:
                    doc_ids.append(doc_id)
        return doc_ids[:500]

    def _candidate_docs_with_citations(
        self,
        direct_rows: list[dict[str, Any]],
        catalog_scores: dict[str, float],
        topic_docs: dict[str, float],
    ) -> list[str]:
        doc_ids = self._candidate_docs(direct_rows, catalog_scores, topic_docs)
        incoming = self.citation_graph.get("incoming") or {}
        outgoing = self.citation_graph.get("outgoing") or {}
        for doc_id in list(doc_ids[:120]):
            for neighbor in [*(incoming.get(doc_id) or [])[:10], *(outgoing.get(doc_id) or [])[:10]]:
                neighbor = str(neighbor)
                if neighbor not in doc_ids:
                    doc_ids.append(neighbor)
        return doc_ids[:800]

    def _rank_candidate_docs(
        self,
        question: str,
        candidate_doc_ids: list[str],
        direct_rows: list[dict[str, Any]],
        catalog_scores: dict[str, float],
        topic_scores: dict[str, float],
        citation_scores: dict[str, float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        direct_doc_scores: dict[str, float] = defaultdict(float)
        direct_best_row: dict[str, dict[str, Any]] = {}
        for rank, row in enumerate(direct_rows, start=1):
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            direct_doc_scores[doc_id] += 1.0 / (60 + rank) + 0.001 * float(row.get("score") or 0.0)
            direct_best_row.setdefault(doc_id, row)

        query_terms = content_terms(normalize_source(question))
        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(candidate_doc_ids):
            catalog = self.catalog_by_doc.get(doc_id) or {}
            catalog_text = " ".join(
                [
                    str(catalog.get("title") or ""),
                    str(catalog.get("topic_label") or ""),
                    " ".join(str(item) for item in catalog.get("core_problem") or []),
                    " ".join(str(item) for item in catalog.get("methods") or []),
                    " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                    " ".join(str(item) for item in catalog.get("key_terms") or []),
                ]
            )
            overlap = len(query_terms & content_terms(normalize_source(catalog_text)))
            score = 0.0
            score += 4.0 * direct_doc_scores.get(doc_id, 0.0)
            score += 2.5 * catalog_scores.get(doc_id, 0.0)
            score += 2.0 * topic_scores.get(doc_id, 0.0)
            score += 1.5 * citation_scores.get(doc_id, 0.0)
            score += 0.002 * overlap
            score += 0.000001 * (len(candidate_doc_ids) - idx)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)

        rows: list[dict[str, Any]] = []
        seen_chunks: set[str] = set()
        for doc_id, score in scored:
            row = direct_best_row.get(doc_id)
            if row:
                row = dict(row)
                row["score"] = score
                chunk_id = str(row.get("chunk_id") or "")
                if chunk_id and chunk_id not in seen_chunks:
                    rows.append(row)
                    seen_chunks.add(chunk_id)
            else:
                for chunk_id in self.doc_to_chunks.get(doc_id, [])[:1]:
                    if chunk_id in seen_chunks:
                        continue
                    base = self.chunk_map.get(chunk_id)
                    if not base:
                        continue
                    row = dict(base)
                    row["score"] = score
                    rows.append(row)
                    seen_chunks.add(chunk_id)
                    break
            if len(rows) >= top_k:
                break
        return rows

    def _rank_candidate_doc_ids(
        self,
        question: str,
        candidate_doc_ids: list[str],
        direct_rows: list[dict[str, Any]],
        catalog_scores: dict[str, float],
        topic_scores: dict[str, float],
        citation_scores: dict[str, float],
        direct_weight: float = 4.0,
    ) -> list[tuple[str, float]]:
        direct_doc_scores: dict[str, float] = defaultdict(float)
        for rank, row in enumerate(direct_rows, start=1):
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            direct_doc_scores[doc_id] += 1.0 / (60 + rank) + 0.001 * float(row.get("score") or 0.0)

        query_terms = content_terms(normalize_source(question))
        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(candidate_doc_ids):
            catalog = self.catalog_by_doc.get(doc_id) or {}
            catalog_text = " ".join(
                [
                    str(catalog.get("title") or ""),
                    str(catalog.get("topic_label") or ""),
                    " ".join(str(item) for item in catalog.get("core_problem") or []),
                    " ".join(str(item) for item in catalog.get("methods") or []),
                    " ".join(str(item) for item in catalog.get("datasets") or []),
                    " ".join(str(item) for item in catalog.get("entities") or []),
                    " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                    " ".join(str(item) for item in catalog.get("key_terms") or []),
                ]
            )
            overlap = len(query_terms & content_terms(normalize_source(catalog_text)))
            score = 0.0
            score += direct_weight * direct_doc_scores.get(doc_id, 0.0)
            score += 2.8 * catalog_scores.get(doc_id, 0.0)
            score += 2.0 * topic_scores.get(doc_id, 0.0)
            score += 1.2 * citation_scores.get(doc_id, 0.0)
            score += 0.003 * overlap
            score += 0.000001 * (len(candidate_doc_ids) - idx)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _guard_chunk_sequence(self, doc_id: str) -> list[str]:
        chunk_ids = self.doc_to_chunks.get(doc_id, [])
        if len(chunk_ids) <= 1:
            return chunk_ids
        content_ids: list[str] = []
        metadata_ids: list[str] = []
        for chunk_id in chunk_ids:
            text = str((self.chunk_map.get(chunk_id) or {}).get("text") or "")
            lowered = text[:180].lower()
            if lowered.startswith("title:") or " arxiv id:" in lowered:
                metadata_ids.append(chunk_id)
            else:
                content_ids.append(chunk_id)
        return [*content_ids, *metadata_ids]

    def _candidate_chunk_count(self, doc_ids: list[str]) -> int:
        wanted = set(str(doc_id) for doc_id in doc_ids)
        return int(self.chunks["doc_id"].astype(str).isin(wanted).sum())

    def _guard_rows_for_docs(
        self,
        doc_ids: list[str],
        max_chunks_per_doc: int,
        top_k: int,
        seen: set[str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        guard_sequences = [
            (doc_rank, doc_id, self._guard_chunk_sequence(doc_id)[:max_chunks_per_doc])
            for doc_rank, doc_id in enumerate(doc_ids, start=1)
        ]
        for chunk_pos in range(max_chunks_per_doc):
            for doc_rank, _doc_id, chunk_ids in guard_sequences:
                if chunk_pos >= len(chunk_ids):
                    continue
                chunk_id = chunk_ids[chunk_pos]
                if chunk_id in seen:
                    continue
                base = self.chunk_map.get(chunk_id)
                if not base:
                    continue
                row = dict(base)
                row["score"] = 100.0 - chunk_pos - doc_rank / 100.0
                rows.append(row)
                seen.add(chunk_id)
                if len(rows) >= top_k:
                    return rows
        return rows

    def _retrieve_with_structured_guard(
        self,
        question: str,
        top_k: int,
        direct_preserve: bool,
    ) -> list[dict[str, Any]]:
        candidate_pool = max(top_k * 15, 300)
        direct_rows = self._direct_rows(question, candidate_pool)
        catalog_scores = self._catalog_doc_scores(question, limit=max(candidate_pool, 320))
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=10)
        citation_scores = self._citation_scores(direct_rows, catalog_scores, topic_docs)
        candidate_doc_ids = self._candidate_docs_with_citations(direct_rows, catalog_scores, topic_docs)
        ranked_docs = self._rank_candidate_doc_ids(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_rows=direct_rows,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
            direct_weight=7.0 if direct_preserve else 4.0,
        )
        guard_doc_count = 4 if top_k >= 20 else 2
        guard_doc_ids = [doc_id for doc_id, _score in ranked_docs[:guard_doc_count]]

        reranked_rows = self._rank_candidate_docs(
            question=question,
            candidate_doc_ids=[doc_id for doc_id, _score in ranked_docs[: max(80, top_k * 5)]],
            direct_rows=direct_rows,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
            top_k=max(top_k * 2, 40),
        )

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_rows(rows: list[dict[str, Any]], limit: int | None = None) -> None:
            added = 0
            for row in rows:
                if len(selected) >= top_k:
                    return
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id or chunk_id in seen:
                    continue
                selected.append(dict(row))
                seen.add(chunk_id)
                added += 1
                if limit is not None and added >= limit:
                    return

        if direct_preserve:
            add_rows(direct_rows, limit=min(8, top_k // 2))
            selected.extend(self._guard_rows_for_docs(guard_doc_ids, 1, top_k - len(selected), seen))
            add_rows(reranked_rows)
            add_rows(direct_rows)
        else:
            selected.extend(self._guard_rows_for_docs(guard_doc_ids, 1, top_k, seen))
            add_rows(reranked_rows)
            add_rows(direct_rows)

        plan = {
            "planner_mode": self.name,
            "mode": "structured_clause_guard_direct_preserve" if direct_preserve else "structured_clause_guard",
            "candidate_pool": candidate_pool,
            "candidate_doc_count": len(candidate_doc_ids),
            "guard_doc_ids": guard_doc_ids,
            "guard_doc_count": len(guard_doc_ids),
            "max_chunks_per_guard_doc": 1,
            "top_topics": topic_scores[:8],
            "uses_gold_labels": False,
        }
        candidate_count = self._candidate_chunk_count(candidate_doc_ids)
        for rank, row in enumerate(selected[:top_k], start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return selected[:top_k]

    def _should_hard_route(self, question: str) -> bool:
        q = question.lower()
        if "/paper_library/" in q or "first author" in q:
            return True
        if re.search(r"\b(compare|another|third|distinct)\b", q):
            return True
        return False

    def _hard_route(self, question: str, direct_rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        catalog_scores = self._catalog_doc_scores(question, limit=80)
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=4)
        candidate_doc_ids = self._candidate_docs(direct_rows[: max(top_k, 40)], catalog_scores, topic_docs)[:80]
        rows = self._rank_candidate_docs(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_rows=direct_rows,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores={},
            top_k=top_k,
        )
        plan = {
            "planner_mode": self.name,
            "mode": "adaptive_hard_route",
            "candidate_doc_count": len(candidate_doc_ids),
            "top_topics": topic_scores[:4],
            "uses_gold_labels": False,
        }
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = len(candidate_doc_ids)
            row["scoped_candidate_count"] = len(candidate_doc_ids)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return rows


class OrganizedLitSearchCitationRetriever(OrganizedLitSearchRetriever):
    name = "organized_litsearch_citation"
    mode = "citation_expand"


class OrganizedLitSearchAdaptiveRetriever(OrganizedLitSearchRetriever):
    name = "organized_litsearch_adaptive"
    mode = "adaptive"


class OrganizedLitSearchClauseGuardRetriever(OrganizedLitSearchRetriever):
    name = "organized_litsearch_clause_guard"

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        return self._retrieve_with_structured_guard(question, top_k=top_k, direct_preserve=False)


class OrganizedLitSearchDirectGuardRetriever(OrganizedLitSearchRetriever):
    name = "organized_litsearch_direct_guard"

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        return self._retrieve_with_structured_guard(question, top_k=top_k, direct_preserve=True)


class OrganizedLitSearchDenseGuardRetriever(OrganizedLitSearchRetriever):
    name = "organized_litsearch_dense_guard"
    dense_model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, artifacts_dir: Path):
        super().__init__(artifacts_dir)
        self.chunk_ids = [str(chunk_id) for chunk_id in self.chunks["chunk_id"].tolist()]
        self.chunk_texts = self.chunks["text"].fillna("").tolist()
        self.dense_index = DenseChunkIndex(
            artifacts_dir=artifacts_dir,
            chunk_ids=self.chunk_ids,
            texts=self._build_dense_texts(),
            model_name=os.environ.get("RAG_ORGANIZED_DENSE_MODEL") or self.dense_model_name,
            batch_size=64,
        )

    def _build_dense_texts(self) -> list[str]:
        docs_by_id = {str(row.get("doc_id")): row for row in self.documents.to_dict(orient="records")}
        texts: list[str] = []
        for row in self.chunks.to_dict(orient="records"):
            doc = docs_by_id.get(str(row.get("doc_id"))) or {}
            catalog = self.catalog_by_doc.get(str(row.get("doc_id"))) or {}
            metadata = parse_metadata(doc.get("metadata"))
            fields = [
                f"title: {doc.get('title') or ''}",
                f"path: {row.get('path') or doc.get('path') or ''}",
                f"categories: {' '.join(str(item) for item in metadata.get('categories', []) or [])}",
                f"topic: {catalog.get('topic_label') or ''}",
                "methods: " + " ".join(str(item) for item in catalog.get("methods") or []),
                "entities: " + " ".join(str(item) for item in catalog.get("entities") or []),
                "datasets: " + " ".join(str(item) for item in catalog.get("datasets") or []),
                "routing: " + " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                f"text: {row.get('text') or ''}",
            ]
            texts.append("\n".join(field for field in fields if field.strip()))
        return texts

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        direct_pool = max(top_k * 5, 100)
        dense_pool = max(top_k * 5, 100)
        direct_rows = self._direct_rows(question, direct_pool)
        dense_ranking = self.dense_index.search(question, dense_pool)
        dense_rows = self._rows_from_chunk_ranking(dense_ranking, dense_pool)
        catalog_scores = self._catalog_doc_scores(question, limit=160)
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=6)
        citation_scores = self._citation_scores(direct_rows[:40], catalog_scores, topic_docs)

        direct_doc_scores = self._doc_scores_from_rows(direct_rows)
        dense_doc_scores = self._doc_scores_from_rows(dense_rows)
        candidate_doc_ids = self._ordered_candidate_docs([direct_rows, dense_rows], catalog_scores, topic_docs)[:320]
        ranked_docs = self._rank_dense_guard_docs(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_doc_scores=direct_doc_scores,
            dense_doc_scores=dense_doc_scores,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
        )

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_rows(rows: list[dict[str, Any]], limit: int | None = None) -> None:
            added = 0
            for row in rows:
                if len(selected) >= top_k:
                    return
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id or chunk_id in seen:
                    continue
                selected.append(dict(row))
                seen.add(chunk_id)
                added += 1
                if limit is not None and added >= limit:
                    return

        # Keep the fast high-precision heads, then spend a tiny budget on routed local reads.
        add_rows(dense_rows, limit=max(6, top_k // 3))
        add_rows(direct_rows, limit=max(4, top_k // 4))
        guard_doc_ids = [doc_id for doc_id, _score in ranked_docs[:2]]
        selected.extend(self._guard_rows_for_docs(guard_doc_ids, 1, top_k - len(selected), seen))
        reranked_rows = self._rows_from_ranked_docs(ranked_docs, direct_rows, dense_rows, top_k=max(top_k * 2, 40))
        add_rows(reranked_rows)
        add_rows(dense_rows)
        add_rows(direct_rows)

        plan = {
            "planner_mode": self.name,
            "mode": "dense_direct_structured_guard_fast",
            "direct_pool": direct_pool,
            "dense_pool": dense_pool,
            "candidate_doc_count": len(candidate_doc_ids),
            "guard_doc_ids": guard_doc_ids,
            "guard_doc_count": len(guard_doc_ids),
            "top_topics": topic_scores[:6],
            "uses_gold_labels": False,
        }
        candidate_count = self._candidate_chunk_count(candidate_doc_ids)
        for rank, row in enumerate(selected[:top_k], start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return selected[:top_k]

    def _rows_from_chunk_ranking(self, ranking: list[tuple[str, float]], top_k: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for chunk_id, score in ranking:
            chunk_id = str(chunk_id)
            if chunk_id in seen:
                continue
            base = self.chunk_map.get(chunk_id)
            if not base:
                continue
            row = dict(base)
            row["rank"] = len(rows) + 1
            row["score"] = float(score)
            rows.append(row)
            seen.add(chunk_id)
            if len(rows) >= top_k:
                break
        return rows

    @staticmethod
    def _doc_scores_from_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        for rank, row in enumerate(rows, start=1):
            doc_id = str(row.get("doc_id") or "")
            if doc_id:
                scores[doc_id] += 1.0 / (20 + rank) + 0.0005 * float(row.get("score") or 0.0)
        return dict(scores)

    @staticmethod
    def _row_doc_set(rows: list[dict[str, Any]], depth: int) -> set[str]:
        return {str(row.get("doc_id") or "") for row in rows[:depth] if row.get("doc_id")}

    @staticmethod
    def _ordered_candidate_docs(
        row_groups: list[list[dict[str, Any]]],
        catalog_scores: dict[str, float],
        topic_docs: dict[str, float],
    ) -> list[str]:
        doc_ids: list[str] = []
        for rows in row_groups:
            for row in rows:
                doc_id = str(row.get("doc_id") or "")
                if doc_id and doc_id not in doc_ids:
                    doc_ids.append(doc_id)
        for source in (catalog_scores, topic_docs):
            for doc_id, _score in sorted(source.items(), key=lambda item: item[1], reverse=True)[:120]:
                if doc_id not in doc_ids:
                    doc_ids.append(doc_id)
        return doc_ids

    def _rank_dense_guard_docs(
        self,
        question: str,
        candidate_doc_ids: list[str],
        direct_doc_scores: dict[str, float],
        dense_doc_scores: dict[str, float],
        catalog_scores: dict[str, float],
        topic_scores: dict[str, float],
        citation_scores: dict[str, float],
    ) -> list[tuple[str, float]]:
        query_terms = content_terms(normalize_source(question))
        scored: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(candidate_doc_ids):
            catalog = self.catalog_by_doc.get(doc_id) or {}
            catalog_text = " ".join(
                [
                    str(catalog.get("title") or ""),
                    str(catalog.get("topic_label") or ""),
                    " ".join(str(item) for item in catalog.get("methods") or []),
                    " ".join(str(item) for item in catalog.get("datasets") or []),
                    " ".join(str(item) for item in catalog.get("entities") or []),
                    " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                    " ".join(str(item) for item in catalog.get("key_terms") or []),
                ]
            )
            overlap = len(query_terms & content_terms(normalize_source(catalog_text)))
            score = 0.0
            score += 4.5 * dense_doc_scores.get(doc_id, 0.0)
            score += 3.0 * direct_doc_scores.get(doc_id, 0.0)
            score += 1.8 * catalog_scores.get(doc_id, 0.0)
            score += 1.2 * topic_scores.get(doc_id, 0.0)
            score += 0.6 * citation_scores.get(doc_id, 0.0)
            score += 0.002 * overlap
            score += 0.000001 * (len(candidate_doc_ids) - idx)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _rows_from_ranked_docs(
        self,
        ranked_docs: list[tuple[str, float]],
        direct_rows: list[dict[str, Any]],
        dense_rows: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        best_rows: dict[str, dict[str, Any]] = {}
        for rows in (dense_rows, direct_rows):
            for row in rows:
                doc_id = str(row.get("doc_id") or "")
                if doc_id and doc_id not in best_rows:
                    best_rows[doc_id] = row
        rows_out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for doc_id, score in ranked_docs:
            row = best_rows.get(doc_id)
            if row:
                row = dict(row)
                row["score"] = score
                chunk_id = str(row.get("chunk_id") or "")
                if chunk_id and chunk_id not in seen:
                    rows_out.append(row)
                    seen.add(chunk_id)
            else:
                for chunk_id in self.doc_to_chunks.get(doc_id, [])[:1]:
                    if chunk_id in seen:
                        continue
                    base = self.chunk_map.get(chunk_id)
                    if not base:
                        continue
                    row = dict(base)
                    row["score"] = score
                    rows_out.append(row)
                    seen.add(chunk_id)
                    break
            if len(rows_out) >= top_k:
                break
        return rows_out


class OrganizedLitSearchAdaptiveDepthRetriever(OrganizedLitSearchDenseGuardRetriever):
    name = "organized_litsearch_adaptive_depth"
    dense_model_name = "BAAI/bge-small-en-v1.5"

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        cap = self._dynamic_ceiling(top_k)
        dense_ranking = self.dense_index.search(question, cap)
        dense_rows = self._rows_from_chunk_ranking(dense_ranking, cap)
        direct_rows = self._direct_rows(question, cap)
        catalog_scores = self._catalog_doc_scores(question, limit=max(top_k * 4, int(math.sqrt(len(self.chunks)))))
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=max(4, int(math.log2(len(self.chunks)))))
        citation_scores = self._citation_scores(direct_rows[: max(top_k, 40)], catalog_scores, topic_docs)
        direct_doc_scores = self._doc_scores_from_rows(direct_rows)
        dense_doc_scores = self._doc_scores_from_rows(dense_rows)
        candidate_doc_ids = self._ordered_candidate_docs([dense_rows, direct_rows], catalog_scores, topic_docs)
        ranked_docs = self._rank_dense_guard_docs(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_doc_scores=direct_doc_scores,
            dense_doc_scores=dense_doc_scores,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
        )
        depth, depth_debug = self._adaptive_depth(ranked_docs, dense_rows, direct_rows, top_k, cap)
        selected_docs = [doc_id for doc_id, _score in ranked_docs[:depth]]
        selected_set = set(selected_docs)
        selected_dense_rows = [row for row in dense_rows if str(row.get("doc_id") or "") in selected_set]
        selected_direct_rows = [row for row in direct_rows if str(row.get("doc_id") or "") in selected_set]
        reranked_rows = self._rows_from_ranked_docs(
            ranked_docs[:depth],
            selected_direct_rows,
            selected_dense_rows,
            top_k=max(top_k * 2, 40),
        )

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_rows(rows: list[dict[str, Any]], limit: int | None = None) -> None:
            added = 0
            for row in rows:
                if len(selected) >= top_k:
                    return
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id or chunk_id in seen:
                    continue
                selected.append(dict(row))
                seen.add(chunk_id)
                added += 1
                if limit is not None and added >= limit:
                    return

        # Keep high-confidence dense head; dynamic depth controls the remaining candidate pool.
        head_budget = max(4, min(top_k // 2, int(round(top_k * depth_debug["confidence"]))))
        add_rows(dense_rows, limit=head_budget)
        add_rows(reranked_rows)
        if depth_debug["guard_enabled"]:
            guard_doc_ids = [doc_id for doc_id, _score in ranked_docs[: depth_debug["guard_doc_count"]]]
            selected.extend(self._guard_rows_for_docs(guard_doc_ids, 1, top_k - len(selected), seen))
            add_rows(reranked_rows)
        else:
            guard_doc_ids = []
        add_rows(dense_rows)
        add_rows(direct_rows)

        plan = {
            "planner_mode": self.name,
            "mode": "adaptive_depth_dense_structured",
            "dynamic_ceiling": cap,
            "selected_doc_depth": depth,
            "selected_candidate_chunks": self._candidate_chunk_count(selected_docs),
            "adaptive_depth": depth_debug,
            "guard_doc_ids": guard_doc_ids,
            "top_topics": topic_scores[:6],
            "uses_gold_labels": False,
        }
        candidate_count = self._candidate_chunk_count(selected_docs)
        for rank, row in enumerate(selected[:top_k], start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return selected[:top_k]

    def _dynamic_ceiling(self, top_k: int) -> int:
        corpus_size = max(1, len(self.chunks))
        # Sublinear ceiling: grows with collection size but avoids linear scans for reranking.
        ceiling = int(math.ceil(math.sqrt(corpus_size) * math.log2(corpus_size) / 4.0))
        return max(top_k * 3, min(corpus_size, ceiling))

    def _adaptive_depth(
        self,
        ranked_docs: list[tuple[str, float]],
        dense_rows: list[dict[str, Any]],
        direct_rows: list[dict[str, Any]],
        top_k: int,
        cap: int,
    ) -> tuple[int, dict[str, Any]]:
        if len(ranked_docs) <= top_k:
            return len(ranked_docs), {
                "confidence": 1.0,
                "entropy": 0.0,
                "direct_dense_overlap": 1.0,
                "mass_target": 1.0,
                "guard_enabled": False,
                "guard_doc_count": 0,
                "reason": "candidate_count_le_top_k",
            }
        scores = [max(0.0, float(score)) for _doc_id, score in ranked_docs[:cap]]
        total = sum(scores) or 1.0
        probs = [score / total for score in scores if score > 0]
        entropy = -sum(p * math.log(p) for p in probs) / math.log(max(2, len(probs))) if probs else 1.0
        overlap = len(self._row_doc_set(dense_rows, top_k) & self._row_doc_set(direct_rows, top_k)) / max(
            1, min(top_k, len(dense_rows), len(direct_rows))
        )
        top_score = scores[0] if scores else 0.0
        boundary_score = scores[min(top_k - 1, len(scores) - 1)] if scores else 0.0
        margin = (top_score - boundary_score) / max(abs(top_score), 1e-9)
        confidence = max(0.0, min(1.0, 0.45 * overlap + 0.35 * margin + 0.20 * (1.0 - entropy)))
        mass_target = 0.72 + 0.18 * entropy + 0.08 * (1.0 - overlap)
        if margin > 0.45 and overlap > 0.35:
            mass_target -= 0.08
        mass_target = max(0.62, min(0.94, mass_target))

        cumulative = 0.0
        chosen = min(len(scores), cap)
        for idx, score in enumerate(scores, start=1):
            cumulative += score
            if idx < top_k:
                continue
            tail = scores[idx : min(len(scores), idx + max(5, top_k // 2))]
            tail_gain = sum(tail) / total if tail else 0.0
            boundary_ratio = score / max(top_score, 1e-9)
            if cumulative / total >= mass_target and (tail_gain < 0.035 or boundary_ratio < 0.35):
                chosen = idx
                break

        guard_enabled = confidence < 0.52 and chosen > top_k
        guard_doc_count = 1 if guard_enabled and confidence > 0.35 else 2 if guard_enabled else 0
        return min(max(top_k, chosen), len(ranked_docs)), {
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4),
            "direct_dense_overlap": round(overlap, 4),
            "margin": round(margin, 4),
            "mass_target": round(mass_target, 4),
            "guard_enabled": guard_enabled,
            "guard_doc_count": guard_doc_count,
            "reason": "mass_tail_boundary_stop",
        }


class OrganizedLitSearchEarlyExitRetriever(OrganizedLitSearchDenseGuardRetriever):
    name = "organized_litsearch_early_exit"
    dense_model_name = "BAAI/bge-small-en-v1.5"

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        stage1_pool = max(top_k * 3, 60)
        dense_ranking = self.dense_index.search(question, stage1_pool)
        dense_rows = self._rows_from_chunk_ranking(dense_ranking, stage1_pool)
        bm25_ranking = self.doc_bm25.search(question, top_k=max(top_k * 4, 80))
        stage1_confidence = self._stage1_confidence(dense_ranking, dense_rows, bm25_ranking, top_k)
        if stage1_confidence["decision"] == "stop":
            return self._finalize_early_exit(
                rows=dense_rows[:top_k],
                top_k=top_k,
                candidate_doc_ids=[str(row.get("doc_id")) for row in dense_rows[:top_k] if row.get("doc_id")],
                plan={
                    "planner_mode": self.name,
                    "stage": "stage1_dense_stop",
                    "stage1_pool": stage1_pool,
                    "confidence": stage1_confidence,
                    "uses_gold_labels": False,
                },
            )

        # Stage 2: expand dense adaptively but avoid Semble/catalog unless the dense distribution is weak.
        expanded_pool = self._expanded_pool_from_confidence(stage1_confidence, top_k)
        if expanded_pool > stage1_pool:
            dense_ranking = self.dense_index.search(question, expanded_pool)
            dense_rows = self._rows_from_chunk_ranking(dense_ranking, expanded_pool)
        dense_doc_scores = self._doc_scores_from_rows(dense_rows)
        candidate_doc_ids = self._ordered_candidate_docs([dense_rows], {}, {})
        dense_doc_ranking = sorted(dense_doc_scores.items(), key=lambda item: item[1], reverse=True)
        stage2_rows = self._rows_from_ranked_docs(
            dense_doc_ranking,
            direct_rows=[],
            dense_rows=dense_rows,
            top_k=max(top_k * 2, 40),
        )
        stage2_confidence = self._stage2_confidence(dense_ranking, stage2_rows, top_k)
        if stage2_confidence["decision"] == "stop":
            return self._finalize_early_exit(
                rows=stage2_rows[:top_k],
                top_k=top_k,
                candidate_doc_ids=candidate_doc_ids[:expanded_pool],
                plan={
                    "planner_mode": self.name,
                    "stage": "stage2_dense_expand_stop",
                    "stage1_pool": stage1_pool,
                    "expanded_pool": expanded_pool,
                    "confidence": stage2_confidence,
                    "stage1_confidence": stage1_confidence,
                    "uses_gold_labels": False,
                },
            )

        # Stage 3: only now pay for direct/catalog/topic/citation structured rerank.
        direct_pool = max(top_k * 4, min(expanded_pool, 120))
        direct_rows = self._direct_rows(question, direct_pool)
        catalog_scores = self._catalog_doc_scores(question, limit=max(top_k * 4, 80))
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=6)
        citation_scores = self._citation_scores(direct_rows[:40], catalog_scores, topic_docs)
        direct_doc_scores = self._doc_scores_from_rows(direct_rows)
        candidate_doc_ids = self._ordered_candidate_docs([dense_rows, direct_rows], catalog_scores, topic_docs)[:320]
        ranked_docs = self._rank_dense_guard_docs(
            question=question,
            candidate_doc_ids=candidate_doc_ids,
            direct_doc_scores=direct_doc_scores,
            dense_doc_scores=dense_doc_scores,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
        )
        structured_rows = self._rows_from_ranked_docs(
            ranked_docs,
            direct_rows=direct_rows,
            dense_rows=dense_rows,
            top_k=max(top_k * 2, 40),
        )
        stage3_confidence = self._stage3_confidence(ranked_docs, dense_rows, direct_rows, top_k)

        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_rows(rows: list[dict[str, Any]], limit: int | None = None) -> None:
            added = 0
            for row in rows:
                if len(selected) >= top_k:
                    return
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id or chunk_id in seen:
                    continue
                selected.append(dict(row))
                seen.add(chunk_id)
                added += 1
                if limit is not None and added >= limit:
                    return

        add_rows(dense_rows, limit=max(4, top_k // 4))
        add_rows(structured_rows)
        guard_doc_ids: list[str] = []
        if stage3_confidence["guard_enabled"] and len(selected) < top_k:
            guard_doc_ids = [doc_id for doc_id, _score in ranked_docs[: stage3_confidence["guard_doc_count"]]]
            selected.extend(self._guard_rows_for_docs(guard_doc_ids, 1, top_k - len(selected), seen))
            add_rows(structured_rows)
        add_rows(dense_rows)
        add_rows(direct_rows)

        return self._finalize_early_exit(
            rows=selected[:top_k],
            top_k=top_k,
            candidate_doc_ids=candidate_doc_ids,
            plan={
                "planner_mode": self.name,
                "stage": "stage3_structured",
                "stage1_pool": stage1_pool,
                "expanded_pool": expanded_pool,
                "direct_pool": direct_pool,
                "stage1_confidence": stage1_confidence,
                "stage2_confidence": stage2_confidence,
                "stage3_confidence": stage3_confidence,
                "guard_doc_ids": guard_doc_ids,
                "top_topics": topic_scores[:6],
                "uses_gold_labels": False,
            },
        )

    def _finalize_early_exit(
        self,
        rows: list[dict[str, Any]],
        top_k: int,
        candidate_doc_ids: list[str],
        plan: dict[str, Any],
    ) -> list[dict[str, Any]]:
        candidate_doc_ids = list(dict.fromkeys(str(doc_id) for doc_id in candidate_doc_ids if doc_id))
        candidate_count = self._candidate_chunk_count(candidate_doc_ids) if candidate_doc_ids else len(rows)
        finalized = [dict(row) for row in rows[:top_k]]
        for rank, row in enumerate(finalized, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return finalized

    @staticmethod
    def _score_stats(ranking: list[tuple[str, float]], top_k: int) -> dict[str, float]:
        scores = [float(score) for _chunk_id, score in ranking]
        if not scores:
            return {"margin": 0.0, "entropy": 1.0, "tail_ratio": 1.0}
        top = scores[0]
        kth = scores[min(top_k - 1, len(scores) - 1)]
        margin = (top - kth) / max(abs(top), 1e-9)
        shifted = [max(0.0, score - min(scores)) + 1e-9 for score in scores]
        total = sum(shifted)
        probs = [score / total for score in shifted]
        entropy = -sum(p * math.log(p) for p in probs) / math.log(max(2, len(probs)))
        tail_start = min(top_k, len(scores) - 1)
        tail = scores[tail_start : min(len(scores), tail_start + max(5, top_k // 2))]
        tail_ratio = (sum(tail) / max(1, len(tail))) / max(abs(top), 1e-9) if tail else 0.0
        return {
            "margin": round(margin, 4),
            "entropy": round(entropy, 4),
            "tail_ratio": round(tail_ratio, 4),
        }

    def _stage1_confidence(
        self,
        dense_ranking: list[tuple[str, float]],
        dense_rows: list[dict[str, Any]],
        bm25_doc_ranking: list[tuple[str, float]],
        top_k: int,
    ) -> dict[str, Any]:
        stats = self._score_stats(dense_ranking, top_k)
        dense_docs = self._row_doc_set(dense_rows, top_k)
        bm25_docs = {str(doc_id) for doc_id, _score in bm25_doc_ranking[:top_k]}
        overlap = len(dense_docs & bm25_docs) / max(1, min(len(dense_docs), top_k))
        confidence = 0.45 * stats["margin"] + 0.35 * overlap + 0.20 * (1.0 - stats["entropy"])
        decision = "stop" if confidence >= 0.34 and stats["tail_ratio"] < 0.86 else "expand"
        return {
            **stats,
            "dense_bm25_doc_overlap": round(overlap, 4),
            "confidence": round(confidence, 4),
            "decision": decision,
        }

    @staticmethod
    def _expanded_pool_from_confidence(confidence: dict[str, Any], top_k: int) -> int:
        conf = float(confidence.get("confidence") or 0.0)
        entropy = float(confidence.get("entropy") or 1.0)
        if conf >= 0.28:
            return max(top_k * 3, 60)
        if conf >= 0.18 or entropy < 0.96:
            return max(top_k * 5, 100)
        return max(top_k * 8, 160)

    def _stage2_confidence(
        self,
        dense_ranking: list[tuple[str, float]],
        rows: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, Any]:
        stats = self._score_stats(dense_ranking, top_k)
        doc_count = len({str(row.get("doc_id") or "") for row in rows[:top_k] if row.get("doc_id")})
        diversity = doc_count / max(1, top_k)
        confidence = 0.55 * stats["margin"] + 0.25 * (1.0 - stats["entropy"]) + 0.20 * min(1.0, diversity)
        decision = "stop" if confidence >= 0.28 and stats["tail_ratio"] < 0.88 else "structure"
        return {
            **stats,
            "doc_diversity": round(diversity, 4),
            "confidence": round(confidence, 4),
            "decision": decision,
        }

    def _stage3_confidence(
        self,
        ranked_docs: list[tuple[str, float]],
        dense_rows: list[dict[str, Any]],
        direct_rows: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, Any]:
        scores = [(doc_id, score) for doc_id, score in ranked_docs[: max(top_k * 4, 80)]]
        stats = self._score_stats(scores, top_k)
        overlap = len(self._row_doc_set(dense_rows, top_k) & self._row_doc_set(direct_rows, top_k)) / max(1, top_k)
        confidence = 0.45 * stats["margin"] + 0.35 * overlap + 0.20 * (1.0 - stats["entropy"])
        guard_enabled = confidence < 0.22 and overlap < 0.2
        return {
            **stats,
            "dense_direct_overlap": round(overlap, 4),
            "confidence": round(confidence, 4),
            "guard_enabled": guard_enabled,
            "guard_doc_count": 1 if confidence >= 0.14 else 2,
        }


class OrganizedLitSearchLinearCascadeRetriever(OrganizedLitSearchDenseGuardRetriever):
    """Fast dense-first cascade with lightweight structured reranking.

    This retriever treats BGE dense+BM25 as the high-recall first stage and uses
    catalog/topic/citation signals only as reranking features. Unlike the older
    guard variants, it does not hard-prune the dense candidate pool before the
    final top-k selection.
    """

    name = "organized_litsearch_linear_cascade"
    dense_model_name = "BAAI/bge-small-en-v1.5"
    feature_names = [
        "dense_rr",
        "bm25_rr",
        "base_rr",
        "doc_dense_rr",
        "doc_bm25_rr",
        "dense_score_norm",
        "bm25_score_norm",
        "doc_frequency",
        "title_overlap",
        "core_overlap",
        "method_overlap",
        "dataset_entity_overlap",
        "routing_overlap",
        "keyterm_overlap",
        "chunk_overlap",
        "topic_match",
        "citation_neighbor",
    ]

    def __init__(self, artifacts_dir: Path):
        super().__init__(artifacts_dir)
        self.index_texts = build_chunk_index_texts(self.documents, self.chunks)
        self.chunk_bm25 = BM25Index(self.chunk_ids, self.index_texts)
        self.chunk_to_doc = {
            str(row.get("chunk_id")): str(row.get("doc_id"))
            for row in dataframe_records(self.chunks)
        }
        self.catalog_feature_terms = self._build_catalog_feature_terms()

    def _build_catalog_feature_terms(self) -> dict[str, dict[str, set[str]]]:
        feature_terms: dict[str, dict[str, set[str]]] = {}
        for doc_id, catalog in self.catalog_by_doc.items():
            methods = " ".join(str(item) for item in catalog.get("methods") or [])
            datasets = " ".join(str(item) for item in catalog.get("datasets") or [])
            entities = " ".join(str(item) for item in catalog.get("entities") or [])
            routing = " ".join(str(item) for item in catalog.get("routing_phrases") or [])
            key_terms = " ".join(str(item) for item in catalog.get("key_terms") or [])
            core = " ".join(str(item) for item in catalog.get("core_problem") or [])
            title = str(catalog.get("title") or "")
            topic = str(catalog.get("topic_label") or "")
            feature_terms[str(doc_id)] = {
                "title": content_terms(normalize_source(title)),
                "core": content_terms(normalize_source(core)),
                "method": content_terms(normalize_source(methods)),
                "dataset_entity": content_terms(normalize_source(f"{datasets} {entities}")),
                "routing": content_terms(normalize_source(routing)),
                "keyterm": content_terms(normalize_source(key_terms)),
                "topic": content_terms(normalize_source(topic)),
                "all": content_terms(
                    normalize_source(
                        " ".join([title, topic, core, methods, datasets, entities, routing, key_terms])
                    )
                ),
            }
        return feature_terms

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        stage1_pool = max(top_k * 3, 60)
        dense_ranking = self.dense_index.search(question, stage1_pool)
        bm25_ranking = self.chunk_bm25.search(question, top_k=stage1_pool)
        stage1_confidence = self._dense_bm25_confidence(dense_ranking, bm25_ranking, top_k)

        if stage1_confidence["decision"] == "stop":
            ranking = rrf_fuse([dense_ranking[:top_k], bm25_ranking[:top_k]])[:top_k]
            rows = self._rows_from_scored_chunks(ranking)
            return self._finalize_linear_cascade(
                rows=rows,
                top_k=top_k,
                candidate_chunk_ids=[chunk_id for chunk_id, _score in dense_ranking[:stage1_pool]],
                plan={
                    "planner_mode": self.name,
                    "stage": "stage1_dense_bm25_stop",
                    "stage1_pool": stage1_pool,
                    "confidence": stage1_confidence,
                    "uses_gold_labels": False,
                },
            )

        expanded_pool = self._linear_expanded_pool(stage1_confidence, top_k)
        if expanded_pool > stage1_pool:
            dense_ranking = self.dense_index.search(question, expanded_pool)
            bm25_ranking = self.chunk_bm25.search(question, top_k=expanded_pool)

        candidate_chunk_ids = self._candidate_chunks_from_rankings(dense_ranking, bm25_ranking, expanded_pool)
        catalog_limit = self._structured_limit(stage1_confidence, top_k)
        catalog_scores = self._catalog_doc_scores(question, limit=catalog_limit)
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=6)
        citation_scores = self._citation_scores(
            self._rows_from_scored_chunks(bm25_ranking[:40]),
            catalog_scores,
            topic_docs,
        )
        ranking = self._linear_rerank_chunks(
            question=question,
            candidate_chunk_ids=candidate_chunk_ids,
            dense_ranking=dense_ranking,
            bm25_ranking=bm25_ranking,
            catalog_scores=catalog_scores,
            topic_scores=topic_docs,
            citation_scores=citation_scores,
        )[:top_k]
        rows = self._rows_from_scored_chunks(ranking)
        return self._finalize_linear_cascade(
            rows=rows,
            top_k=top_k,
            candidate_chunk_ids=candidate_chunk_ids,
            plan={
                "planner_mode": self.name,
                "stage": "stage2_linear_structured_rerank",
                "stage1_pool": stage1_pool,
                "expanded_pool": expanded_pool,
                "structured_limit": catalog_limit,
                "confidence": stage1_confidence,
                "top_topics": topic_scores[:6],
                "uses_gold_labels": False,
            },
        )

    def _dense_bm25_confidence(
        self,
        dense_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        top_k: int,
    ) -> dict[str, Any]:
        stats = self._score_stats(dense_ranking, top_k)
        dense_docs = {
            self.chunk_to_doc.get(str(chunk_id), "")
            for chunk_id, _score in dense_ranking[:top_k]
        }
        bm25_docs = {
            self.chunk_to_doc.get(str(chunk_id), "")
            for chunk_id, _score in bm25_ranking[:top_k]
        }
        dense_docs.discard("")
        bm25_docs.discard("")
        overlap = len(dense_docs & bm25_docs) / max(1, min(len(dense_docs), len(bm25_docs), top_k))
        confidence = 0.42 * overlap + 0.33 * stats["margin"] + 0.25 * (1.0 - stats["entropy"])
        decision = "stop" if confidence >= 0.36 and stats["tail_ratio"] < 0.90 else "expand"
        return {
            **stats,
            "dense_bm25_doc_overlap": round(overlap, 4),
            "confidence": round(confidence, 4),
            "decision": decision,
        }

    @staticmethod
    def _score_stats(ranking: list[tuple[str, float]], top_k: int) -> dict[str, float]:
        scores = [float(score) for _chunk_id, score in ranking]
        if not scores:
            return {"margin": 0.0, "entropy": 1.0, "tail_ratio": 1.0}
        top = scores[0]
        kth = scores[min(top_k - 1, len(scores) - 1)]
        margin = (top - kth) / max(abs(top), 1e-9)
        shifted = [max(0.0, score - min(scores)) + 1e-9 for score in scores]
        total = sum(shifted)
        probs = [score / total for score in shifted]
        entropy = -sum(p * math.log(p) for p in probs) / math.log(max(2, len(probs)))
        tail_start = min(top_k, len(scores) - 1)
        tail = scores[tail_start : min(len(scores), tail_start + max(5, top_k // 2))]
        tail_ratio = (sum(tail) / max(1, len(tail))) / max(abs(top), 1e-9) if tail else 0.0
        return {
            "margin": round(margin, 4),
            "entropy": round(entropy, 4),
            "tail_ratio": round(tail_ratio, 4),
        }

    @staticmethod
    def _linear_expanded_pool(confidence: dict[str, Any], top_k: int) -> int:
        conf = float(confidence.get("confidence") or 0.0)
        entropy = float(confidence.get("entropy") or 1.0)
        if conf >= 0.30:
            return max(top_k * 4, 80)
        if conf >= 0.20 or entropy < 0.97:
            return max(top_k * 5, 100)
        return max(top_k * 8, 160)

    @staticmethod
    def _structured_limit(confidence: dict[str, Any], top_k: int) -> int:
        conf = float(confidence.get("confidence") or 0.0)
        if conf >= 0.30:
            return max(top_k * 3, 60)
        if conf >= 0.20:
            return max(top_k * 4, 80)
        return max(top_k * 6, 120)

    @staticmethod
    def _candidate_chunks_from_rankings(
        dense_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        limit: int,
    ) -> list[str]:
        chunk_ids: list[str] = []
        for ranking in (dense_ranking, bm25_ranking):
            for chunk_id, _score in ranking[:limit]:
                chunk_id = str(chunk_id)
                if chunk_id not in chunk_ids:
                    chunk_ids.append(chunk_id)
        return chunk_ids[: max(limit, len(chunk_ids))]

    def _rows_from_scored_chunks(self, ranking: list[tuple[str, float]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for chunk_id, score in ranking:
            chunk_id = str(chunk_id)
            if chunk_id in seen:
                continue
            base = self.chunk_map.get(chunk_id)
            if not base:
                continue
            row = dict(base)
            row["rank"] = len(rows) + 1
            row["score"] = float(score)
            rows.append(row)
            seen.add(chunk_id)
        return rows

    def _linear_rerank_chunks(
        self,
        question: str,
        candidate_chunk_ids: list[str],
        dense_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        catalog_scores: dict[str, float],
        topic_scores: dict[str, float],
        citation_scores: dict[str, float],
    ) -> list[tuple[str, float]]:
        dense_rank = {str(chunk_id): rank for rank, (chunk_id, _score) in enumerate(dense_ranking, start=1)}
        bm25_rank = {str(chunk_id): rank for rank, (chunk_id, _score) in enumerate(bm25_ranking, start=1)}
        dense_scores = {str(chunk_id): float(score) for chunk_id, score in dense_ranking}
        bm25_scores = {str(chunk_id): float(score) for chunk_id, score in bm25_ranking}
        query_terms = content_terms(normalize_source(question))
        scored: list[tuple[str, float]] = []
        for idx, chunk_id in enumerate(candidate_chunk_ids):
            row = self.chunk_map.get(chunk_id) or {}
            doc_id = str(row.get("doc_id") or "")
            catalog = self.catalog_by_doc.get(doc_id) or {}
            catalog_text = " ".join(
                [
                    str(catalog.get("title") or ""),
                    str(catalog.get("topic_label") or ""),
                    " ".join(str(item) for item in catalog.get("core_problem") or []),
                    " ".join(str(item) for item in catalog.get("methods") or []),
                    " ".join(str(item) for item in catalog.get("datasets") or []),
                    " ".join(str(item) for item in catalog.get("entities") or []),
                    " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                    " ".join(str(item) for item in catalog.get("key_terms") or []),
                ]
            )
            text = str(row.get("text") or "")
            title_overlap = len(query_terms & content_terms(normalize_source(catalog_text)))
            chunk_overlap = len(query_terms & content_terms(normalize_source(text[:1200])))
            score = 0.0
            score += 3.2 / (20 + dense_rank.get(chunk_id, 9999))
            score += 2.0 / (20 + bm25_rank.get(chunk_id, 9999))
            score += 0.20 * max(0.0, dense_scores.get(chunk_id, 0.0))
            score += 0.002 * max(0.0, bm25_scores.get(chunk_id, 0.0))
            score += 1.2 * catalog_scores.get(doc_id, 0.0)
            score += 0.8 * topic_scores.get(doc_id, 0.0)
            score += 0.35 * citation_scores.get(doc_id, 0.0)
            score += 0.0025 * title_overlap
            score += 0.0010 * chunk_overlap
            score += 0.0000001 * (len(candidate_chunk_ids) - idx)
            scored.append((chunk_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def candidate_features(
        self,
        question: str,
        candidate_pool: int,
    ) -> list[dict[str, Any]]:
        dense_ranking = self.dense_index.search(question, candidate_pool)
        bm25_ranking = self.chunk_bm25.search(question, top_k=candidate_pool)
        base_ranking = rrf_fuse([dense_ranking, bm25_ranking])[:candidate_pool]
        return self._feature_rows(question, dense_ranking, bm25_ranking, base_ranking)

    def _feature_rows(
        self,
        question: str,
        dense_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        base_ranking: list[tuple[str, float]],
    ) -> list[dict[str, Any]]:
        dense_rank = {str(chunk_id): rank for rank, (chunk_id, _score) in enumerate(dense_ranking, start=1)}
        bm25_rank = {str(chunk_id): rank for rank, (chunk_id, _score) in enumerate(bm25_ranking, start=1)}
        base_rank = {str(chunk_id): rank for rank, (chunk_id, _score) in enumerate(base_ranking, start=1)}
        dense_scores = self._normalize_scores(dense_ranking)
        bm25_scores = self._normalize_scores(bm25_ranking)
        query_terms = content_terms(normalize_source(question))
        doc_dense_best = self._doc_best_ranks(dense_ranking)
        doc_bm25_best = self._doc_best_ranks(bm25_ranking)
        doc_frequency: dict[str, int] = defaultdict(int)
        for chunk_id, _score in [*dense_ranking, *bm25_ranking]:
            doc_id = self.chunk_to_doc.get(str(chunk_id), "")
            if doc_id:
                doc_frequency[doc_id] += 1
        top_docs = list(dict.fromkeys(self.chunk_to_doc.get(str(chunk_id), "") for chunk_id, _score in base_ranking[:40]))
        top_docs = [doc_id for doc_id in top_docs if doc_id]
        incoming = self.citation_graph.get("incoming") or {}
        outgoing = self.citation_graph.get("outgoing") or {}
        neighbor_docs: set[str] = set()
        for doc_id in top_docs[:20]:
            neighbor_docs.update(str(item) for item in (incoming.get(doc_id) or [])[:8])
            neighbor_docs.update(str(item) for item in (outgoing.get(doc_id) or [])[:8])

        rows: list[dict[str, Any]] = []
        for chunk_id, _score in base_ranking:
            chunk_id = str(chunk_id)
            chunk = self.chunk_map.get(chunk_id) or {}
            doc_id = self.chunk_to_doc.get(chunk_id, "")
            catalog_terms = self.catalog_feature_terms.get(doc_id) or {}
            text_terms = content_terms(normalize_source(str(chunk.get("text") or "")[:1600]))
            features = {
                "dense_rr": 1.0 / (20 + dense_rank.get(chunk_id, 9999)),
                "bm25_rr": 1.0 / (20 + bm25_rank.get(chunk_id, 9999)),
                "base_rr": 1.0 / (20 + base_rank.get(chunk_id, 9999)),
                "doc_dense_rr": 1.0 / (20 + doc_dense_best.get(doc_id, 9999)),
                "doc_bm25_rr": 1.0 / (20 + doc_bm25_best.get(doc_id, 9999)),
                "dense_score_norm": dense_scores.get(chunk_id, 0.0),
                "bm25_score_norm": bm25_scores.get(chunk_id, 0.0),
                "doc_frequency": min(1.0, doc_frequency.get(doc_id, 0) / 8.0),
                "title_overlap": self._overlap_feature(query_terms, catalog_terms.get("title") or set()),
                "core_overlap": self._overlap_feature(query_terms, catalog_terms.get("core") or set()),
                "method_overlap": self._overlap_feature(query_terms, catalog_terms.get("method") or set()),
                "dataset_entity_overlap": self._overlap_feature(query_terms, catalog_terms.get("dataset_entity") or set()),
                "routing_overlap": self._overlap_feature(query_terms, catalog_terms.get("routing") or set()),
                "keyterm_overlap": self._overlap_feature(query_terms, catalog_terms.get("keyterm") or set()),
                "chunk_overlap": self._overlap_feature(query_terms, text_terms),
                "topic_match": self._overlap_feature(query_terms, catalog_terms.get("topic") or set()),
                "citation_neighbor": 1.0 if doc_id in neighbor_docs else 0.0,
            }
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "features": features,
                    "base_rank": base_rank.get(chunk_id, 9999),
                    "dense_rank": dense_rank.get(chunk_id, 9999),
                    "bm25_rank": bm25_rank.get(chunk_id, 9999),
                }
            )
        return rows

    def _doc_best_ranks(self, ranking: list[tuple[str, float]]) -> dict[str, int]:
        best: dict[str, int] = {}
        for rank, (chunk_id, _score) in enumerate(ranking, start=1):
            doc_id = self.chunk_to_doc.get(str(chunk_id), "")
            if doc_id and doc_id not in best:
                best[doc_id] = rank
        return best

    @staticmethod
    def _normalize_scores(ranking: list[tuple[str, float]]) -> dict[str, float]:
        if not ranking:
            return {}
        values = [float(score) for _chunk_id, score in ranking]
        lo = min(values)
        hi = max(values)
        span = max(hi - lo, 1e-9)
        return {str(chunk_id): (float(score) - lo) / span for chunk_id, score in ranking}

    @staticmethod
    def _overlap_feature(query_terms: set[str], candidate_terms: set[str]) -> float:
        if not query_terms or not candidate_terms:
            return 0.0
        return len(query_terms & candidate_terms) / max(1.0, math.sqrt(len(candidate_terms)))

    def _finalize_linear_cascade(
        self,
        rows: list[dict[str, Any]],
        top_k: int,
        candidate_chunk_ids: list[str],
        plan: dict[str, Any],
    ) -> list[dict[str, Any]]:
        candidate_chunk_ids = list(dict.fromkeys(str(chunk_id) for chunk_id in candidate_chunk_ids if chunk_id))
        candidate_docs = {
            str((self.chunk_map.get(chunk_id) or {}).get("doc_id") or "")
            for chunk_id in candidate_chunk_ids
        }
        candidate_docs.discard("")
        finalized = [dict(row) for row in rows[:top_k]]
        for rank, row in enumerate(finalized, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = len(candidate_chunk_ids)
            row["scoped_candidate_count"] = len(candidate_docs)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return finalized


class OrganizedLitSearchTailChallengeRetriever(OrganizedLitSearchLinearCascadeRetriever):
    """Preserve the dense head and use structured signals only for the tail."""

    name = "organized_litsearch_tail_challenge"

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        candidate_pool = max(top_k * 5, 100)
        dense_ranking = self.dense_index.search(question, candidate_pool)
        bm25_ranking = self.chunk_bm25.search(question, top_k=candidate_pool)
        base_ranking = rrf_fuse([dense_ranking, bm25_ranking])[:candidate_pool]
        head_keep = min(top_k, max(top_k // 2, int(round(top_k * 0.60))))
        head = self._doc_unique_prefix(base_ranking, head_keep)
        seen = {chunk_id for chunk_id, _score in head}
        seen_docs = {
            self.chunk_to_doc.get(str(chunk_id), "")
            for chunk_id, _score in head
        }
        seen_docs.discard("")

        catalog_scores = self._local_catalog_scores(question, base_ranking)
        topic_scores, topic_docs = self._topic_doc_scores(question, limit=6)
        local_topic_scores = {
            doc_id: score
            for doc_id, score in topic_docs.items()
            if doc_id in {self.chunk_to_doc.get(str(chunk_id), "") for chunk_id, _score in base_ranking}
        }
        citation_scores = self._citation_scores(
            self._rows_from_scored_chunks(base_ranking[:40]),
            catalog_scores,
            local_topic_scores,
        )
        challenged = self._linear_rerank_chunks(
            question=question,
            candidate_chunk_ids=[chunk_id for chunk_id, _score in base_ranking],
            dense_ranking=dense_ranking,
            bm25_ranking=bm25_ranking,
            catalog_scores=catalog_scores,
            topic_scores=local_topic_scores,
            citation_scores=citation_scores,
        )

        selected = list(head)
        for chunk_id, score in challenged:
            if len(selected) >= top_k:
                break
            doc_id = self.chunk_to_doc.get(str(chunk_id), "")
            if chunk_id in seen:
                continue
            if doc_id and doc_id in seen_docs and len(selected) < top_k - 2:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            if doc_id:
                seen_docs.add(doc_id)
        for chunk_id, score in base_ranking:
            if len(selected) >= top_k:
                break
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)

        rows = self._rows_from_scored_chunks(selected[:top_k])
        return self._finalize_linear_cascade(
            rows=rows,
            top_k=top_k,
            candidate_chunk_ids=[chunk_id for chunk_id, _score in base_ranking],
            plan={
                "planner_mode": self.name,
                "stage": "dense_head_structured_tail",
                "candidate_pool": candidate_pool,
                "head_keep": head_keep,
                "top_topics": topic_scores[:6],
                "uses_gold_labels": False,
            },
        )

    def _doc_unique_prefix(self, ranking: list[tuple[str, float]], limit: int) -> list[tuple[str, float]]:
        selected: list[tuple[str, float]] = []
        seen_docs: set[str] = set()
        deferred: list[tuple[str, float]] = []
        for chunk_id, score in ranking:
            doc_id = self.chunk_to_doc.get(str(chunk_id), "")
            if doc_id and doc_id in seen_docs:
                deferred.append((chunk_id, score))
                continue
            selected.append((str(chunk_id), float(score)))
            if doc_id:
                seen_docs.add(doc_id)
            if len(selected) >= limit:
                break
        if len(selected) < limit:
            for chunk_id, score in deferred:
                selected.append((str(chunk_id), float(score)))
                if len(selected) >= limit:
                    break
        return selected[:limit]

    def _local_catalog_scores(
        self,
        question: str,
        candidate_ranking: list[tuple[str, float]],
    ) -> dict[str, float]:
        query_terms = content_terms(normalize_source(question))
        doc_ids = []
        for chunk_id, _score in candidate_ranking:
            doc_id = self.chunk_to_doc.get(str(chunk_id), "")
            if doc_id and doc_id not in doc_ids:
                doc_ids.append(doc_id)
        scores: dict[str, float] = {}
        for rank, doc_id in enumerate(doc_ids, start=1):
            catalog = self.catalog_by_doc.get(doc_id) or {}
            fields = [
                str(catalog.get("title") or ""),
                str(catalog.get("topic_label") or ""),
                " ".join(str(item) for item in catalog.get("core_problem") or []),
                " ".join(str(item) for item in catalog.get("methods") or []),
                " ".join(str(item) for item in catalog.get("datasets") or []),
                " ".join(str(item) for item in catalog.get("entities") or []),
                " ".join(str(item) for item in catalog.get("routing_phrases") or []),
                " ".join(str(item) for item in catalog.get("key_terms") or []),
            ]
            terms = content_terms(normalize_source(" ".join(fields)))
            overlap = len(query_terms & terms)
            if overlap:
                scores[doc_id] = overlap / max(4.0, math.sqrt(len(terms) or 1.0)) + 1.0 / (200 + rank)
            else:
                scores[doc_id] = 1.0 / (1000 + rank)
        return scores


class OrganizedLitSearchLearnedRerankRetriever(OrganizedLitSearchLinearCascadeRetriever):
    """Top-N to top-k compressor using a dev-trained linear model."""

    name = "organized_litsearch_learned_rerank"

    def __init__(self, artifacts_dir: Path):
        super().__init__(artifacts_dir)
        model_path = Path(
            os.environ.get("RAG_LITSEARCH_RERANKER")
            or artifacts_dir / "litsearch_linear_reranker.json"
        )
        if not model_path.exists():
            raise FileNotFoundError(
                f"Learned reranker model not found: {model_path}. "
                "Run src/train_litsearch_linear_reranker.py first or set RAG_LITSEARCH_RERANKER."
            )
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        self.reranker_path = model_path
        self.reranker_weights = {
            str(name): float(value)
            for name, value in (payload.get("weights") or {}).items()
        }
        self.reranker_intercept = float(payload.get("intercept") or 0.0)
        self.reranker_candidate_pool = int(payload.get("candidate_pool") or 100)
        self.reranker_alpha = float(payload.get("alpha") or 1.0)
        self.reranker_metadata = payload

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        candidate_pool = max(top_k, self.reranker_candidate_pool)
        feature_rows = self.candidate_features(question, candidate_pool)
        scored = []
        for row in feature_rows:
            features = row.get("features") or {}
            score = self.reranker_intercept
            for name in self.feature_names:
                score += self.reranker_weights.get(name, 0.0) * float(features.get(name) or 0.0)
            # Keep the learned model conservative: the base rank remains a weak
            # stable tie-breaker so the reranker challenges the head instead of
            # replacing it wholesale.
            score += 0.01 / (20 + int(row.get("base_rank") or 9999))
            scored.append((str(row["chunk_id"]), float(score)))
        scored.sort(key=lambda item: item[1], reverse=True)
        rows = self._rows_from_scored_chunks(scored[:top_k])
        return self._finalize_linear_cascade(
            rows=rows,
            top_k=top_k,
            candidate_chunk_ids=[str(row["chunk_id"]) for row in feature_rows],
            plan={
                "planner_mode": self.name,
                "stage": "dev_trained_linear_topn_to_topk",
                "candidate_pool": candidate_pool,
                "model_path": str(self.reranker_path),
                "alpha": self.reranker_alpha,
                "uses_gold_labels_on_dev": True,
                "uses_gold_labels_at_query_time": False,
            },
        )
