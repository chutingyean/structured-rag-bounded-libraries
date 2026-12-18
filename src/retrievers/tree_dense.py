from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from .common import BM25Index, attach_chunks, make_chunk_map
    from .dense import (
        DEFAULT_DENSE_MODEL,
        DEFAULT_RERANKER_MODEL,
        DENSE_METHODS,
        DenseChunkIndex,
        DenseReranker,
        build_chunk_index_texts,
    )
    from .tree_routed import TreeRoutedRetriever
except ImportError:  # pragma: no cover
    from common import BM25Index, attach_chunks, make_chunk_map
    from dense import DEFAULT_DENSE_MODEL, DEFAULT_RERANKER_MODEL, DENSE_METHODS, DenseChunkIndex, DenseReranker, build_chunk_index_texts
    from tree_routed import TreeRoutedRetriever


TREE_DENSE_METHODS = {
    f"tree_{method}" for method in DENSE_METHODS
}


class TreeDenseRetriever(TreeRoutedRetriever):
    """Tree/doc-map scope selection followed by dense retrieval or reranking."""

    name = "tree_dense"

    def __init__(
        self,
        artifacts_dir: Path,
        mode: str = "tree_dense_hybrid_rerank",
        dense_model: str | None = None,
        reranker_model: str | None = None,
        dense_cache_dir: Path | None = None,
        dense_device: str | None = None,
        reranker_device: str | None = None,
        dense_batch_size: int = 64,
        reranker_batch_size: int = 16,
        dense_pool_size: int = 100,
        rerank_pool_size: int = 50,
        **kwargs: Any,
    ):
        if mode not in TREE_DENSE_METHODS:
            raise ValueError(f"Unknown tree dense mode: {mode}")
        super().__init__(artifacts_dir, **kwargs)
        self.mode = mode
        self.base_mode = mode.replace("tree_", "", 1)
        self.dense_pool_size = max(1, int(dense_pool_size))
        self.rerank_pool_size = max(1, int(rerank_pool_size))
        self.dense_index = DenseChunkIndex(
            artifacts_dir=artifacts_dir,
            chunk_ids=[str(chunk_id) for chunk_id in self.chunks["chunk_id"].tolist()],
            texts=build_chunk_index_texts(self.documents, self.chunks),
            model_name=dense_model or os.environ.get("RAG_DENSE_MODEL") or DEFAULT_DENSE_MODEL,
            cache_dir=dense_cache_dir,
            device=dense_device,
            batch_size=dense_batch_size,
        )
        self.reranker = None
        if self._uses_rerank:
            self.reranker = DenseReranker(
                model_name=reranker_model or os.environ.get("RAG_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL,
                device=reranker_device,
                batch_size=reranker_batch_size,
            )

    @property
    def _uses_hybrid(self) -> bool:
        return "hybrid" in self.base_mode

    @property
    def _uses_rerank(self) -> bool:
        return "rerank" in self.base_mode

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        candidates, plan = self._filter_chunks(question)
        plan["allocation_mode"] = self.allocation_mode
        plan["fallback_k"] = min(self.fallback_k, top_k)
        plan["fallback_mode"] = "global_dense_hybrid" if self.fallback_k else "none"
        plan["retriever"] = self.mode
        plan["dense_model"] = self.dense_index.model_name
        plan["reranker_model"] = self.reranker.model_name if self.reranker else None

        chunk_map = make_chunk_map(candidates)
        ids = [str(chunk_id) for chunk_id in candidates["chunk_id"].tolist()]
        texts = candidates["text"].fillna("").tolist()
        pool_size = max(top_k, self.dense_pool_size, self.rerank_pool_size if self._uses_rerank else 0)
        dense_ranking = self.dense_index.search(question, pool_size, candidate_ids=ids)
        if self._uses_hybrid:
            ranking = self._scoped_dense_hybrid(question, ids, texts, dense_ranking, pool_size)
        else:
            ranking = dense_ranking

        if not ranking:
            ranking = self._global_dense_hybrid(question, pool_size)
            chunk_map = self.all_chunk_map

        if doc_count(plan) > 1:
            ranking = self._cap_by_doc(ranking, candidates, max(top_k, self.rerank_pool_size), max_per_doc=max(1, top_k // 2))

        fallback_k = min(self.fallback_k, top_k)
        fallback_candidate_count = 0
        if fallback_k:
            scoped_slots = max(top_k - fallback_k, 0)
            fallback_candidate_count = int(len(self.chunks))
            ranking = self._append_dense_fallback(question, ranking[:scoped_slots], top_k, fallback_k)
            chunk_map = self.all_chunk_map
            plan["fallback_used"] = True
        else:
            plan["fallback_used"] = False

        rerank_candidate_count = 0
        if self.reranker:
            rerank_pool = ranking[: max(top_k, self.rerank_pool_size)]
            rerank_candidate_count = len(rerank_pool)
            ranking = self.reranker.rerank(question, rerank_pool, self.all_chunk_map, top_k)
            chunk_map = self.all_chunk_map
        else:
            ranking = ranking[:top_k]

        plan["dense_pool_size"] = pool_size
        plan["rerank_candidate_count"] = rerank_candidate_count
        rows = attach_chunks(ranking[:top_k], chunk_map)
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
            row["rerank_candidate_count"] = rerank_candidate_count
        return rows

    def _scoped_dense_hybrid(
        self,
        question: str,
        ids: list[str],
        texts: list[str],
        dense_ranking: list[tuple[str, float]],
        pool_size: int,
    ) -> list[tuple[str, float]]:
        bm25_ranking = BM25Index(ids, texts).search(question, pool_size)
        return self._weighted_rrf([dense_ranking, bm25_ranking], [1.25, 1.0])[:pool_size]

    def _global_dense_hybrid(self, question: str, pool_size: int) -> list[tuple[str, float]]:
        dense_ranking = self.dense_index.search(question, pool_size)
        if not self._uses_hybrid:
            return dense_ranking
        bm25_ranking = self.all_bm25.search(question, pool_size)
        return self._weighted_rrf([dense_ranking, bm25_ranking], [1.25, 1.0])[:pool_size]

    def _append_dense_fallback(
        self,
        question: str,
        scoped_ranking: list[tuple[str, float]],
        top_k: int,
        fallback_k: int,
    ) -> list[tuple[str, float]]:
        fallback_pool = self._global_dense_hybrid(question, max(top_k * 6, self.dense_pool_size))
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


def doc_count(plan: dict[str, Any]) -> int:
    return len(plan.get("doc_ids") or [])
