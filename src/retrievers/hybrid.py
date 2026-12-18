from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse
except ImportError:  # pragma: no cover
    from common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse


class HybridRetriever:
    name = "hybrid"

    def __init__(self, artifacts_dir: Path):
        _docs, _sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.ids = self.chunks["chunk_id"].tolist()
        self.texts = self.chunks["text"].fillna("").tolist()
        self.bm25 = BM25Index(self.ids, self.texts)
        self.tfidf = TfidfIndex(self.ids, self.texts)

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        vector_ranking = self.tfidf.search(question, max(top_k * 3, 20))
        bm25_ranking = self.bm25.search(question, max(top_k * 3, 20))
        ranking = rrf_fuse([vector_ranking, bm25_ranking])[:top_k]
        rows = attach_chunks(ranking, self.chunk_map)
        for row in rows:
            row["candidate_count"] = len(self.chunks)
            row["scoped_candidate_count"] = len(self.chunks)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = len(self.chunks)
            row["corpus_candidate_count"] = len(self.chunks)
            row["fallback_k"] = 0
        return rows
