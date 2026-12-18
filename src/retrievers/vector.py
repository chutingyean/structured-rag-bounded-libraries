from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from .common import TfidfIndex, attach_chunks, load_artifacts, make_chunk_map
except ImportError:  # pragma: no cover
    from common import TfidfIndex, attach_chunks, load_artifacts, make_chunk_map


class VectorRetriever:
    name = "vector"

    def __init__(self, artifacts_dir: Path):
        _docs, _sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.ids = self.chunks["chunk_id"].tolist()
        self.texts = self.chunks["text"].fillna("").tolist()
        self.index = TfidfIndex(self.ids, self.texts)

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        ranking = self.index.search(question, top_k)
        rows = attach_chunks(ranking, self.chunk_map)
        for row in rows:
            row["candidate_count"] = len(self.chunks)
            row["scoped_candidate_count"] = len(self.chunks)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = len(self.chunks)
            row["corpus_candidate_count"] = len(self.chunks)
            row["fallback_k"] = 0
        return rows
