from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
try:
    from .common import BM25Index, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
except ImportError:  # pragma: no cover
    from common import BM25Index, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse


DENSE_METHODS = {
    "dense",
    "dense_hybrid",
    "dense_rerank",
    "dense_hybrid_rerank",
}

DEFAULT_DENSE_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_RERANKER_CACHE: dict[tuple[str, str], Any] = {}
_EMBEDDING_CACHE: dict[Path, tuple[np.ndarray, dict[str, int]]] = {}


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_name).strip("_") or "model"


def default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


def query_prefix_for(model_name: str) -> str:
    lowered = model_name.lower()
    if "bge-" in lowered and "reranker" not in lowered:
        return "Represent this sentence for searching relevant passages: "
    if "e5-" in lowered:
        return "query: "
    return ""


def document_prefix_for(model_name: str) -> str:
    lowered = model_name.lower()
    if "e5-" in lowered:
        return "passage: "
    return ""


def load_sentence_model(model_name: str, device: str) -> Any:
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[key]


def load_cross_encoder(model_name: str, device: str) -> Any:
    key = (model_name, device)
    if key not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        _RERANKER_CACHE[key] = CrossEncoder(model_name, device=device)
    return _RERANKER_CACHE[key]


def corpus_hash(ids: list[str], texts: list[str], model_name: str) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8", errors="ignore"))
    for chunk_id, text in zip(ids, texts):
        digest.update(str(chunk_id).encode("utf-8", errors="ignore"))
        digest.update(b"\0")
        digest.update(str(text).encode("utf-8", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()


class DenseChunkIndex:
    def __init__(
        self,
        artifacts_dir: Path,
        chunk_ids: list[str],
        texts: list[str],
        model_name: str = DEFAULT_DENSE_MODEL,
        cache_dir: Path | None = None,
        device: str | None = None,
        batch_size: int = 64,
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.chunk_ids = [str(chunk_id) for chunk_id in chunk_ids]
        self.texts = [str(text or "") for text in texts]
        self.model_name = model_name
        self.device = device or os.environ.get("RAG_DENSE_DEVICE") or default_device()
        self.batch_size = max(1, int(batch_size))
        self.cache_dir = cache_dir or self.artifacts_dir / "dense_cache"
        self.query_prefix = query_prefix_for(model_name)
        self.document_prefix = document_prefix_for(model_name)
        self.hash = corpus_hash(self.chunk_ids, self.texts, model_name)
        self.cache_path = self.cache_dir / f"{safe_model_name(model_name)}__{self.hash[:16]}.npz"
        self.embeddings, self.id_to_index = self._load_or_build()

    def _load_or_build(self) -> tuple[np.ndarray, dict[str, int]]:
        cache_path = self.cache_path.resolve()
        cached = _EMBEDDING_CACHE.get(cache_path)
        if cached:
            return cached

        if self.cache_path.exists():
            payload = np.load(self.cache_path, allow_pickle=False)
            metadata = json.loads(str(payload["metadata"].item()))
            if (
                metadata.get("model_name") == self.model_name
                and metadata.get("corpus_hash") == self.hash
                and metadata.get("chunk_ids") == self.chunk_ids
            ):
                embeddings = payload["embeddings"].astype(np.float32, copy=False)
                id_to_index = {chunk_id: idx for idx, chunk_id in enumerate(self.chunk_ids)}
                _EMBEDDING_CACHE[cache_path] = (embeddings, id_to_index)
                return embeddings, id_to_index

        model = load_sentence_model(self.model_name, self.device)
        encoded_texts = [self.document_prefix + text for text in self.texts]
        embeddings = model.encode(
            encoded_texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32, copy=False)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "model_name": self.model_name,
            "corpus_hash": self.hash,
            "chunk_ids": self.chunk_ids,
            "device": self.device,
            "script": "src/retrievers/dense.py",
        }
        np.savez_compressed(
            self.cache_path,
            embeddings=embeddings,
            metadata=np.array(json.dumps(metadata, ensure_ascii=False)),
        )
        id_to_index = {chunk_id: idx for idx, chunk_id in enumerate(self.chunk_ids)}
        _EMBEDDING_CACHE[cache_path] = (embeddings, id_to_index)
        return embeddings, id_to_index

    def encode_query(self, query: str) -> np.ndarray:
        model = load_sentence_model(self.model_name, self.device)
        embedding = model.encode(
            [self.query_prefix + str(query or "")],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        return embedding[0]

    def search(
        self,
        query: str,
        top_k: int,
        candidate_ids: Iterable[str] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0 or not self.chunk_ids:
            return []
        query_embedding = self.encode_query(query)
        if candidate_ids is None:
            indices = np.arange(len(self.chunk_ids), dtype=np.int64)
        else:
            indices = np.array(
                [
                    self.id_to_index[str(chunk_id)]
                    for chunk_id in candidate_ids
                    if str(chunk_id) in self.id_to_index
                ],
                dtype=np.int64,
            )
        if indices.size == 0:
            return []
        scores = self.embeddings[indices] @ query_embedding
        top_n = min(top_k, indices.size)
        if top_n <= 0:
            return []
        if top_n == indices.size:
            order = np.argsort(-scores)
        else:
            partial = np.argpartition(-scores, top_n - 1)[:top_n]
            order = partial[np.argsort(-scores[partial])]
        return [
            (self.chunk_ids[int(indices[i])], float(scores[i]))
            for i in order
        ]


class DenseReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 16,
    ):
        self.model_name = model_name
        self.device = device or os.environ.get("RAG_RERANKER_DEVICE") or default_device()
        self.batch_size = max(1, int(batch_size))

    def rerank(
        self,
        query: str,
        ranking: list[tuple[str, float]],
        chunk_map: dict[str, dict[str, Any]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not ranking or top_k <= 0:
            return []
        model = load_cross_encoder(self.model_name, self.device)
        pairs = [
            (str(query or ""), str(chunk_map.get(chunk_id, {}).get("text") or ""))
            for chunk_id, _score in ranking
        ]
        scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = [
            (chunk_id, float(score))
            for (chunk_id, _base_score), score in zip(ranking, scores)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        artifacts_dir: Path,
        mode: str = "dense",
        dense_model: str | None = None,
        reranker_model: str | None = None,
        dense_cache_dir: Path | None = None,
        dense_device: str | None = None,
        reranker_device: str | None = None,
        dense_batch_size: int = 64,
        reranker_batch_size: int = 16,
        dense_pool_size: int = 100,
        rerank_pool_size: int = 50,
    ):
        if mode not in DENSE_METHODS:
            raise ValueError(f"Unknown dense mode: {mode}")
        self.documents, _sections, self.chunks = load_artifacts(artifacts_dir)
        self.mode = mode
        self.chunk_map = make_chunk_map(self.chunks)
        self.ids = [str(chunk_id) for chunk_id in self.chunks["chunk_id"].tolist()]
        self.texts = self.chunks["text"].fillna("").tolist()
        self.index_texts = build_chunk_index_texts(self.documents, self.chunks)
        self.dense_pool_size = max(1, int(dense_pool_size))
        self.rerank_pool_size = max(1, int(rerank_pool_size))
        self.dense_index = DenseChunkIndex(
            artifacts_dir=artifacts_dir,
            chunk_ids=self.ids,
            texts=self.index_texts,
            model_name=dense_model or os.environ.get("RAG_DENSE_MODEL") or DEFAULT_DENSE_MODEL,
            cache_dir=dense_cache_dir,
            device=dense_device,
            batch_size=dense_batch_size,
        )
        self.bm25 = BM25Index(self.ids, self.index_texts)
        self.reranker = None
        if self._uses_rerank:
            self.reranker = DenseReranker(
                model_name=reranker_model or os.environ.get("RAG_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL,
                device=reranker_device,
                batch_size=reranker_batch_size,
            )

    @property
    def _uses_hybrid(self) -> bool:
        return "hybrid" in self.mode

    @property
    def _uses_rerank(self) -> bool:
        return "rerank" in self.mode

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        pool_size = max(top_k, self.dense_pool_size, self.rerank_pool_size if self._uses_rerank else 0)
        ranking = self._rank(question, pool_size, self.ids, self.texts, self.bm25)
        rerank_candidate_count = 0
        if self.reranker:
            rerank_pool = ranking[: max(top_k, self.rerank_pool_size)]
            rerank_candidate_count = len(rerank_pool)
            ranking = self.reranker.rerank(question, rerank_pool, self.chunk_map, top_k)
        else:
            ranking = ranking[:top_k]
        rows = attach_chunks(ranking[:top_k], self.chunk_map)
        for row in rows:
            row["candidate_count"] = len(self.chunks)
            row["scoped_candidate_count"] = len(self.chunks)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = len(self.chunks)
            row["corpus_candidate_count"] = len(self.chunks)
            row["fallback_k"] = 0
            row["rerank_candidate_count"] = rerank_candidate_count
            row["query_plan"] = {
                "retriever": self.mode,
                "dense_model": self.dense_index.model_name,
                "reranker_model": self.reranker.model_name if self.reranker else None,
                "dense_pool_size": pool_size,
                "rerank_candidate_count": rerank_candidate_count,
            }
        return rows

    def _rank(
        self,
        question: str,
        pool_size: int,
        ids: list[str],
        texts: list[str],
        bm25: BM25Index,
    ) -> list[tuple[str, float]]:
        dense_ranking = self.dense_index.search(question, pool_size, candidate_ids=ids)
        if not self._uses_hybrid:
            return dense_ranking
        bm25_ranking = bm25.search(question, pool_size)
        return rrf_fuse([dense_ranking, bm25_ranking])[:pool_size]


def tree_dense_method_base(method: str) -> str:
    return method.replace("tree_", "", 1)


def build_chunk_index_texts(documents: Any, chunks: Any) -> list[str]:
    docs_by_id = {str(row.get("doc_id")): row for row in documents.to_dict(orient="records")}
    texts: list[str] = []
    for row in chunks.to_dict(orient="records"):
        doc = docs_by_id.get(str(row.get("doc_id"))) or {}
        metadata = parse_metadata(doc.get("metadata"))
        aliases = " ".join(str(alias) for alias in metadata.get("aliases", []) or [])
        source = str(metadata.get("source") or "")
        category = str(metadata.get("category") or "")
        published_at = str(metadata.get("published_at") or "")
        title = str(doc.get("title") or "")
        filename = str(doc.get("filename") or "")
        path = str(row.get("path") or doc.get("path") or "")
        chunk_text = str(row.get("text") or "")
        texts.append(
            "\n".join(
                part
                for part in (
                    f"title: {title}",
                    f"source: {source}",
                    f"category: {category}",
                    f"published_at: {published_at[:10]}",
                    f"aliases: {aliases}",
                    f"filename: {filename}",
                    f"path: {path}",
                    f"text: {chunk_text}",
                )
                if part.strip()
            )
        )
    return texts
