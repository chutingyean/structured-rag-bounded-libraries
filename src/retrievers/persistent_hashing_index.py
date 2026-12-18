from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer


INDEX_DIR_NAME = "persistent_hashing_index"
MATRIX_FILENAME = "matrix.npz"
META_FILENAME = "index_meta.json"


@dataclass(frozen=True)
class PersistentChunk:
    file_path: str
    language: str = "markdown"


@dataclass(frozen=True)
class PersistentSearchResult:
    chunk: PersistentChunk
    score: float


def index_dir_for(corpus_dir: Path, index_dir: Path | None = None) -> Path:
    return index_dir or corpus_dir / INDEX_DIR_NAME


def vectorizer_from_config(config: dict[str, Any] | None = None) -> HashingVectorizer:
    config = config or {}
    return HashingVectorizer(
        n_features=int(config.get("n_features") or 2**20),
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        stop_words="english",
        ngram_range=tuple(config.get("ngram_range") or (1, 2)),
    )


def load_manifest(corpus_dir: Path) -> dict[str, Any]:
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Semble corpus manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("files"), dict):
        raise ValueError(f"Invalid corpus manifest: {manifest_path}")
    return payload


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass
    try:
        payload = json.loads(str(value))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def read_index_meta(index_dir: Path) -> dict[str, Any]:
    meta_path = index_dir / META_FILENAME
    if not meta_path.exists():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


class PersistentHashingIndex:
    """Disk-backed lexical index for product-style incremental ingestion.

    Semble 0.1.x exposes ``from_path`` but not a public save/load or append API.
    This small adapter gives the research-graph retrievers a persistent search
    backend with the same minimal ``search(..., filter_paths=...)`` surface.
    It uses HashingVectorizer so new chunks can be appended without refitting a
    vocabulary over the whole corpus.
    """

    def __init__(
        self,
        corpus_dir: Path,
        index_dir: Path,
        matrix: sparse.csr_matrix,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        build_stats: dict[str, Any] | None = None,
    ):
        self.corpus_dir = corpus_dir
        self.index_dir = index_dir
        self.matrix = matrix.tocsr()
        self.records = records
        self.config = config
        self.vectorizer = vectorizer_from_config(config)
        self.chunks = [PersistentChunk(str(record.get("file_path") or "")) for record in records]
        self.file_to_index = {
            str(record.get("file_path") or ""): idx
            for idx, record in enumerate(records)
            if record.get("file_path")
        }
        self.build_stats = build_stats or {}

    @classmethod
    def from_corpus_dir(cls, corpus_dir: Path, index_dir: Path | None = None) -> PersistentHashingIndex:
        resolved_index_dir = index_dir_for(corpus_dir, index_dir)
        meta = read_index_meta(resolved_index_dir)
        matrix_path = resolved_index_dir / MATRIX_FILENAME
        if not meta or not matrix_path.exists():
            raise FileNotFoundError(f"Persistent hashing index not found under {resolved_index_dir}")
        matrix = sparse.load_npz(matrix_path)
        records = list(meta.get("records") or [])
        return cls(
            corpus_dir=corpus_dir,
            index_dir=resolved_index_dir,
            matrix=matrix,
            records=records,
            config=dict(meta.get("vectorizer") or {}),
            build_stats=dict(meta.get("last_build") or {}),
        )

    @classmethod
    def build_or_update(
        cls,
        corpus_dir: Path,
        index_dir: Path | None = None,
        artifacts_dir: Path | None = None,
        n_features: int = 2**20,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        corpus_dir = Path(corpus_dir)
        resolved_index_dir = index_dir_for(corpus_dir, index_dir)
        resolved_index_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_manifest(corpus_dir)
        files = manifest.get("files") or {}
        vectorizer_config = {"n_features": int(n_features), "ngram_range": [1, 2]}
        existing_meta = read_index_meta(resolved_index_dir)
        matrix_path = resolved_index_dir / MATRIX_FILENAME
        existing_last_build = existing_meta.get("last_build") if isinstance(existing_meta.get("last_build"), dict) else {}
        if (
            matrix_path.exists()
            and existing_meta.get("vectorizer") == vectorizer_config
            and existing_last_build.get("manifest_artifact_fingerprint") == manifest.get("artifact_fingerprint")
            and len(existing_meta.get("records") or []) == len(files)
        ):
            return {
                "build_seconds": round(time.perf_counter() - started, 3),
                "cache_hit": True,
                "chunk_count": len(existing_meta.get("records") or []),
                "kept_files": len(existing_meta.get("records") or []),
                "written_files": 0,
                "rewritten_files": 0,
                "removed_files": 0,
                "manifest_artifact_fingerprint": manifest.get("artifact_fingerprint"),
                "note": "Persistent hashing index fingerprint unchanged; no matrix load or rewrite needed.",
            }
        text_by_chunk_id: dict[str, str] = {}
        if artifacts_dir is not None:
            chunks_path = Path(artifacts_dir) / "chunks.parquet"
            docs_path = Path(artifacts_dir) / "documents.parquet"
            if chunks_path.exists():
                chunks = pd.read_parquet(chunks_path)
                docs_by_id: dict[str, dict[str, Any]] = {}
                if docs_path.exists():
                    docs_by_id = {
                        str(row.get("doc_id") or ""): row
                        for row in pd.read_parquet(docs_path).replace({pd.NA: None}).to_dict(orient="records")
                    }
                body_only = bool(manifest.get("body_only"))
                text_by_chunk_id = {}
                for row in chunks.replace({pd.NA: None}).to_dict(orient="records"):
                    chunk_id = str(row.get("chunk_id") or "")
                    doc = docs_by_id.get(str(row.get("doc_id") or "")) or {}
                    text_by_chunk_id[chunk_id] = render_searchable_body(row, doc, body_only)
        vectorizer = vectorizer_from_config(vectorizer_config)

        existing_records = list(existing_meta.get("records") or [])
        existing_by_file = {
            str(record.get("file_path") or ""): (idx, record)
            for idx, record in enumerate(existing_records)
            if record.get("file_path")
        }
        existing_matrix: sparse.csr_matrix | None = None
        if existing_records and matrix_path.exists():
            existing_matrix = sparse.load_npz(matrix_path).tocsr()

        kept_indices: list[int] = []
        kept_records: list[dict[str, Any]] = []
        new_records: list[dict[str, Any]] = []
        new_texts: list[str] = []
        rewritten_files = 0
        written_files = 0

        for filename, file_meta in files.items():
            filename = str(filename)
            body_sha = str((file_meta or {}).get("body_sha256") or "")
            old = existing_by_file.get(filename)
            if old and existing_matrix is not None and str(old[1].get("body_sha256") or "") == body_sha:
                kept_indices.append(old[0])
                kept_records.append(dict(old[1]))
                continue
            chunk_id = str((file_meta or {}).get("chunk_id") or "")
            text = text_by_chunk_id.get(chunk_id)
            text_path = corpus_dir / filename
            if text is None:
                text = text_path.read_text(encoding="utf-8", errors="replace")
            record = {
                "file_path": filename,
                "chunk_id": chunk_id,
                "doc_id": str((file_meta or {}).get("doc_id") or ""),
                "body_sha256": body_sha,
                "bytes": len(text.encode("utf-8", errors="ignore")),
            }
            new_records.append(record)
            new_texts.append(text)
            if old:
                rewritten_files += 1
            else:
                written_files += 1

        active_file_set = set(str(filename) for filename in files)
        removed_files = sum(
            1
            for record in existing_records
            if str(record.get("file_path") or "") and str(record.get("file_path") or "") not in active_file_set
        )

        matrices: list[sparse.csr_matrix] = []
        if kept_indices and existing_matrix is not None:
            matrices.append(existing_matrix[kept_indices])
        if new_texts:
            matrices.append(vectorizer.transform(new_texts).tocsr())
        if matrices:
            matrix = sparse.vstack(matrices, format="csr")
        else:
            matrix = sparse.csr_matrix((0, int(n_features)))

        records = [*kept_records, *new_records]
        tmp_matrix_path = resolved_index_dir / f"{MATRIX_FILENAME}.tmp"
        sparse.save_npz(tmp_matrix_path, matrix)
        # scipy appends ".npz" when the provided path has another suffix.
        actual_tmp_matrix_path = (
            tmp_matrix_path if tmp_matrix_path.exists() else tmp_matrix_path.with_suffix(tmp_matrix_path.suffix + ".npz")
        )
        if actual_tmp_matrix_path != tmp_matrix_path:
            shutil.move(str(actual_tmp_matrix_path), str(tmp_matrix_path))
        last_build = {
            "build_seconds": round(time.perf_counter() - started, 3),
            "cache_hit": not new_records and removed_files == 0,
            "chunk_count": len(records),
            "kept_files": len(kept_records),
            "written_files": written_files,
            "rewritten_files": rewritten_files,
            "removed_files": removed_files,
            "manifest_artifact_fingerprint": manifest.get("artifact_fingerprint"),
            "note": "HashingVectorizer index update; unchanged chunk vectors are reused by row slicing.",
        }
        meta = {
            "schema": "persistent_hashing_index_v1",
            "corpus_dir": str(corpus_dir),
            "vectorizer": vectorizer_config,
            "records": records,
            "last_build": last_build,
        }
        tmp_meta_path = resolved_index_dir / f"{META_FILENAME}.tmp"
        tmp_meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_matrix_path.replace(matrix_path)
        tmp_meta_path.replace(resolved_index_dir / META_FILENAME)
        return last_build

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid",
        alpha: float | None = None,
        filter_languages: list[str] | None = None,
        filter_paths: list[str] | None = None,
    ) -> list[PersistentSearchResult]:
        del mode, alpha, filter_languages
        if top_k <= 0 or not self.records:
            return []
        if filter_paths:
            selector = [
                self.file_to_index[file_path]
                for file_path in filter_paths
                if file_path in self.file_to_index
            ]
        else:
            selector = list(range(len(self.records)))
        if not selector:
            return []

        query_vector = self.vectorizer.transform([query]).tocsr()
        submatrix = self.matrix[selector]
        scores = (submatrix @ query_vector.T).toarray().ravel()
        if scores.size == 0:
            return []
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        effective_k = min(top_k, positive.size)
        if positive.size > effective_k:
            candidate_positions = positive[np.argpartition(-scores[positive], effective_k - 1)[:effective_k]]
        else:
            candidate_positions = positive
        ordered_positions = candidate_positions[np.argsort(-scores[candidate_positions])]
        results: list[PersistentSearchResult] = []
        for local_pos in ordered_positions:
            global_index = selector[int(local_pos)]
            record = self.records[global_index]
            results.append(
                PersistentSearchResult(
                    chunk=PersistentChunk(str(record.get("file_path") or "")),
                    score=float(scores[int(local_pos)]),
                )
            )
        return results


def render_searchable_body(row: dict[str, Any], doc: dict[str, Any], body_only: bool) -> str:
    chunk_id = str(row.get("chunk_id") or "")
    doc_id = str(row.get("doc_id") or "")
    doc_meta = parse_metadata(doc.get("metadata"))
    chunk_meta = parse_metadata(row.get("metadata"))
    title = str(doc.get("title") or "")
    authors = ", ".join(str(author) for author in doc_meta.get("authors", []) or [])
    categories = ", ".join(str(category) for category in doc_meta.get("categories", []) or [])
    arxiv_id = str(doc_meta.get("arxiv_id") or chunk_meta.get("arxiv_id") or "")
    path = str(row.get("path") or doc.get("path") or "")
    section = path.rsplit("/", 1)[-1] if "/" in path else path
    source_uri = str(doc.get("source_uri") or "")
    raw_source_path = str(row.get("raw_source_path") or doc.get("raw_source_path") or "")
    text = str(row.get("text") or "")
    if body_only:
        return "\n".join([f"Section: {section}", "", text, ""])
    return "\n".join(
        [
            "---",
            f"chunk_id: {chunk_id}",
            f"doc_id: {doc_id}",
            f"title: {title}",
            f"authors: {authors}",
            f"arxiv_id: {arxiv_id}",
            f"categories: {categories}",
            f"path: {path}",
            f"section: {section}",
            f"source_uri: {source_uri}",
            f"raw_source_path: {raw_source_path}",
            "---",
            "",
            f"Title: {title}",
            f"Authors: {authors}",
            f"arXiv ID: {arxiv_id}",
            f"Categories: {categories}",
            f"Path: {path}",
            f"Section: {section}",
            "",
            text,
            "",
        ]
    )
