from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from ..chunking import normalize_ws, tokenize
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, tokenize


def load_artifacts(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    docs = pd.read_parquet(artifacts_dir / "documents.parquet")
    sections = pd.read_parquet(artifacts_dir / "sections.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    return docs, sections, chunks


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(value)
    except Exception:
        return {}


def dataframe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.replace({np.nan: None}).to_dict(orient="records")


def make_chunk_map(chunks: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["chunk_id"]: row for row in dataframe_records(chunks)}


def cosine_rank(query: str, texts: list[str], ids: list[str], top_k: int) -> list[tuple[str, float]]:
    if not texts:
        return []
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = np.argsort(-scores)[:top_k]
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids = ids
        self.docs = [tokenize(t) for t in texts]
        self.k1 = k1
        self.b = b
        self.doc_freq: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        for doc in self.docs:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            self.doc_lens.append(len(doc))
            self.doc_freq.update(tf.keys())
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.n = len(self.docs)

    def idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q_terms = tokenize(query)
        scores: list[tuple[str, float]] = []
        if not q_terms or not self.docs:
            return scores
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            dl = self.doc_lens[i] or 1
            for term in q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += self.idf(term) * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scores.append((self.ids[i], float(score)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class TfidfIndex:
    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self.texts = texts
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)
        try:
            self.matrix = self.vectorizer.fit_transform(texts) if texts else None
        except ValueError:
            self.matrix = None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self.matrix is None or not self.ids:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        order = np.argsort(-scores)[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


def rrf_fuse(rankings: Iterable[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (item_id, _score) in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def attach_chunks(ranking: list[tuple[str, float]], chunk_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for rank, (chunk_id, score) in enumerate(ranking, start=1):
        row = dict(chunk_map[chunk_id])
        row["rank"] = rank
        row["score"] = score
        rows.append(row)
    return rows


def evidence_hit(text: str, evidence_terms: list[str], mode: str = "any") -> bool:
    if not evidence_terms:
        return False
    lowered = normalize_for_match(text)
    hits = [normalize_for_match(term) in lowered for term in evidence_terms if term]
    return all(hits) if mode == "all" else any(hits)


def normalize_for_match(text: str) -> str:
    """Normalize extraction noise before checking gold evidence terms."""
    text = text or ""
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = normalize_ws(text).lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text)
    return normalize_ws(text)


def compact_context(rows: list[dict[str, Any]], max_chars: int = 12000) -> str:
    parts = []
    total = 0
    for row in rows:
        text = row.get("text") or ""
        header = (
            f"[{row.get('chunk_id')} doc={row.get('doc_id')} "
            f"page={row.get('page_start')} path={row.get('path')}]"
        )
        block = f"{header}\n{text}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)
