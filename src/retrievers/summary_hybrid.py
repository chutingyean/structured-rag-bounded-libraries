from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .common import BM25Index, attach_chunks, cosine_rank, load_artifacts, make_chunk_map, rrf_fuse
except ImportError:  # pragma: no cover
    from common import BM25Index, attach_chunks, cosine_rank, load_artifacts, make_chunk_map, rrf_fuse


SUMMARY_FALLBACK_MODES = {
    "none",
    "global",
    "coverage_doc",
}


def validate_summary_fallback_mode(mode: str) -> str:
    if mode not in SUMMARY_FALLBACK_MODES:
        raise ValueError(f"Unknown summary fallback mode={mode}; choices={sorted(SUMMARY_FALLBACK_MODES)}")
    return mode


class SummaryHybridRetriever:
    name = "summary_hybrid"

    def __init__(
        self,
        artifacts_dir: Path,
        section_multiplier: int = 2,
        fallback_k: int = 0,
        fallback_mode: str = "none",
    ):
        self.documents, _sections, self.chunks = load_artifacts(artifacts_dir)
        self.summaries = pd.read_parquet(artifacts_dir / "section_summaries.parquet")
        self.chunk_map = make_chunk_map(self.chunks)
        self.section_multiplier = max(1, section_multiplier)
        self.fallback_k = max(0, int(fallback_k))
        self.fallback_mode = validate_summary_fallback_mode(fallback_mode)
        self.summary_ids = self.summaries["summary_id"].tolist()
        self.summary_texts = self.summaries["summary_text"].fillna("").tolist()
        self.summary_bm25 = BM25Index(self.summary_ids, self.summary_texts)
        self.chunk_ids = self.chunks["chunk_id"].tolist()
        self.chunk_texts = self.chunks["text"].fillna("").tolist()
        self.chunk_bm25 = BM25Index(self.chunk_ids, self.chunk_texts)
        self.summary_records = self.summaries.set_index("summary_id").to_dict(orient="index")

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        summary_pool = max(top_k * self.section_multiplier, top_k)
        vector_ranking = cosine_rank(question, self.summary_texts, self.summary_ids, summary_pool)
        bm25_ranking = self.summary_bm25.search(question, summary_pool)
        summary_ranking = rrf_fuse([vector_ranking, bm25_ranking])[:summary_pool]
        summary_scores = dict(summary_ranking)
        summary_to_section = dict(zip(self.summaries["summary_id"], self.summaries["section_id"]))
        ranked_sections = [
            (str(summary_to_section[summary_id]), score)
            for summary_id, score in summary_ranking
            if summary_id in summary_to_section
        ]
        section_scores = {section_id: score for section_id, score in ranked_sections}
        section_ids = [section_id for section_id, _score in ranked_sections]
        candidates = self.chunks[self.chunks["section_id"].isin(section_ids)].copy()
        if candidates.empty:
            candidates = self.chunks.copy()
        candidate_ids = candidates["chunk_id"].tolist()
        candidate_texts = candidates["text"].fillna("").tolist()
        chunk_vector = cosine_rank(question, candidate_texts, candidate_ids, max(top_k * 4, 30))
        chunk_bm25 = BM25Index(candidate_ids, candidate_texts).search(question, max(top_k * 4, 30))
        chunk_ranking = rrf_fuse([chunk_vector, chunk_bm25])
        ranking = self._add_section_prior(chunk_ranking, candidates, section_scores)
        fallback_k = min(self.fallback_k, top_k)
        fallback_candidate_count = 0
        fallback_used = False
        missing_doc_ids: list[str] = []
        if fallback_k:
            if self.fallback_mode == "global":
                fallback_candidate_count = int(len(self.chunks))
                ranking = self._append_global_fallback(question, ranking[: max(top_k - fallback_k, 0)], top_k, fallback_k)
                fallback_used = True
            elif self.fallback_mode == "coverage_doc":
                expected_doc_ids = self._expected_doc_ids(summary_ranking)
                represented_doc_ids = self._represented_doc_ids(ranking[:top_k])
                missing_doc_ids = [doc_id for doc_id in expected_doc_ids if doc_id not in represented_doc_ids]
                if missing_doc_ids:
                    fallback_df = self.chunks[self.chunks["doc_id"].isin(missing_doc_ids)]
                    fallback_candidate_count = int(len(fallback_df))
                    ranking = self._append_doc_fallback(
                        question,
                        ranking[: max(top_k - fallback_k, 0)],
                        fallback_df,
                        top_k,
                        fallback_k,
                    )
                    fallback_used = True
                else:
                    ranking = ranking[:top_k]
            else:
                ranking = ranking[:top_k]
        else:
            ranking = ranking[:top_k]
        rows = attach_chunks(ranking, self.chunk_map)
        summary_provider_counts = self.summaries["summary_provider"].value_counts().to_dict()
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = fallback_candidate_count
            row["search_candidate_count"] = int(len(self.summaries)) + int(len(candidates)) + fallback_candidate_count
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = fallback_k
            row["query_plan"] = {
                "planner_mode": "summary_first",
                "summary_pool": summary_pool,
                "selected_section_count": len(section_ids),
                "selected_sections": section_ids,
                "summary_candidate_count": int(len(self.summaries)),
                "chunk_candidate_count": int(len(candidates)),
                "fallback_k": fallback_k,
                "fallback_mode": self.fallback_mode if fallback_k else "none",
                "fallback_used": fallback_used,
                "missing_doc_ids": missing_doc_ids,
                "summary_provider_counts": summary_provider_counts,
            }
        return rows

    def _append_global_fallback(
        self,
        question: str,
        scoped_ranking: list[tuple[str, float]],
        top_k: int,
        fallback_k: int,
    ) -> list[tuple[str, float]]:
        vector_ranking = cosine_rank(question, self.chunk_texts, self.chunk_ids, max(top_k * 4, 30))
        bm25_ranking = self.chunk_bm25.search(question, max(top_k * 4, 30))
        fallback_pool = rrf_fuse([vector_ranking, bm25_ranking])
        selected = list(scoped_ranking)
        seen = {chunk_id for chunk_id, _score in selected}
        added = 0
        for chunk_id, score in fallback_pool:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            added += 1
            if len(selected) >= top_k or added >= fallback_k:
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

    def _append_doc_fallback(
        self,
        question: str,
        scoped_ranking: list[tuple[str, float]],
        fallback_df: pd.DataFrame,
        top_k: int,
        fallback_k: int,
    ) -> list[tuple[str, float]]:
        if fallback_df.empty:
            return scoped_ranking[:top_k]
        ids = fallback_df["chunk_id"].tolist()
        texts = fallback_df["text"].fillna("").tolist()
        vector_ranking = cosine_rank(question, texts, ids, max(top_k * 4, 30))
        bm25_ranking = BM25Index(ids, texts).search(question, max(top_k * 4, 30))
        fallback_pool = rrf_fuse([vector_ranking, bm25_ranking])
        selected = list(scoped_ranking)
        seen = {chunk_id for chunk_id, _score in selected}
        added = 0
        for chunk_id, score in fallback_pool:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            added += 1
            if len(selected) >= top_k or added >= fallback_k:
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

    def _expected_doc_ids(self, summary_ranking: list[tuple[str, float]]) -> list[str]:
        doc_ids: list[str] = []
        for summary_id, _score in summary_ranking:
            record = self.summary_records.get(summary_id) or {}
            doc_id = str(record.get("doc_id") or "")
            if doc_id and doc_id not in doc_ids:
                doc_ids.append(doc_id)
            if len(doc_ids) >= 3:
                break
        return doc_ids

    def _represented_doc_ids(self, ranking: list[tuple[str, float]]) -> set[str]:
        represented: set[str] = set()
        for chunk_id, _score in ranking:
            chunk = self.chunk_map.get(chunk_id) or {}
            doc_id = chunk.get("doc_id")
            if doc_id:
                represented.add(str(doc_id))
        return represented

    @staticmethod
    def _add_section_prior(
        chunk_ranking: list[tuple[str, float]],
        candidates: pd.DataFrame,
        section_scores: dict[str, float],
    ) -> list[tuple[str, float]]:
        chunk_sections = dict(zip(candidates["chunk_id"], candidates["section_id"]))
        adjusted: list[tuple[str, float]] = []
        for chunk_id, score in chunk_ranking:
            section_id = str(chunk_sections.get(chunk_id, ""))
            adjusted.append((chunk_id, score + 0.25 * section_scores.get(section_id, 0.0)))
        adjusted.sort(key=lambda item: item[1], reverse=True)
        return adjusted
