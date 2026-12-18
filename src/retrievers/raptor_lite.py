from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from ..chunking import tokenize
except ImportError:  # pragma: no cover
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from chunking import tokenize


class RaptorLiteRetriever:
    """Same-setting local RAPTOR-style baseline.

    The original RAPTOR builds recursive abstractive summaries with an embedding
    model and an LLM summarizer. For a fast, local same-corpus baseline we build
    an extractive two-layer tree from the full-PDF artifacts already used by the
    other methods: document parent nodes, section parent nodes, and leaf chunks.
    Retrieval ranks parent nodes, expands their children, then reranks leaf
    chunks with lexical + TF-IDF scoring and a parent prior.
    """

    name = "raptor_lite"

    def __init__(
        self,
        artifacts_dir: Path,
        section_budget: int = 10,
        doc_budget: int = 4,
        chunk_pool_multiplier: int = 8,
    ):
        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.section_budget = max(1, int(section_budget))
        self.doc_budget = max(1, int(doc_budget))
        self.chunk_pool_multiplier = max(2, int(chunk_pool_multiplier))

        self.section_summaries = self._load_section_summaries()
        self.parent_nodes = self._build_parent_nodes()
        self.parent_ids = [node["node_id"] for node in self.parent_nodes]
        self.parent_texts = [node["node_text"] for node in self.parent_nodes]
        self.parent_bm25 = BM25Index(self.parent_ids, self.parent_texts)
        self.parent_tfidf = TfidfIndex(self.parent_ids, self.parent_texts)
        self.parent_records = {node["node_id"]: node for node in self.parent_nodes}

        self.all_ids = self.chunks["chunk_id"].tolist()
        self.all_texts = self.chunks["text"].fillna("").tolist()
        self.all_bm25 = BM25Index(self.all_ids, self.all_texts)
        self.all_tfidf = TfidfIndex(self.all_ids, self.all_texts)

        self.section_to_chunks = self._build_section_to_chunks()
        self.doc_to_chunks = self._build_doc_to_chunks()

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        parent_pool = min(
            len(self.parent_ids),
            max(top_k * 8, (self.section_budget + self.doc_budget) * 6, 50),
        )
        parent_ranking = rrf_fuse(
            [
                self.parent_tfidf.search(question, parent_pool),
                self.parent_bm25.search(question, parent_pool),
            ]
        )
        selected_parents = self._select_parent_nodes(parent_ranking)
        candidates = self._candidate_chunks(selected_parents)
        fallback_used = False
        if candidates.empty:
            candidates = self.chunks.copy()
            fallback_used = True

        ids = candidates["chunk_id"].tolist()
        texts = candidates["text"].fillna("").tolist()
        chunk_pool = max(top_k * self.chunk_pool_multiplier, 60)
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, min(chunk_pool, len(ids))),
                BM25Index(ids, texts).search(question, min(chunk_pool, len(ids))),
                self._parent_prior_rank(selected_parents, candidates, min(chunk_pool, len(ids))),
            ]
        )
        ranking = self._add_parent_prior(ranking, selected_parents, candidates)[:top_k]
        if not ranking:
            fallback_used = True
            ranking = rrf_fuse(
                [
                    self.all_tfidf.search(question, max(top_k * self.chunk_pool_multiplier, 60)),
                    self.all_bm25.search(question, max(top_k * self.chunk_pool_multiplier, 60)),
                ]
            )[:top_k]
            row_map = self.chunk_map
        else:
            row_map = make_chunk_map(candidates)

        rows = attach_chunks(ranking[:top_k], row_map)
        query_plan = self._query_plan(
            question=question,
            parent_ranking=parent_ranking,
            selected_parents=selected_parents,
            candidates=candidates,
            final_rows=rows,
            top_k=top_k,
            fallback_used=fallback_used,
        )
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = int(len(self.chunks)) if fallback_used else 0
            row["search_candidate_count"] = int(len(self.parent_nodes) + len(candidates))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = top_k if fallback_used else 0
            row["query_plan"] = query_plan
        return rows

    def _load_section_summaries(self) -> pd.DataFrame:
        path = self.artifacts_dir / "section_summaries.parquet"
        if path.exists():
            return pd.read_parquet(path)
        summaries = self.sections.copy()
        summaries["summary_text"] = (
            summaries.get("title", "").fillna("").astype(str)
            + " "
            + summaries.get("summary", "").fillna("").astype(str)
        )
        summaries["summary_id"] = summaries["section_id"].astype(str)
        return summaries

    def _build_parent_nodes(self) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        summary_by_section = {
            str(row.get("section_id") or ""): row
            for row in self.section_summaries.to_dict(orient="records")
        }
        for doc in self.documents.to_dict(orient="records"):
            doc_id = str(doc.get("doc_id") or "")
            if not doc_id:
                continue
            doc_sections = self.sections[self.sections["doc_id"].astype(str) == doc_id]
            section_texts: list[str] = []
            for section in doc_sections.to_dict(orient="records"):
                section_id = str(section.get("section_id") or "")
                summary = summary_by_section.get(section_id) or section
                section_texts.append(
                    " ".join(
                        str(part)
                        for part in [
                            section.get("title"),
                            section.get("path"),
                            summary.get("summary_text") or summary.get("summary"),
                        ]
                        if part
                    )
                )
            metadata = parse_metadata(doc.get("metadata"))
            alias_text = " ".join(str(value) for value in metadata.get("aliases", []) or [])
            category_text = " ".join(str(value) for value in metadata.get("categories", []) or [])
            author_text = " ".join(str(value) for value in metadata.get("authors", []) or [])
            doc_text = " ".join(
                part
                for part in [
                    alias_text,
                    str(doc.get("filename") or ""),
                    str(doc.get("title") or ""),
                    str(doc.get("path") or ""),
                    category_text,
                    author_text,
                    " ".join(section_texts[:12]),
                ]
                if part
            )
            nodes.append(
                {
                    "node_id": f"doc:{doc_id}",
                    "node_type": "doc",
                    "doc_id": doc_id,
                    "section_id": "",
                    "title": str(doc.get("title") or doc.get("filename") or ""),
                    "path": str(doc.get("path") or ""),
                    "start_page": 1,
                    "end_page": self._safe_int(doc.get("page_count"), 1),
                    "node_text": doc_text,
                }
            )

        for section in self.sections.to_dict(orient="records"):
            section_id = str(section.get("section_id") or "")
            doc_id = str(section.get("doc_id") or "")
            if not section_id or not doc_id:
                continue
            summary = summary_by_section.get(section_id) or section
            doc = self._doc_record(doc_id)
            metadata = parse_metadata(doc.get("metadata") if doc else None)
            node_text = " ".join(
                str(part)
                for part in [
                    doc.get("filename") if doc else "",
                    doc.get("title") if doc else "",
                    " ".join(str(value) for value in metadata.get("aliases", []) or []),
                    section.get("path"),
                    section.get("title"),
                    summary.get("summary_text") or summary.get("summary") or section.get("summary"),
                    summary.get("key_entities"),
                    summary.get("methods"),
                    summary.get("datasets_tools_metrics"),
                    summary.get("routing_phrases"),
                ]
                if part
            )
            nodes.append(
                {
                    "node_id": f"section:{section_id}",
                    "node_type": "section",
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "title": str(section.get("title") or ""),
                    "path": str(section.get("path") or ""),
                    "start_page": self._safe_int(section.get("start_page"), 1),
                    "end_page": self._safe_int(section.get("end_page"), self._safe_int(section.get("start_page"), 1)),
                    "node_text": node_text,
                }
            )
        return nodes

    def _doc_record(self, doc_id: str) -> dict[str, Any] | None:
        matches = self.documents[self.documents["doc_id"].astype(str) == str(doc_id)]
        if matches.empty:
            return None
        return matches.iloc[0].to_dict()

    def _build_section_to_chunks(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for section_id, group in self.chunks.groupby("section_id"):
            mapping[str(section_id)] = [str(value) for value in group["chunk_id"].tolist()]
        return mapping

    def _build_doc_to_chunks(self) -> dict[str, list[str]]:
        mapping: dict[str, list[str]] = {}
        for doc_id, group in self.chunks.groupby("doc_id"):
            mapping[str(doc_id)] = [str(value) for value in group["chunk_id"].tolist()]
        return mapping

    def _select_parent_nodes(self, parent_ranking: list[tuple[str, float]]) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        sections: list[dict[str, Any]] = []
        seen_sections: set[str] = set()
        seen_docs: set[str] = set()
        for node_id, score in parent_ranking:
            node = dict(self.parent_records.get(node_id) or {})
            if not node:
                continue
            node["parent_score"] = float(score)
            node_type = str(node.get("node_type") or "")
            if node_type == "section":
                section_id = str(node.get("section_id") or "")
                if section_id in seen_sections:
                    continue
                sections.append(node)
                seen_sections.add(section_id)
            elif node_type == "doc":
                doc_id = str(node.get("doc_id") or "")
                if doc_id in seen_docs:
                    continue
                docs.append(node)
                seen_docs.add(doc_id)
            if len(sections) >= self.section_budget and len(docs) >= self.doc_budget:
                break

        selected = sections[: self.section_budget]
        doc_selected = docs[: self.doc_budget]
        selected_doc_ids = {str(node.get("doc_id") or "") for node in selected}
        for doc_node in doc_selected:
            doc_id = str(doc_node.get("doc_id") or "")
            if doc_id not in selected_doc_ids or len(selected) < max(1, math.ceil(self.section_budget / 2)):
                selected.append(doc_node)
                selected_doc_ids.add(doc_id)
        return selected

    def _candidate_chunks(self, selected_parents: list[dict[str, Any]]) -> pd.DataFrame:
        chunk_ids: list[str] = []
        for node in selected_parents:
            if node.get("node_type") == "section":
                chunk_ids.extend(self.section_to_chunks.get(str(node.get("section_id") or ""), []))
            elif node.get("node_type") == "doc":
                chunk_ids.extend(self.doc_to_chunks.get(str(node.get("doc_id") or ""), []))
        chunk_ids = list(dict.fromkeys(chunk_ids))
        if not chunk_ids:
            return self.chunks.iloc[0:0].copy()
        return self.chunks[self.chunks["chunk_id"].isin(chunk_ids)].copy().reset_index(drop=True)

    @staticmethod
    def _parent_prior_rank(
        selected_parents: list[dict[str, Any]],
        candidates: pd.DataFrame,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if candidates.empty or not selected_parents:
            return []
        section_scores: dict[str, float] = {}
        doc_scores: dict[str, float] = {}
        for rank, node in enumerate(selected_parents, start=1):
            score = float(node.get("parent_score") or 0.0) + 1.0 / (rank + 3)
            if node.get("node_type") == "section":
                section_scores[str(node.get("section_id") or "")] = max(
                    section_scores.get(str(node.get("section_id") or ""), 0.0),
                    score,
                )
            elif node.get("node_type") == "doc":
                doc_scores[str(node.get("doc_id") or "")] = max(
                    doc_scores.get(str(node.get("doc_id") or ""), 0.0),
                    score,
                )
        scores: list[tuple[str, float]] = []
        for row in candidates.to_dict(orient="records"):
            chunk_id = str(row.get("chunk_id") or "")
            section_id = str(row.get("section_id") or "")
            doc_id = str(row.get("doc_id") or "")
            score = section_scores.get(section_id, 0.0) + 0.45 * doc_scores.get(doc_id, 0.0)
            if score > 0:
                scores.append((chunk_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    def _add_parent_prior(
        self,
        ranking: list[tuple[str, float]],
        selected_parents: list[dict[str, Any]],
        candidates: pd.DataFrame,
    ) -> list[tuple[str, float]]:
        prior = dict(self._parent_prior_rank(selected_parents, candidates, len(candidates)))
        adjusted = [(chunk_id, score + 0.10 * prior.get(chunk_id, 0.0)) for chunk_id, score in ranking]
        adjusted.sort(key=lambda item: item[1], reverse=True)
        return adjusted

    def _query_plan(
        self,
        question: str,
        parent_ranking: list[tuple[str, float]],
        selected_parents: list[dict[str, Any]],
        candidates: pd.DataFrame,
        final_rows: list[dict[str, Any]],
        top_k: int,
        fallback_used: bool,
    ) -> dict[str, Any]:
        selected_doc_ids: list[str] = []
        for node in selected_parents:
            doc_id = str(node.get("doc_id") or "")
            if doc_id and doc_id not in selected_doc_ids:
                selected_doc_ids.append(doc_id)
        structure_tokens_read = sum(len(tokenize(node.get("node_text") or "")) for node in self.parent_nodes)
        chunk_tokens_read = sum(len(tokenize(row.get("text") or "")) for row in final_rows)
        return {
            "planner_mode": "raptor_lite_tree_organized_retrieval",
            "baseline_note": "local extractive RAPTOR-style tree over doc/section/chunk artifacts; not original recursive LLM abstractive RAPTOR",
            "top_k": int(top_k),
            "section_budget": int(self.section_budget),
            "doc_budget": int(self.doc_budget),
            "chunk_pool_multiplier": int(self.chunk_pool_multiplier),
            "doc_ids": selected_doc_ids,
            "selected_nodes": [
                {
                    "node_id": node.get("node_id"),
                    "node_type": node.get("node_type"),
                    "doc_id": node.get("doc_id"),
                    "section_id": node.get("section_id"),
                    "title": node.get("title"),
                    "path": node.get("path"),
                    "start_page": node.get("start_page"),
                    "end_page": node.get("end_page"),
                    "parent_score": node.get("parent_score"),
                }
                for node in selected_parents
            ],
            "parent_candidate_count": int(len(self.parent_nodes)),
            "parent_top_ids": [item_id for item_id, _score in parent_ranking[: self.section_budget + self.doc_budget]],
            "candidate_count": int(len(candidates)),
            "fallback_used": bool(fallback_used),
            "structure_read_calls": 1,
            "parent_search_calls": 2,
            "chunk_search_calls": 2,
            "chunk_read_calls": len(final_rows),
            "estimated_tool_calls": 5 + len(final_rows),
            "tool_tokens_read": structure_tokens_read + chunk_tokens_read,
            "question": question,
        }

    @staticmethod
    def _safe_int(value: Any, default: int) -> int:
        try:
            if pd.isna(value):
                return default
            return int(value)
        except (TypeError, ValueError):
            return default
