from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    from .common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from ..chunking import tokenize
except ImportError:  # pragma: no cover
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
    from chunking import tokenize


class PageIndexTreeRetriever:
    """Deterministic local baseline over PageIndex structure JSON files.

    The public PageIndex demo uses an LLM agent to read a tree index and fetch
    pages. For retriever-only comparison we replace the runtime LLM with a
    deterministic tree search: rank PageIndex nodes by title/summary/path, pick
    a small page range, then run local BM25 + TF-IDF over chunks from those
    pages. This reproduces the open-source artifact shape without using gold
    labels or external services.
    """

    name = "pageindex_tree"

    def __init__(
        self,
        artifacts_dir: Path,
        structure_dir: Path | None = None,
        node_budget: int = 4,
    ):
        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.structure_dir = structure_dir or self._structure_dir_for_artifacts(artifacts_dir)
        self.node_budget = max(1, int(node_budget))
        self.chunk_map = make_chunk_map(self.chunks)
        self.all_ids = self.chunks["chunk_id"].tolist()
        self.all_texts = self.chunks["text"].fillna("").tolist()
        self.all_bm25 = BM25Index(self.all_ids, self.all_texts)
        self.all_tfidf = TfidfIndex(self.all_ids, self.all_texts)
        self.doc_aliases = self._doc_aliases()
        self.nodes = self._load_nodes()
        self.node_ids = [node["node_key"] for node in self.nodes]
        self.node_texts = [node["node_text"] for node in self.nodes]
        self.node_bm25 = BM25Index(self.node_ids, self.node_texts)
        self.node_tfidf = TfidfIndex(self.node_ids, self.node_texts)
        self.node_records = {node["node_key"]: node for node in self.nodes}

    @staticmethod
    def _default_structure_dir() -> Path:
        return Path("REF") / "PageIndex" / "examples" / "documents" / "results"

    @classmethod
    def _structure_dir_for_artifacts(cls, artifacts_dir: Path) -> Path:
        artifact_structure_dir = artifacts_dir / "pageindex_structures"
        if artifact_structure_dir.exists():
            return artifact_structure_dir
        return cls._default_structure_dir()

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        node_pool = min(len(self.node_ids), max(top_k * 8, self.node_budget * 5, 30))
        node_ranking = rrf_fuse(
            [
                self.node_tfidf.search(question, node_pool),
                self.node_bm25.search(question, node_pool),
            ]
        )
        node_ranking = self._boost_nodes(question, node_ranking)
        selected_nodes = self._select_nodes(question, node_ranking)
        candidates = self._candidate_chunks(selected_nodes)
        if candidates.empty:
            candidates = self.chunks.copy()

        ids = candidates["chunk_id"].tolist()
        texts = candidates["text"].fillna("").tolist()
        pool = max(top_k * 6, 50)
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, pool),
                BM25Index(ids, texts).search(question, pool),
                self._page_prior_rank(selected_nodes, candidates, pool),
            ]
        )
        if not ranking:
            ranking = rrf_fuse([self.all_tfidf.search(question, pool), self.all_bm25.search(question, pool)])
            chunk_map = self.chunk_map
        else:
            ranking = ranking[:top_k]
            chunk_map = make_chunk_map(candidates)

        rows = attach_chunks(ranking[:top_k], chunk_map)
        query_plan = self._query_plan(question, node_ranking, selected_nodes, candidates, rows, top_k)
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(candidates))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
            row["query_plan"] = query_plan
        return rows

    def _load_nodes(self) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        for doc in self.documents.to_dict(orient="records"):
            doc_id = str(doc.get("doc_id") or "")
            structure_path = self._structure_path_for_doc(doc)
            if not structure_path:
                nodes.extend(self._fallback_section_nodes(doc))
                continue
            try:
                payload = json.loads(structure_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                nodes.extend(self._fallback_section_nodes(doc))
                continue
            structure = payload.get("structure") if isinstance(payload, dict) else payload
            doc_description = payload.get("doc_description", "") if isinstance(payload, dict) else ""
            doc_name = payload.get("doc_name") if isinstance(payload, dict) else ""
            for node in self._walk_structure(structure or [], doc_id, doc, doc_name or "", doc_description or ""):
                nodes.append(node)
        return nodes

    def _structure_path_for_doc(self, doc: dict[str, Any]) -> Path | None:
        filename = str(doc.get("filename") or "")
        stems = [Path(filename).stem] if filename else []
        stems.extend(self._doc_name_variants(doc))
        for stem in dict.fromkeys(stems):
            path = self.structure_dir / f"{stem}_structure.json"
            if path.exists():
                return path
        return None

    def _doc_name_variants(self, doc: dict[str, Any]) -> list[str]:
        values: list[str] = []
        metadata = parse_metadata(doc.get("metadata"))
        values.extend(str(alias) for alias in metadata.get("aliases", []) or [])
        values.append(str(doc.get("title") or ""))
        values.append(Path(str(doc.get("path") or "")).name)
        variants: list[str] = []
        for value in values:
            if not value:
                continue
            variants.append(value)
            variants.append(re.sub(r"\.pdf$", "", value, flags=re.IGNORECASE))
        return [value for value in variants if value]

    def _walk_structure(
        self,
        structure: Any,
        doc_id: str,
        doc: dict[str, Any],
        doc_name: str,
        doc_description: str,
        parent_titles: tuple[str, ...] = (),
    ) -> Iterable[dict[str, Any]]:
        if isinstance(structure, dict):
            iterable = [structure]
        elif isinstance(structure, list):
            iterable = structure
        else:
            return []
        rows: list[dict[str, Any]] = []
        for idx, node in enumerate(iterable):
            if not isinstance(node, dict):
                continue
            title = str(node.get("title") or "")
            node_id = str(node.get("node_id") or f"node_{idx}")
            start_page = self._safe_int(node.get("start_index") or node.get("start_page"), 1)
            end_page = self._safe_int(node.get("end_index") or node.get("end_page"), start_page)
            path_titles = (*parent_titles, title) if title else parent_titles
            metadata = parse_metadata(doc.get("metadata"))
            aliases = metadata.get("aliases", []) or []
            alias_text = " ".join(str(alias) for alias in aliases)
            node_text = " ".join(
                part
                for part in [
                    alias_text,
                    str(doc.get("filename") or ""),
                    str(doc.get("title") or ""),
                    str(doc.get("path") or ""),
                    doc_name,
                    doc_description,
                    " / ".join(path_titles),
                    str(node.get("summary") or ""),
                ]
                if part
            )
            rows.append(
                {
                    "node_key": f"{doc_id}:{node_id}:{start_page}-{end_page}:{len(rows)}",
                    "node_id": node_id,
                    "doc_id": doc_id,
                    "path": " / ".join(path_titles),
                    "title": title,
                    "summary": str(node.get("summary") or ""),
                    "start_page": start_page,
                    "end_page": max(start_page, end_page),
                    "node_text": node_text,
                }
            )
            rows.extend(
                self._walk_structure(
                    node.get("nodes") or [],
                    doc_id,
                    doc,
                    doc_name,
                    doc_description,
                    parent_titles=path_titles,
                )
            )
        return rows

    def _fallback_section_nodes(self, doc: dict[str, Any]) -> list[dict[str, Any]]:
        doc_id = str(doc.get("doc_id") or "")
        doc_sections = self.sections[self.sections["doc_id"].astype(str) == doc_id]
        rows: list[dict[str, Any]] = []
        for idx, section in enumerate(doc_sections.to_dict(orient="records")):
            start_page = self._safe_int(section.get("start_page"), 1)
            end_page = self._safe_int(section.get("end_page"), start_page)
            node_text = " ".join(
                str(part)
                for part in [
                    doc.get("filename"),
                    doc.get("title"),
                    section.get("path"),
                    section.get("title"),
                    section.get("summary"),
                ]
                if part
            )
            rows.append(
                {
                    "node_key": f"{doc_id}:section:{idx}:{start_page}-{end_page}",
                    "node_id": str(section.get("section_id") or idx),
                    "doc_id": doc_id,
                    "path": str(section.get("path") or ""),
                    "title": str(section.get("title") or ""),
                    "summary": str(section.get("summary") or ""),
                    "start_page": start_page,
                    "end_page": max(start_page, end_page),
                    "node_text": node_text,
                }
            )
        return rows

    def _doc_aliases(self) -> list[tuple[str, str]]:
        aliases: list[tuple[str, str]] = []
        for record in self.documents.to_dict(orient="records"):
            doc_id = str(record.get("doc_id") or "")
            if not doc_id:
                continue
            metadata = parse_metadata(record.get("metadata"))
            candidates = [record.get("title"), record.get("filename"), record.get("path")]
            candidates.extend(metadata.get("aliases") or [])
            candidates.extend(metadata.get("arxiv_ids") or [])
            if record.get("filename"):
                candidates.append(Path(str(record.get("filename"))).stem)
            if record.get("path"):
                candidates.append(Path(str(record.get("path"))).name)
            for value in candidates:
                alias = str(value or "").strip()
                if alias:
                    aliases.append((alias, doc_id))
        return aliases

    def _explicit_doc_ids(self, question: str) -> list[str]:
        normalized_question = self._normalize_anchor(question)
        doc_ids: list[str] = []
        for alias, doc_id in self.doc_aliases:
            normalized_alias = self._normalize_anchor(alias)
            if normalized_alias and normalized_alias in normalized_question and doc_id not in doc_ids:
                doc_ids.append(doc_id)
        return doc_ids

    @staticmethod
    def _normalize_anchor(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text).lower())

    def _boost_nodes(
        self,
        question: str,
        ranking: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        explicit_doc_ids = set(self._explicit_doc_ids(question))
        if not explicit_doc_ids:
            return ranking
        boosted = []
        ranked_ids = {node_key for node_key, _score in ranking}
        for node_key, score in ranking:
            node = self.node_records.get(node_key) or {}
            if str(node.get("doc_id") or "") in explicit_doc_ids:
                score += 0.1
            boosted.append((node_key, score))
        for node in self.nodes:
            if node["node_key"] in ranked_ids:
                continue
            if str(node.get("doc_id") or "") in explicit_doc_ids:
                boosted.append((node["node_key"], 0.1))
        boosted.sort(key=lambda item: item[1], reverse=True)
        return boosted

    def _select_nodes(self, question: str, node_ranking: list[tuple[str, float]]) -> list[dict[str, Any]]:
        explicit_doc_ids = self._explicit_doc_ids(question)
        selected: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int, int]] = set()
        for doc_id in explicit_doc_ids:
            doc_nodes = [node for node in self.nodes if node["doc_id"] == doc_id]
            if doc_nodes:
                ranked_doc_nodes = [
                    self.node_records[node_key]
                    for node_key, _score in node_ranking
                    if self.node_records.get(node_key, {}).get("doc_id") == doc_id
                ]
                selected.extend(ranked_doc_nodes[: max(1, math.ceil(self.node_budget / max(len(explicit_doc_ids), 1)))])
        for node_key, _score in node_ranking:
            node = self.node_records.get(node_key)
            if not node:
                continue
            key = (str(node["doc_id"]), int(node["start_page"]), int(node["end_page"]))
            if key in seen_pages:
                continue
            selected.append(node)
            seen_pages.add(key)
            if len(selected) >= self.node_budget:
                break
        return selected[: self.node_budget]

    def _candidate_chunks(self, selected_nodes: list[dict[str, Any]]) -> pd.DataFrame:
        if not selected_nodes:
            return self.chunks.iloc[0:0].copy()
        masks = []
        for node in selected_nodes:
            doc_id = str(node.get("doc_id") or "")
            start_page = int(node.get("start_page") or 1)
            end_page = int(node.get("end_page") or start_page)
            mask = (
                (self.chunks["doc_id"].astype(str) == doc_id)
                & (self.chunks["page_start"].fillna(0).astype(int) <= end_page)
                & (self.chunks["page_end"].fillna(self.chunks["page_start"]).astype(int) >= start_page)
            )
            masks.append(mask)
        if not masks:
            return self.chunks.iloc[0:0].copy()
        combined = masks[0]
        for mask in masks[1:]:
            combined = combined | mask
        return self.chunks[combined].copy().reset_index(drop=True)

    @staticmethod
    def _page_prior_rank(
        selected_nodes: list[dict[str, Any]],
        candidates: pd.DataFrame,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if candidates.empty or not selected_nodes:
            return []
        scores: list[tuple[str, float]] = []
        for record in candidates.to_dict(orient="records"):
            doc_id = str(record.get("doc_id") or "")
            page = int(record.get("page_start") or 0)
            best_distance = 9999
            for node in selected_nodes:
                if str(node.get("doc_id") or "") != doc_id:
                    continue
                start = int(node.get("start_page") or 0)
                end = int(node.get("end_page") or start)
                if start <= page <= end:
                    best_distance = 0
                    break
                best_distance = min(best_distance, abs(page - start), abs(page - end))
            if best_distance < 9999:
                scores.append((str(record.get("chunk_id")), 1.0 / (1 + best_distance)))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    def _query_plan(
        self,
        question: str,
        node_ranking: list[tuple[str, float]],
        selected_nodes: list[dict[str, Any]],
        candidates: pd.DataFrame,
        final_rows: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, Any]:
        structure_tokens_read = sum(len(tokenize(text)) for text in self.node_texts)
        chunk_read_tokens = sum(len(tokenize(row.get("text") or "")) for row in final_rows)
        planned_doc_ids: list[str] = []
        for node in selected_nodes:
            doc_id = str(node.get("doc_id") or "")
            if doc_id and doc_id not in planned_doc_ids:
                planned_doc_ids.append(doc_id)
        return {
            "planner_mode": "pageindex_tree_search",
            "top_k": top_k,
            "node_budget": self.node_budget,
            "structure_dir": str(self.structure_dir),
            "doc_ids": planned_doc_ids,
            "selected_nodes": [
                {
                    "doc_id": node.get("doc_id"),
                    "node_id": node.get("node_id"),
                    "title": node.get("title"),
                    "path": node.get("path"),
                    "start_page": node.get("start_page"),
                    "end_page": node.get("end_page"),
                }
                for node in selected_nodes
            ],
            "node_candidate_count": int(len(self.nodes)),
            "node_top_ids": [item_id for item_id, _score in node_ranking[: self.node_budget]],
            "candidate_count": int(len(candidates)),
            "structure_read_calls": 1,
            "keyword_search_calls": 1,
            "semantic_search_calls": 1,
            "page_read_calls": len(selected_nodes),
            "chunk_read_calls": len(final_rows),
            "chunk_read_count": len(final_rows),
            "estimated_tool_calls": 3 + len(selected_nodes) + len(final_rows),
            "tool_tokens_read": structure_tokens_read + chunk_read_tokens,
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
