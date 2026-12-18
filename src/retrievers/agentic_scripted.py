from __future__ import annotations

import math
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from ..chunking import tokenize
    from .common import (
        BM25Index,
        attach_chunks,
        cosine_rank,
        load_artifacts,
        make_chunk_map,
        parse_metadata,
        rrf_fuse,
    )
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from retrievers.common import (
        BM25Index,
        attach_chunks,
        cosine_rank,
        load_artifacts,
        make_chunk_map,
        parse_metadata,
        rrf_fuse,
    )


class AgenticScriptedRetriever:
    """Deterministic tool-style Agentic Retrieval baseline.

    The goal is not to be a strong new method. It approximates a map-and-tools
    agent: read a lightweight catalog, choose scopes, run keyword/semantic
    searches inside those scopes, then read chunks.
    """

    name = "agentic_scripted"

    def __init__(self, artifacts_dir: Path, section_budget: int = 8):
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.section_budget = max(1, int(section_budget))
        self.chunk_map = make_chunk_map(self.chunks)
        self.catalog = self._load_catalog(artifacts_dir)
        self.catalog_ids = self.catalog["catalog_id"].tolist()
        self.catalog_texts = self.catalog["catalog_text"].fillna("").tolist()
        self.catalog_bm25 = BM25Index(self.catalog_ids, self.catalog_texts)
        self.catalog_records = self.catalog.set_index("catalog_id").to_dict(orient="index")
        self.doc_aliases = self._doc_aliases()

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        catalog_pool = min(len(self.catalog), max(top_k * 3, self.section_budget * 3))
        catalog_vector = cosine_rank(question, self.catalog_texts, self.catalog_ids, catalog_pool)
        catalog_keyword = self.catalog_bm25.search(question, catalog_pool)
        catalog_ranking = self._boost_catalog_rrf(question, rrf_fuse([catalog_vector, catalog_keyword]))
        explicit_doc_ids = self._explicit_doc_ids(question)
        selected_scopes = self._select_scopes(catalog_ranking, explicit_doc_ids)

        scope_rankings: list[list[tuple[str, float]]] = []
        searched_chunk_ids: set[str] = set()
        search_result_chunk_ids: set[str] = set()
        selected_scope_payloads: list[dict[str, Any]] = []
        per_scope_pool = max(4, math.ceil(top_k / max(len(selected_scopes), 1)) * 3)

        for scope in selected_scopes:
            candidates = self._scope_candidates(scope)
            if candidates.empty:
                continue
            candidate_ids = [str(item) for item in candidates["chunk_id"].tolist()]
            candidate_texts = candidates["text"].fillna("").tolist()
            searched_chunk_ids.update(candidate_ids)
            keyword_ranking = BM25Index(candidate_ids, candidate_texts).search(question, per_scope_pool)
            semantic_ranking = cosine_rank(question, candidate_texts, candidate_ids, per_scope_pool)
            search_result_chunk_ids.update(chunk_id for chunk_id, _score in keyword_ranking)
            search_result_chunk_ids.update(chunk_id for chunk_id, _score in semantic_ranking)
            boosted = self._add_scope_prior(
                rrf_fuse([keyword_ranking, semantic_ranking]),
                candidates,
                float(scope.get("catalog_score") or 0.0),
            )
            if boosted:
                scope_rankings.append(boosted)
            selected_scope_payloads.append(
                {
                    "kind": scope["kind"],
                    "doc_id": scope.get("doc_id"),
                    "section_id": scope.get("section_id"),
                    "catalog_id": scope.get("catalog_id"),
                    "candidate_count": int(len(candidates)),
                }
            )

        fused = rrf_fuse(scope_rankings)
        final_ranking = self._diversify_by_doc(fused, top_k)
        rows = attach_chunks(final_ranking, self.chunk_map)
        query_plan = self._query_plan(
            question=question,
            catalog_ranking=catalog_ranking,
            explicit_doc_ids=explicit_doc_ids,
            selected_scopes=selected_scope_payloads,
            searched_chunk_ids=searched_chunk_ids,
            search_result_chunk_ids=search_result_chunk_ids,
            final_rows=rows,
            top_k=top_k,
        )
        for row in rows:
            row["candidate_count"] = len(searched_chunk_ids)
            row["scoped_candidate_count"] = len(searched_chunk_ids)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = query_plan["search_candidate_count"]
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
            row["query_plan"] = query_plan
        return rows

    def _load_catalog(self, artifacts_dir: Path) -> pd.DataFrame:
        summary_path = artifacts_dir / "section_summaries.parquet"
        if summary_path.exists():
            summaries = pd.read_parquet(summary_path)
            rows: list[dict[str, Any]] = []
            for record in summaries.to_dict(orient="records"):
                catalog_text = self._summary_catalog_text(record)
                rows.append(
                    {
                        "catalog_id": str(record.get("summary_id") or record.get("section_id")),
                        "section_id": str(record.get("section_id") or ""),
                        "doc_id": str(record.get("doc_id") or ""),
                        "path": str(record.get("path") or ""),
                        "title": str(record.get("title") or ""),
                        "catalog_text": catalog_text,
                    }
                )
            return pd.DataFrame(rows)

        rows = []
        for record in self.sections.to_dict(orient="records"):
            text = " ".join(
                str(part)
                for part in [
                    record.get("path"),
                    record.get("title"),
                    record.get("summary"),
                ]
                if part
            )
            rows.append(
                {
                    "catalog_id": str(record.get("section_id") or ""),
                    "section_id": str(record.get("section_id") or ""),
                    "doc_id": str(record.get("doc_id") or ""),
                    "path": str(record.get("path") or ""),
                    "title": str(record.get("title") or ""),
                    "catalog_text": text,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _summary_catalog_text(record: dict[str, Any]) -> str:
        parts: list[str] = []
        for field in [
            "path",
            "title",
            "summary_text",
            "summary",
            "key_entities",
            "methods",
            "datasets_tools_metrics",
            "routing_phrases",
        ]:
            value = record.get(field)
            if isinstance(value, list):
                parts.extend(str(item) for item in value if item)
            elif value:
                parts.append(str(value))
        return " ".join(parts)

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
            if not normalized_alias:
                continue
            if normalized_alias in normalized_question and doc_id not in doc_ids:
                doc_ids.append(doc_id)
        return doc_ids

    @staticmethod
    def _normalize_anchor(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text).lower())

    def _boost_catalog_rrf(
        self,
        question: str,
        ranking: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        explicit_doc_ids = set(self._explicit_doc_ids(question))
        if not explicit_doc_ids:
            return ranking
        boosted: list[tuple[str, float]] = []
        for catalog_id, score in ranking:
            record = self.catalog_records.get(catalog_id) or {}
            doc_id = str(record.get("doc_id") or "")
            if doc_id in explicit_doc_ids:
                score += 0.05
            boosted.append((catalog_id, score))
        boosted.sort(key=lambda item: item[1], reverse=True)
        return boosted

    def _select_scopes(
        self,
        catalog_ranking: list[tuple[str, float]],
        explicit_doc_ids: list[str],
    ) -> list[dict[str, Any]]:
        scopes: list[dict[str, Any]] = []
        for doc_id in explicit_doc_ids:
            scopes.append({"kind": "doc", "doc_id": doc_id, "catalog_score": 1.0})
            if len(scopes) >= self.section_budget:
                return scopes

        seen_sections: set[str] = set()
        seen_doc_scopes = set(explicit_doc_ids)
        for catalog_id, score in catalog_ranking:
            record = self.catalog_records.get(catalog_id) or {}
            section_id = str(record.get("section_id") or "")
            doc_id = str(record.get("doc_id") or "")
            if not section_id or section_id in seen_sections or doc_id in seen_doc_scopes:
                continue
            scopes.append(
                {
                    "kind": "section",
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "catalog_id": catalog_id,
                    "catalog_score": float(score),
                }
            )
            seen_sections.add(section_id)
            if len(scopes) >= self.section_budget:
                break
        return scopes

    def _scope_candidates(self, scope: dict[str, Any]) -> pd.DataFrame:
        if scope.get("kind") == "doc":
            return self.chunks[self.chunks["doc_id"] == scope.get("doc_id")].copy()
        if scope.get("kind") == "section":
            return self.chunks[self.chunks["section_id"] == scope.get("section_id")].copy()
        return self.chunks.iloc[0:0].copy()

    @staticmethod
    def _add_scope_prior(
        ranking: list[tuple[str, float]],
        candidates: pd.DataFrame,
        catalog_score: float,
    ) -> list[tuple[str, float]]:
        if not ranking:
            return []
        candidate_sections = dict(zip(candidates["chunk_id"], candidates["section_id"]))
        adjusted: list[tuple[str, float]] = []
        for chunk_id, score in ranking:
            section_bonus = 0.01 if candidate_sections.get(chunk_id) else 0.0
            adjusted.append((chunk_id, score + section_bonus + 0.25 * catalog_score))
        adjusted.sort(key=lambda item: item[1], reverse=True)
        return adjusted

    def _diversify_by_doc(
        self,
        ranking: list[tuple[str, float]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not ranking:
            return []
        doc_count = len({self.chunk_map.get(chunk_id, {}).get("doc_id") for chunk_id, _ in ranking})
        max_per_doc = max(2, math.ceil(top_k / max(min(doc_count, 3), 1)))
        selected: list[tuple[str, float]] = []
        doc_counts: dict[str, int] = {}
        seen: set[str] = set()
        for chunk_id, score in ranking:
            if chunk_id in seen:
                continue
            doc_id = str(self.chunk_map.get(chunk_id, {}).get("doc_id") or "")
            if doc_counts.get(doc_id, 0) >= max_per_doc:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            if len(selected) >= top_k:
                return selected
        for chunk_id, score in ranking:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break
        return selected

    def _query_plan(
        self,
        question: str,
        catalog_ranking: list[tuple[str, float]],
        explicit_doc_ids: list[str],
        selected_scopes: list[dict[str, Any]],
        searched_chunk_ids: set[str],
        search_result_chunk_ids: set[str],
        final_rows: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, Any]:
        catalog_tokens_read = sum(len(tokenize(text)) for text in self.catalog_texts)
        search_result_tokens = sum(
            min(80, len(tokenize(str(self.chunk_map.get(chunk_id, {}).get("text") or ""))))
            for chunk_id in search_result_chunk_ids
        )
        chunk_read_tokens = sum(len(tokenize(row.get("text") or "")) for row in final_rows)
        keyword_search_calls = len(selected_scopes)
        semantic_search_calls = len(selected_scopes)
        chunk_read_calls = len(final_rows)
        catalog_read_calls = 1
        estimated_tool_calls = (
            catalog_read_calls + keyword_search_calls + semantic_search_calls + chunk_read_calls
        )
        planned_doc_ids = []
        for scope in selected_scopes:
            doc_id = str(scope.get("doc_id") or "")
            if doc_id and doc_id not in planned_doc_ids:
                planned_doc_ids.append(doc_id)
        return {
            "planner_mode": "agentic_scripted",
            "section_budget": self.section_budget,
            "top_k": top_k,
            "doc_ids": planned_doc_ids,
            "catalog_candidate_count": int(len(self.catalog)),
            "catalog_read_calls": catalog_read_calls,
            "catalog_tokens_read": catalog_tokens_read,
            "catalog_top_ids": [item_id for item_id, _score in catalog_ranking[: self.section_budget]],
            "explicit_doc_ids": explicit_doc_ids,
            "selected_scope_count": len(selected_scopes),
            "selected_scopes": selected_scopes,
            "keyword_search_calls": keyword_search_calls,
            "semantic_search_calls": semantic_search_calls,
            "chunk_read_calls": chunk_read_calls,
            "chunk_read_count": chunk_read_calls,
            "search_result_chunk_count": len(search_result_chunk_ids),
            "searched_chunk_count": len(searched_chunk_ids),
            "search_candidate_count": int(len(self.catalog) + len(searched_chunk_ids)),
            "search_result_tokens": search_result_tokens,
            "chunk_read_tokens": chunk_read_tokens,
            "tool_tokens_read": catalog_tokens_read + search_result_tokens + chunk_read_tokens,
            "estimated_tool_calls": estimated_tool_calls,
            "question": question,
        }


class AgenticDocmapRetriever:
    """More Claude-Code-like scripted baseline using a compact document map.

    This baseline does not read every section summary into the model. It reads a
    short LM-text-style document map, chooses a few documents, searches within
    those documents, and then reads final chunks.
    """

    name = "agentic_docmap"

    def __init__(
        self,
        artifacts_dir: Path,
        doc_budget: int = 3,
        concept_hints_path: Path | None = None,
    ):
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.doc_budget = max(1, int(doc_budget))
        self.chunk_map = make_chunk_map(self.chunks)
        if concept_hints_path is None:
            concept_hints_path = self._default_concept_hints_path(artifacts_dir)
        self.concept_hints_path = str(concept_hints_path) if concept_hints_path else None
        self.doc_catalog = self._build_doc_catalog(concept_hints_path)
        self.doc_catalog_ids = self.doc_catalog["doc_id"].tolist()
        self.doc_catalog_texts = self.doc_catalog["catalog_text"].fillna("").tolist()
        self.doc_catalog_bm25 = BM25Index(self.doc_catalog_ids, self.doc_catalog_texts)
        self.doc_catalog_records = self.doc_catalog.set_index("doc_id").to_dict(orient="index")
        self.doc_aliases = self._doc_aliases()

    @staticmethod
    def _default_concept_hints_path(artifacts_dir: Path) -> Path | None:
        for filename in ("concept_hints.generated.json", "concept_hints.codex.json"):
            path = artifacts_dir / filename
            if path.exists():
                return path
        return None

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        doc_pool = min(len(self.doc_catalog), max(self.doc_budget * 2, 5))
        doc_vector = cosine_rank(question, self.doc_catalog_texts, self.doc_catalog_ids, doc_pool)
        doc_keyword = self.doc_catalog_bm25.search(question, doc_pool)
        doc_ranking = self._boost_doc_ranking(question, rrf_fuse([doc_vector, doc_keyword]))
        explicit_doc_ids = self._explicit_doc_ids(question)
        selected_doc_ids = self._select_doc_ids(doc_ranking, explicit_doc_ids)

        per_doc_pool = max(top_k * 3, 20)
        doc_rankings: list[list[tuple[str, float]]] = []
        searched_chunk_ids: set[str] = set()
        search_result_chunk_ids: set[str] = set()
        selected_docs: list[dict[str, Any]] = []
        for doc_id in selected_doc_ids:
            candidates = self.chunks[self.chunks["doc_id"] == doc_id].copy()
            if candidates.empty:
                continue
            candidate_ids = [str(item) for item in candidates["chunk_id"].tolist()]
            candidate_texts = candidates["text"].fillna("").tolist()
            searched_chunk_ids.update(candidate_ids)
            subquery = self._doc_subquery(question, doc_id)
            keyword_ranking = BM25Index(candidate_ids, candidate_texts).search(subquery, per_doc_pool)
            semantic_ranking = cosine_rank(subquery, candidate_texts, candidate_ids, per_doc_pool)
            exact_ranking = self._exact_keyword_rank(subquery, candidates, per_doc_pool)
            search_result_chunk_ids.update(chunk_id for chunk_id, _score in keyword_ranking)
            search_result_chunk_ids.update(chunk_id for chunk_id, _score in semantic_ranking)
            search_result_chunk_ids.update(chunk_id for chunk_id, _score in exact_ranking)
            doc_rankings.append(rrf_fuse([exact_ranking, keyword_ranking, semantic_ranking]))
            selected_docs.append(
                {
                    "doc_id": doc_id,
                    "alias": self.doc_catalog_records.get(doc_id, {}).get("alias"),
                    "candidate_count": int(len(candidates)),
                }
            )

        fused = rrf_fuse(doc_rankings)
        ranking = self._cap_by_doc(fused, top_k, max_per_doc=max(2, math.ceil(top_k / max(len(selected_doc_ids), 1))))
        rows = attach_chunks(ranking, self.chunk_map)
        query_plan = self._query_plan(
            question=question,
            doc_ranking=doc_ranking,
            explicit_doc_ids=explicit_doc_ids,
            selected_docs=selected_docs,
            searched_chunk_ids=searched_chunk_ids,
            search_result_chunk_ids=search_result_chunk_ids,
            final_rows=rows,
            top_k=top_k,
        )
        for row in rows:
            row["candidate_count"] = len(searched_chunk_ids)
            row["scoped_candidate_count"] = len(searched_chunk_ids)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = query_plan["search_candidate_count"]
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
            row["query_plan"] = query_plan
        return rows

    def _build_doc_catalog(self, concept_hints_path: Path | None) -> pd.DataFrame:
        structured_catalog: dict[str, Any] = {}
        flat_hints: dict[str, list[str]] = {}
        if concept_hints_path and concept_hints_path.exists():
            payload = json.loads(concept_hints_path.read_text(encoding="utf-8"))
            structured_catalog = payload.get("structured_catalog") or {}
            raw_hints = payload.get("concept_hints") or {}
            if isinstance(raw_hints, dict):
                flat_hints = {
                    str(alias): [str(item) for item in values if str(item).strip()]
                    for alias, values in raw_hints.items()
                    if isinstance(values, list)
                }

        rows: list[dict[str, Any]] = []
        for record in self.documents.to_dict(orient="records"):
            doc_id = str(record.get("doc_id") or "")
            metadata = parse_metadata(record.get("metadata"))
            aliases = [str(alias) for alias in metadata.get("aliases", []) or []]
            alias = aliases[0] if aliases else Path(str(record.get("filename") or "")).stem
            parts = [
                alias,
                str(record.get("title") or ""),
                str(record.get("filename") or ""),
                str(record.get("path") or ""),
                " ".join(str(item) for item in metadata.get("arxiv_ids", []) or []),
            ]
            if alias in structured_catalog:
                parts.extend(self._flatten_structured_catalog(structured_catalog[alias]))
            else:
                parts.extend(flat_hints.get(alias, []))
                doc_sections = self.sections[self.sections["doc_id"] == doc_id].head(2)
                parts.extend(str(item) for item in doc_sections["summary"].fillna("").tolist())
            rows.append(
                {
                    "doc_id": doc_id,
                    "alias": alias,
                    "catalog_text": " ".join(part for part in parts if part),
                }
            )
        return pd.DataFrame(rows)

    @classmethod
    def _flatten_structured_catalog(cls, value: Any) -> list[str]:
        parts: list[str] = []
        if isinstance(value, dict):
            for nested_value in value.values():
                parts.extend(cls._flatten_structured_catalog(nested_value))
        elif isinstance(value, list):
            for item in value:
                parts.extend(cls._flatten_structured_catalog(item))
        elif value:
            parts.append(str(value))
        return parts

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
            if not normalized_alias:
                continue
            if normalized_alias in normalized_question and doc_id not in doc_ids:
                doc_ids.append(doc_id)
        return doc_ids

    @staticmethod
    def _normalize_anchor(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(text).lower())

    def _boost_doc_ranking(
        self,
        question: str,
        ranking: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        explicit_doc_ids = set(self._explicit_doc_ids(question))
        boosted = []
        ranked_ids = {doc_id for doc_id, _score in ranking}
        for doc_id, score in ranking:
            if doc_id in explicit_doc_ids:
                score += 0.08
            boosted.append((doc_id, score))
        for doc_id in explicit_doc_ids - ranked_ids:
            boosted.append((doc_id, 0.08))
        boosted.sort(key=lambda item: item[1], reverse=True)
        return boosted

    def _select_doc_ids(
        self,
        doc_ranking: list[tuple[str, float]],
        explicit_doc_ids: list[str],
    ) -> list[str]:
        selected: list[str] = []
        for doc_id in explicit_doc_ids:
            if doc_id not in selected:
                selected.append(doc_id)
        for doc_id, _score in doc_ranking:
            if doc_id not in selected:
                selected.append(doc_id)
            if len(selected) >= self.doc_budget:
                break
        return selected

    def _doc_subquery(self, question: str, doc_id: str) -> str:
        record = self.doc_catalog_records.get(doc_id) or {}
        alias = str(record.get("alias") or "")
        catalog_terms = [
            token
            for token in tokenize(str(record.get("catalog_text") or ""))
            if len(token) >= 4
        ][:16]
        question_terms = [
            token
            for token in tokenize(question)
            if len(token) >= 3
        ][:24]
        return " ".join([alias, *question_terms, *catalog_terms])

    @staticmethod
    def _exact_keyword_rank(
        query: str,
        candidates: pd.DataFrame,
        top_k: int,
    ) -> list[tuple[str, float]]:
        query_terms = [
            token
            for token in tokenize(query)
            if len(token) >= 4
        ]
        scores: list[tuple[str, float]] = []
        for record in candidates.to_dict(orient="records"):
            text = str(record.get("text") or "").lower()
            score = sum(1.0 for term in query_terms if term in text)
            if score > 0:
                scores.append((str(record.get("chunk_id")), score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]

    def _cap_by_doc(
        self,
        ranking: list[tuple[str, float]],
        top_k: int,
        max_per_doc: int,
    ) -> list[tuple[str, float]]:
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        doc_counts: dict[str, int] = {}
        for chunk_id, score in ranking:
            doc_id = str(self.chunk_map.get(chunk_id, {}).get("doc_id") or "")
            if doc_counts.get(doc_id, 0) >= max_per_doc:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            if len(selected) >= top_k:
                return selected
        for chunk_id, score in ranking:
            if chunk_id in seen:
                continue
            selected.append((chunk_id, score))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break
        return selected

    def _query_plan(
        self,
        question: str,
        doc_ranking: list[tuple[str, float]],
        explicit_doc_ids: list[str],
        selected_docs: list[dict[str, Any]],
        searched_chunk_ids: set[str],
        search_result_chunk_ids: set[str],
        final_rows: list[dict[str, Any]],
        top_k: int,
    ) -> dict[str, Any]:
        doc_map_tokens_read = sum(len(tokenize(text)) for text in self.doc_catalog_texts)
        search_result_tokens = sum(
            min(60, len(tokenize(str(self.chunk_map.get(chunk_id, {}).get("text") or ""))))
            for chunk_id in search_result_chunk_ids
        )
        chunk_read_tokens = sum(len(tokenize(row.get("text") or "")) for row in final_rows)
        doc_count = len(selected_docs)
        keyword_search_calls = doc_count
        semantic_search_calls = doc_count
        exact_search_calls = doc_count
        chunk_read_calls = len(final_rows)
        catalog_read_calls = 1
        estimated_tool_calls = (
            catalog_read_calls
            + keyword_search_calls
            + semantic_search_calls
            + exact_search_calls
            + chunk_read_calls
        )
        planned_doc_ids = [str(doc.get("doc_id")) for doc in selected_docs if doc.get("doc_id")]
        return {
            "planner_mode": "agentic_docmap",
            "doc_budget": self.doc_budget,
            "top_k": top_k,
            "doc_ids": planned_doc_ids,
            "catalog_candidate_count": int(len(self.doc_catalog)),
            "catalog_read_calls": catalog_read_calls,
            "catalog_tokens_read": doc_map_tokens_read,
            "catalog_top_ids": [item_id for item_id, _score in doc_ranking[: self.doc_budget]],
            "concept_hints_path": self.concept_hints_path,
            "explicit_doc_ids": explicit_doc_ids,
            "selected_doc_count": doc_count,
            "selected_docs": selected_docs,
            "keyword_search_calls": keyword_search_calls,
            "semantic_search_calls": semantic_search_calls,
            "exact_search_calls": exact_search_calls,
            "chunk_read_calls": chunk_read_calls,
            "chunk_read_count": chunk_read_calls,
            "search_result_chunk_count": len(search_result_chunk_ids),
            "searched_chunk_count": len(searched_chunk_ids),
            "search_candidate_count": int(len(self.doc_catalog) + len(searched_chunk_ids)),
            "search_result_tokens": search_result_tokens,
            "chunk_read_tokens": chunk_read_tokens,
            "tool_tokens_read": doc_map_tokens_read + search_result_tokens + chunk_read_tokens,
            "estimated_tool_calls": estimated_tool_calls,
            "question": question,
        }
