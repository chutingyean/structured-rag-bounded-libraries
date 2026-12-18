from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from semble import SembleIndex
except ImportError:  # pragma: no cover
    SembleIndex = None  # type: ignore[assignment]

try:
    from .persistent_hashing_index import PersistentHashingIndex
    from .common import dataframe_records, load_artifacts, make_chunk_map, parse_metadata
    from .tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses
except ImportError:  # pragma: no cover
    from persistent_hashing_index import PersistentHashingIndex
    from common import dataframe_records, load_artifacts, make_chunk_map, parse_metadata
    from tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses


SECTION_ROLE_MARKERS = {
    "introduction": [
        "introduction",
        "background",
        "motivation",
        "challenge",
        "problem",
        "gap",
        "we address",
        "we study",
        "we investigate",
    ],
    "method": [
        "method",
        "methods",
        "methodology",
        "approach",
        "framework",
        "architecture",
        "algorithm",
        "we propose",
        "we introduce",
        "we present",
        "we design",
        "we develop",
        "our method",
        "our framework",
        "our model",
        "our system",
        "pipeline",
        "module",
        "training objective",
    ],
    "results": [
        "experiment",
        "experiments",
        "evaluation",
        "results",
        "ablation",
        "benchmark",
        "outperform",
        "outperforms",
        "achieve",
        "achieves",
        "improve",
        "improves",
        "accuracy",
        "recall",
        "precision",
    ],
    "conclusion": [
        "conclusion",
        "limitations",
        "limitation",
        "future work",
        "future directions",
        "we conclude",
        "in conclusion",
        "in summary",
        "overall",
        "suggests",
    ],
}


def infer_section_role(text: str) -> str:
    normalized = normalize_source(text)
    role_patterns = [
        ("method", [r"\bmethod\s+approach\b", r"\bmethod\b", r"\bapproach\b"]),
        ("results", [r"\bexperiments\s+results\b", r"\bexperiments?\b", r"\bevaluation\b", r"\bresults?\b"]),
        ("conclusion", [r"\bconclusion\s+limitations\b", r"\bconclusions?\b", r"\blimitations?\b", r"\bfuture work\b"]),
        ("introduction", [r"\bintroduction\s+background\b", r"\bintroduction\b", r"\bbackground\b"]),
    ]
    for role, patterns in role_patterns:
        if any(re.search(pattern, normalized) for pattern in patterns):
            return role
    return ""


class SembleDirectRetriever:
    name = "semble_direct"

    def __init__(
        self,
        artifacts_dir: Path,
        corpus_dir: Path | None = None,
        use_persistent_index: bool = False,
        persistent_index_dir: Path | None = None,
    ):
        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.corpus_dir = corpus_dir or artifacts_dir / "semble_corpus"
        manifest_path = self.corpus_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Semble corpus manifest not found: {manifest_path}. "
                "Run src/build_semble_corpus.py first."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.file_to_meta = self.manifest.get("files") or {}
        started = time.perf_counter()
        if use_persistent_index:
            self.index = PersistentHashingIndex.from_corpus_dir(self.corpus_dir, index_dir=persistent_index_dir)
            self.index_backend = "persistent_hashing"
        else:
            if SembleIndex is None:
                raise ImportError("semble is not installed. Run: python -m pip install semble")
            self.index = SembleIndex.from_path(self.corpus_dir, extensions=[".md"], include_text_files=True)
            self.index_backend = "semble"
        self.index_build_ms = int((time.perf_counter() - started) * 1000)

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        results = self.index.search(question, top_k=top_k, mode="hybrid")
        rows = self._rows_from_results(results, top_k)
        for row in rows:
            row["query_plan"] = {
                "planner_mode": "semble_direct",
                "corpus_dir": str(self.corpus_dir),
                "index_build_ms": self.index_build_ms,
                "index_backend": self.index_backend,
                "selected_doc_ids": list(dict.fromkeys(str(r.get("doc_id")) for r in rows if r.get("doc_id"))),
            }
        return rows

    def _rows_from_results(self, results: list[Any], top_k: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for result in results:
            file_path = str(result.chunk.file_path).replace("\\", "/")
            meta = self.file_to_meta.get(file_path) or self.file_to_meta.get(Path(file_path).name) or {}
            chunk_id = str(meta.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            base = dict(self.chunk_map.get(chunk_id) or {})
            if not base:
                continue
            base["rank"] = len(rows) + 1
            base["score"] = float(result.score)
            base["candidate_count"] = int(len(self.chunks))
            base["scoped_candidate_count"] = int(len(self.chunks))
            base["fallback_candidate_count"] = 0
            base["search_candidate_count"] = int(len(self.index.chunks))
            base["corpus_candidate_count"] = int(len(self.chunks))
            base["fallback_k"] = 0
            rows.append(base)
            seen.add(chunk_id)
            if len(rows) >= top_k:
                break
        return rows


class SembleClauseRetriever(SembleDirectRetriever):
    name = "semble_clause_alloc"

    def __init__(
        self,
        artifacts_dir: Path,
        corpus_dir: Path | None = None,
        doc_budget: int = 24,
        use_persistent_index: bool = False,
        persistent_index_dir: Path | None = None,
    ):
        super().__init__(
            artifacts_dir,
            corpus_dir=corpus_dir,
            use_persistent_index=use_persistent_index,
            persistent_index_dir=persistent_index_dir,
        )
        self.doc_budget = max(2, int(doc_budget))
        self.doc_chunk_ids = self._build_doc_chunk_ids()
        self.doc_ids, self.doc_texts, self.doc_terms, self.doc_norms = self._build_doc_graph_rows()
        self.doc_metadata = self._build_doc_metadata_rows()
        self.primary_category_year_to_docs, self.secondary_category_year_to_docs = self._build_category_year_indexes()
        self.first_author_last_to_docs, self.first_author_initial_last_to_docs = self._build_first_author_indexes()
        self.arxiv_id_to_docs, self.alias_to_docs = self._build_identifier_indexes()
        self.term_to_docs = self._build_term_to_docs()
        self.doc_index = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        clauses = parse_paperlib_clauses(question)
        if len(clauses) < 2:
            selected_doc_ids, doc_debug = self._select_docs(question, self.doc_budget)
            rows = self._search_selected_docs(question, selected_doc_ids, top_k)
            plan = {
                "planner_mode": "semble_clause_alloc",
                "clause_aware": False,
                "selected_doc_ids": selected_doc_ids,
                "doc_ranking": doc_debug,
                "index_build_ms": self.index_build_ms,
            }
            for row in rows:
                row["query_plan"] = plan
                row["candidate_count"] = int(self._candidate_chunk_count(selected_doc_ids))
                row["scoped_candidate_count"] = row["candidate_count"]
                row["search_candidate_count"] = int(len(self.index.chunks))
            return rows

        clause_results: list[list[dict[str, Any]]] = []
        selected_doc_ids: list[str] = []
        clause_debug: list[dict[str, Any]] = []
        per_clause_doc_budget = max(2, min(4, math.ceil(self.doc_budget / len(clauses))))
        per_clause_fetch = max(top_k * 6, 50)
        for clause in clauses:
            doc_ids, doc_ranking = self._select_docs(clause, per_clause_doc_budget)
            for doc_id in doc_ids:
                if doc_id not in selected_doc_ids:
                    selected_doc_ids.append(doc_id)
            query = clause_query_text(clause)
            rows = self._search_selected_docs(query, doc_ids, per_clause_fetch)
            clause_results.append(rows)
            section_role = infer_section_role(clause)
            clause_debug.append(
                {
                    "clause": clause,
                    "query": query,
                    "section_role": section_role,
                    "selected_doc_ids": doc_ids,
                    "doc_ranking": doc_ranking[:6],
                    "chunk_results": len(rows),
                }
            )

        global_rows = self._search_selected_docs(question, selected_doc_ids, max(top_k * 6, 50))
        selected = self._allocate_rows(global_rows, clause_results, top_k)
        candidate_count = int(self._candidate_chunk_count(selected_doc_ids))
        plan = {
            "planner_mode": "semble_clause_alloc",
            "clause_aware": True,
            "doc_budget": self.doc_budget,
            "selected_doc_ids": selected_doc_ids,
            "clause_allocation": {
                    "quota": max(1, min(5, top_k // max(1, len(clause_results)))),
                "clauses": clause_debug,
            },
            "index_build_ms": self.index_build_ms,
        }
        for rank, row in enumerate(selected, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.index.chunks))
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
        return selected

    def _search_selected_docs(self, query: str, doc_ids: list[str], top_k: int) -> list[dict[str, Any]]:
        filter_paths = self._filter_paths_for_doc_ids(doc_ids)
        if not filter_paths:
            return []
        results = self.index.search(query, top_k=top_k, mode="hybrid", filter_paths=filter_paths)
        rows = self._rows_from_results(results, top_k)
        candidate_count = int(self._candidate_chunk_count(doc_ids))
        for row in rows:
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = candidate_count
            row["search_candidate_count"] = int(len(self.index.chunks))
        return rows

    def _allocate_rows(
        self,
        global_rows: list[dict[str, Any]],
        clause_results: list[list[dict[str, Any]]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        quota = max(1, min(5, top_k // max(1, len(clause_results))))
        for rows in clause_results:
            added = 0
            for row in rows:
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id or chunk_id in seen:
                    continue
                row = dict(row)
                row["score"] = float(row.get("score") or 0.0) + 2.0
                selected.append(row)
                seen.add(chunk_id)
                added += 1
                if added >= quota or len(selected) >= top_k:
                    break

        combined_scores: dict[str, float] = {}
        combined_rows: dict[str, dict[str, Any]] = {}
        for weight, rows in [(0.5, global_rows), *[(4.0, rows) for rows in clause_results]]:
            for rank, row in enumerate(rows, start=1):
                chunk_id = str(row.get("chunk_id") or "")
                if not chunk_id:
                    continue
                combined_scores[chunk_id] = combined_scores.get(chunk_id, 0.0) + weight / (60 + rank)
                combined_rows[chunk_id] = row
        chunk_docs = {str(row["chunk_id"]): str(row["doc_id"]) for row in dataframe_records(self.chunks)}
        doc_counts: dict[str, int] = defaultdict(int)
        for row in selected:
            doc_counts[chunk_docs.get(str(row.get("chunk_id")), "")] += 1
        max_per_doc = max(1, top_k // max(2, len(clause_results)))
        for chunk_id, _score in sorted(combined_scores.items(), key=lambda item: item[1], reverse=True):
            if chunk_id in seen:
                continue
            doc_id = chunk_docs.get(chunk_id, "")
            if doc_counts[doc_id] >= max_per_doc and len(selected) < top_k - 2:
                continue
            row = dict(combined_rows[chunk_id])
            row["score"] = float(_score)
            selected.append(row)
            seen.add(chunk_id)
            doc_counts[doc_id] += 1
            if len(selected) >= top_k:
                break
        for chunk_id, _score in sorted(combined_scores.items(), key=lambda item: item[1], reverse=True):
            if len(selected) >= top_k:
                break
            if chunk_id in seen:
                continue
            row = dict(combined_rows[chunk_id])
            row["score"] = float(_score)
            selected.append(row)
            seen.add(chunk_id)
        return selected[:top_k]

    def _filter_paths_for_doc_ids(self, doc_ids: list[str]) -> list[str]:
        wanted = set(str(doc_id) for doc_id in doc_ids)
        return [
            file_path
            for file_path, meta in self.file_to_meta.items()
            if str(meta.get("doc_id") or "") in wanted
        ]

    def _candidate_chunk_count(self, doc_ids: list[str]) -> int:
        wanted = set(str(doc_id) for doc_id in doc_ids)
        return int(self.chunks["doc_id"].astype(str).isin(wanted).sum())

    def _build_doc_chunk_ids(self) -> dict[str, list[str]]:
        doc_chunk_ids: dict[str, list[str]] = defaultdict(list)
        ordered = self.chunks.copy()
        ordered["_chunk_index_sort"] = ordered["chunk_index"].fillna(0).astype(int)
        ordered = ordered.sort_values(["doc_id", "_chunk_index_sort"], kind="stable")
        for row in dataframe_records(ordered):
            doc_chunk_ids[str(row["doc_id"])].append(str(row["chunk_id"]))
        return dict(doc_chunk_ids)

    def _build_doc_graph_rows(self) -> tuple[list[str], list[str], dict[str, set[str]], dict[str, str]]:
        section_summaries = (
            self.sections.groupby("doc_id", sort=False)["summary"]
            .apply(lambda values: " ".join(str(value) for value in values if str(value).strip()))
            .to_dict()
        )
        chunk_texts = (
            self.chunks.groupby("doc_id", sort=False)["text"]
            .apply(lambda values: " ".join(str(value) for value in values if str(value).strip()))
            .to_dict()
        )
        doc_ids: list[str] = []
        doc_texts: list[str] = []
        doc_terms: dict[str, set[str]] = {}
        doc_norms: dict[str, str] = {}
        for row in dataframe_records(self.documents):
            doc_id = str(row["doc_id"])
            metadata = parse_metadata(row.get("metadata"))
            aliases = metadata.get("aliases") or []
            authors = metadata.get("authors") or []
            categories = metadata.get("categories") or []
            source_pointer = metadata.get("source_pointer") or {}
            fields = [
                str(row.get("title") or ""),
                str(row.get("title") or ""),
                str(row.get("filename") or ""),
                str(row.get("path") or ""),
                str(row.get("source_uri") or ""),
                str(metadata.get("arxiv_id") or ""),
                " ".join(str(item) for item in aliases),
                " ".join(str(item) for item in authors),
                str(metadata.get("primary_category") or ""),
                " ".join(str(item) for item in categories),
                str(metadata.get("published_at") or "")[:10],
                str(metadata.get("updated_at") or "")[:10],
                str(source_pointer.get("source_id") or ""),
                str(section_summaries.get(doc_id) or ""),
                str(chunk_texts.get(doc_id) or "")[:2500],
            ]
            text = " ".join(field for field in fields if field)
            norm = normalize_source(text)
            doc_ids.append(doc_id)
            doc_texts.append(text)
            doc_terms[doc_id] = content_terms(norm)
            doc_norms[doc_id] = norm
        return doc_ids, doc_texts, doc_terms, doc_norms

    def _build_term_to_docs(self) -> dict[str, set[str]]:
        term_to_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, terms in self.doc_terms.items():
            for term in terms:
                term_to_docs[term].add(doc_id)
        return term_to_docs

    def _build_doc_metadata_rows(self) -> dict[str, dict[str, Any]]:
        metadata_rows: dict[str, dict[str, Any]] = {}
        for row in dataframe_records(self.documents):
            doc_id = str(row["doc_id"])
            metadata = parse_metadata(row.get("metadata"))
            authors = [str(author) for author in metadata.get("authors") or [] if str(author).strip()]
            first_author = authors[0] if authors else ""
            first_author_norm = normalize_source(first_author)
            author_parts = first_author_norm.split()
            first_last = author_parts[-1] if author_parts else ""
            first_initials = "".join(part[0] for part in author_parts[:-1] if part)
            published_at = str(metadata.get("published_at") or metadata.get("updated_at") or "")
            metadata_rows[doc_id] = {
                "first_author_norm": first_author_norm,
                "first_author_last": first_last,
                "first_author_initials": first_initials,
                "author_norms": [normalize_source(author) for author in authors],
                "primary_category": str(metadata.get("primary_category") or "").lower(),
                "categories": [str(category).lower() for category in metadata.get("categories") or []],
                "published_year": published_at[:4],
                "arxiv_ids": [normalize_source(value) for value in metadata.get("arxiv_ids") or []],
                "aliases": [normalize_source(value) for value in metadata.get("aliases") or []],
                "title_norm": normalize_source(str(row.get("title") or "")),
                "path_norm": normalize_source(str(row.get("path") or "")),
            }
        return metadata_rows

    def _build_category_year_indexes(self) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]]]:
        primary_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        secondary_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        for doc_id, metadata in self.doc_metadata.items():
            year = str(metadata.get("published_year") or "")
            if not year:
                continue
            primary = str(metadata.get("primary_category") or "").lower()
            categories = set(metadata.get("categories", []))
            if primary:
                primary_index[(primary, year)].add(doc_id)
            for category in categories:
                category = str(category).lower()
                if category and category != primary:
                    secondary_index[(category, year)].add(doc_id)
        return dict(primary_index), dict(secondary_index)

    def _build_first_author_indexes(self) -> tuple[dict[str, set[str]], dict[tuple[str, str], set[str]]]:
        last_to_docs: dict[str, set[str]] = defaultdict(set)
        initial_last_to_docs: dict[tuple[str, str], set[str]] = defaultdict(set)
        for doc_id, metadata in self.doc_metadata.items():
            last_name = str(metadata.get("first_author_last") or "")
            initials = str(metadata.get("first_author_initials") or "")
            if last_name:
                last_to_docs[last_name].add(doc_id)
            if last_name and initials:
                for length in range(1, len(initials) + 1):
                    initial_last_to_docs[(initials[:length], last_name)].add(doc_id)
        return dict(last_to_docs), dict(initial_last_to_docs)

    def _build_identifier_indexes(self) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        arxiv_id_to_docs: dict[str, set[str]] = defaultdict(set)
        alias_to_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, metadata in self.doc_metadata.items():
            for value in metadata.get("arxiv_ids") or []:
                for key in self._arxiv_identifier_keys(str(value)):
                    arxiv_id_to_docs[key].add(doc_id)
            for value in [
                str(metadata.get("title_norm") or ""),
                *(str(alias) for alias in metadata.get("aliases") or []),
            ]:
                alias = normalize_source(value)
                if alias:
                    alias_to_docs[alias].add(doc_id)
                for key in self._arxiv_identifier_keys(value):
                    arxiv_id_to_docs[key].add(doc_id)
        return dict(arxiv_id_to_docs), dict(alias_to_docs)

    def _select_docs(self, query: str, limit: int) -> tuple[list[str], list[tuple[str, float]]]:
        ranking = self._rank_docs_by_graph(query, limit=max(limit * 3, 12))
        doc_ids = [doc_id for doc_id, _score in ranking[:limit]]
        return doc_ids, ranking

    def _rank_docs_by_graph(self, query: str, limit: int) -> list[tuple[str, float]]:
        query_norm = normalize_source(query)
        query_terms = content_terms(query_norm)
        phrase_anchors = [normalize_source(value) for value in re.findall(r"`([^`]+)`", query)]
        raw_author_cues = [
            value.strip()
            for value in re.findall(r"first author\s+([^,;]+)", query, flags=re.IGNORECASE)
            if value.strip()
        ]
        author_cues = [
            normalize_source(value)
            for value in raw_author_cues
            if normalize_source(value)
        ]
        compiled_author_cues = [self._compile_author_cue(author) for author in author_cues]
        path_cues = [normalize_source(value) for value in re.findall(r"(/paper_library/arxiv/[^` ;]+/\d{4}/)", query)]
        category_year_cues = self._metadata_category_year_cues(query)

        expansion_scores: dict[str, float] = defaultdict(float)
        n_docs = max(1, len(self.doc_ids))
        for term in query_terms:
            docs = self.term_to_docs.get(term) or set()
            if not docs:
                continue
            idf = math.log(1.0 + n_docs / (1.0 + len(docs)))
            for doc_id in docs:
                expansion_scores[doc_id] += idf
        for category, year in category_year_cues:
            key = (category.lower(), str(year))
            for doc_id in self.primary_category_year_to_docs.get(key, set()):
                expansion_scores[doc_id] += 10.0
            for doc_id in self.secondary_category_year_to_docs.get(key, set()):
                expansion_scores[doc_id] += 2.0
        for doc_id, bonus in self._identifier_index_scores(query, query_norm, phrase_anchors, path_cues).items():
            expansion_scores[doc_id] += bonus
        for author in compiled_author_cues:
            for doc_id, bonus in self._author_index_scores(author).items():
                expansion_scores[doc_id] += bonus

        scored: list[tuple[str, float]] = []
        for doc_id in self.doc_ids:
            doc_norm = self.doc_norms.get(doc_id, "")
            doc_terms = self.doc_terms.get(doc_id, set())
            score = expansion_scores.get(doc_id, 0.0)
            for phrase in phrase_anchors:
                phrase_terms = content_terms(phrase)
                if not phrase_terms:
                    continue
                if phrase in doc_norm:
                    score += 14.0
                else:
                    overlap = len(phrase_terms & doc_terms)
                    if overlap:
                        score += 7.0 * overlap / max(1, len(phrase_terms))
            for cue in path_cues:
                cue_terms = content_terms(cue)
                if cue and cue in doc_norm:
                    score += 6.0
                elif cue_terms:
                    score += 2.0 * len(cue_terms & doc_terms) / max(1, len(cue_terms))
            score += min(4.0, 0.2 * len(query_terms & doc_terms))
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _metadata_category_year_cues(self, query: str) -> list[tuple[str, str]]:
        cues: list[tuple[str, str]] = []
        for namespace, category, year in re.findall(
            r"/paper_library/arxiv/([a-z]+)-([a-z]+)/(\d{4})/",
            query,
            flags=re.IGNORECASE,
        ):
            cues.append((f"{namespace}.{category}".lower(), year))
        for namespace, category, year in re.findall(
            r"\b([a-z]+)[.\-]([a-z]+)\s+(\d{4})\s+arxiv\s+shelf\b",
            query,
            flags=re.IGNORECASE,
        ):
            cues.append((f"{namespace}.{category}".lower(), year))
        return list(dict.fromkeys(cues))

    def _compile_author_cue(self, author_cue: str) -> dict[str, Any]:
        cue_parts = normalize_source(author_cue).split()
        cue_last = cue_parts[-1] if cue_parts else ""
        cue_initials = "".join(part[0] for part in cue_parts[:-1] if part)
        return {
            "norm": normalize_source(author_cue),
            "terms": content_terms(author_cue),
            "last": cue_last,
            "initials": cue_initials,
        }

    def _author_index_scores(self, author_cue: dict[str, Any]) -> dict[str, float]:
        cue_last = str(author_cue.get("last") or "")
        cue_initials = str(author_cue.get("initials") or "")
        scores: dict[str, float] = {}
        if cue_last and cue_initials:
            for doc_id in self.first_author_initial_last_to_docs.get((cue_initials, cue_last), set()):
                scores[doc_id] = max(scores.get(doc_id, 0.0), 18.0)
        if cue_last:
            for doc_id in self.first_author_last_to_docs.get(cue_last, set()):
                scores[doc_id] = max(scores.get(doc_id, 0.0), 10.0)
        return scores

    def _identifier_index_scores(
        self,
        query: str,
        query_norm: str,
        phrase_anchors: list[str],
        path_cues: list[str],
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for cue in self._arxiv_identifier_cues(query):
            for doc_id in self.arxiv_id_to_docs.get(cue, set()):
                scores[doc_id] = max(scores.get(doc_id, 0.0), 30.0)

        for phrase in phrase_anchors:
            if not phrase:
                continue
            for doc_id in self.alias_to_docs.get(phrase, set()):
                scores[doc_id] = max(scores.get(doc_id, 0.0), 24.0)

        for alias, doc_ids in self.alias_to_docs.items():
            if len(alias.split()) < 3:
                continue
            if alias and alias in query_norm:
                for doc_id in doc_ids:
                    scores[doc_id] = max(scores.get(doc_id, 0.0), 20.0)

        for cue in path_cues:
            if not cue:
                continue
            for doc_id, metadata in self.doc_metadata.items():
                path_norm = str(metadata.get("path_norm") or "")
                if cue in path_norm:
                    scores[doc_id] = max(scores.get(doc_id, 0.0), 8.0)
        return scores

    def _arxiv_identifier_cues(self, query: str) -> set[str]:
        cues: set[str] = set()
        for value in re.findall(
            r"(?:arxiv\s*:?\s*)?(\d{4}\.\d{4,6}(?:v\d+)?)\b",
            query,
            flags=re.IGNORECASE,
        ):
            cues.update(self._arxiv_identifier_keys(value))
        return cues

    @staticmethod
    def _arxiv_identifier_keys(value: str) -> set[str]:
        norm = normalize_source(value)
        compact = re.sub(r"[^a-z0-9]+", "", (value or "").lower())
        keys = {key for key in (norm, compact, "".join(norm.split())) if key}
        match = re.fullmatch(r"(\d{4})(\d{4,6})(v\d+)?", compact)
        if match:
            namespace, number, version = match.groups()
            keys.add(f"{namespace}{number}")
            keys.add(f"{namespace} {number}")
            if version:
                keys.add(f"{namespace}{number}{version}")
                keys.add(f"{namespace} {number}{version}")
        return keys


class SembleClauseBodyRetriever(SembleClauseRetriever):
    name = "semble_clause_body_alloc"

    def __init__(
        self,
        artifacts_dir: Path,
        corpus_dir: Path | None = None,
        use_persistent_index: bool = False,
        persistent_index_dir: Path | None = None,
    ):
        super().__init__(
            artifacts_dir,
            corpus_dir=corpus_dir or artifacts_dir / "semble_corpus_body",
            use_persistent_index=use_persistent_index,
            persistent_index_dir=persistent_index_dir,
        )


class SembleClauseGuardRetriever(SembleClauseRetriever):
    """Clause allocator with a routed-document read guard.

    Semble often ranks title/metadata chunks above the later abstract sentence
    that contains the actual result claim. Once the catalog router has selected
    a likely document for a clause, this guard reads the small local abstract
    neighborhood for that routed document before filling with normal Semble
    results. It does not inspect gold evidence terms.
    """

    name = "semble_clause_guard"
    docs_per_clause = 1

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        rows = super().retrieve(question, top_k=top_k, **kwargs)
        if not rows:
            return rows

        original_plan = rows[0].get("query_plan") or {}
        plan = dict(original_plan)
        guard_doc_ids, guard_debug = self._guard_docs_from_plan(plan, top_k)
        if not guard_doc_ids:
            return rows

        selected = self._apply_doc_read_guard(rows, guard_doc_ids, top_k, guard_debug)
        plan["planner_mode"] = "semble_clause_guard"
        plan["evidence_guard"] = {
            "strategy": "routed_doc_local_read",
            "guard_doc_ids": guard_doc_ids,
            "guarded_chunks": sum(len(self.doc_chunk_ids.get(doc_id, [])) for doc_id in guard_doc_ids),
            "debug": guard_debug,
        }

        template = rows[0]
        candidate_count = int(template.get("candidate_count") or self._candidate_chunk_count(guard_doc_ids))
        scoped_candidate_count = int(template.get("scoped_candidate_count") or candidate_count)
        search_candidate_count = int(template.get("search_candidate_count") or len(self.index.chunks))
        for rank, row in enumerate(selected, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = scoped_candidate_count
            row["fallback_candidate_count"] = int(template.get("fallback_candidate_count") or 0)
            row["search_candidate_count"] = search_candidate_count
            row["corpus_candidate_count"] = int(template.get("corpus_candidate_count") or len(self.chunks))
            row["fallback_k"] = int(template.get("fallback_k") or 0)
        return selected

    def _guard_docs_from_plan(self, plan: dict[str, Any], top_k: int) -> tuple[list[str], list[dict[str, Any]]]:
        guard_doc_ids: list[str] = []
        debug: list[dict[str, Any]] = []

        if plan.get("clause_aware"):
            clauses = (plan.get("clause_allocation") or {}).get("clauses") or []
            for idx, clause in enumerate(clauses, start=1):
                clause_doc_ids = [
                    str(doc_id)
                    for doc_id in clause.get("selected_doc_ids") or []
                    if str(doc_id) in self.doc_chunk_ids
                ][: self.docs_per_clause]
                for doc_id in clause_doc_ids:
                    if doc_id not in guard_doc_ids:
                        guard_doc_ids.append(doc_id)
                debug.append(
                    {
                        "clause_index": idx,
                        "clause": clause.get("clause"),
                        "section_role": clause.get("section_role") or infer_section_role(str(clause.get("clause") or "")),
                        "selected_doc_ids": clause.get("selected_doc_ids") or [],
                        "guard_doc_ids": clause_doc_ids,
                    }
                )
        else:
            query_doc_ids = [
                str(doc_id)
                for doc_id in plan.get("selected_doc_ids") or []
                if str(doc_id) in self.doc_chunk_ids
            ][: self.docs_per_clause]
            guard_doc_ids.extend(query_doc_ids)
            debug.append(
                {
                    "selected_doc_ids": plan.get("selected_doc_ids") or [],
                    "guard_doc_ids": query_doc_ids,
                    "section_role": infer_section_role(str(plan.get("question") or "")),
                }
            )

        return guard_doc_ids, debug

    def _apply_doc_read_guard(
        self,
        rows: list[dict[str, Any]],
        guard_doc_ids: list[str],
        top_k: int,
        guard_debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        doc_roles, doc_queries = self._guard_doc_role_queries(guard_debug or [])

        def add_chunk(chunk_id: str, score: float) -> None:
            if len(selected) >= top_k or chunk_id in seen:
                return
            base = self.chunk_map.get(chunk_id)
            if not base:
                return
            row = dict(base)
            row["score"] = score
            selected.append(row)
            seen.add(chunk_id)

        max_chunks_per_doc = 6 if top_k >= 20 else max(3, min(5, math.ceil(top_k / max(1, len(guard_doc_ids)))))
        guard_sequences = [
            (
                doc_rank,
                doc_id,
                self._guard_chunk_sequence(
                    doc_id,
                    doc_roles.get(doc_id, ""),
                    doc_queries.get(doc_id, ""),
                )[:max_chunks_per_doc],
            )
            for doc_rank, doc_id in enumerate(guard_doc_ids, start=1)
        ]
        for chunk_pos in range(max_chunks_per_doc):
            for doc_rank, _doc_id, chunk_ids in guard_sequences:
                if chunk_pos >= len(chunk_ids):
                    continue
                add_chunk(chunk_ids[chunk_pos], 100.0 - chunk_pos - doc_rank / 100.0)

        for row in rows:
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            selected.append(dict(row))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break

        return selected[:top_k]

    def _guard_chunk_sequence(self, doc_id: str, section_role: str = "", query: str = "") -> list[str]:
        chunk_ids = self.doc_chunk_ids.get(doc_id, [])
        if len(chunk_ids) <= 1:
            return chunk_ids

        content_ids: list[str] = []
        metadata_ids: list[str] = []
        for chunk_id in chunk_ids:
            text = str((self.chunk_map.get(chunk_id) or {}).get("text") or "")
            lowered = text[:160].lower()
            if lowered.startswith("title:") or " arxiv id:" in lowered:
                metadata_ids.append(chunk_id)
            else:
                content_ids.append(chunk_id)
        ordered = [*content_ids, *metadata_ids]
        section_role = infer_section_role(section_role)
        if not section_role:
            return ordered
        return self._role_aware_chunk_sequence(ordered, section_role, query)

    def _role_aware_chunk_sequence(self, chunk_ids: list[str], section_role: str, query: str = "") -> list[str]:
        markers = SECTION_ROLE_MARKERS.get(section_role) or []
        query_terms = content_terms(normalize_source(query))
        scored: list[tuple[str, float, int]] = []
        for position, chunk_id in enumerate(chunk_ids):
            row = self.chunk_map.get(chunk_id) or {}
            text = str(row.get("text") or "")
            path = str(row.get("path") or "")
            lowered = text.lower()
            path_norm = normalize_source(path)
            score = 0.0
            if section_role in path_norm:
                score += 6.0
            if "front matter" in path_norm and section_role in {"introduction", "method"}:
                score += 1.0
            for marker in markers:
                if marker in lowered:
                    score += 2.0
            if section_role == "results" and re.search(r"\b\d+(?:\.\d+)?\s*%", text):
                score += 1.0
            if section_role == "conclusion" and re.search(r"\b(future work|limitations?|in conclusion|we conclude|in summary)\b", lowered):
                score += 3.0
            if query_terms:
                text_terms = content_terms(normalize_source(text[:1600]))
                score += min(3.0, 0.25 * len(query_terms & text_terms))
            if lowered[:180].startswith("title:") or " arxiv id:" in lowered[:220]:
                score -= 2.0
            # Keep original document order as a stable tie-breaker. Body PDFs
            # are noisy, so this should nudge sections without fully replacing
            # the local read order.
            scored.append((chunk_id, score, position))
        scored.sort(key=lambda item: (-item[1], item[2]))
        return [chunk_id for chunk_id, _score, _position in scored]

    def _guard_doc_role_queries(self, guard_debug: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str]]:
        roles: dict[str, str] = {}
        queries: dict[str, str] = {}
        for item in guard_debug:
            role = str(item.get("section_role") or "")
            clause = str(item.get("clause") or "")
            for doc_id in item.get("guard_doc_ids") or []:
                doc_id = str(doc_id)
                if not doc_id:
                    continue
                if role and doc_id not in roles:
                    roles[doc_id] = role
                if clause and doc_id not in queries:
                    queries[doc_id] = clause
        return roles, queries


class SembleClauseGuardWideRetriever(SembleClauseGuardRetriever):
    name = "semble_clause_guard_wide"
    docs_per_clause = 2


class ResearchGraphStructuredRAGRetriever(SembleClauseGuardRetriever):
    """Stabilized Structured RAG method with confidence-based guard depth.

    This keeps the current best bounded-library recipe but gives it a stable
    research-facing name. Unlike ``semble_clause_guard``, the number of routed
    documents read by the guard is selected per clause from routing confidence
    instead of being a fixed class attribute.
    """

    name = "research_graph_structured_rag"
    min_docs_per_clause = 1
    max_docs_per_clause = 3
    confident_margin = 8.0
    uncertain_margin = 2.5
    confident_ratio = 1.18
    backup_doc_budget = 2

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        rows = SembleClauseRetriever.retrieve(self, question, top_k=top_k, **kwargs)
        if not rows:
            return rows

        original_plan = rows[0].get("query_plan") or {}
        plan = dict(original_plan)
        guard_doc_ids, guard_debug, guard_doc_budgets = self._dynamic_guard_docs_from_plan(plan, top_k, question)
        if not guard_doc_ids:
            return rows

        selected = self._apply_weighted_doc_read_guard(rows, guard_doc_ids, guard_doc_budgets, top_k, guard_debug)
        plan["planner_mode"] = self.name
        plan["dynamic_expansion"] = {
            "strategy": "confidence_based_guard_depth",
            "min_docs_per_clause": self.min_docs_per_clause,
            "max_docs_per_clause": self.max_docs_per_clause,
            "confident_margin": self.confident_margin,
            "uncertain_margin": self.uncertain_margin,
            "confident_ratio": self.confident_ratio,
            "backup_doc_budget": self.backup_doc_budget,
        }
        plan["evidence_guard"] = {
            "strategy": "routed_doc_local_read_dynamic",
            "guard_doc_ids": guard_doc_ids,
            "guarded_chunks": sum(len(self.doc_chunk_ids.get(doc_id, [])) for doc_id in guard_doc_ids),
            "debug": guard_debug,
        }

        template = rows[0]
        candidate_doc_ids = list(dict.fromkeys([*plan.get("selected_doc_ids", []), *guard_doc_ids]))
        candidate_count = int(self._candidate_chunk_count(candidate_doc_ids)) if candidate_doc_ids else int(
            template.get("candidate_count") or 0
        )
        scoped_candidate_count = candidate_count or int(template.get("scoped_candidate_count") or 0)
        search_candidate_count = int(template.get("search_candidate_count") or len(self.index.chunks))
        for rank, row in enumerate(selected, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = scoped_candidate_count
            row["fallback_candidate_count"] = int(template.get("fallback_candidate_count") or 0)
            row["search_candidate_count"] = search_candidate_count
            row["corpus_candidate_count"] = int(template.get("corpus_candidate_count") or len(self.chunks))
            row["fallback_k"] = int(template.get("fallback_k") or 0)
        return selected

    def _dynamic_guard_docs_from_plan(
        self,
        plan: dict[str, Any],
        top_k: int,
        question: str = "",
    ) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
        guard_doc_ids: list[str] = []
        guard_doc_budgets: dict[str, int] = {}
        debug: list[dict[str, Any]] = []
        primary_budget = 6 if top_k >= 20 else max(3, min(5, top_k))
        secondary_budget = self.backup_doc_budget if top_k >= 20 else 1

        if plan.get("clause_aware"):
            clauses = (plan.get("clause_allocation") or {}).get("clauses") or []
            for idx, clause in enumerate(clauses, start=1):
                ranking = [
                    (str(item[0]), float(item[1]))
                    for item in clause.get("doc_ranking") or []
                    if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[0]) in self.doc_chunk_ids
                ]
                depth, confidence = self._guard_depth_from_doc_ranking(ranking)
                clause_doc_ids = [doc_id for doc_id, _score in ranking[:depth]]
                if not clause_doc_ids:
                    clause_doc_ids = [
                        str(doc_id)
                        for doc_id in clause.get("selected_doc_ids") or []
                        if str(doc_id) in self.doc_chunk_ids
                    ][: self.min_docs_per_clause]
                clause_budgets: dict[str, int] = {}
                for doc_rank, doc_id in enumerate(clause_doc_ids, start=1):
                    if doc_id not in guard_doc_ids:
                        guard_doc_ids.append(doc_id)
                    budget = primary_budget if doc_rank == 1 else secondary_budget
                    guard_doc_budgets[doc_id] = max(guard_doc_budgets.get(doc_id, 0), budget)
                    clause_budgets[doc_id] = budget
                debug.append(
                    {
                        "clause_index": idx,
                        "clause": clause.get("clause"),
                        "section_role": clause.get("section_role") or infer_section_role(str(clause.get("clause") or "")),
                        "selected_doc_ids": clause.get("selected_doc_ids") or [],
                        "guard_doc_ids": clause_doc_ids,
                        "guard_doc_budgets": clause_budgets,
                        "routing_confidence": confidence,
                    }
                )
        else:
            selected_doc_ids = [
                str(doc_id)
                for doc_id in plan.get("selected_doc_ids") or []
                if str(doc_id) in self.doc_chunk_ids
            ]
            guard_doc_ids = selected_doc_ids[: self.min_docs_per_clause]
            for doc_id in guard_doc_ids:
                guard_doc_budgets[doc_id] = primary_budget if doc_id == guard_doc_ids[0] else secondary_budget
            debug.append(
                {
                    "selected_doc_ids": selected_doc_ids,
                    "guard_doc_ids": guard_doc_ids,
                    "guard_doc_budgets": guard_doc_budgets,
                    "section_role": infer_section_role(question),
                    "routing_confidence": {"depth": len(guard_doc_ids), "reason": "single_query_default"},
                }
            )

        return guard_doc_ids, debug, guard_doc_budgets

    def _guard_docs_for_metadata_fallback(
        self,
        plan: dict[str, Any],
        top_k: int,
        question: str,
        docs: int,
    ) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
        primary_budget = 6 if top_k >= 20 else max(3, min(5, top_k))
        secondary_budget = self.backup_doc_budget if top_k >= 20 else 1
        selected_doc_ids = [doc_id for doc_id, _score in self._rank_docs_by_graph(question, limit=max(24, docs))]
        if not selected_doc_ids:
            selected_doc_ids = [
                str(doc_id)
                for doc_id in plan.get("selected_doc_ids") or []
                if str(doc_id) in self.doc_chunk_ids
            ]
        guard_doc_ids = selected_doc_ids[: max(self.min_docs_per_clause, docs)]
        guard_doc_budgets = {
            doc_id: (primary_budget if idx == 0 else secondary_budget)
            for idx, doc_id in enumerate(guard_doc_ids)
        }
        debug = [
            {
                "selected_doc_ids": selected_doc_ids,
                "guard_doc_ids": guard_doc_ids,
                "guard_doc_budgets": guard_doc_budgets,
                "section_role": infer_section_role(question),
                "routing_confidence": {"depth": len(guard_doc_ids), "reason": "metadata_fallback_v1"},
            }
        ]
        return guard_doc_ids, debug, guard_doc_budgets

    def _finish_guarded_rows(
        self,
        rows: list[dict[str, Any]],
        selected: list[dict[str, Any]],
        plan: dict[str, Any],
        guard_doc_ids: list[str],
    ) -> list[dict[str, Any]]:
        template = rows[0]
        candidate_doc_ids = list(dict.fromkeys([*plan.get("selected_doc_ids", []), *guard_doc_ids]))
        candidate_count = int(self._candidate_chunk_count(candidate_doc_ids)) if candidate_doc_ids else int(
            template.get("candidate_count") or 0
        )
        scoped_candidate_count = candidate_count or int(template.get("scoped_candidate_count") or 0)
        search_candidate_count = int(template.get("search_candidate_count") or len(self.index.chunks))
        for rank, row in enumerate(selected, start=1):
            row["rank"] = rank
            row["query_plan"] = plan
            row["candidate_count"] = candidate_count
            row["scoped_candidate_count"] = scoped_candidate_count
            row["fallback_candidate_count"] = int(template.get("fallback_candidate_count") or 0)
            row["search_candidate_count"] = search_candidate_count
            row["corpus_candidate_count"] = int(template.get("corpus_candidate_count") or len(self.chunks))
            row["fallback_k"] = int(template.get("fallback_k") or 0)
        return selected

    def _apply_evidence_packing_guard(
        self,
        rows: list[dict[str, Any]],
        guard_debug: list[dict[str, Any]],
        guard_doc_budgets: dict[str, int],
        top_k: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_chunk(chunk_id: str, score: float, source: str) -> None:
            if len(selected) >= top_k or chunk_id in seen:
                return
            base = self.chunk_map.get(chunk_id)
            if not base:
                return
            row = dict(base)
            row["score"] = score
            row["packing_source"] = source
            selected.append(row)
            seen.add(chunk_id)

        clauses = [item for item in guard_debug if item.get("guard_doc_ids")]
        if not clauses:
            return self._apply_weighted_doc_read_guard(rows, [], guard_doc_budgets, top_k, guard_debug)

        per_clause_cap = max(1, min(self.clause_min_slots, top_k // max(1, len(clauses))))
        # Phase 1: reserve local slots per clause. This is the key difference
        # from weighted guard: each clause gets a minimum chance to surface its
        # evidence before global fill happens.
        for clause in clauses:
            clause_index = int(clause.get("clause_index") or 0)
            added_for_clause = 0
            doc_ids = [str(doc_id) for doc_id in clause.get("guard_doc_ids") or []]
            for doc_rank, doc_id in enumerate(doc_ids, start=1):
                budget = max(1, int(guard_doc_budgets.get(doc_id, 1)))
                if doc_rank > 1:
                    budget = min(budget, self.backup_doc_budget)
                sequence = self._guard_chunk_sequence(
                    doc_id,
                    str(clause.get("section_role") or ""),
                    str(clause.get("clause") or ""),
                )
                for chunk_pos, chunk_id in enumerate(sequence[:budget]):
                    add_chunk(
                        chunk_id,
                        120.0 - clause_index - doc_rank / 10.0 - chunk_pos / 100.0,
                        f"clause_{clause_index}_reserved",
                    )
                    if chunk_id in seen:
                        added_for_clause += 1
                    if added_for_clause >= per_clause_cap or len(selected) >= top_k:
                        break
                if added_for_clause >= per_clause_cap or len(selected) >= top_k:
                    break

        # Phase 2: ensure every primary clause doc gets a deeper read if budget
        # remains. This rescues evidence sentences that appear after metadata or
        # first abstract chunk.
        for chunk_pos in range(1, 6):
            for clause in clauses:
                clause_index = int(clause.get("clause_index") or 0)
                doc_ids = [str(doc_id) for doc_id in clause.get("guard_doc_ids") or []]
                if not doc_ids:
                    continue
                primary_doc = doc_ids[0]
                sequence = self._guard_chunk_sequence(
                    primary_doc,
                    str(clause.get("section_role") or ""),
                    str(clause.get("clause") or ""),
                )
                if chunk_pos >= len(sequence):
                    continue
                add_chunk(sequence[chunk_pos], 100.0 - chunk_pos - clause_index / 100.0, "primary_deep_fill")
                if len(selected) >= top_k:
                    break
            if len(selected) >= top_k:
                break

        # Phase 3: global fill from normal Semble/clause allocation results.
        for row in rows:
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            selected.append(dict(row))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break

        return selected[:top_k]

    def _apply_weighted_doc_read_guard(
        self,
        rows: list[dict[str, Any]],
        guard_doc_ids: list[str],
        guard_doc_budgets: dict[str, int],
        top_k: int,
        guard_debug: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        doc_roles, doc_queries = self._guard_doc_role_queries(guard_debug or [])
        guard_sequences = [
            (
                doc_rank,
                doc_id,
                self._guard_chunk_sequence(
                    doc_id,
                    doc_roles.get(doc_id, ""),
                    doc_queries.get(doc_id, ""),
                )[: max(1, guard_doc_budgets.get(doc_id, 1))],
            )
            for doc_rank, doc_id in enumerate(guard_doc_ids, start=1)
        ]

        def add_chunk(chunk_id: str, score: float) -> None:
            if len(selected) >= top_k or chunk_id in seen:
                return
            base = self.chunk_map.get(chunk_id)
            if not base:
                return
            row = dict(base)
            row["score"] = score
            selected.append(row)
            seen.add(chunk_id)

        # First pass: shallowly cover every expanded document so uncertain
        # routes can rescue misses without immediately starving the primary
        # routed documents.
        for doc_rank, _doc_id, chunk_ids in guard_sequences:
            if chunk_ids:
                add_chunk(chunk_ids[0], 100.0 - doc_rank / 100.0)

        # Deep pass: prioritize primary/high-budget documents. This preserves
        # the previous fixed-guard behavior for confident routes while still
        # allowing low-confidence expansion.
        max_budget = max((len(chunk_ids) for _rank, _doc_id, chunk_ids in guard_sequences), default=1)
        for chunk_pos in range(1, max_budget):
            eligible = [
                (doc_rank, doc_id, chunk_ids)
                for doc_rank, doc_id, chunk_ids in guard_sequences
                if chunk_pos < len(chunk_ids) and guard_doc_budgets.get(doc_id, 1) >= 3
            ]
            for doc_rank, _doc_id, chunk_ids in eligible:
                add_chunk(chunk_ids[chunk_pos], 90.0 - chunk_pos - doc_rank / 100.0)

        # Final shallow expansion pass for secondary documents.
        for chunk_pos in range(1, max_budget):
            eligible = [
                (doc_rank, doc_id, chunk_ids)
                for doc_rank, doc_id, chunk_ids in guard_sequences
                if chunk_pos < len(chunk_ids) and guard_doc_budgets.get(doc_id, 1) < 3
            ]
            for doc_rank, _doc_id, chunk_ids in eligible:
                add_chunk(chunk_ids[chunk_pos], 80.0 - chunk_pos - doc_rank / 100.0)

        for row in rows:
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            selected.append(dict(row))
            seen.add(chunk_id)
            if len(selected) >= top_k:
                break

        return selected[:top_k]

    def _guard_depth_from_doc_ranking(self, ranking: list[tuple[str, float]]) -> tuple[int, dict[str, Any]]:
        if not ranking:
            return self.min_docs_per_clause, {"depth": self.min_docs_per_clause, "reason": "empty_ranking"}
        if len(ranking) == 1:
            return 1, {
                "depth": 1,
                "reason": "single_candidate",
                "top_score": ranking[0][1],
                "second_score": None,
                "margin": None,
                "ratio": None,
            }

        top_score = float(ranking[0][1])
        second_score = float(ranking[1][1])
        margin = top_score - second_score
        ratio = top_score / max(second_score, 1e-9)

        if margin >= self.confident_margin or ratio >= self.confident_ratio:
            depth = self.min_docs_per_clause
            reason = "high_margin"
        elif margin <= self.uncertain_margin:
            depth = self.max_docs_per_clause
            reason = "low_margin_expand"
        else:
            depth = min(2, self.max_docs_per_clause)
            reason = "medium_margin_expand"

        depth = max(self.min_docs_per_clause, min(depth, self.max_docs_per_clause, len(ranking)))
        return depth, {
            "depth": depth,
            "reason": reason,
            "top_score": top_score,
            "second_score": second_score,
            "margin": margin,
            "ratio": ratio,
        }


class ResearchGraphEvidencePackingV1Retriever(ResearchGraphStructuredRAGRetriever):
    """Experimental per-clause packing variant.

    Keep this separate from ``research_graph_structured_rag`` so ablations can
    report the mixed result honestly instead of silently replacing the current
    best weighted guard behavior.
    """

    name = "research_graph_evidence_packing_v1"
    clause_min_slots = 5
    backup_doc_budget = 1
    metadata_fallback_docs = 4

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        rows = SembleClauseRetriever.retrieve(self, question, top_k=top_k, **kwargs)
        if not rows:
            return rows

        original_plan = rows[0].get("query_plan") or {}
        plan = dict(original_plan)
        if plan.get("clause_aware"):
            guard_doc_ids, guard_debug, guard_doc_budgets = self._dynamic_guard_docs_from_plan(plan, top_k, question)
            if not guard_doc_ids:
                return rows
            selected = self._apply_evidence_packing_guard(rows, guard_debug, guard_doc_budgets, top_k)
            packing_strategy = "evidence_packing_v1"
        else:
            guard_doc_ids, guard_debug, guard_doc_budgets = self._guard_docs_for_metadata_fallback(
                plan,
                top_k,
                question,
                self.metadata_fallback_docs,
            )
            if not guard_doc_ids:
                return rows
            selected = self._apply_weighted_doc_read_guard(rows, guard_doc_ids, guard_doc_budgets, top_k, guard_debug)
            packing_strategy = "metadata_fallback_v1"

        plan["planner_mode"] = self.name
        plan["dynamic_expansion"] = {
            "strategy": "confidence_based_guard_depth",
            "min_docs_per_clause": self.min_docs_per_clause,
            "max_docs_per_clause": self.max_docs_per_clause,
            "confident_margin": self.confident_margin,
            "uncertain_margin": self.uncertain_margin,
            "confident_ratio": self.confident_ratio,
            "packing_strategy": packing_strategy,
            "clause_min_slots": self.clause_min_slots,
            "backup_doc_budget": self.backup_doc_budget,
            "metadata_fallback_docs": self.metadata_fallback_docs,
        }
        plan["evidence_guard"] = {
            "strategy": "routed_doc_local_read_dynamic",
            "guard_doc_ids": guard_doc_ids,
            "guarded_chunks": sum(len(self.doc_chunk_ids.get(doc_id, [])) for doc_id in guard_doc_ids),
            "debug": guard_debug,
        }
        return self._finish_guarded_rows(rows, selected, plan, guard_doc_ids)


class ResearchGraphConfidenceGatedPackingRetriever(ResearchGraphStructuredRAGRetriever):
    """Conservative patching variant for weak clauses only.

    The default weighted guard keeps good global ordering. This variant first
    builds that weighted pack, then inserts at most one original clause-local
    candidate from low/medium-confidence clauses by replacing a redundant tail
    chunk from a primary routed document. It is intentionally conservative: no
    metadata fallback for single-doc queries and no fixed per-clause slot
    reservation.
    """

    name = "research_graph_confidence_gated_packing"
    patch_budget = 1
    preserve_top_ranks = 12
    min_primary_chunks_to_patch = 5
    min_replace_chunk_position = 3

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        rows = SembleClauseRetriever.retrieve(self, question, top_k=top_k, **kwargs)
        if not rows:
            return rows

        original_plan = rows[0].get("query_plan") or {}
        plan = dict(original_plan)
        guard_doc_ids, guard_debug, guard_doc_budgets = self._dynamic_guard_docs_from_plan(plan, top_k, question)
        if not guard_doc_ids:
            return rows

        selected = self._apply_weighted_doc_read_guard(rows, guard_doc_ids, guard_doc_budgets, top_k, guard_debug)
        patch_debug: dict[str, Any] = {"applied": False, "reason": "not_clause_aware"}
        if plan.get("clause_aware"):
            selected, patch_debug = self._apply_confidence_gated_patch(rows, selected, guard_debug, top_k)

        plan["planner_mode"] = self.name
        plan["dynamic_expansion"] = {
            "strategy": "confidence_gated_packing",
            "base_strategy": "confidence_based_guard_depth",
            "min_docs_per_clause": self.min_docs_per_clause,
            "max_docs_per_clause": self.max_docs_per_clause,
            "confident_margin": self.confident_margin,
            "uncertain_margin": self.uncertain_margin,
            "confident_ratio": self.confident_ratio,
            "backup_doc_budget": self.backup_doc_budget,
            "patch_budget": self.patch_budget,
            "preserve_top_ranks": self.preserve_top_ranks,
            "min_primary_chunks_to_patch": self.min_primary_chunks_to_patch,
            "min_replace_chunk_position": self.min_replace_chunk_position,
            "patch": patch_debug,
        }
        plan["evidence_guard"] = {
            "strategy": "routed_doc_local_read_dynamic_confidence_gated",
            "guard_doc_ids": guard_doc_ids,
            "guarded_chunks": sum(len(self.doc_chunk_ids.get(doc_id, [])) for doc_id in guard_doc_ids),
            "debug": guard_debug,
        }
        return self._finish_guarded_rows(rows, selected, plan, guard_doc_ids)

    def _apply_confidence_gated_patch(
        self,
        rows: list[dict[str, Any]],
        selected: list[dict[str, Any]],
        guard_debug: list[dict[str, Any]],
        top_k: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if top_k < 10 or self.patch_budget <= 0:
            return selected, {"applied": False, "reason": "budget_disabled"}

        weak_doc_ids = self._weak_clause_candidate_docs(guard_debug)
        if not weak_doc_ids:
            return selected, {"applied": False, "reason": "no_weak_clause"}

        seen = {str(row.get("chunk_id") or "") for row in selected}
        candidates = [
            dict(row)
            for row in rows
            if str(row.get("doc_id") or "") in weak_doc_ids
            and str(row.get("chunk_id") or "") not in seen
        ]
        if not candidates:
            return selected, {"applied": False, "reason": "no_clause_local_candidate", "weak_doc_ids": sorted(weak_doc_ids)}

        replacement_indexes = self._confidence_patch_replacement_indexes(selected, guard_debug)
        if not replacement_indexes:
            return selected, {"applied": False, "reason": "no_safe_tail_replacement", "weak_doc_ids": sorted(weak_doc_ids)}

        patched = [dict(row) for row in selected]
        replacements: list[dict[str, Any]] = []
        patch_count = 0
        for candidate in candidates:
            if patch_count >= self.patch_budget or not replacement_indexes:
                break
            chunk_id = str(candidate.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen:
                continue
            replace_idx = replacement_indexes.pop(0)
            removed = patched[replace_idx]
            candidate["packing_source"] = "confidence_gated_clause_patch"
            patched[replace_idx] = candidate
            seen.add(chunk_id)
            patch_count += 1
            replacements.append(
                {
                    "rank": replace_idx + 1,
                    "inserted_doc_id": candidate.get("doc_id"),
                    "inserted_chunk_id": candidate.get("chunk_id"),
                    "removed_doc_id": removed.get("doc_id"),
                    "removed_chunk_id": removed.get("chunk_id"),
                }
            )

        if not replacements:
            return selected, {"applied": False, "reason": "no_candidate_inserted", "weak_doc_ids": sorted(weak_doc_ids)}
        return patched[:top_k], {
            "applied": True,
            "weak_doc_ids": sorted(weak_doc_ids),
            "replacement_count": len(replacements),
            "replacements": replacements,
        }

    def _weak_clause_candidate_docs(self, guard_debug: list[dict[str, Any]]) -> set[str]:
        doc_ids: set[str] = set()
        for clause in guard_debug:
            confidence = clause.get("routing_confidence") or {}
            if confidence.get("reason") == "high_margin":
                continue
            for doc_id in clause.get("selected_doc_ids") or []:
                doc_id = str(doc_id)
                if doc_id in self.doc_chunk_ids:
                    doc_ids.add(doc_id)
        return doc_ids

    def _confidence_patch_replacement_indexes(
        self,
        selected: list[dict[str, Any]],
        guard_debug: list[dict[str, Any]],
    ) -> list[int]:
        primary_doc_ids = {
            str((clause.get("guard_doc_ids") or [""])[0])
            for clause in guard_debug
            if clause.get("guard_doc_ids")
        }
        doc_counts: dict[str, int] = defaultdict(int)
        for row in selected:
            doc_counts[str(row.get("doc_id") or "")] += 1

        replacement_indexes: list[int] = []
        for idx in range(len(selected) - 1, self.preserve_top_ranks - 1, -1):
            row = selected[idx]
            doc_id = str(row.get("doc_id") or "")
            if doc_id not in primary_doc_ids:
                continue
            if doc_counts.get(doc_id, 0) < self.min_primary_chunks_to_patch:
                continue
            if self._chunk_position_in_doc(row) < self.min_replace_chunk_position:
                continue
            replacement_indexes.append(idx)
        return replacement_indexes

    def _chunk_position_in_doc(self, row: dict[str, Any]) -> int:
        doc_id = str(row.get("doc_id") or "")
        chunk_id = str(row.get("chunk_id") or "")
        try:
            return self._guard_chunk_sequence(doc_id).index(chunk_id)
        except ValueError:
            return 10**6


class ResearchGraphDeeperRoleReadRetriever(ResearchGraphStructuredRAGRetriever):
    """Confidence-gated deeper local reads for hard PDF section roles.

    The section-aware guard fixed most full-PDF misses, but remaining errors are
    concentrated in method/results evidence that sits deeper in the routed PDF.
    This variant keeps the same document router, then spends a little more local
    read budget only when the query explicitly asks for a hard section role and
    the document route is confident.
    """

    name = "research_graph_deeper_role_read"
    deep_roles = {"method", "results"}
    deep_role_budget = 9
    min_deep_margin = 8.0
    min_deep_ratio = 1.10
    cross_doc_backup_budget = 2

    def _dynamic_guard_docs_from_plan(
        self,
        plan: dict[str, Any],
        top_k: int,
        question: str = "",
    ) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
        guard_doc_ids, debug, guard_doc_budgets = super()._dynamic_guard_docs_from_plan(plan, top_k, question)
        if not guard_doc_ids:
            return guard_doc_ids, debug, guard_doc_budgets

        self._maybe_add_cross_doc_backup_guard(
            plan,
            guard_doc_ids,
            debug,
            guard_doc_budgets,
            question,
        )

        clause_count = max(1, sum(1 for item in debug if item.get("guard_doc_ids")))
        topk_limited_budget = max(6, min(self.deep_role_budget, max(1, top_k // clause_count - 1)))

        for item in debug:
            role = infer_section_role(str(item.get("section_role") or item.get("clause") or question))
            item["deeper_role_read"] = {"enabled": False, "role": role}
            if role not in self.deep_roles:
                item["deeper_role_read"]["reason"] = "role_not_targeted"
                continue

            confidence = item.get("routing_confidence") or {}
            if confidence.get("reason") == "single_query_default":
                ranking = self._normalized_doc_ranking(plan.get("doc_ranking") or [])
                _depth, confidence = self._guard_depth_from_doc_ranking(ranking)
                confidence = {**confidence, "reason": f"single_query_{confidence.get('reason')}"}
                item["routing_confidence"] = confidence

            if not self._deep_role_confident(confidence):
                item["deeper_role_read"]["reason"] = "routing_not_confident"
                continue

            doc_ids = [str(doc_id) for doc_id in item.get("guard_doc_ids") or [] if str(doc_id) in self.doc_chunk_ids]
            if not doc_ids:
                item["deeper_role_read"]["reason"] = "no_guard_doc"
                continue

            primary_doc = doc_ids[0]
            old_budget = int(guard_doc_budgets.get(primary_doc, 1))
            new_budget = max(old_budget, topk_limited_budget)
            guard_doc_budgets[primary_doc] = new_budget
            item["guard_doc_budgets"] = {
                **(item.get("guard_doc_budgets") or {}),
                primary_doc: new_budget,
            }
            item["deeper_role_read"] = {
                "enabled": new_budget > old_budget,
                "role": role,
                "doc_id": primary_doc,
                "old_budget": old_budget,
                "new_budget": new_budget,
                "reason": "confident_hard_section_role",
            }

        return guard_doc_ids, debug, guard_doc_budgets

    def _maybe_add_cross_doc_backup_guard(
        self,
        plan: dict[str, Any],
        guard_doc_ids: list[str],
        debug: list[dict[str, Any]],
        guard_doc_budgets: dict[str, int],
        question: str,
    ) -> None:
        if plan.get("clause_aware") or not self._has_cross_doc_cue(question):
            return
        ranking = [
            (doc_id, score)
            for doc_id, score in self._normalized_doc_ranking(plan.get("doc_ranking") or [])
            if doc_id in self.doc_chunk_ids
        ]
        ranked_doc_ids = [doc_id for doc_id, _score in ranking]
        if len(ranked_doc_ids) < 2:
            ranked_doc_ids = [
                str(doc_id)
                for doc_id in plan.get("selected_doc_ids") or []
                if str(doc_id) in self.doc_chunk_ids
            ]
        if len(ranked_doc_ids) < 2:
            return

        added_doc_ids: list[str] = []
        for doc_id in ranked_doc_ids[:2]:
            if doc_id not in guard_doc_ids:
                guard_doc_ids.append(doc_id)
                added_doc_ids.append(doc_id)
            if doc_id != guard_doc_ids[0]:
                guard_doc_budgets[doc_id] = max(
                    int(guard_doc_budgets.get(doc_id, 0)),
                    self.cross_doc_backup_budget,
                )

        if not added_doc_ids:
            return
        if not debug:
            debug.append({})
        debug[0]["guard_doc_ids"] = list(guard_doc_ids)
        debug[0]["guard_doc_budgets"] = dict(guard_doc_budgets)
        debug[0]["cross_doc_backup"] = {
            "enabled": True,
            "reason": "cross_document_query_cue",
            "added_doc_ids": added_doc_ids,
            "backup_budget": self.cross_doc_backup_budget,
            "doc_ranking": ranking[:4],
        }

    @staticmethod
    def _has_cross_doc_cue(question: str) -> bool:
        normalized = normalize_source(question)
        patterns = [
            r"\bacross\b",
            r"\bbetween\b",
            r"\bfor each\b",
            r"\beach\s+(?:paper|document|source|file|report|release)\b",
            r"\bboth\s+(?:papers|documents|sources|files|reports|releases)\b",
            r"\b(?:papers|documents|sources|files|reports|releases)\b.*\bboth\b",
            r"\b(?:first|1st)\s+(?:paper|document|source|file|report|release)\b.*\b(?:second|2nd)\b",
            r"\bmulti\s*(?:doc|document|source)\b",
            r"\bmulti[-_](?:doc|document|source)\b",
        ]
        return any(re.search(pattern, normalized) for pattern in patterns)

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        rows = SembleClauseRetriever.retrieve(self, question, top_k=top_k, **kwargs)
        if not rows:
            return rows

        original_plan = rows[0].get("query_plan") or {}
        plan = dict(original_plan)
        guard_doc_ids, guard_debug, guard_doc_budgets = self._dynamic_guard_docs_from_plan(plan, top_k, question)
        if not guard_doc_ids:
            return rows

        selected = self._apply_weighted_doc_read_guard(rows, guard_doc_ids, guard_doc_budgets, top_k, guard_debug)
        plan["planner_mode"] = self.name
        plan["dynamic_expansion"] = {
            "strategy": "confidence_gated_deeper_role_local_read",
            "base_strategy": "confidence_based_guard_depth",
            "deep_roles": sorted(self.deep_roles),
            "deep_role_budget": self.deep_role_budget,
            "min_deep_margin": self.min_deep_margin,
            "min_deep_ratio": self.min_deep_ratio,
            "min_docs_per_clause": self.min_docs_per_clause,
            "max_docs_per_clause": self.max_docs_per_clause,
            "backup_doc_budget": self.backup_doc_budget,
        }
        plan["evidence_guard"] = {
            "strategy": "routed_doc_local_read_dynamic_deeper_role",
            "guard_doc_ids": guard_doc_ids,
            "guarded_chunks": sum(len(self.doc_chunk_ids.get(doc_id, [])) for doc_id in guard_doc_ids),
            "debug": guard_debug,
        }
        return self._finish_guarded_rows(rows, selected, plan, guard_doc_ids)

    def _deep_role_confident(self, confidence: dict[str, Any]) -> bool:
        reason = str(confidence.get("reason") or "")
        if "single_candidate" in reason:
            return True
        margin = confidence.get("margin")
        ratio = confidence.get("ratio")
        try:
            if margin is not None and float(margin) >= self.min_deep_margin:
                return True
        except (TypeError, ValueError):
            pass
        try:
            if ratio is not None and float(ratio) >= self.min_deep_ratio:
                return True
        except (TypeError, ValueError):
            pass
        return False

    @staticmethod
    def _normalized_doc_ranking(raw_ranking: list[Any]) -> list[tuple[str, float]]:
        ranking: list[tuple[str, float]] = []
        for item in raw_ranking:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    ranking.append((str(item[0]), float(item[1])))
                except (TypeError, ValueError):
                    continue
        return ranking
