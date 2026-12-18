from __future__ import annotations

import argparse
import json
import re
import sys
import time
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from .retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse
    from .provider_guard import configure_gemini_flash_provider, require_paid_api_allowed
except ImportError:  # pragma: no cover
    from eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse
    from provider_guard import configure_gemini_flash_provider, require_paid_api_allowed


def add_pageindex_ref() -> None:
    ref = Path("REF/PageIndex").resolve()
    if str(ref) not in sys.path:
        sys.path.insert(0, str(ref))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def text_hash(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="ignore")).hexdigest()


def parse_json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    try:
        payload = json.loads(str(value))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


class OfficialPageIndexOpenSourceRetriever:
    """Adapter around the public PageIndex tree/page-content API.

    This uses the official open-source PageIndexClient document format and
    retrieval helpers, but replaces the runtime OpenAI Agents tool-calling loop
    with deterministic node ranking so the output can be scored in our
    retriever-only harness. It is therefore an official-code adapter, not the
    PageIndex cloud service or Mafin2.5 production pipeline.
    """

    def __init__(
        self,
        artifacts_dir: Path,
        workspace: Path,
        node_budget: int = 6,
        page_window: int = 1,
    ):
        add_pageindex_ref()
        from pageindex import PageIndexClient

        self.artifacts_dir = artifacts_dir
        self.workspace = workspace
        self.client = PageIndexClient(workspace=workspace)
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.node_budget = node_budget
        self.page_window = page_window
        self.doc_id_by_name = self._map_client_docs_to_artifact_docs()
        self.nodes = self._load_client_nodes()
        self.node_ids = [node["node_key"] for node in self.nodes]
        self.node_texts = [node["node_text"] for node in self.nodes]
        self.node_bm25 = BM25Index(self.node_ids, self.node_texts)
        self.node_tfidf = TfidfIndex(self.node_ids, self.node_texts)
        self.node_records = {node["node_key"]: node for node in self.nodes}

    def retrieve(self, question: str, top_k: int = 10) -> list[dict[str, Any]]:
        pool = min(len(self.node_ids), max(30, self.node_budget * 8, top_k * 8))
        node_ranking = rrf_fuse([self.node_tfidf.search(question, pool), self.node_bm25.search(question, pool)])
        selected_nodes = [self.node_records[node_id] for node_id, _score in node_ranking[: self.node_budget]]
        candidates = self._candidate_chunks(selected_nodes)
        if candidates.empty:
            candidates = self.chunks.copy()
        ids = candidates["chunk_id"].tolist()
        texts = candidates["text"].fillna("").tolist()
        chunk_pool = min(len(ids), max(60, top_k * 8))
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, chunk_pool),
                BM25Index(ids, texts).search(question, chunk_pool),
                self._page_prior(selected_nodes, candidates, chunk_pool),
            ]
        )[:top_k]
        rows = attach_chunks(ranking, make_chunk_map(candidates))
        plan = {
            "planner_mode": "official_pageindex_open_source_adapter",
            "baseline_note": (
                "Uses official PageIndexClient workspace/document tree API with deterministic "
                "node ranking; not PageIndex cloud/Mafin production agent."
            ),
            "workspace": str(self.workspace),
            "node_budget": self.node_budget,
            "selected_nodes": selected_nodes,
            "node_candidate_count": len(self.nodes),
            "candidate_count": len(candidates),
            "estimated_tool_calls": 3 + len(selected_nodes) + len(rows),
            "structure_read_calls": len(set(node["client_doc_id"] for node in selected_nodes)),
            "page_read_calls": len(selected_nodes),
            "chunk_read_calls": len(rows),
        }
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.nodes) + len(candidates))
            row["fallback_k"] = 0
            row["query_plan"] = plan
        return rows

    def _map_client_docs_to_artifact_docs(self) -> dict[str, str]:
        manifest_mapping = self._map_docs_from_manifest()
        if len(manifest_mapping) == len(self.client.documents):
            return manifest_mapping

        artifact_rows = self.documents.to_dict(orient="records")
        artifact_by_key: dict[str, str] = {}
        artifact_page_counts: dict[int, list[str]] = {}

        def add_artifact_key(value: Any, doc_id: str) -> None:
            text = str(value or "").strip()
            if not text:
                return
            path = Path(text)
            for key in {
                text.lower(),
                path.name.lower(),
                path.stem.lower(),
                normalize_key(text),
                normalize_key(path.name),
                normalize_key(path.stem),
            }:
                if key:
                    artifact_by_key[key] = doc_id

        for row in artifact_rows:
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            metadata = parse_json_dict(row.get("metadata"))
            source_pointer = metadata.get("source_pointer") if isinstance(metadata.get("source_pointer"), dict) else {}
            for value in [
                row.get("doc_id"),
                row.get("filename"),
                row.get("path"),
                row.get("source_uri"),
                row.get("raw_source_path"),
                row.get("source_sha256"),
                source_pointer.get("raw_source_path"),
                source_pointer.get("source_sha256"),
            ]:
                add_artifact_key(value, doc_id)
            page_count = safe_int(row.get("page_count"), 0)
            if page_count:
                artifact_page_counts.setdefault(page_count, []).append(doc_id)

        mapping: dict[str, str] = {}
        mapping.update(manifest_mapping)
        for client_doc_id, doc in self.client.documents.items():
            if client_doc_id in mapping:
                continue
            client_values = [
                client_doc_id,
                doc.get("doc_name"),
                doc.get("path"),
                Path(str(doc.get("path") or "")).name,
                Path(str(doc.get("path") or "")).stem,
            ]
            artifact_doc_id = ""
            for value in client_values:
                text = str(value or "").strip()
                if not text:
                    continue
                path = Path(text)
                for key in [
                    text.lower(),
                    path.name.lower(),
                    path.stem.lower(),
                    normalize_key(text),
                    normalize_key(path.name),
                    normalize_key(path.stem),
                ]:
                    artifact_doc_id = artifact_by_key.get(key, "")
                    if artifact_doc_id:
                        break
                if artifact_doc_id:
                    break
            if not artifact_doc_id:
                page_count = safe_int(doc.get("page_count"), 0)
                page_matches = artifact_page_counts.get(page_count, [])
                if len(page_matches) == 1 and page_matches[0] not in mapping.values():
                    artifact_doc_id = page_matches[0]
            if not artifact_doc_id and len(self.client.documents) == 1 and len(artifact_rows) == 1:
                artifact_doc_id = str(artifact_rows[0].get("doc_id") or "")
            if artifact_doc_id:
                mapping[client_doc_id] = artifact_doc_id
        return mapping

    def _map_docs_from_manifest(self) -> dict[str, str]:
        manifest_path = self.workspace / "full_selfhosted_index_manifest.json"
        if not manifest_path.exists():
            return {}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        artifact_doc_ids = set(self.documents["doc_id"].astype(str).tolist())
        mapping: dict[str, str] = {}
        for row in manifest.get("indexed") or []:
            if not isinstance(row, dict):
                continue
            client_doc_id = str(row.get("pageindex_doc_id") or "")
            artifact_doc_id = str(row.get("input_doc_id") or "")
            if client_doc_id and artifact_doc_id in artifact_doc_ids:
                mapping[client_doc_id] = artifact_doc_id
        return mapping

    def _load_client_nodes(self) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        for client_doc_id, artifact_doc_id in self.doc_id_by_name.items():
            doc_meta = json.loads(self.client.get_document(client_doc_id))
            structure = json.loads(self.client.get_document_structure(client_doc_id))
            nodes.extend(self._walk_nodes(client_doc_id, artifact_doc_id, doc_meta, structure))
        return nodes

    def _walk_nodes(
        self,
        client_doc_id: str,
        artifact_doc_id: str,
        doc_meta: dict[str, Any],
        structure: Any,
        parents: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        if isinstance(structure, dict):
            iterable = [structure]
        elif isinstance(structure, list):
            iterable = structure
        else:
            return []
        rows: list[dict[str, Any]] = []
        for index, node in enumerate(iterable):
            if not isinstance(node, dict):
                continue
            title = str(node.get("title") or "")
            path = " / ".join((*parents, title))
            start_page = safe_int(node.get("start_index") or node.get("physical_index") or node.get("line_num"), 1)
            end_page = safe_int(node.get("end_index"), start_page)
            text = " ".join(
                part
                for part in [
                    str(doc_meta.get("doc_name") or ""),
                    str(doc_meta.get("doc_description") or ""),
                    path,
                    str(node.get("summary") or ""),
                ]
                if part
            )
            node_id = str(node.get("node_id") or index)
            rows.append(
                {
                    "node_key": f"{client_doc_id}:{node_id}:{start_page}-{end_page}:{len(rows)}",
                    "client_doc_id": client_doc_id,
                    "doc_id": artifact_doc_id,
                    "node_id": node_id,
                    "title": title,
                    "path": path,
                    "start_page": start_page,
                    "end_page": max(start_page, end_page),
                    "node_text": text,
                }
            )
            rows.extend(
                self._walk_nodes(
                    client_doc_id,
                    artifact_doc_id,
                    doc_meta,
                    node.get("nodes") or [],
                    parents=(*parents, title),
                )
            )
        return rows

    def _candidate_chunks(self, selected_nodes: list[dict[str, Any]]) -> pd.DataFrame:
        if not selected_nodes:
            return self.chunks.iloc[0:0].copy()
        mask = None
        for node in selected_nodes:
            doc_id = str(node.get("doc_id") or "")
            start = int(node.get("selected_start_page") or node.get("start_page") or 1)
            end = int(node.get("selected_end_page") or node.get("end_page") or start)
            start = max(1, start - self.page_window)
            end = end + self.page_window
            node_mask = (
                (self.chunks["doc_id"].astype(str) == doc_id)
                & (self.chunks["page_start"].fillna(0).astype(int) <= end)
                & (self.chunks["page_end"].fillna(self.chunks["page_start"]).astype(int) >= start)
            )
            mask = node_mask if mask is None else (mask | node_mask)
        if mask is None:
            return self.chunks.iloc[0:0].copy()
        return self.chunks[mask].copy().reset_index(drop=True)

    @staticmethod
    def _page_prior(selected_nodes: list[dict[str, Any]], candidates: pd.DataFrame, top_k: int) -> list[tuple[str, float]]:
        scores: list[tuple[str, float]] = []
        for row in candidates.to_dict(orient="records"):
            doc_id = str(row.get("doc_id") or "")
            page = safe_int(row.get("page_start"), 0)
            best = 9999
            for node in selected_nodes:
                if str(node.get("doc_id") or "") != doc_id:
                    continue
                start = int(node.get("selected_start_page") or node.get("start_page") or 0)
                end = int(node.get("selected_end_page") or node.get("end_page") or start)
                best = min(best, 0 if start <= page <= end else min(abs(page - start), abs(page - end)))
            if best < 9999:
                scores.append((str(row.get("chunk_id")), 1.0 / (1 + best)))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class PageIndexLLMTreeSearchRetriever(OfficialPageIndexOpenSourceRetriever):
    """LLM tree-search over the official PageIndex structure.

    This mirrors the PageIndex cookbook flow more closely than the deterministic
    adapter: show the model document/node structure, ask it to select relevant
    nodes/pages, then read those pages and score the retrieved evidence in the
    same local harness.
    """

    def __init__(
        self,
        artifacts_dir: Path,
        workspace: Path,
        *,
        model: str,
        cache_path: Path,
        node_budget: int = 8,
        page_window: int = 1,
        max_structure_chars: int = 18000,
        use_page_content: bool = False,
    ):
        super().__init__(artifacts_dir, workspace, node_budget=node_budget, page_window=page_window)
        from litellm import completion

        self.model = model
        self.completion = completion
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = self._load_cache()
        self.max_structure_chars = max_structure_chars
        self.use_page_content = use_page_content
        self.doc_cards = self._make_doc_cards()
        self.structure_prompt = self._make_structure_prompt()

    def retrieve(self, question: str, top_k: int = 10) -> list[dict[str, Any]]:
        started = time.perf_counter()
        selection = self._select_nodes(question)
        selected_nodes = self._nodes_from_selection(selection)
        if not selected_nodes:
            selected_nodes = self._lexical_fallback_nodes(question)
        candidates = self._page_content_candidates(selected_nodes) if self.use_page_content else self._candidate_chunks(selected_nodes)
        if candidates.empty:
            candidates = self.chunks.copy()
        ids = candidates["chunk_id"].astype(str).tolist()
        texts = candidates["text"].fillna("").astype(str).tolist()
        chunk_pool = min(len(ids), max(60, top_k * 8))
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, chunk_pool),
                BM25Index(ids, texts).search(question, chunk_pool),
                self._page_prior(selected_nodes, candidates, chunk_pool),
            ]
        )[:top_k]
        rows = attach_chunks(ranking, make_chunk_map(candidates))
        prompt_tokens = self._rough_tokens(self.structure_prompt) + self._rough_tokens(question)
        plan = {
            "planner_mode": "pageindex_llm_tree_search",
            "baseline_note": (
                "Uses official PageIndexClient index plus Gemini Flash to select nodes/pages "
                "from the PageIndex structure before page-content retrieval."
            ),
            "workspace": str(self.workspace),
            "model": self.model,
            "node_budget": self.node_budget,
            "selected_nodes": selected_nodes,
            "llm_selection": selection,
            "node_candidate_count": len(self.nodes),
            "candidate_count": len(candidates),
            "estimated_tool_calls": 2 + len(selected_nodes) + len(rows),
            "structure_read_calls": len(self.doc_id_by_name),
            "page_read_calls": len(selected_nodes),
            "chunk_read_calls": len(rows),
            "use_page_content": self.use_page_content,
            "tool_tokens_read": prompt_tokens + sum(len(str(row.get("text") or "").split()) for row in rows),
            "llm_tree_search_elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.nodes) + len(candidates))
            row["fallback_k"] = 0
            row["query_plan"] = plan
        return rows

    def _page_content_candidates(self, selected_nodes: list[dict[str, Any]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        artifact_meta = {str(row.get("doc_id") or ""): row for row in self.documents.to_dict(orient="records")}
        for node in selected_nodes:
            client_doc_id = str(node.get("client_doc_id") or "")
            doc_id = str(node.get("doc_id") or "")
            start = int(node.get("selected_start_page") or node.get("start_page") or 1)
            end = int(node.get("selected_end_page") or node.get("end_page") or start)
            start = max(1, start - self.page_window)
            end = end + self.page_window
            page_json = self.client.get_page_content(client_doc_id, f"{start}-{end}")
            try:
                pages = json.loads(page_json)
            except Exception:
                pages = []
            if not isinstance(pages, list):
                continue
            meta = artifact_meta.get(doc_id, {})
            base_path = str(meta.get("path") or meta.get("filename") or client_doc_id)
            for page in pages:
                if not isinstance(page, dict):
                    continue
                page_num = safe_int(page.get("page"), 0)
                content = str(page.get("content") or "")
                if not page_num or not content.strip():
                    continue
                key = (doc_id, page_num)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "chunk_id": f"pageindex:{client_doc_id}:page:{page_num}",
                        "doc_id": doc_id,
                        "section_id": "",
                        "path": f"{base_path}/Page {page_num}",
                        "page_start": page_num,
                        "page_end": page_num,
                        "chunk_index": page_num,
                        "text": content,
                        "source_id": meta.get("source_id"),
                        "source_sha256": meta.get("source_sha256"),
                        "raw_source_path": meta.get("raw_source_path"),
                        "metadata": json.dumps(
                            {
                                "source": "pageindex_get_page_content",
                                "client_doc_id": client_doc_id,
                                "selected_node_id": node.get("node_id"),
                                "selected_pages": node.get("selected_pages"),
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def _make_doc_cards(self) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        for client_doc_id, artifact_doc_id in self.doc_id_by_name.items():
            meta = json.loads(self.client.get_document(client_doc_id))
            cards.append(
                {
                    "client_doc_id": client_doc_id,
                    "artifact_doc_id": artifact_doc_id,
                    "doc_name": meta.get("doc_name"),
                    "doc_description": meta.get("doc_description"),
                    "page_count": meta.get("page_count"),
                }
            )
        return cards

    def _make_structure_prompt(self) -> str:
        doc_lines = ["DOCUMENTS:"]
        for card in self.doc_cards:
            doc_lines.append(
                f"- client_doc_id={card['client_doc_id']} artifact_doc_id={card['artifact_doc_id']} "
                f"pages={card.get('page_count')} name={card.get('doc_name')} desc={card.get('doc_description')}"
            )
        node_lines = ["NODES:"]
        for node in self.nodes:
            line = (
                f"- client_doc_id={node['client_doc_id']} artifact_doc_id={node['doc_id']} "
                f"node_id={node['node_id']} pages={node['start_page']}-{node['end_page']} "
                f"title={node['path']} summary={node['node_text']}"
            )
            node_lines.append(line)
        text = "\n".join(doc_lines + node_lines)
        if len(text) > self.max_structure_chars:
            text = text[: self.max_structure_chars] + "\n...[truncated]"
        return text

    def _select_nodes(self, question: str) -> dict[str, Any]:
        key = text_hash(json.dumps({"model": self.model, "question": question, "structure": self.structure_prompt}, sort_keys=True))
        if key in self.cache:
            return self.cache[key]
        prompt = (
            "You are performing PageIndex-style retrieval. Read the document tree, "
            "select the nodes/pages most likely to contain direct evidence for the query. "
            "Return only JSON with this schema: "
            "{\"selections\":[{\"client_doc_id\":\"...\",\"node_id\":\"...\",\"pages\":\"2-4\",\"reason\":\"...\"}],"
            "\"reasoning\":\"short\"}. Select at most "
            f"{self.node_budget} nodes. Prefer precise pages over broad ranges.\n\n"
            f"{self.structure_prompt}\n\nQUERY:\n{question}"
        )
        last_error: Exception | None = None
        response_text = ""
        for attempt in range(6):
            try:
                response = self.completion(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=900,
                )
                response_text = response.choices[0].message.content or ""
                break
            except Exception as exc:
                last_error = exc
                if attempt == 5:
                    raise
                time.sleep(min(60.0, 2.0 * (2**attempt)))
        payload = extract_json_object(response_text)
        if not payload:
            payload = {"selections": [], "reasoning": f"parse_failed: {type(last_error).__name__ if last_error else 'invalid_json'}"}
        payload["_raw_response_preview"] = response_text[:1000]
        self.cache[key] = payload
        self._save_cache()
        return payload

    def _nodes_from_selection(self, selection: dict[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        selections = selection.get("selections") if isinstance(selection, dict) else []
        if not isinstance(selections, list):
            return rows
        for item in selections[: self.node_budget]:
            if not isinstance(item, dict):
                continue
            client_doc_id = str(item.get("client_doc_id") or "")
            node_id = str(item.get("node_id") or "")
            pages = str(item.get("pages") or "")
            matched = [
                node
                for node in self.nodes
                if (not client_doc_id or node["client_doc_id"] == client_doc_id)
                and (not node_id or node["node_id"] == node_id)
            ]
            if not matched and client_doc_id and pages:
                page_start, page_end = self._parse_page_range(pages)
                matched = [
                    node
                    for node in self.nodes
                    if node["client_doc_id"] == client_doc_id
                    and int(node["start_page"]) <= page_end
                    and int(node["end_page"]) >= page_start
                ]
            for node in matched[:2]:
                key = node["node_key"]
                if key in seen:
                    continue
                enriched = dict(node)
                enriched["llm_reason"] = item.get("reason")
                if pages:
                    page_start, page_end = self._parse_page_range(pages)
                    enriched["selected_pages"] = pages
                    enriched["selected_start_page"] = page_start
                    enriched["selected_end_page"] = page_end
                rows.append(enriched)
                seen.add(key)
                if len(rows) >= self.node_budget:
                    return rows
        return rows

    def _lexical_fallback_nodes(self, question: str) -> list[dict[str, Any]]:
        pool = min(len(self.node_ids), max(30, self.node_budget * 8))
        ranking = rrf_fuse([self.node_tfidf.search(question, pool), self.node_bm25.search(question, pool)])
        return [self.node_records[node_id] for node_id, _score in ranking[: self.node_budget]]

    @staticmethod
    def _parse_page_range(pages: str) -> tuple[int, int]:
        nums = [int(x) for x in re.findall(r"\d+", str(pages))]
        if not nums:
            return 1, 1
        return min(nums), max(nums)

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.cache_path)

    @staticmethod
    def _rough_tokens(text: str) -> int:
        return max(1, len(str(text or "").split()))


def safe_int(value: Any, default: int) -> int:
    try:
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def evaluate_rows(questions: list[dict[str, Any]], retriever: Any, method: str, top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question_row in questions:
        started = time.perf_counter()
        retrieved = retriever.retrieve(str(question_row["question"]), top_k=top_k)
        latency_ms = int((time.perf_counter() - started) * 1000)
        group_results = evaluate_evidence_groups(retrieved, question_row.get("evidence_groups") or [])
        query_plan = retrieved[0].get("query_plan") if retrieved else None
        metric = {
            "question_id": question_row.get("id"),
            "method": method,
            "question": question_row.get("question"),
            "query_type": question_row.get("query_type"),
            "hit": bool(group_results["all_groups_hit"]),
            "hit_rank": None,
            "recall_at_k": 1 if group_results["all_groups_hit"] else 0,
            "mrr": group_results.get("group_mrr", 0.0),
            "context_precision": group_results.get("group_context_precision", 0.0),
            "hit_count": group_results["groups_hit"],
            "packed_context_hit": False,
            "evidence_group_count": group_results["group_count"],
            "evidence_groups_hit": group_results["groups_hit"],
            "group_recall_at_k": group_results["group_recall"],
            "all_groups_hit": group_results["all_groups_hit"],
            "latency_ms": latency_ms,
            "retrieved_count": len(retrieved),
            "candidate_count": retrieved[0].get("candidate_count") if retrieved else 0,
            "scoped_candidate_count": retrieved[0].get("scoped_candidate_count") if retrieved else 0,
            "fallback_candidate_count": retrieved[0].get("fallback_candidate_count") if retrieved else 0,
            "search_candidate_count": retrieved[0].get("search_candidate_count") if retrieved else 0,
            "fallback_k": retrieved[0].get("fallback_k") if retrieved else 0,
            "query_plan": query_plan,
            **retrieval_cost_metrics(
                method,
                retrieved,
                question_row.get("evidence_terms") or [],
                question_row.get("evidence_mode", "any"),
                question_row.get("evidence_groups") or [],
                query_plan,
                group_results.get("evidence_chunk_ids", set()),
            ),
        }
        detail = {
            **metric,
            "evidence_groups": question_row.get("evidence_groups") or [],
            "group_details": group_results["details"],
            "retrieved": [
                {
                    "rank": row.get("rank"),
                    "score": row.get("score"),
                    "chunk_id": row.get("chunk_id"),
                    "doc_id": row.get("doc_id"),
                    "path": row.get("path"),
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "text_preview": (row.get("text") or "")[:600],
                }
                for row in retrieved
            ],
        }
        metrics.append(metric)
        details.append(detail)
    return metrics, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate official open-source PageIndex adapter on a same-corpus subset.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--node-budget", type=int, default=6)
    parser.add_argument("--page-window", type=int, default=1)
    parser.add_argument("--mode", choices=["adapter", "llm_tree_search"], default="adapter")
    parser.add_argument("--model", type=str, default=None, help="Gemini Flash/Flash-Lite model for LLM tree search.")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument(
        "--use-page-content",
        action="store_true",
        help="Score PageIndex LLM tree-search on PageIndexClient.get_page_content() page text instead of artifact chunks.",
    )
    parser.add_argument("--allow-paid-api", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = read_jsonl(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    if args.mode == "llm_tree_search":
        require_paid_api_allowed("PageIndex LLM tree-search retrieval", args.allow_paid_api)
        model = configure_gemini_flash_provider(args.model, require_key=True)
        retriever = PageIndexLLMTreeSearchRetriever(
            args.artifacts_dir,
            args.workspace,
            model=model,
            cache_path=args.cache_path or args.out_dir / "llm_tree_search_cache.json",
            node_budget=args.node_budget,
            page_window=args.page_window,
            use_page_content=args.use_page_content,
        )
        method = "official_pageindex_llm_tree_search"
    else:
        model = None
        retriever = OfficialPageIndexOpenSourceRetriever(
            args.artifacts_dir,
            args.workspace,
            node_budget=args.node_budget,
            page_window=args.page_window,
        )
        method = "official_pageindex_open_source_adapter"
    metrics, details = evaluate_rows(questions, retriever, method, args.top_k)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    attach_locality_metrics(metrics, details, temporal_window=5, spatial_page_window=2)
    write_csv(args.out_dir / "retrieval_metrics.csv", metrics)
    summarize(metrics).to_csv(args.out_dir / "retrieval_summary.csv", index=False)
    write_jsonl(args.out_dir / "retrieved_contexts.jsonl", details)
    manifest = {
        "method": method,
        "artifacts_dir": str(args.artifacts_dir),
        "workspace": str(args.workspace),
        "questions": str(args.questions),
        "limit": args.limit,
        "top_k": args.top_k,
        "node_budget": args.node_budget,
        "page_window": args.page_window,
        "mode": args.mode,
        "model": model,
        "use_page_content": args.use_page_content,
        "note": (
            "Official PageIndex open-source tree/page-content API with Gemini Flash LLM tree-search."
            if args.mode == "llm_tree_search"
            else "Official PageIndex open-source tree/page-content API with deterministic retriever-only adapter."
        ),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print((args.out_dir / "retrieval_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
