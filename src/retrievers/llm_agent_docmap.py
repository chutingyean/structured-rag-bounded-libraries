from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import request

import pandas as pd

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from ..chunking import normalize_ws, tokenize
    from .common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, tokenize
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, parse_metadata, rrf_fuse


SYSTEM_PROMPT = """You are a retrieval agent. Your job is to find evidence chunks, not answer the user.

You can use these JSON actions:
{"action":"keyword_search","query":"...","doc_ids":["optional_doc_id"],"k":5}
{"action":"semantic_search","query":"...","doc_ids":["optional_doc_id"],"k":5}
{"action":"read_chunk","chunk_id":"..."}
{"action":"stop","evidence_chunk_ids":["chunk_id_1","chunk_id_2"]}

Rules:
- Return exactly one strict JSON object per turn.
- First choose likely documents from the catalog.
- Use keyword_search for exact names, numbers, years, table labels, or quoted phrases.
- Use semantic_search for conceptual wording.
- Use read_chunk before stop whenever possible.
- For multi-document questions, include evidence from each relevant document.
- Do not invent chunk ids.
- Stop as soon as you have enough evidence chunk ids.
"""


class LLMAgentDocmapRetriever:
    """True LLM agent baseline over a compact document map and local tools.

    The LLM decides which local search/read tools to call. The benchmark still
    evaluates retrieval only: the returned items are evidence chunks, not final
    answers.
    """

    name = "llm_agent_docmap"

    def __init__(
        self,
        artifacts_dir: Path,
        concept_hints_path: Path | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_steps: int = 6,
        max_reads: int = 6,
        search_k: int = 5,
        cache_path: Path | None = None,
    ):
        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.max_steps = max(1, int(max_steps))
        self.max_reads = max(1, int(max_reads))
        self.search_k = max(1, int(search_k))
        max_catalog_chars_value = os.environ.get("LLM_AGENT_MAX_CATALOG_CHARS") or self._config_value("MAX_CATALOG_CHARS")
        self.max_catalog_chars = safe_nonnegative_int(max_catalog_chars_value, 0)
        self.model = model or os.environ.get("LLM_AGENT_MODEL") or self._config_value("MODEL") or "gpt-4.1-mini"
        self.base_url = (
            base_url
            or os.environ.get("LLM_AGENT_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or self._config_value("BASE_URL")
            or "https://api.openai.com/v1"
        )
        self.api_key = (
            api_key
            or os.environ.get("LLM_AGENT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or self._config_value("API_KEY")
            or ""
        )
        self.cache_path = cache_path or artifacts_dir / "llm_agent_docmap_cache.json"
        self.cache = self._load_cache(self.cache_path)
        self.doc_catalog = self._build_doc_catalog(concept_hints_path)
        self.doc_map_text = self._doc_map_text()
        self.doc_map_hash = sha256_text(self.doc_map_text)
        self.all_ids = [str(item) for item in self.chunks["chunk_id"].tolist()]
        self.all_texts = self.chunks["text"].fillna("").tolist()
        self.all_bm25 = BM25Index(self.all_ids, self.all_texts)
        self.all_tfidf = TfidfIndex(self.all_ids, self.all_texts)
        self.doc_indexes: dict[str, dict[str, Any]] = {}
        for doc_id, doc_df in self.chunks.groupby("doc_id", sort=False):
            ids = [str(item) for item in doc_df["chunk_id"].tolist()]
            texts = doc_df["text"].fillna("").tolist()
            self.doc_indexes[str(doc_id)] = {
                "ids": ids,
                "texts": texts,
                "bm25": BM25Index(ids, texts),
                "tfidf": TfidfIndex(ids, texts),
                "df": doc_df.copy(),
            }

    @staticmethod
    def _config_value(name: str) -> str | None:
        if local_config is None:
            return None
        value = getattr(local_config, name, None)
        return str(value) if value else None

    def retrieve(self, question: str, top_k: int = 10, **_: Any) -> list[dict[str, Any]]:
        started = time.perf_counter()
        cache_key = self._cache_key(question, top_k)
        cached = self.cache.get(cache_key)
        if cached:
            rows = self._rows_from_cached(cached, top_k)
            for row in rows:
                row["query_plan"]["cache_hit"] = True
            return rows

        if not self.api_key:
            return self._error_rows(question, top_k, "missing_api_key")

        transcript: list[dict[str, Any]] = []
        read_chunk_ids: list[str] = []
        search_result_ids: list[str] = []
        searched_chunk_ids: set[str] = set()
        tool_calls: list[dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        error: str | None = None
        stopped_ids: list[str] = []

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._initial_user_prompt(question, top_k),
            },
        ]

        for step in range(1, self.max_steps + 1):
            try:
                content, usage, latency_ms = self._chat(messages)
            except Exception as exc:  # pragma: no cover - network/provider variability
                error = f"provider_error:{type(exc).__name__}"
                break
            total_prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            action = parse_action(content)
            transcript.append({"step": step, "model_action": action, "raw": content[:1000]})
            tool_name = str(action.get("action") or "").strip().lower()

            if tool_name == "stop":
                stopped_ids = [
                    str(chunk_id)
                    for chunk_id in action.get("evidence_chunk_ids", [])
                    if str(chunk_id) in self.chunk_map
                ]
                tool_calls.append({"tool": "stop", "args": action, "latency_ms": latency_ms})
                break

            observation = self._run_tool(action, read_chunk_ids, search_result_ids, searched_chunk_ids)
            tool_calls.append(
                {
                    "tool": tool_name or "invalid",
                    "args": scrub_tool_args(action),
                    "latency_ms": latency_ms,
                    "observation_preview": observation[:800],
                }
            )
            messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
            messages.append({"role": "user", "content": f"OBSERVATION:\n{observation}\n\nNext JSON action:"})
            if len(read_chunk_ids) >= self.max_reads and not stopped_ids:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Read budget reached. Return stop with the best evidence_chunk_ids from chunks already read."
                        ),
                    }
                )

        selected_ids = self._final_chunk_ids(stopped_ids, read_chunk_ids, search_result_ids, question, top_k)
        ranking = [(chunk_id, float(len(selected_ids) - idx)) for idx, chunk_id in enumerate(selected_ids)]
        rows = attach_chunks(ranking, self.chunk_map)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        query_plan = {
            "planner_mode": "llm_agent_docmap",
            "model": self.model,
            "base_url_host": host_only(self.base_url),
            "top_k": top_k,
            "max_steps": self.max_steps,
            "max_reads": self.max_reads,
            "search_k": self.search_k,
            "doc_ids": self._planned_doc_ids(tool_calls, rows),
            "catalog_candidate_count": int(len(self.doc_catalog)),
            "catalog_tokens_read": len(tokenize(self.doc_map_text)),
            "tool_calls": tool_calls,
            "estimated_tool_calls": len(tool_calls),
            "chunk_read_count": len(read_chunk_ids),
            "search_result_chunk_count": len(set(search_result_ids)),
            "searched_chunk_count": len(searched_chunk_ids),
            "search_candidate_count": int(len(self.doc_catalog) + len(searched_chunk_ids)),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "tool_tokens_read": self._tool_tokens_read(read_chunk_ids, search_result_ids),
            "latency_ms_internal": elapsed_ms,
            "transcript": transcript,
            "error": error,
            "cache_hit": False,
            "question": question,
        }
        for row in rows:
            row["candidate_count"] = len(searched_chunk_ids)
            row["scoped_candidate_count"] = len(searched_chunk_ids)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = query_plan["search_candidate_count"]
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
            row["query_plan"] = query_plan

        self.cache[cache_key] = {
            "chunk_ids": selected_ids,
            "query_plan": query_plan,
        }
        self._save_cache()
        return rows

    def _run_tool(
        self,
        action: dict[str, Any],
        read_chunk_ids: list[str],
        search_result_ids: list[str],
        searched_chunk_ids: set[str],
    ) -> str:
        tool_name = str(action.get("action") or "").strip().lower()
        if tool_name in {"keyword_search", "semantic_search"}:
            query = str(action.get("query") or "").strip()
            doc_ids = normalize_doc_ids(action.get("doc_ids"))
            k = safe_int(action.get("k"), self.search_k)
            results, candidate_ids = self._search(tool_name, query, doc_ids, k)
            searched_chunk_ids.update(candidate_ids)
            search_result_ids.extend(chunk_id for chunk_id, _score in results)
            return json.dumps(
                [
                    self._search_result_payload(chunk_id, score)
                    for chunk_id, score in results
                ],
                ensure_ascii=False,
            )
        if tool_name == "read_chunk":
            chunk_id = str(action.get("chunk_id") or "")
            if chunk_id not in self.chunk_map:
                return json.dumps({"error": "unknown_chunk_id", "chunk_id": chunk_id})
            if chunk_id not in read_chunk_ids:
                read_chunk_ids.append(chunk_id)
            row = self.chunk_map[chunk_id]
            return json.dumps(
                {
                    "chunk_id": chunk_id,
                    "doc_id": row.get("doc_id"),
                    "path": row.get("path"),
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "text": str(row.get("text") or "")[:2400],
                },
                ensure_ascii=False,
            )
        return json.dumps({"error": "invalid_action", "allowed_actions": ["keyword_search", "semantic_search", "read_chunk", "stop"]})

    def _search(
        self,
        tool_name: str,
        query: str,
        doc_ids: list[str],
        k: int,
    ) -> tuple[list[tuple[str, float]], list[str]]:
        doc_ids = [doc_id for doc_id in doc_ids if doc_id in self.doc_indexes]
        if doc_ids:
            rankings = []
            candidate_ids: list[str] = []
            for doc_id in doc_ids:
                index = self.doc_indexes[doc_id]
                candidate_ids.extend(index["ids"])
                if tool_name == "keyword_search":
                    rankings.append(index["bm25"].search(query, max(k, self.search_k)))
                else:
                    rankings.append(index["tfidf"].search(query, max(k, self.search_k)))
            return rrf_fuse(rankings)[:k], candidate_ids
        if tool_name == "keyword_search":
            return self.all_bm25.search(query, k), self.all_ids
        return self.all_tfidf.search(query, k), self.all_ids

    def _search_result_payload(self, chunk_id: str, score: float) -> dict[str, Any]:
        row = self.chunk_map.get(chunk_id) or {}
        text = str(row.get("text") or "")
        return {
            "chunk_id": chunk_id,
            "score": round(float(score), 6),
            "doc_id": row.get("doc_id"),
            "path": row.get("path"),
            "page_start": row.get("page_start"),
            "page_end": row.get("page_end"),
            "snippet": text[:700],
        }

    def _chat(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any], int]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        started = time.perf_counter()
        with request.urlopen(req, timeout=180) as resp:
            response = json.loads(resp.read().decode("utf-8"))
        latency_ms = int((time.perf_counter() - started) * 1000)
        content = response["choices"][0]["message"]["content"]
        return content, response.get("usage", {}), latency_ms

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
                parts.extend(flatten_values(structured_catalog[alias]))
            else:
                parts.extend(flat_hints.get(alias, []))
                doc_sections = self.sections[self.sections["doc_id"] == doc_id].head(4)
                parts.extend(str(item) for item in doc_sections["summary"].fillna("").tolist())
            rows.append({"doc_id": doc_id, "alias": alias, "catalog_text": normalize_ws(" ".join(parts))[:1600]})
        return pd.DataFrame(rows)

    def _doc_map_text(self) -> str:
        records = []
        for row in self.doc_catalog.to_dict(orient="records"):
            records.append(
                {
                    "doc_id": row["doc_id"],
                    "alias": row["alias"],
                    "description": row["catalog_text"],
                }
            )
        text = json.dumps(records, ensure_ascii=False, indent=2)
        if self.max_catalog_chars and len(text) > self.max_catalog_chars:
            return text[: self.max_catalog_chars] + "\n... catalog truncated by LLM_AGENT_MAX_CATALOG_CHARS ..."
        return text

    def _initial_user_prompt(self, question: str, top_k: int) -> str:
        return f"""Question:
{question}

Return up to {top_k} evidence chunk ids.

Compact document map:
{self.doc_map_text}

Start with one JSON action."""

    def _final_chunk_ids(
        self,
        stopped_ids: list[str],
        read_chunk_ids: list[str],
        search_result_ids: list[str],
        question: str,
        top_k: int,
    ) -> list[str]:
        selected: list[str] = []
        for chunk_id in [*stopped_ids, *read_chunk_ids, *search_result_ids]:
            if chunk_id in self.chunk_map and chunk_id not in selected:
                selected.append(chunk_id)
            if len(selected) >= top_k:
                return selected
        if len(selected) < top_k:
            fallback = rrf_fuse(
                [
                    self.all_bm25.search(question, max(top_k * 3, 20)),
                    self.all_tfidf.search(question, max(top_k * 3, 20)),
                ]
            )
            for chunk_id, _score in fallback:
                if chunk_id not in selected:
                    selected.append(chunk_id)
                if len(selected) >= top_k:
                    break
        return selected[:top_k]

    def _tool_tokens_read(self, read_chunk_ids: list[str], search_result_ids: list[str]) -> int:
        catalog_tokens = len(tokenize(self.doc_map_text))
        search_tokens = sum(
            min(80, len(tokenize(str(self.chunk_map.get(chunk_id, {}).get("text") or ""))))
            for chunk_id in set(search_result_ids)
        )
        read_tokens = sum(
            len(tokenize(str(self.chunk_map.get(chunk_id, {}).get("text") or "")))
            for chunk_id in set(read_chunk_ids)
        )
        return catalog_tokens + search_tokens + read_tokens

    def _planned_doc_ids(self, tool_calls: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[str]:
        planned: list[str] = []
        for call in tool_calls:
            args = call.get("args") or {}
            for doc_id in normalize_doc_ids(args.get("doc_ids")):
                if doc_id not in planned:
                    planned.append(doc_id)
        for row in rows:
            doc_id = str(row.get("doc_id") or "")
            if doc_id and doc_id not in planned:
                planned.append(doc_id)
        return planned

    def _cache_key(self, question: str, top_k: int) -> str:
        payload = {
            "question": question,
            "top_k": top_k,
            "model": self.model,
            "base_url": host_only(self.base_url),
            "doc_map_hash": self.doc_map_hash,
            "max_steps": self.max_steps,
            "max_reads": self.max_reads,
            "search_k": self.search_k,
            "max_catalog_chars": self.max_catalog_chars,
        }
        return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def _rows_from_cached(self, cached: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
        chunk_ids = [chunk_id for chunk_id in cached.get("chunk_ids", []) if chunk_id in self.chunk_map]
        ranking = [(chunk_id, float(len(chunk_ids) - idx)) for idx, chunk_id in enumerate(chunk_ids[:top_k])]
        rows = attach_chunks(ranking, self.chunk_map)
        query_plan = dict(cached.get("query_plan") or {})
        for row in rows:
            row["candidate_count"] = int(query_plan.get("searched_chunk_count") or 0)
            row["scoped_candidate_count"] = int(query_plan.get("searched_chunk_count") or 0)
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(query_plan.get("search_candidate_count") or 0)
            row["corpus_candidate_count"] = int(len(self.chunks))
            row["fallback_k"] = 0
            row["query_plan"] = query_plan
        return rows

    def _error_rows(self, question: str, top_k: int, error: str) -> list[dict[str, Any]]:
        query_plan = {
            "planner_mode": "llm_agent_docmap",
            "model": self.model,
            "base_url_host": host_only(self.base_url),
            "top_k": top_k,
            "doc_ids": [],
            "estimated_tool_calls": 0,
            "search_candidate_count": 0,
            "tool_tokens_read": len(tokenize(self.doc_map_text)),
            "error": error,
            "question": question,
        }
        return []

    def _load_cache(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.cache_path)


def parse_action(content: str) -> dict[str, Any]:
    text = str(content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(extract_first_json_object(text))
    return parsed if isinstance(parsed, dict) else {"action": "invalid"}


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return "{}"
    depth = 0
    in_string = False
    escape = False
    for idx, char in enumerate(text[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return "{}"


def normalize_doc_ids(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def safe_int(value: Any, default: int) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def safe_nonnegative_int(value: Any, default: int) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def flatten_values(value: Any) -> list[str]:
    parts: list[str] = []
    if isinstance(value, dict):
        for nested in value.values():
            parts.extend(flatten_values(nested))
    elif isinstance(value, list):
        for item in value:
            parts.extend(flatten_values(item))
    elif value:
        parts.append(str(value))
    return parts


def scrub_tool_args(action: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in action.items()
        if key in {"action", "query", "doc_ids", "k", "chunk_id", "evidence_chunk_ids"}
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def host_only(url: str) -> str:
    return re.sub(r"^https?://", "", str(url or "")).split("/")[0]
