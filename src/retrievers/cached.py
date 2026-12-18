from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

try:
    from .semble_search import ResearchGraphDeeperRoleReadRetriever
except ImportError:  # pragma: no cover
    from semble_search import ResearchGraphDeeperRoleReadRetriever


def artifact_fingerprint(artifacts_dir: Path) -> str:
    payload: list[dict[str, Any]] = []
    for name in [
        "documents.parquet",
        "sections.parquet",
        "chunks.parquet",
        "section_summaries.parquet",
        "summary_embeddings.parquet",
        "concept_hints.generated.json",
    ]:
        path = artifacts_dir / name
        if not path.exists():
            continue
        stat = path.stat()
        payload.append({"name": name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def cache_key(method: str, fingerprint: str, question: str, top_k: int) -> str:
    raw = json.dumps(
        {
            "method": method,
            "fingerprint": fingerprint,
            "question": question,
            "top_k": top_k,
            "cache_schema": 1,
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


class CachedResearchGraphDeeperRoleReadRetriever:
    """Disk-backed query result cache with lazy cold retriever initialization."""

    name = "research_graph_deeper_role_read_cached"

    def __init__(self, artifacts_dir: Path, corpus_dir: Path | None = None):
        self.artifacts_dir = artifacts_dir
        self.corpus_dir = corpus_dir
        self.fingerprint = artifact_fingerprint(artifacts_dir)
        self.cache_path = artifacts_dir / "retrieval_cache" / f"{self.name}.{self.fingerprint[:16]}.json"
        self.cache = self._load_cache()
        self.delegate: ResearchGraphDeeperRoleReadRetriever | None = None

    def retrieve(self, question: str, top_k: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        key = cache_key(self.name, self.fingerprint, question, top_k)
        cached = self.cache.get(key)
        if cached:
            rows = json_safe(cached.get("rows") or [])[:top_k]
            for rank, row in enumerate(rows, start=1):
                row["rank"] = rank
                plan = dict(row.get("query_plan") or {})
                plan.update(
                    {
                        "planner_mode": self.name,
                        "cache_hit": True,
                        "cache_key": key,
                        "base_method": "research_graph_deeper_role_read",
                        "estimated_tool_calls": 0,
                    }
                )
                row["query_plan"] = plan
            return rows

        if self.delegate is None:
            self.delegate = ResearchGraphDeeperRoleReadRetriever(self.artifacts_dir, corpus_dir=self.corpus_dir)
        rows = self.delegate.retrieve(question, top_k=top_k, **kwargs)
        safe_rows = json_safe(rows)
        self.cache[key] = {
            "created_at_unix": int(time.time()),
            "question": question,
            "top_k": top_k,
            "fingerprint": self.fingerprint,
            "rows": safe_rows,
        }
        self._save_cache()
        for row in rows:
            plan = dict(row.get("query_plan") or {})
            plan.update(
                {
                    "cache_hit": False,
                    "cache_key": key,
                    "base_method": "research_graph_deeper_role_read",
                }
            )
            row["query_plan"] = plan
        return rows

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if payload.get("fingerprint") != self.fingerprint:
            return {}
        return payload.get("entries") or {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "method": self.name,
                    "fingerprint": self.fingerprint,
                    "entries": self.cache,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.cache_path)
