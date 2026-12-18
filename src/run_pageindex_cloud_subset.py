from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    from .eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from .provider_guard import (
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
        resolve_pageindex_config,
    )
except ImportError:  # pragma: no cover
    from eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from provider_guard import (
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
        resolve_pageindex_config,
    )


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


class PageIndexCloudClient:
    def __init__(self, api_key: str, base_url: str, timeout: int = 120):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {"api_key": self.api_key}

    def list_docs(self) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}/docs",
            headers=self.headers,
            params={"limit": 100, "offset": 0},
            timeout=self.timeout,
        )
        return self._json_response(response)

    def upload_doc(self, pdf_path: Path) -> dict[str, Any]:
        with pdf_path.open("rb") as f:
            files = {"file": (pdf_path.name, f, "application/pdf")}
            response = requests.post(
                f"{self.base_url}/doc/",
                headers=self.headers,
                files=files,
                timeout=self.timeout,
            )
        return self._json_response(response)

    def doc_tree(self, doc_id: str) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}/doc/{doc_id}/",
            headers=self.headers,
            params={"type": "tree"},
            timeout=self.timeout,
        )
        return self._json_response(response)

    def submit_retrieval(self, query: str, doc_id: str, thinking: bool = False) -> dict[str, Any]:
        payload = {"query": query, "doc_id": doc_id, "thinking": thinking}
        response = requests.post(
            f"{self.base_url}/retrieval/",
            headers={**self.headers, "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        return self._json_response(response)

    def get_retrieval(self, retrieval_id: str) -> dict[str, Any]:
        response = requests.get(
            f"{self.base_url}/retrieval/{retrieval_id}/",
            headers=self.headers,
            timeout=self.timeout,
        )
        return self._json_response(response)

    def chat(self, query: str, doc_ids: list[str], enable_citations: bool = True) -> dict[str, Any]:
        payload = {
            "doc_id": doc_ids[0] if len(doc_ids) == 1 else doc_ids,
            "messages": [{"role": "user", "content": query}],
            "stream": False,
            "enable_citations": enable_citations,
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={**self.headers, "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        return self._json_response(response)

    @staticmethod
    def _json_response(response: requests.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except Exception:
            payload = {"text": response.text}
        if not response.ok:
            raise RuntimeError(
                json.dumps(
                    {
                        "status_code": response.status_code,
                        "payload": payload,
                    },
                    ensure_ascii=False,
                )
            )
        if isinstance(payload, dict):
            return payload
        return {"payload": payload}


def existing_doc_by_filename(docs_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = docs_payload.get("documents") or docs_payload.get("docs") or []
    mapping: dict[str, dict[str, Any]] = {}
    if not isinstance(rows, list):
        return mapping
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("filename") or row.get("file_name") or row.get("name") or row.get("title") or "")
        if name:
            mapping[Path(name).name.lower()] = row
    return mapping


def doc_id_from_payload(payload: dict[str, Any]) -> str:
    for key in ("doc_id", "document_id", "id"):
        value = payload.get(key)
        if value:
            return str(value)
    data = payload.get("document") or payload.get("doc")
    if isinstance(data, dict):
        for key in ("doc_id", "document_id", "id"):
            value = data.get(key)
            if value:
                return str(value)
    raise RuntimeError(f"Could not find document id in PageIndex response keys: {list(payload.keys())}")


def artifact_documents(artifacts_dir: Path) -> list[dict[str, Any]]:
    docs = read_jsonl(artifacts_dir / "documents.jsonl")
    for doc in docs:
        raw = Path(str(doc.get("raw_source_path") or ""))
        if not raw.exists():
            raw = artifacts_dir / "raw_sources" / Path(str(doc.get("source_uri") or doc.get("filename") or "")).name
        doc["_upload_path"] = str(raw)
    return docs


def wait_for_doc_ready(
    client: PageIndexCloudClient,
    doc_id: str,
    *,
    poll_seconds: float,
    max_wait_seconds: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_payload: dict[str, Any] = {}
    while True:
        last_payload = client.doc_tree(doc_id)
        status = str(last_payload.get("status") or last_payload.get("state") or "").lower()
        if status in {"", "completed", "complete", "ready", "success", "succeeded", "indexed"}:
            if last_payload.get("tree") or last_payload.get("structure") or last_payload.get("result") or not status:
                return last_payload
        if status in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"PageIndex document failed: {last_payload}")
        elapsed = time.perf_counter() - started
        if elapsed >= max_wait_seconds:
            raise TimeoutError(f"Timed out waiting for PageIndex doc {doc_id}; last payload={last_payload}")
        time.sleep(poll_seconds)


def retrieval_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("retrieved_nodes", "results", "retrieval_results", "chunks", "references", "contexts", "data"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def item_text(item: dict[str, Any]) -> str:
    for key in ("text", "content", "page_content", "chunk", "context", "source_text"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for key in ("document", "metadata"):
        value = item.get(key)
        if isinstance(value, dict):
            nested = item_text(value)
            if nested:
                return nested
    return json.dumps(item, ensure_ascii=False)[:2000]


def flatten_pageindex_retrieved_nodes(payload: dict[str, Any]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for node in retrieval_items(payload):
        relevant_contents = node.get("relevant_contents")
        if isinstance(relevant_contents, list):
            for content_index, content in enumerate(relevant_contents):
                if not isinstance(content, dict):
                    continue
                flattened.append(
                    {
                        "id": f"{node.get('node_id', 'node')}:{content_index}",
                        "doc_id": payload.get("doc_id"),
                        "path": node.get("title"),
                        "page": content.get("page_index"),
                        "text": content.get("relevant_content") or content.get("content") or "",
                        "metadata": {"node_id": node.get("node_id"), "title": node.get("title")},
                    }
                )
        else:
            flattened.append(node)
    return flattened


def normalize_retrieved(payload: dict[str, Any], rank_limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    items = flatten_pageindex_retrieved_nodes(payload)
    for rank, item in enumerate(items[:rank_limit], start=1):
        text = item_text(item)
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        rows.append(
            {
                "rank": rank,
                "score": item.get("score") or item.get("similarity") or item.get("rank_score") or 0.0,
                "chunk_id": str(item.get("chunk_id") or item.get("id") or f"pageindex_cloud_{rank}"),
                "doc_id": str(item.get("doc_id") or item.get("document_id") or meta.get("doc_id") or ""),
                "path": str(item.get("path") or item.get("source") or meta.get("path") or ""),
                "page_start": item.get("page") or item.get("page_start") or meta.get("page") or meta.get("page_start"),
                "page_end": item.get("page_end") or meta.get("page_end") or item.get("page") or meta.get("page"),
                "text": text,
                "candidate_count": len(items),
                "scoped_candidate_count": len(items),
                "fallback_candidate_count": 0,
                "search_candidate_count": len(items),
                "fallback_k": 0,
                "query_plan": {
                    "planner_mode": "pageindex_cloud_retrieval_api",
                    "baseline_note": "Uses PageIndex Cloud legacy retrieval endpoint. Response schema is normalized for local scoring.",
                    "estimated_tool_calls": 1,
                },
            }
        )
    return rows


def wait_for_retrieval(
    client: PageIndexCloudClient,
    retrieval_id: str,
    *,
    poll_seconds: float,
    max_wait_seconds: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    last_payload: dict[str, Any] = {}
    while True:
        last_payload = client.get_retrieval(retrieval_id)
        status = str(last_payload.get("status") or "").lower()
        if status in {"completed", "complete", "ready", "success", "succeeded"}:
            return last_payload
        if status in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"PageIndex retrieval failed: {last_payload}")
        if time.perf_counter() - started >= max_wait_seconds:
            raise TimeoutError(f"Timed out waiting for PageIndex retrieval {retrieval_id}; last payload={last_payload}")
        time.sleep(poll_seconds)


def evaluate_pageindex_cloud_retrieval(
    questions: list[dict[str, Any]],
    client: PageIndexCloudClient,
    doc_ids: list[str],
    top_k: int,
    *,
    poll_seconds: float,
    max_wait_seconds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question_row in questions:
        started = time.perf_counter()
        # Legacy PageIndex retrieval is single-document. For multi-doc questions,
        # submit one task per document and merge the returned evidence snippets.
        merged_payload: dict[str, Any] = {"retrieved_nodes": []}
        retrieval_ids: list[str] = []
        for doc_id in doc_ids:
            submitted = client.submit_retrieval(str(question_row["question"]), doc_id)
            retrieval_id = str(submitted.get("retrieval_id") or "")
            if not retrieval_id:
                raise RuntimeError(f"Missing retrieval_id from PageIndex response: {submitted}")
            retrieval_ids.append(retrieval_id)
            payload = wait_for_retrieval(
                client,
                retrieval_id,
                poll_seconds=poll_seconds,
                max_wait_seconds=max_wait_seconds,
            )
            merged_payload["retrieved_nodes"].extend(payload.get("retrieved_nodes") or [])
            merged_payload["doc_id"] = payload.get("doc_id")
            merged_payload.setdefault("raw_payloads", []).append(payload)
        latency_ms = int((time.perf_counter() - started) * 1000)
        retrieved = normalize_retrieved(merged_payload, top_k)
        group_results = evaluate_evidence_groups(retrieved, question_row.get("evidence_groups") or [])
        query_plan = retrieved[0].get("query_plan") if retrieved else {
            "planner_mode": "pageindex_cloud_retrieval_api",
            "baseline_note": "PageIndex Cloud returned no normalized contexts.",
            "estimated_tool_calls": 1,
        }
        metric = {
            "question_id": question_row.get("id"),
            "method": "pageindex_cloud_retrieval_api",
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
            "fallback_candidate_count": 0,
            "search_candidate_count": retrieved[0].get("search_candidate_count") if retrieved else 0,
            "fallback_k": 0,
            "query_plan": query_plan,
            **retrieval_cost_metrics(
                "pageindex_cloud_retrieval_api",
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
            "raw_response_keys": sorted(merged_payload.keys()),
            "retrieval_ids": retrieval_ids,
        }
        metrics.append(metric)
        details.append(detail)
    return metrics, details


def answer_text_from_chat(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(message, dict):
            return str(message.get("content") or "")
    return str(payload.get("content") or payload.get("answer") or "")


def answer_hit(answer: str, question_row: dict[str, Any]) -> tuple[bool, int, int]:
    groups = question_row.get("evidence_groups") or []
    if not groups:
        return False, 0, 0
    hits = 0
    lowered = answer.lower()
    for group in groups:
        terms = [str(term).lower() for term in group.get("terms", []) if str(term).strip()]
        mode = group.get("mode", "all")
        if not terms:
            continue
        if mode == "any":
            ok = any(term in lowered for term in terms)
        else:
            ok = all(term in lowered for term in terms)
        if ok:
            hits += 1
    return hits == len(groups), hits, len(groups)


def evaluate_pageindex_cloud_chat(
    questions: list[dict[str, Any]],
    client: PageIndexCloudClient,
    doc_ids: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question_row in questions:
        started = time.perf_counter()
        payload = client.chat(str(question_row["question"]), doc_ids, enable_citations=True)
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = answer_text_from_chat(payload)
        hit, groups_hit, group_count = answer_hit(answer, question_row)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        metric = {
            "question_id": question_row.get("id"),
            "method": "pageindex_cloud_chat_answer",
            "question": question_row.get("question"),
            "query_type": question_row.get("query_type"),
            "hit": hit,
            "recall_at_k": 1 if hit else 0,
            "mrr": 1.0 if hit else 0.0,
            "context_precision": 0.0,
            "evidence_group_count": group_count,
            "evidence_groups_hit": groups_hit,
            "group_recall_at_k": groups_hit / group_count if group_count else 0.0,
            "all_groups_hit": hit,
            "latency_ms": latency_ms,
            "retrieved_count": 0,
            "candidate_count": 0,
            "answer_context_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
        details.append(
            {
                **metric,
                "answer_preview": answer[:1200],
                "raw_response_keys": sorted(payload.keys()),
            }
        )
        metrics.append(metric)
    return metrics, details


def summarize_answer_metrics(metrics: list[dict[str, Any]]) -> pd.DataFrame:
    if not metrics:
        return pd.DataFrame()
    df = pd.DataFrame(metrics)
    rows = []
    for method, group in df.groupby("method", dropna=False):
        rows.append(
            {
                "method": method,
                "questions": len(group),
                "answer_accuracy": group["recall_at_k"].mean(),
                "group_recall": group["group_recall_at_k"].mean(),
                "latency_ms": group["latency_ms"].mean(),
                "prompt_tokens": group.get("answer_context_tokens", pd.Series(dtype=float)).mean(),
                "completion_tokens": group.get("completion_tokens", pd.Series(dtype=float)).mean(),
                "total_tokens": group.get("total_tokens", pd.Series(dtype=float)).mean(),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PageIndex Cloud/API on a bounded subset.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--limit-questions", type=int, default=None)
    parser.add_argument("--dry-run-estimate", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--max-wait-seconds", type=int, default=600)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--run-chat-fallback", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key, base_url = resolve_pageindex_config(require_key=not args.dry_run_estimate)
    docs = artifact_documents(args.artifacts_dir)
    if args.limit_docs:
        docs = docs[: args.limit_docs]
    questions = read_jsonl(args.questions)
    if args.limit_questions:
        questions = questions[: args.limit_questions]
    scope = estimate_artifact_scope(args.artifacts_dir)
    if args.limit_docs:
        selected_pages = sum(int(doc.get("page_count") or 0) for doc in docs)
        scope["pages"] = selected_pages or scope["pages"]
        scope["documents"] = len(docs)
    if args.dry_run_estimate:
        scope.update(
            {
                "method": "pageindex_cloud_retrieval_api",
                "base_url": base_url,
                "questions": len(questions),
                "top_k": args.top_k,
                "requires_paid_api": True,
                "will_run": False,
                "note": "Dry run only; no upload, indexing, retrieval, or credit-consuming API call.",
            }
        )
        print_json(scope)
        return

    require_paid_api_allowed("PageIndex Cloud upload/index/retrieval", args.allow_paid_api)
    client = PageIndexCloudClient(api_key=api_key, base_url=base_url, timeout=args.timeout)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    existing = existing_doc_by_filename(client.list_docs()) if args.reuse_existing else {}
    uploaded: list[dict[str, Any]] = []
    doc_ids: list[str] = []
    for doc in docs:
        upload_path = Path(str(doc.get("_upload_path") or ""))
        if not upload_path.exists():
            raise FileNotFoundError(f"Missing upload source for {doc.get('filename')}: {upload_path}")
        existing_doc = existing.get(upload_path.name.lower()) or existing.get(str(doc.get("filename") or "").lower())
        if existing_doc:
            doc_id = doc_id_from_payload(existing_doc)
            status_payload = client.doc_tree(doc_id)
            reused = True
        else:
            started = time.perf_counter()
            payload = client.upload_doc(upload_path)
            doc_id = doc_id_from_payload(payload)
            status_payload = wait_for_doc_ready(
                client,
                doc_id,
                poll_seconds=args.poll_seconds,
                max_wait_seconds=args.max_wait_seconds,
            )
            payload["upload_elapsed_sec"] = round(time.perf_counter() - started, 3)
            reused = False
        doc_ids.append(doc_id)
        uploaded.append(
            {
                "filename": doc.get("filename") or upload_path.name,
                "doc_id": doc_id,
                "page_count": doc.get("page_count"),
                "reused": reused,
                "status": status_payload.get("status"),
                "retrieval_ready": bool(status_payload.get("retrieval_ready")),
                "status_keys": sorted(status_payload.keys()),
            }
        )

    retrieval_ready = all(bool(item.get("retrieval_ready")) for item in uploaded)
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    if retrieval_ready:
        metrics, details = evaluate_pageindex_cloud_retrieval(
            questions,
            client,
            doc_ids,
            args.top_k,
            poll_seconds=args.poll_seconds,
            max_wait_seconds=args.max_wait_seconds,
        )
        attach_locality_metrics(metrics, details, temporal_window=5, spatial_page_window=2)
        write_csv(args.out_dir / "retrieval_metrics.csv", metrics)
        summarize(metrics).to_csv(args.out_dir / "retrieval_summary.csv", index=False)
        write_jsonl(args.out_dir / "retrieved_contexts.jsonl", details)
    else:
        (args.out_dir / "retrieval_unavailable.json").write_text(
            json.dumps(
                {
                    "reason": "retrieval_ready_false",
                    "uploaded": uploaded,
                    "note": "Tree/OCR processing completed, but PageIndex legacy retrieval is not available for at least one document.",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    chat_metrics: list[dict[str, Any]] = []
    chat_details: list[dict[str, Any]] = []
    if args.run_chat_fallback:
        chat_metrics, chat_details = evaluate_pageindex_cloud_chat(questions, client, doc_ids)
        write_csv(args.out_dir / "chat_answer_metrics.csv", chat_metrics)
        write_jsonl(args.out_dir / "chat_answer_details.jsonl", chat_details)
        summarize_answer_metrics(chat_metrics).to_csv(args.out_dir / "chat_answer_summary.csv", index=False)
    manifest = {
        "method": "pageindex_cloud_retrieval_api",
        "base_url": base_url,
        "artifacts_dir": str(args.artifacts_dir),
        "questions": str(args.questions),
        "top_k": args.top_k,
        "uploaded": uploaded,
        "doc_ids": doc_ids,
        "retrieval_ready": retrieval_ready,
        "ran_retrieval": bool(metrics),
        "ran_chat_fallback": bool(chat_metrics),
        "scope": scope,
        "note": "Uses PageIndex Cloud REST API. API key is intentionally not stored in the manifest.",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if metrics:
        print((args.out_dir / "retrieval_summary.csv").read_text(encoding="utf-8"))
    elif chat_metrics:
        print((args.out_dir / "chat_answer_summary.csv").read_text(encoding="utf-8"))
    else:
        print_json({"ran_retrieval": False, "ran_chat_fallback": False, "uploaded": uploaded})


if __name__ == "__main__":
    main()
