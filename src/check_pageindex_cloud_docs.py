from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests

try:
    from .provider_guard import print_json, resolve_pageindex_config
except ImportError:  # pragma: no cover
    from provider_guard import print_json, resolve_pageindex_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check PageIndex Cloud document statuses without uploading or querying.")
    parser.add_argument("--doc-id", type=str, default=None)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=60)
    return parser.parse_args()


def request_json(url: str, api_key: str, *, params: dict[str, Any] | None = None, timeout: int = 60) -> dict[str, Any]:
    response = requests.get(url, headers={"api_key": api_key}, params=params or {}, timeout=timeout)
    try:
        payload = response.json()
    except Exception:
        payload = {"text": response.text[:500]}
    if not response.ok:
        raise SystemExit(json.dumps({"status_code": response.status_code, "payload": payload}, ensure_ascii=False, indent=2))
    return payload if isinstance(payload, dict) else {"payload": payload}


def main() -> None:
    args = parse_args()
    api_key, base_url = resolve_pageindex_config(require_key=True)
    limit = min(max(1, args.limit), 100)
    rows: list[dict[str, Any]] = []
    if args.doc_id:
        docs = [{"id": args.doc_id}]
    else:
        payload = request_json(
            f"{base_url}/docs",
            api_key,
            params={"limit": limit, "offset": 0},
            timeout=args.timeout,
        )
        docs = payload.get("documents") or payload.get("docs") or []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        doc_id = str(doc.get("id") or doc.get("doc_id") or "")
        if not doc_id:
            continue
        tree = request_json(
            f"{base_url}/doc/{doc_id}/",
            api_key,
            params={"type": "tree"},
            timeout=args.timeout,
        )
        rows.append(
            {
                "doc_id": doc_id,
                "name": doc.get("name") or doc.get("filename") or doc.get("title"),
                "page_count": doc.get("pageNum") or doc.get("page_count"),
                "doc_list_status": doc.get("status"),
                "tree_status": tree.get("status"),
                "retrieval_ready": bool(tree.get("retrieval_ready")),
                "tree_nodes": len(tree.get("result") or []),
            }
        )
    print_json({"documents": rows})


if __name__ == "__main__":
    main()
