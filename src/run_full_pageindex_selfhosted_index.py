from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


try:
    from .provider_guard import (
        configure_gemini_flash_provider,
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
    )
except ImportError:  # pragma: no cover
    from provider_guard import (
        configure_gemini_flash_provider,
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
    )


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full self-hosted PageIndex indexing with PageIndexClient.index().")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None, help="Gemini Flash/Flash-Lite model only.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run-estimate", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run_estimate:
        scope = estimate_artifact_scope(args.artifacts_dir)
        scope.update(
            {
                "method": "full_pageindex_selfhosted",
                "provider_policy": "Gemini Flash only; OpenAI blocked.",
                "resolved_model": configure_gemini_flash_provider(args.model, require_key=False),
                "requires_paid_api": True,
                "will_run": False,
            }
        )
        print_json(scope)
        return

    require_paid_api_allowed("PageIndexClient.index() full self-hosted indexing", args.allow_paid_api)
    resolved_model = configure_gemini_flash_provider(args.model, require_key=True)
    add_pageindex_ref()
    from pageindex import PageIndexClient

    documents = read_jsonl(args.artifacts_dir / "documents.jsonl")
    if args.limit:
        documents = documents[: args.limit]
    args.workspace.mkdir(parents=True, exist_ok=True)
    client = PageIndexClient(workspace=str(args.workspace), model=resolved_model)
    existing_paths = {str(doc.get("path") or "") for doc in client.documents.values()}
    indexed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for row in documents:
        raw_path = Path(str(row.get("raw_source_path") or ""))
        if not raw_path.exists():
            skipped.append({"filename": row.get("filename"), "reason": "missing_raw_source"})
            continue
        if not args.force and str(raw_path.resolve()) in existing_paths:
            skipped.append({"filename": row.get("filename"), "reason": "already_indexed"})
            continue
        started = time.perf_counter()
        doc_id = client.index(str(raw_path))
        elapsed = time.perf_counter() - started
        indexed.append(
            {
                "input_doc_id": row.get("doc_id"),
                "pageindex_doc_id": doc_id,
                "filename": row.get("filename"),
                "raw_source_path": str(raw_path),
                "elapsed_sec": round(elapsed, 3),
            }
        )
    manifest = {
        "method": "full_pageindex_selfhosted",
        "model": resolved_model,
        "provider_policy": "Gemini Flash only; OpenAI blocked.",
        "artifacts_dir": str(args.artifacts_dir),
        "workspace": str(args.workspace),
        "input_documents": len(documents),
        "indexed_count": len(indexed),
        "skipped_count": len(skipped),
        "elapsed_sec": round(time.perf_counter() - started_all, 3),
        "indexed": indexed,
        "skipped": skipped,
        "note": "Calls PageIndexClient.index(); this is full self-hosted PageIndex, not PageIndex cloud/Mafin production.",
    }
    (args.workspace / "full_selfhosted_index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: manifest[k] for k in ["method", "model", "input_documents", "indexed_count", "skipped_count", "elapsed_sec", "note"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
