from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from retrievers.common import parse_metadata


def safe_slug(value: str, max_len: int = 72) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value or "").strip("-").lower()
    value = re.sub(r"-+", "-", value)
    return (value[:max_len].strip("-") or "item")


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return total
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def artifact_fingerprint(artifacts_dir: Path, body_only: bool) -> str:
    payload: list[dict[str, Any]] = [{"body_only": body_only}]
    for name in ["documents.parquet", "chunks.parquet"]:
        path = artifacts_dir / name
        stat = path.stat()
        payload.append({"name": name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_semble_corpus(artifacts_dir: Path, out_dir: Path, body_only: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    fingerprint = artifact_fingerprint(artifacts_dir, body_only)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}
        if existing_manifest.get("artifact_fingerprint") == fingerprint:
            existing_manifest["cache_hit"] = True
            existing_manifest["build_seconds"] = round(time.perf_counter() - started, 3)
            print(json.dumps({k: v for k, v in existing_manifest.items() if k != "files"}, ensure_ascii=False, indent=2))
            return existing_manifest
    docs = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_records = docs.set_index("doc_id").to_dict(orient="index")
    manifest: dict[str, Any] = {
        "artifacts_dir": str(artifacts_dir),
        "body_only": body_only,
        "files": {},
        "chunk_count": 0,
        "doc_count": int(len(docs)),
        "artifact_fingerprint": fingerprint,
        "cache_hit": False,
    }
    for row in chunks.to_dict(orient="records"):
        chunk_id = str(row["chunk_id"])
        doc_id = str(row["doc_id"])
        doc = doc_records.get(doc_id) or {}
        doc_meta = parse_metadata(doc.get("metadata"))
        chunk_meta = parse_metadata(row.get("metadata"))
        title = str(doc.get("title") or "")
        authors = ", ".join(str(author) for author in doc_meta.get("authors", []) or [])
        categories = ", ".join(str(cat) for cat in doc_meta.get("categories", []) or [])
        arxiv_id = str(doc_meta.get("arxiv_id") or chunk_meta.get("arxiv_id") or "")
        path = str(row.get("path") or doc.get("path") or "")
        section = path.rsplit("/", 1)[-1] if "/" in path else path
        source_uri = str(doc.get("source_uri") or "")
        raw_source_path = str(row.get("raw_source_path") or doc.get("raw_source_path") or "")
        text = str(row.get("text") or "")
        filename = f"{safe_slug(doc_id)}__{safe_slug(chunk_id)}.md"
        file_path = out_dir / filename
        if body_only:
            body = "\n".join([f"Section: {section}", "", text, ""])
        else:
            body = "\n".join(
                [
                    "---",
                    f"chunk_id: {chunk_id}",
                    f"doc_id: {doc_id}",
                    f"title: {title}",
                    f"authors: {authors}",
                    f"arxiv_id: {arxiv_id}",
                    f"categories: {categories}",
                    f"path: {path}",
                    f"section: {section}",
                    f"source_uri: {source_uri}",
                    f"raw_source_path: {raw_source_path}",
                    "---",
                    "",
                    f"Title: {title}",
                    f"Authors: {authors}",
                    f"arXiv ID: {arxiv_id}",
                    f"Categories: {categories}",
                    f"Path: {path}",
                    f"Section: {section}",
                    "",
                    text,
                    "",
                ]
            )
        file_path.write_text(body, encoding="utf-8")
        manifest["files"][filename] = {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "path": path,
            "title": title,
            "page_start": row.get("page_start"),
            "page_end": row.get("page_end"),
            "source_id": row.get("source_id"),
            "source_sha256": row.get("source_sha256"),
            "raw_source_path": raw_source_path,
        }
        manifest["chunk_count"] += 1
    manifest["build_seconds"] = round(time.perf_counter() - started, 3)
    manifest["storage_bytes"] = directory_size(out_dir)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Semble-friendly text corpus from benchmark artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--body-only",
        action="store_true",
        help="Write chunk body text only; metadata remains in manifest but is not repeated in every searchable file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = write_semble_corpus(args.artifacts_dir, args.out_dir, body_only=args.body_only)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
