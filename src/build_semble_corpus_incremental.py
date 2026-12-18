from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .build_semble_corpus import artifact_fingerprint, directory_size, safe_slug
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from build_semble_corpus import artifact_fingerprint, directory_size, safe_slug
    from retrievers.common import parse_metadata


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def clean_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


def clean_text(value: Any) -> str:
    value = clean_scalar(value)
    return str(value or "")


def chunk_filename(doc_id: str, chunk_id: str) -> str:
    return f"{safe_slug(doc_id)}__{safe_slug(chunk_id)}.md"


def render_chunk_body(row: dict[str, Any], doc: dict[str, Any], body_only: bool) -> tuple[str, dict[str, Any]]:
    chunk_id = clean_text(row.get("chunk_id"))
    doc_id = clean_text(row.get("doc_id"))
    doc_meta = parse_metadata(doc.get("metadata"))
    chunk_meta = parse_metadata(row.get("metadata"))
    title = clean_text(doc.get("title"))
    authors = ", ".join(str(author) for author in doc_meta.get("authors", []) or [])
    categories = ", ".join(str(cat) for cat in doc_meta.get("categories", []) or [])
    arxiv_id = clean_text(doc_meta.get("arxiv_id") or chunk_meta.get("arxiv_id") or "")
    path = clean_text(row.get("path") or doc.get("path") or "")
    section = path.rsplit("/", 1)[-1] if "/" in path else path
    source_uri = clean_text(doc.get("source_uri"))
    raw_source_path = clean_text(row.get("raw_source_path") or doc.get("raw_source_path") or "")
    text = clean_text(row.get("text"))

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

    file_meta = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "path": path,
        "title": title,
        "page_start": clean_scalar(row.get("page_start")),
        "page_end": clean_scalar(row.get("page_end")),
        "source_id": clean_scalar(row.get("source_id")),
        "source_sha256": clean_scalar(row.get("source_sha256")),
        "raw_source_path": raw_source_path,
        "body_sha256": sha256_text(body),
    }
    return body, file_meta


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def write_semble_corpus_incremental(
    artifacts_dir: Path,
    out_dir: Path,
    body_only: bool = False,
    remove_stale: bool = True,
    manifest_only: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    fingerprint = artifact_fingerprint(artifacts_dir, body_only)
    manifest_path = out_dir / "manifest.json"
    existing_manifest = load_manifest(manifest_path)
    if existing_manifest.get("artifact_fingerprint") == fingerprint:
        existing_manifest["cache_hit"] = True
        existing_manifest["incremental"] = True
        existing_manifest["written_files"] = 0
        existing_manifest["rewritten_files"] = 0
        existing_manifest["skipped_files"] = int(existing_manifest.get("chunk_count") or 0)
        existing_manifest["removed_files"] = 0
        existing_manifest["build_seconds"] = round(time.perf_counter() - started, 3)
        return existing_manifest

    docs = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)

    doc_records = docs.replace({pd.NA: None}).set_index("doc_id").to_dict(orient="index")
    existing_files = existing_manifest.get("files") if isinstance(existing_manifest.get("files"), dict) else {}
    previous_filenames = set(existing_files)
    active_filenames: set[str] = set()
    files: dict[str, dict[str, Any]] = {}
    written_files = 0
    rewritten_files = 0
    skipped_files = 0

    for row in chunks.replace({pd.NA: None}).to_dict(orient="records"):
        chunk_id = clean_text(row.get("chunk_id"))
        doc_id = clean_text(row.get("doc_id"))
        doc = doc_records.get(doc_id) or {}
        filename = chunk_filename(doc_id, chunk_id)
        active_filenames.add(filename)
        file_path = out_dir / filename
        body, file_meta = render_chunk_body(row, doc, body_only)
        previous_meta = existing_files.get(filename) if isinstance(existing_files.get(filename), dict) else {}
        unchanged = (
            previous_meta.get("body_sha256") == file_meta["body_sha256"]
            and previous_meta.get("chunk_id") == chunk_id
            and previous_meta.get("doc_id") == doc_id
        )
        if file_path.exists() and unchanged:
            skipped_files += 1
        else:
            if manifest_only and unchanged:
                skipped_files += 1
            elif file_path.exists():
                rewritten_files += 1
                if not manifest_only:
                    file_path.write_text(body, encoding="utf-8")
            else:
                written_files += 1
                if not manifest_only:
                    file_path.write_text(body, encoding="utf-8")
        files[filename] = file_meta

    removed_files = 0
    if remove_stale and not manifest_only:
        for filename in sorted(previous_filenames - active_filenames):
            stale_path = out_dir / filename
            if stale_path.exists() and stale_path.is_file():
                stale_path.unlink()
                removed_files += 1

    manifest: dict[str, Any] = {
        "artifacts_dir": str(artifacts_dir),
        "body_only": body_only,
        "files": files,
        "chunk_count": int(len(chunks)),
        "doc_count": int(len(docs)),
        "artifact_fingerprint": fingerprint,
        "cache_hit": False,
        "incremental": True,
        "written_files": written_files,
        "rewritten_files": rewritten_files,
        "skipped_files": skipped_files,
        "removed_files": removed_files,
        "build_seconds": round(time.perf_counter() - started, 3),
        "storage_bytes": directory_size(out_dir),
        "manifest_only": manifest_only,
        "note": (
            "Manifest-only Semble corpus writer; chunk files were not materialized."
            if manifest_only
            else "Append-style Semble corpus writer. Existing chunk files are skipped when their rendered body hash is unchanged."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incrementally update a Semble-friendly corpus from benchmark artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--body-only", action="store_true")
    parser.add_argument(
        "--keep-stale",
        action="store_true",
        help="Keep files for chunks that disappeared from the current artifact.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Write only manifest metadata and body hashes, without materializing markdown chunk files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = write_semble_corpus_incremental(
        artifacts_dir=args.artifacts_dir,
        out_dir=args.out_dir,
        body_only=args.body_only,
        remove_stale=not args.keep_stale,
        manifest_only=args.manifest_only,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
