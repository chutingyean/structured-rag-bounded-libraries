from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

try:
    from .build_fulltext_paperlib import (
        build_fulltext_paperlib,
        fulltext_record_from_doc,
        read_jsonl,
        write_tables,
    )
except ImportError:  # pragma: no cover
    from build_fulltext_paperlib import (
        build_fulltext_paperlib,
        fulltext_record_from_doc,
        read_jsonl,
        write_tables,
    )


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


def load_jsonl_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def write_source_artifacts(out_dir: Path, source_rows: list[dict[str, Any]]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_df = pd.DataFrame(source_rows)
    docs_df.to_parquet(out_dir / "documents.parquet", index=False)
    with (out_dir / "documents.jsonl").open("w", encoding="utf-8") as f:
        for row in source_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_dir


def source_doc_id_for_fulltext_doc(doc: dict[str, Any]) -> str:
    metadata = parse_metadata(doc.get("metadata"))
    return str(metadata.get("source_doc_id") or "")


def selected_base_doc_ids(base_artifacts_dir: Path, requested_source_rows: list[dict[str, Any]]) -> tuple[set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    requested_source_doc_ids = {str(row.get("doc_id") or "") for row in requested_source_rows}
    base_docs = load_jsonl_table(base_artifacts_dir / "documents.jsonl")
    base_by_source_doc_id = {
        source_doc_id_for_fulltext_doc(doc): doc
        for doc in base_docs
        if source_doc_id_for_fulltext_doc(doc)
    }
    selected_doc_ids: set[str] = set()
    missing_source_rows: list[dict[str, Any]] = []
    reused_source_rows: list[dict[str, Any]] = []
    for source_row in requested_source_rows:
        source_doc_id = str(source_row.get("doc_id") or "")
        base_doc = base_by_source_doc_id.get(source_doc_id)
        if base_doc:
            selected_doc_ids.add(str(base_doc["doc_id"]))
            reused_source_rows.append(source_row)
        else:
            # Validate that the source row is at least eligible for fulltext build.
            if fulltext_record_from_doc(source_row).get("arxiv_id"):
                missing_source_rows.append(source_row)
    return selected_doc_ids, reused_source_rows, missing_source_rows


def rows_for_doc_ids(rows: list[dict[str, Any]], doc_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("doc_id") or "") in doc_ids]


def manifest_for_sources(rows: list[dict[str, Any]], source_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("source_id") or "") in source_ids]


def load_selected_artifacts(artifacts_dir: Path, doc_ids: set[str]) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    documents = rows_for_doc_ids(load_jsonl_table(artifacts_dir / "documents.jsonl"), doc_ids)
    source_ids = {str(row.get("source_id") or "") for row in documents}
    return (
        documents,
        rows_for_doc_ids(load_jsonl_table(artifacts_dir / "sections.jsonl"), doc_ids),
        rows_for_doc_ids(load_jsonl_table(artifacts_dir / "chunks.jsonl"), doc_ids),
        rows_for_doc_ids(load_jsonl_table(artifacts_dir / "section_summaries.jsonl"), doc_ids),
        rows_for_doc_ids(load_jsonl_table(artifacts_dir / "summary_embeddings.jsonl"), doc_ids),
        manifest_for_sources(load_jsonl_table(artifacts_dir / "source_manifest.jsonl"), source_ids),
    )


def merge_concepts(base_artifacts_dir: Path, missing_artifacts_dir: Path | None) -> dict[str, Any]:
    payloads = []
    for path in [
        base_artifacts_dir / "concept_hints.generated.json",
        (missing_artifacts_dir / "concept_hints.generated.json") if missing_artifacts_dir else None,
    ]:
        if path and path.exists():
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    structured_catalog: dict[str, Any] = {}
    concept_hints: dict[str, Any] = {}
    for payload in payloads:
        structured_catalog.update(payload.get("structured_catalog") or {})
        concept_hints.update(payload.get("concept_hints") or {})
    return {
        "generator": {
            "provider": "deterministic",
            "model": "incremental-fulltext-catalog-v1",
            "source_layers": ["existing fulltext artifacts", "newly parsed PDFs"],
            "generated_at_unix": int(time.time()),
            "script": "src/build_fulltext_paperlib_incremental.py",
        },
        "catalog_schema_version": 2,
        "structured_catalog": structured_catalog,
        "concept_hints": concept_hints,
        "provenance": {
            "base_artifacts_dir": str(base_artifacts_dir),
            "missing_artifacts_dir": str(missing_artifacts_dir) if missing_artifacts_dir else None,
            "script": "src/build_fulltext_paperlib_incremental.py",
        },
        "prompts": {},
    }


def build_incremental(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_docs = pd.read_parquet(args.source_artifacts_dir / "documents.parquet")
    requested_rows = source_docs.head(args.count).replace({pd.NA: None}).to_dict(orient="records")
    selected_doc_ids, reused_source_rows, missing_source_rows = selected_base_doc_ids(args.base_artifacts_dir, requested_rows)

    missing_artifacts_dir: Path | None = None
    missing_manifest: dict[str, Any] | None = None
    missing_doc_ids: set[str] = set()
    if missing_source_rows:
        missing_source_dir = args.out_dir / "_incremental_missing_source"
        missing_artifacts_dir = args.out_dir / "_incremental_missing_fulltext"
        if missing_source_dir.exists():
            shutil.rmtree(missing_source_dir)
        if missing_artifacts_dir.exists():
            shutil.rmtree(missing_artifacts_dir)
        write_source_artifacts(missing_source_dir, missing_source_rows)
        missing_args = SimpleNamespace(
            source_artifacts_dir=missing_source_dir,
            out_dir=missing_artifacts_dir,
            count=len(missing_source_rows),
            pdf_cache_dir=args.pdf_cache_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            max_section_tokens=args.max_section_tokens,
            min_text_chars=args.min_text_chars,
            timeout=args.timeout,
            retries=args.retries,
            retry_sleep=args.retry_sleep,
            sleep_seconds=args.sleep_seconds,
            skip_download=args.skip_download,
        )
        missing_manifest = build_fulltext_paperlib(missing_args)
        missing_doc_ids = {str(row.get("doc_id") or "") for row in load_jsonl_table(missing_artifacts_dir / "documents.jsonl")}

    base_tables = load_selected_artifacts(args.base_artifacts_dir, selected_doc_ids)
    missing_tables = (
        load_selected_artifacts(missing_artifacts_dir, missing_doc_ids)
        if missing_artifacts_dir and missing_artifacts_dir.exists()
        else ([], [], [], [], [], [])
    )
    documents = [*base_tables[0], *missing_tables[0]]
    sections = [*base_tables[1], *missing_tables[1]]
    chunks = [*base_tables[2], *missing_tables[2]]
    summaries = [*base_tables[3], *missing_tables[3]]
    embeddings = [*base_tables[4], *missing_tables[4]]
    source_manifest = [*base_tables[5], *missing_tables[5]]
    write_tables(args.out_dir, documents, sections, chunks, summaries, embeddings, source_manifest)

    concept_payload = merge_concepts(args.base_artifacts_dir, missing_artifacts_dir)
    (args.out_dir / "concept_hints.generated.json").write_text(
        json.dumps(concept_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "source_artifacts_dir": str(args.source_artifacts_dir),
        "base_artifacts_dir": str(args.base_artifacts_dir),
        "out_dir": str(args.out_dir),
        "requested_count": args.count,
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "reused_documents": len(base_tables[0]),
        "new_source_rows": len(missing_source_rows),
        "new_documents": len(missing_tables[0]),
        "missing_failures": (missing_manifest or {}).get("failures", []),
        "build_seconds": round(time.perf_counter() - started, 3),
        "note": "Incremental builder reuses existing fulltext artifact rows and only parses PDFs missing from the requested source prefix.",
    }
    (args.out_dir / "fulltext_incremental_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incrementally extend a full-PDF PaperLib artifact from an existing artifact directory.")
    parser.add_argument("--source-artifacts-dir", type=Path, required=True)
    parser.add_argument("--base-artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--pdf-cache-dir", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=260)
    parser.add_argument("--chunk-overlap", type=int, default=60)
    parser.add_argument("--max-section-tokens", type=int, default=1800)
    parser.add_argument("--min-text-chars", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--skip-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    manifest = build_incremental(parse_args())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
