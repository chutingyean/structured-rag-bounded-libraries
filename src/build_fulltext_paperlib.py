from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib import request

import duckdb
import pandas as pd
from pypdf import PdfReader

try:
    from .build_paper_library_benchmark import (
        dedupe_strings,
        make_catalog,
        make_summary_text,
        sha256_text,
        slugify,
    )
    from .chunking import normalize_ws, short_summary, token_windows
    from .generate_summary_embeddings import hashing_embedding
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from build_paper_library_benchmark import (
        dedupe_strings,
        make_catalog,
        make_summary_text,
        sha256_text,
        slugify,
    )
    from chunking import normalize_ws, short_summary, token_windows
    from generate_summary_embeddings import hashing_embedding
    from ingest import stable_id


USER_AGENT = "RAG-Test full-text PaperLib builder (local research prototype; contact: local)"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(value)
    except Exception:
        return {}


def clean_text(value: Any) -> str:
    text = str(value or "")
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", text)
    return normalize_ws(text)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def arxiv_pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id}.pdf"


def download_pdf(url: str, out_path: Path, timeout: int, retries: int, retry_sleep: float) -> bool:
    if out_path.exists() and out_path.stat().st_size > 0:
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,*/*;q=0.5",
    }
    last_error: Exception | None = None
    for attempt in range(max(1, retries) + 1):
        try:
            req = request.Request(url, headers=headers)
            with request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise RuntimeError(f"Downloaded content is not a PDF: {url}")
            out_path.write_bytes(data)
            return True
        except (HTTPError, URLError, RuntimeError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(retry_sleep * (attempt + 1))
    print(f"WARN failed to download {url}: {last_error}")
    return False


def read_pdf_pages(path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": index, "text": clean_text(text)})
    return pages


def split_sections_by_headings(
    doc_id: str,
    base_path: str,
    pages: list[dict[str, Any]],
    source_id: str,
    source_sha256: str,
    raw_source_path: str,
    max_section_tokens: int,
) -> list[dict[str, Any]]:
    """Build simple section records from PDF text.

    The builder prefers common paper headings but falls back to page windows.
    Source spans are approximate page ranges plus token offsets at chunk level.
    """

    full_lines: list[tuple[int, str]] = []
    for page in pages:
        for line in (page.get("text") or "").splitlines():
            text = clean_text(line)
            if text:
                full_lines.append((int(page["page"]), text))

    heading_re = re.compile(
        r"^(?:\d+(?:\.\d+)*\s+)?"
        r"(abstract|introduction|background|related work|method|methods|approach|experiments?|evaluation|results?|discussion|limitations?|conclusion|references)\b",
        flags=re.IGNORECASE,
    )
    sections: list[dict[str, Any]] = []
    current_title = "Front Matter"
    current_lines: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal current_lines, current_title
        if not current_lines:
            return
        text = clean_text("\n".join(line for _page, line in current_lines))
        if not text:
            current_lines = []
            return
        start_page = current_lines[0][0]
        end_page = current_lines[-1][0]
        title = current_title[:80]
        section_id = stable_id(doc_id, title, str(len(sections)), text[:80])
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": f"{base_path}/{slugify(title, 'section')}",
                "title": title,
                "level": 1,
                "start_page": start_page,
                "end_page": end_page,
                "summary": short_summary(title, [text]),
                "source_id": source_id,
                "source_sha256": source_sha256,
                "raw_source_path": raw_source_path,
                "metadata": json.dumps(
                    {
                        "summary_kind": "fulltext_pdf_section",
                        "summary_model": "deterministic-extractive-v1",
                        "section_parser": "heading_regex_v1",
                    },
                    ensure_ascii=False,
                ),
                "_text": text,
            }
        )
        current_lines = []

    for page, line in full_lines:
        match = heading_re.match(line)
        if match and len(current_lines) >= 8:
            flush()
            current_title = match.group(1).title()
        current_lines.append((page, line))
        if len(" ".join(item[1] for item in current_lines).split()) >= max_section_tokens:
            flush()
            current_title = f"{current_title} continued"
    flush()

    if len(sections) <= 1:
        sections = []
        window_pages = 3
        for start in range(0, len(pages), window_pages):
            group = pages[start : start + window_pages]
            text = clean_text("\n".join(page.get("text") or "" for page in group))
            if not text:
                continue
            start_page = int(group[0]["page"])
            end_page = int(group[-1]["page"])
            title = f"Pages {start_page}-{end_page}"
            section_id = stable_id(doc_id, title, text[:80])
            sections.append(
                {
                    "section_id": section_id,
                    "doc_id": doc_id,
                    "parent_section_id": None,
                    "path": f"{base_path}/{title}",
                    "title": title,
                    "level": 1,
                    "start_page": start_page,
                    "end_page": end_page,
                    "summary": short_summary(title, [text]),
                    "source_id": source_id,
                    "source_sha256": source_sha256,
                    "raw_source_path": raw_source_path,
                    "metadata": json.dumps(
                        {
                            "summary_kind": "fulltext_pdf_page_window",
                            "summary_model": "deterministic-extractive-v1",
                            "section_parser": "page_window_fallback_v1",
                            "window_pages": window_pages,
                        },
                        ensure_ascii=False,
                    ),
                    "_text": text,
                }
            )
    return sections


def make_chunks_for_section(section: dict[str, Any], chunk_size: int, chunk_overlap: int) -> list[dict[str, Any]]:
    text = str(section.get("_text") or "")
    windows = token_windows(text, size=chunk_size, overlap=chunk_overlap)
    chunks: list[dict[str, Any]] = []
    total = max(1, len(windows))
    start_page = int(section.get("start_page") or 1)
    end_page = int(section.get("end_page") or start_page)
    page_span = max(1, end_page - start_page + 1)
    for idx, window in enumerate(windows):
        approx_page_start = start_page + min(page_span - 1, int(idx * page_span / total))
        approx_page_end = min(end_page, approx_page_start)
        window_text = clean_text(window.text)
        chunk_id = stable_id(str(section["section_id"]), str(idx), window_text[:100])
        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": section["doc_id"],
                "section_id": section["section_id"],
                "path": section["path"],
                "page_start": approx_page_start,
                "page_end": approx_page_end,
                "chunk_index": idx,
                "text": window_text,
                "source_id": section["source_id"],
                "source_sha256": section["source_sha256"],
                "raw_source_path": section["raw_source_path"],
                "metadata": json.dumps(
                    {
                        "token_start": window.token_start,
                        "token_end": window.token_end,
                        "source_pointer": {
                            "source_id": section["source_id"],
                            "source_sha256": section["source_sha256"],
                            "page_start": approx_page_start,
                            "page_end": approx_page_end,
                            "section_id": section["section_id"],
                        },
                    },
                    ensure_ascii=False,
                ),
            }
        )
    return chunks


def fulltext_record_from_doc(row: dict[str, Any]) -> dict[str, Any]:
    metadata = parse_metadata(row.get("metadata"))
    arxiv_id = str(metadata.get("arxiv_id") or "").strip()
    return {
        "arxiv_id": arxiv_id,
        "title": str(row.get("title") or ""),
        "abstract": "",
        "authors": metadata.get("authors") or [],
        "published": metadata.get("published_at") or "",
        "updated": metadata.get("updated_at") or "",
        "primary_category": metadata.get("primary_category") or "",
        "categories": metadata.get("categories") or [],
        "abs_url": str(row.get("source_uri") or f"https://arxiv.org/abs/{arxiv_id}"),
        "pdf_url": arxiv_pdf_url(arxiv_id),
        "source_path": str(row.get("path") or ""),
        "source_doc_id": str(row.get("doc_id") or ""),
        "source_metadata": metadata,
    }


def build_fulltext_paperlib(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    source_docs = pd.read_parquet(args.source_artifacts_dir / "documents.parquet")
    source_rows = source_docs.head(args.count).replace({pd.NA: None}).to_dict(orient="records")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pdf_cache_dir = args.pdf_cache_dir or args.out_dir / "pdf_cache"
    raw_sources_dir = args.out_dir / "raw_sources"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)

    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    structured_catalog: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    generated_at = int(time.time())

    for row in source_rows:
        record = fulltext_record_from_doc(row)
        arxiv_id = record["arxiv_id"]
        if not arxiv_id:
            failures.append({"title": record["title"], "reason": "missing_arxiv_id"})
            continue
        pdf_path = pdf_cache_dir / f"{arxiv_id}.pdf"
        if not args.skip_download:
            ok = download_pdf(record["pdf_url"], pdf_path, args.timeout, args.retries, args.retry_sleep)
            if not ok:
                failures.append({"arxiv_id": arxiv_id, "title": record["title"], "reason": "download_failed"})
                continue
            if args.sleep_seconds:
                time.sleep(args.sleep_seconds)
        elif not pdf_path.exists():
            failures.append({"arxiv_id": arxiv_id, "title": record["title"], "reason": "pdf_missing_in_cache"})
            continue

        try:
            pages = read_pdf_pages(pdf_path)
        except Exception as exc:
            failures.append({"arxiv_id": arxiv_id, "title": record["title"], "reason": f"pdf_parse_failed:{exc}"})
            continue
        text_chars = sum(len(page.get("text") or "") for page in pages)
        if text_chars < args.min_text_chars:
            failures.append({"arxiv_id": arxiv_id, "title": record["title"], "reason": "too_little_extracted_text"})
            continue

        source_sha = sha256_file(pdf_path)
        source_id = stable_id(source_sha, arxiv_id)
        raw_pdf_path = raw_sources_dir / f"{source_sha}.pdf"
        if not raw_pdf_path.exists():
            shutil.copy2(pdf_path, raw_pdf_path)
        path = record["source_path"] or f"/paper_library/arxiv/{slugify(record['primary_category'], 'uncat')}/fulltext/{slugify(record['title'], arxiv_id)}"
        doc_id = stable_id(source_sha, record["title"], arxiv_id)
        metadata = dict(record["source_metadata"])
        metadata.update(
            {
                "arxiv_id": arxiv_id,
                "arxiv_ids": dedupe_strings([arxiv_id, re.sub(r"v\d+$", "", arxiv_id)]),
                "authors": record["authors"],
                "primary_category": record["primary_category"],
                "categories": record["categories"],
                "published_at": record["published"],
                "updated_at": record["updated"],
                "source_collection": "arxiv_paper_library_fulltext",
                "source_pointer": {
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "raw_source_path": str(raw_pdf_path.resolve()),
                },
                "pdf_url": record["pdf_url"],
                "abs_url": record["abs_url"],
                "source_doc_id": record["source_doc_id"],
            }
        )
        documents.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "path": path,
                "filename": f"{arxiv_id}.pdf",
                "title": record["title"],
                "doc_type": "pdf_fulltext",
                "source_uri": record["pdf_url"],
                "raw_source_path": str(raw_pdf_path.resolve()),
                "page_count": len(pages),
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        source_manifest.append(
            {
                "source_id": source_id,
                "source_sha256": source_sha,
                "original_path": record["pdf_url"],
                "stored_path": str(raw_pdf_path.resolve()),
                "original_filename": f"{arxiv_id}.pdf",
                "doc_type": "pdf_fulltext",
                "file_size": raw_pdf_path.stat().st_size,
                "ingested_at_unix": generated_at,
                "extractor": "pypdf",
            }
        )

        doc_sections = split_sections_by_headings(
            doc_id,
            path,
            pages,
            source_id,
            source_sha,
            str(raw_pdf_path.resolve()),
            max_section_tokens=args.max_section_tokens,
        )
        first_text = " ".join(str(section.get("_text") or "") for section in doc_sections[:2])
        catalog_record = dict(record)
        catalog_record["abstract"] = first_text[:3000]
        summary_obj = make_catalog(catalog_record)
        summary_text = make_summary_text(catalog_record, summary_obj)

        for section in doc_sections:
            section_text = clean_text(section.pop("_text"))
            sections.append(section)
            section_chunks = make_chunks_for_section({**section, "_text": section_text}, args.chunk_size, args.chunk_overlap)
            chunks.extend(section_chunks)
            summary_id = stable_id(str(section["section_id"]), "summary", source_sha[:12])
            summary_row = {
                "summary_id": summary_id,
                "section_id": section["section_id"],
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(raw_pdf_path.resolve()),
                "path": section["path"],
                "title": section["title"],
                "level": section["level"],
                "start_page": section["start_page"],
                "end_page": section["end_page"],
                "summary": section["summary"],
                "summary_text": normalize_ws(f"{record['title']} {section['title']} {section['summary']} {summary_text}")[:3000],
                "key_entities": summary_obj["entities"],
                "methods": summary_obj["methods"],
                "datasets_tools_metrics": summary_obj["datasets_tools_metrics"],
                "routing_phrases": summary_obj["routing_phrases"],
                "summary_kind": "fulltext_section_summary",
                "summary_model": "deterministic-extractive-v1",
                "summary_provider": "deterministic",
                "summary_target_words": 120,
                "input_sha256": sha256_text(section_text),
                "prompt_sha256": "",
                "generated_at_unix": generated_at,
                "cache_hit": False,
                "provenance": {
                    "script": "src/build_fulltext_paperlib.py",
                    "provider": "deterministic",
                    "model": "deterministic-extractive-v1",
                },
                "prompt": "",
            }
            summaries.append(summary_row)
            embedding = hashing_embedding(str(summary_row["summary_text"]), 384)
            embeddings.append(
                {
                    "embedding_id": stable_id(summary_id, "hashing", sha256_text(json.dumps(embedding))),
                    "summary_id": summary_id,
                    "section_id": section["section_id"],
                    "doc_id": doc_id,
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "path": section["path"],
                    "embedding": embedding,
                    "embedding_dim": 384,
                    "embedding_provider": "hashing",
                    "embedding_model": "hashing-tfidf-style-384",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {
                        "script": "src/build_fulltext_paperlib.py",
                        "provider": "hashing",
                        "model": "hashing-tfidf-style-384",
                    },
                }
            )

        concept_alias = record["title"]
        hints = dedupe_strings(
            [
                record["title"],
                arxiv_id,
                re.sub(r"v\d+$", "", arxiv_id),
                record["primary_category"],
                *record["categories"],
                *record["authors"][:4],
                *summary_obj["core_problem"],
                *summary_obj["methods"],
                *summary_obj["datasets_tools_metrics"],
                *summary_obj["entities"],
                *summary_obj["routing_phrases"],
            ],
            limit=100,
        )
        concept_hints[concept_alias] = hints
        concept_hints[arxiv_id] = hints
        structured_catalog[concept_alias] = {
            "doc_alias": concept_alias,
            "title_abstract_intro": {
                "core_problem": summary_obj["core_problem"],
                "methods": summary_obj["methods"],
                "systems": summary_obj["systems"],
                "datasets": summary_obj["datasets"],
                "metrics": summary_obj["metrics"],
                "tools": summary_obj["tools"],
                "entities": summary_obj["entities"],
                "routing_phrases": summary_obj["routing_phrases"],
            },
            "method_contribution": {
                "core_problem": summary_obj["core_problem"][:4],
                "methods": summary_obj["methods"],
                "systems": summary_obj["systems"],
                "datasets": summary_obj["datasets"],
                "metrics": summary_obj["metrics"],
                "tools": summary_obj["tools"],
                "entities": summary_obj["entities"],
                "routing_phrases": summary_obj["routing_phrases"],
            },
            "datasets_tools_metrics_entities": {
                "core_problem": [],
                "methods": [],
                "systems": summary_obj["systems"],
                "datasets": summary_obj["datasets"],
                "metrics": summary_obj["metrics"],
                "tools": summary_obj["tools"],
                "entities": summary_obj["entities"],
                "routing_phrases": summary_obj["routing_phrases"],
            },
        }

    if not documents:
        raise RuntimeError("No full-text documents were built")

    write_tables(args.out_dir, documents, sections, chunks, summaries, embeddings, source_manifest)
    (args.out_dir / "concept_hints.generated.json").write_text(
        json.dumps(
            {
                "generator": {
                    "provider": "deterministic",
                    "model": "deterministic-fulltext-catalog-v1",
                    "source_layers": ["title", "metadata", "pdf_extracted_text"],
                    "generated_at_unix": generated_at,
                    "script": "src/build_fulltext_paperlib.py",
                },
                "catalog_schema_version": 2,
                "structured_catalog": structured_catalog,
                "concept_hints": concept_hints,
                "provenance": {
                    "documents": {
                        doc["title"]: {
                            "doc_id": doc["doc_id"],
                            "title": doc["title"],
                            "filename": doc["filename"],
                            "input_sha256": doc["source_sha256"],
                        }
                        for doc in documents
                    },
                    "script": "src/build_fulltext_paperlib.py",
                },
                "prompts": {},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "source_artifacts_dir": str(args.source_artifacts_dir),
        "out_dir": str(args.out_dir),
        "requested_count": args.count,
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "failures": failures,
        "build_seconds": round(time.perf_counter() - started, 3),
    }
    (args.out_dir / "fulltext_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def write_tables(
    out_dir: Path,
    documents: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    embeddings: list[dict[str, Any]],
    source_manifest: list[dict[str, Any]],
) -> None:
    write_jsonl(out_dir / "documents.jsonl", documents)
    write_jsonl(out_dir / "sections.jsonl", sections)
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    write_jsonl(out_dir / "section_summaries.jsonl", summaries)
    write_jsonl(out_dir / "summary_embeddings.jsonl", embeddings)
    write_jsonl(out_dir / "source_manifest.jsonl", source_manifest)

    docs_df = pd.DataFrame(documents)
    sections_df = pd.DataFrame(sections)
    chunks_df = pd.DataFrame(chunks)
    summaries_df = pd.DataFrame(summaries)
    embeddings_df = pd.DataFrame(embeddings)
    for df in (summaries_df, embeddings_df):
        for column in ("key_entities", "methods", "datasets_tools_metrics", "routing_phrases", "provenance", "embedding"):
            if column in df.columns:
                df[column] = df[column].apply(lambda value: json.dumps(value, ensure_ascii=False))

    docs_df.to_parquet(out_dir / "documents.parquet", index=False)
    sections_df.to_parquet(out_dir / "sections.parquet", index=False)
    chunks_df.to_parquet(out_dir / "chunks.parquet", index=False)
    summaries_df.to_parquet(out_dir / "section_summaries.parquet", index=False)
    embeddings_df.to_parquet(out_dir / "summary_embeddings.parquet", index=False)

    db_path = out_dir / "rag_benchmark.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    for name, df in [
        ("documents", docs_df),
        ("sections", sections_df),
        ("chunks", chunks_df),
        ("section_summaries", summaries_df),
        ("summary_embeddings", embeddings_df),
    ]:
        con.register(f"{name}_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_df")
    con.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build full-text PaperLib artifacts from arXiv paperlib metadata.")
    parser.add_argument("--source-artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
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
    args = parse_args()
    manifest = build_fulltext_paperlib(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
