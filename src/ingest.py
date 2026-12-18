from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from pypdf import PdfReader
from tqdm import tqdm

try:
    from .chunking import normalize_ws, short_summary, token_windows
except ImportError:  # pragma: no cover - allows direct script execution
    from chunking import normalize_ws, short_summary, token_windows


TITLE_LINE_RE = re.compile(r"^(.{12,180})$")


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "::".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:length]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def preserve_raw_source(path: Path, raw_sources_dir: Path) -> dict[str, Any]:
    sha256 = sha256_file(path)
    suffix = path.suffix.lower() or ".bin"
    stored_path = raw_sources_dir / f"{sha256}{suffix}"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)
    if not stored_path.exists():
        shutil.copy2(path, stored_path)
    source_id = stable_id(sha256, str(path.name))
    stat = path.stat()
    return {
        "source_id": source_id,
        "source_sha256": sha256,
        "original_path": str(path.resolve()),
        "stored_path": str(stored_path.resolve()),
        "original_filename": path.name,
        "file_size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "doc_type": path.suffix.lower().lstrip(".") or "unknown",
    }


def read_pdf_pages(path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": i, "text": normalize_ws(text)})
    return pages


def infer_title(filename: str, pages: list[dict[str, Any]]) -> str:
    first = pages[0]["text"] if pages else ""
    known_patterns = [
        r"(RAPTOR:\s*R\s*ECURSIVE.*?RETRIEVAL)",
        r"(Towards Transparent RAG:.*?Reinforcement Learning)",
        r"(SQuAI:.*?Retrieval-Augmented Generation)",
        r"(A-RAG:.*?Hierarchical Retrieval Interfaces)",
        r"(Filtered Approximate Nearest Neighbor Search.*?Performance Analysis)",
    ]
    for pattern in known_patterns:
        match = re.search(pattern, first, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return normalize_ws(match.group(1))

    before_abstract = re.split(r"\bAbstract\b", first, flags=re.IGNORECASE)[0]
    before_abstract = normalize_ws(before_abstract)
    before_abstract = re.sub(r"^Published as .*?20\d{2}\s+", "", before_abstract, flags=re.IGNORECASE)
    if 12 <= len(before_abstract) <= 220:
        return before_abstract
    if len(before_abstract) > 220:
        return before_abstract[:220].strip()
    return Path(filename).stem


def infer_doc_metadata(path: Path, title: str, first_page_text: str = "") -> dict[str, Any]:
    text = f"{path.stem} {title} {first_page_text[:2500]}"
    years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", text)))
    arxiv_ids = sorted(set(re.findall(r"\b\d{4}\.\d{4,5}v?\d*\b", text)))
    aliases = []
    for alias in ["RAPTOR", "TRACE", "SQuAI", "A-RAG", "FANNS", "PageIndex"]:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            aliases.append(alias)
    metadata: dict[str, Any] = {
        "years": years,
        "arxiv_ids": arxiv_ids,
        "aliases": aliases,
    }
    lower = text.lower()
    if "annual report" in lower or "10-k" in lower:
        metadata["report_type"] = "annual_report"
    if "earnings" in lower:
        metadata["report_type"] = "earnings"
    if "regulation" in lower:
        metadata["domain"] = "regulation"
    if "rag" in lower or "retrieval" in lower:
        metadata["domain"] = "rag"
    return metadata


def make_page_window_sections(
    doc_id: str,
    doc_path: str,
    pages: list[dict[str, Any]],
    window_pages: int,
    source_id: str,
    source_sha256: str,
    raw_source_path: str,
) -> list[dict[str, Any]]:
    if window_pages <= 0:
        raise ValueError("window_pages must be positive")
    sections: list[dict[str, Any]] = []
    total = len(pages)
    for i in range(0, total, window_pages):
        group = pages[i : i + window_pages]
        start = group[0]["page"]
        end = group[-1]["page"]
        title = f"Pages {start}-{end}"
        section_id = stable_id(doc_id, title)
        texts = [p["text"] for p in group]
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": f"{doc_path}/{title}",
                "title": title,
                "level": 1,
                "start_page": start,
                "end_page": end,
                "summary": short_summary(title, texts),
                "source_id": source_id,
                "source_sha256": source_sha256,
                "raw_source_path": raw_source_path,
                "metadata": {
                    "window_pages": window_pages,
                    "summary_kind": "extractive_boundary_window",
                    "summary_model": "none",
                },
                "text": "\n".join(texts),
            }
        )
    return sections


def make_chunks(
    doc_id: str,
    section: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    windows = token_windows(section["text"], size=chunk_size, overlap=chunk_overlap)
    chunks: list[dict[str, Any]] = []
    total = max(1, len(windows))
    page_span = max(1, section["end_page"] - section["start_page"] + 1)
    for idx, window in enumerate(windows):
        approx_page_start = section["start_page"] + math.floor(idx * page_span / total)
        approx_page_end = min(section["end_page"], approx_page_start)
        chunk_id = stable_id(section["section_id"], str(idx), window.text[:80])
        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "section_id": section["section_id"],
                "path": section["path"],
                "page_start": approx_page_start,
                "page_end": approx_page_end,
                "chunk_index": idx,
                "text": window.text,
                "source_id": section["source_id"],
                "source_sha256": section["source_sha256"],
                "raw_source_path": section["raw_source_path"],
                "metadata": {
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
            }
        )
    return chunks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest(
    pdf_dir: Path,
    db_path: Path,
    artifacts_dir: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    window_pages: int = 3,
    limit: int | None = None,
) -> dict[str, int]:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if limit:
        pdfs = pdfs[:limit]
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_sources_dir = artifacts_dir / "raw_sources"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    documents: list[dict[str, Any]] = []
    sections_out: list[dict[str, Any]] = []
    chunks_out: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    ingested_at_unix = int(time.time())

    for pdf in tqdm(pdfs, desc="Ingesting PDFs"):
        source_record = preserve_raw_source(pdf, raw_sources_dir)
        source_record["ingested_at_unix"] = ingested_at_unix
        source_record["extractor"] = "pypdf"
        source_manifest.append(source_record)
        pages = read_pdf_pages(pdf)
        title = infer_title(pdf.name, pages)
        doc_id = stable_id(source_record["source_sha256"], title)
        doc_path = f"/corpus/{pdf.stem}"
        first_page_text = pages[0]["text"] if pages else ""
        metadata = infer_doc_metadata(pdf, title, first_page_text)
        metadata["source_pointer"] = {
            "source_id": source_record["source_id"],
            "source_sha256": source_record["source_sha256"],
            "raw_source_path": source_record["stored_path"],
        }
        documents.append(
            {
                "doc_id": doc_id,
                "source_id": source_record["source_id"],
                "source_sha256": source_record["source_sha256"],
                "path": doc_path,
                "filename": pdf.name,
                "title": title,
                "doc_type": "pdf",
                "source_uri": str(pdf.resolve()),
                "raw_source_path": source_record["stored_path"],
                "page_count": len(pages),
                "metadata": metadata,
            }
        )
        sections = make_page_window_sections(
            doc_id,
            doc_path,
            pages,
            window_pages,
            source_id=source_record["source_id"],
            source_sha256=source_record["source_sha256"],
            raw_source_path=source_record["stored_path"],
        )
        for section in sections:
            section_record = {k: v for k, v in section.items() if k != "text"}
            sections_out.append(section_record)
            chunks_out.extend(make_chunks(doc_id, section, chunk_size, chunk_overlap))

    docs_df = pd.DataFrame(documents)
    sections_df = pd.DataFrame(sections_out)
    chunks_df = pd.DataFrame(chunks_out)

    for df in (docs_df, sections_df, chunks_df):
        if "metadata" in df.columns:
            df["metadata"] = df["metadata"].apply(lambda x: json.dumps(x, ensure_ascii=False))

    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.register("documents_df", docs_df)
    con.register("sections_df", sections_df)
    con.register("chunks_df", chunks_df)
    con.execute("CREATE TABLE documents AS SELECT * FROM documents_df")
    con.execute("CREATE TABLE sections AS SELECT * FROM sections_df")
    con.execute("CREATE TABLE chunks AS SELECT * FROM chunks_df")
    con.close()

    docs_df.to_parquet(artifacts_dir / "documents.parquet", index=False)
    sections_df.to_parquet(artifacts_dir / "sections.parquet", index=False)
    chunks_df.to_parquet(artifacts_dir / "chunks.parquet", index=False)
    write_jsonl(artifacts_dir / "documents.jsonl", documents)
    write_jsonl(artifacts_dir / "sections.jsonl", sections_out)
    write_jsonl(artifacts_dir / "chunks.jsonl", chunks_out)
    write_jsonl(artifacts_dir / "source_manifest.jsonl", source_manifest)

    return {
        "sources": len(source_manifest),
        "documents": len(documents),
        "sections": len(sections_out),
        "chunks": len(chunks_out),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDFs into the benchmark artifacts.")
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=Path("artifacts/rag_benchmark.duckdb"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=100)
    parser.add_argument("--window-pages", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = ingest(
        pdf_dir=args.pdf_dir,
        db_path=args.db,
        artifacts_dir=args.artifacts_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        window_pages=args.window_pages,
        limit=args.limit,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
