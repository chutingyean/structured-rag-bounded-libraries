from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import duckdb
import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

try:
    from .build_fulltext_paperlib import clean_text, write_tables
    from .build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from .chunking import normalize_ws, short_summary, token_windows
    from .generate_summary_embeddings import hashing_embedding
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from build_fulltext_paperlib import clean_text, write_tables
    from build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from chunking import normalize_ws, short_summary, token_windows
    from generate_summary_embeddings import hashing_embedding
    from ingest import stable_id


USER_AGENT = "RAG-Test mixed_real_v2 corpus builder (research prototype)"

MEETINGBANK_URLS = [
    "https://huggingface.co/datasets/huuuyeah/meetingbank/resolve/main/validation.json",
    "https://huggingface.co/datasets/huuuyeah/meetingbank/resolve/main/test.json",
]

OPENWETWARE_PAGES = [
    "PCR_Protocol",
    "PCR",
    "Miniprep/GET_buffer",
    "Griffitts:Gel_electrophoresis",
    "Cloning_Protocol",
    "ICSynBio:Protocols",
    "PCR_Overlap_Extension",
    "Knight:Agarose_gel_electrophoresis",
]

FIGSHARE_INTERVIEW_ARTICLES = [
    19773664,
    19623558,
    21708050,
    1522638,
    24884196,
    28768148,
]

FIGSHARE_LAB_ARTICLES = [
    3979536,
    4037268,
    4055772,
    1558302,
    1558082,
    3840333,
    20280147,
]

SOURCE_LICENSES = {
    "paper": "original paper source license; local benchmark reuse",
    "meetingbank": "CC BY-NC-SA 4.0 according to HuggingFace dataset card",
    "datastorre_interview": "CC BY 4.0",
    "figshare_interview": "CC BY 4.0 via Figshare article metadata",
    "figshare_lab": "CC BY 4.0 via Figshare article metadata",
    "openwetware": "CC BY-SA 3.0 or later / GFDL according to OpenWetWare copyrights page",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def request_bytes(url: str, timeout: int = 60) -> bytes:
    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return response.content


def safe_suffix(filename: str, default: str = ".txt") -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix else default


def docx_to_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", ns):
        text = "".join(t.text or "" for t in p.findall(".//w:t", ns))
        text = normalize_ws(text)
        if text:
            paragraphs.append(text)
    return normalize_ws("\n".join(paragraphs))


def pdf_to_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return clean_text("\n".join(pages))


def csv_to_text(data: bytes, filename: str, max_rows: int = 80) -> str:
    text = data.decode("utf-8", errors="ignore")
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except Exception:
        return clean_text(text)
    if not rows:
        return ""
    output = [f"Dataset file: {filename}"]
    header = rows[0]
    output.append("Columns: " + ", ".join(header[:24]))
    for index, row in enumerate(rows[1 : max_rows + 1], start=1):
        cells = []
        for key, value in zip(header, row):
            value = normalize_ws(value)
            if value:
                cells.append(f"{key}: {value}")
        if cells:
            output.append(f"Observation {index}: " + "; ".join(cells[:20]))
    return clean_text("\n".join(output))


def xlsx_to_text(data: bytes, filename: str, max_rows: int = 80) -> str:
    try:
        frames = pd.read_excel(io.BytesIO(data), sheet_name=None, nrows=max_rows)
    except Exception:
        return f"Spreadsheet file: {filename}"
    output = [f"Spreadsheet file: {filename}"]
    for sheet, df in frames.items():
        output.append(f"Sheet: {sheet}")
        output.append("Columns: " + ", ".join(str(c) for c in df.columns[:24]))
        for idx, row in df.head(max_rows).iterrows():
            cells = []
            for col, value in row.items():
                if pd.isna(value):
                    continue
                cells.append(f"{col}: {normalize_ws(str(value))}")
            if cells:
                output.append(f"Row {idx}: " + "; ".join(cells[:20]))
    return clean_text("\n".join(output))


def bytes_to_text(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".docx":
        return docx_to_text(data)
    if suffix == ".pdf":
        return pdf_to_text(data)
    if suffix == ".csv":
        return csv_to_text(data, filename)
    if suffix in {".xlsx", ".xls"}:
        return xlsx_to_text(data, filename)
    return clean_text(data.decode("utf-8", errors="ignore"))


def read_jsonl_bytes(data: bytes, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(rows) >= limit:
            break
    return rows


def hf_parquet_rows(url: str, limit: int) -> list[dict[str, Any]]:
    data = request_bytes(url, timeout=120)
    df = pd.read_parquet(io.BytesIO(data))
    return df.head(limit).replace({pd.NA: None}).to_dict(orient="records")


def figshare_article(article_id: int) -> dict[str, Any]:
    response = requests.get(f"https://api.figshare.com/v2/articles/{article_id}", timeout=60)
    response.raise_for_status()
    return response.json()


def datastorre_interview_files(limit: int) -> list[dict[str, str]]:
    base = "https://datastorre.stir.ac.uk"
    html_text = request_bytes(f"{base}/handle/11667/239", timeout=60).decode("utf-8", errors="ignore")
    hrefs: list[str] = []
    for match in re.finditer(r'href="([^"]+\.docx)"', html_text):
        href = html.unescape(match.group(1))
        if href not in hrefs:
            hrefs.append(href)
    return [
        {
            "url": base + href,
            "filename": unquote(Path(urlparse(href).path).name),
            "article_title": "Qualitative Interview Transcripts for Faith and Out-of-High-School Transition",
        }
        for href in hrefs[:limit]
    ]


def figshare_files(article_ids: list[int], limit: int, extensions: set[str]) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for article_id in article_ids:
        article = figshare_article(article_id)
        license_name = (article.get("license") or {}).get("name") or ""
        for file_row in article.get("files") or []:
            filename = str(file_row.get("name") or "")
            if Path(filename).suffix.lower() not in extensions:
                continue
            files.append(
                {
                    "url": file_row.get("download_url"),
                    "filename": filename,
                    "article_id": article_id,
                    "article_title": article.get("title") or f"Figshare article {article_id}",
                    "license": license_name,
                }
            )
            if len(files) >= limit:
                return files
    return files


def select_papers(source_artifacts_dir: Path, count: int) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    docs_df = pd.read_parquet(source_artifacts_dir / "documents.parquet").head(count)
    doc_ids = {str(doc_id) for doc_id in docs_df["doc_id"].tolist()}

    def records(path: str) -> list[dict[str, Any]]:
        df = pd.read_parquet(source_artifacts_dir / path)
        return df[df["doc_id"].astype(str).isin(doc_ids)].replace({pd.NA: None}).to_dict(orient="records")

    docs = docs_df.replace({pd.NA: None}).to_dict(orient="records")
    paper_sources = {str(row.get("source_id") or "") for row in docs}
    source_manifest = []
    manifest_path = source_artifacts_dir / "source_manifest.jsonl"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("source_id") or "") in paper_sources:
                    source_manifest.append(row)

    concept_payload = {}
    concept_path = source_artifacts_dir / "concept_hints.generated.json"
    if concept_path.exists():
        concept_payload = json.loads(concept_path.read_text(encoding="utf-8"))
    return (
        docs,
        records("sections.parquet"),
        records("chunks.parquet"),
        records("section_summaries.parquet"),
        records("summary_embeddings.parquet"),
        source_manifest,
        concept_payload,
    )


def make_public_record(
    *,
    source_kind: str,
    title: str,
    text: str,
    filename: str,
    source_uri: str,
    license_name: str,
    collection: str,
    metadata: dict[str, Any],
    raw_bytes: bytes,
) -> dict[str, Any]:
    text = clean_text(text)
    source_sha = sha256_bytes(raw_bytes or text.encode("utf-8"))
    source_id = stable_id(source_kind, source_uri, source_sha)
    doc_id = stable_id(source_id, title, source_sha[:12])
    material_type = source_kind
    path = f"/mixed_real_v2/{slugify(source_kind, 'source')}/{slugify(collection, 'collection')}/{slugify(title, doc_id)}"
    aliases = dedupe_strings(
        [
            title,
            filename,
            source_kind,
            collection,
            *(metadata.get("aliases") or []),
        ],
        limit=80,
    )
    full_metadata = {
        **metadata,
        "aliases": aliases,
        "authors": metadata.get("authors") or [collection],
        "primary_category": metadata.get("primary_category") or f"mixed_real.{source_kind}",
        "categories": dedupe_strings(
            [
                "mixed_real_v2",
                f"mixed_real.{source_kind}",
                collection,
                *(metadata.get("categories") or []),
            ],
            limit=40,
        ),
        "published_at": metadata.get("published_at") or "2026-05-22T00:00:00Z",
        "updated_at": metadata.get("updated_at") or "2026-05-22T00:00:00Z",
        "source_collection": collection,
        "source_license": license_name,
        "source_kind": source_kind,
        "material_type": material_type,
        "synthetic": False,
    }
    return {
        "doc_id": doc_id,
        "source_id": source_id,
        "source_sha256": source_sha,
        "path": path,
        "filename": filename,
        "title": title,
        "doc_type": source_kind,
        "source_uri": source_uri,
        "raw_bytes": raw_bytes or text.encode("utf-8"),
        "text": text,
        "metadata": full_metadata,
    }


def fetch_meetings(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    per_url = max(1, count // max(1, len(MEETINGBANK_URLS)) + 2)
    for url in MEETINGBANK_URLS:
        for item in read_jsonl_bytes(request_bytes(url, timeout=120), per_url):
            uid = str(item.get("uid") or f"meeting-{len(rows)}")
            transcript = str(item.get("transcript") or "")
            summary = str(item.get("summary") or "")
            title = f"MeetingBank {uid}"
            text = normalize_ws(f"Summary: {summary}\n\nTranscript: {transcript}")
            raw_bytes = json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")
            rows.append(
                make_public_record(
                    source_kind="meeting_transcript",
                    title=title,
                    text=text,
                    filename=f"{slugify(uid, 'meeting')}.json",
                    source_uri=f"{url}#{uid}",
                    license_name=SOURCE_LICENSES["meetingbank"],
                    collection="meetingbank",
                    metadata={
                        "aliases": [uid, "city council meeting", "municipal meeting", "agenda summary"],
                        "primary_category": "mixed_real.meeting",
                        "categories": ["meetingbank", "meeting_transcript", "municipal_minutes"],
                    },
                    raw_bytes=raw_bytes,
                )
            )
            if len(rows) >= count:
                return rows
    return rows


def fetch_qmsum_meetings(count: int) -> list[dict[str, Any]]:
    url = "https://huggingface.co/datasets/pszemraj/qmsum-cleaned/resolve/main/data/validation-00000-of-00001.parquet"
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(hf_parquet_rows(url, count), start=1):
        title = str(item.get("id") or item.get("meeting_id") or f"QMSum meeting {idx}")
        text = normalize_ws(
            " ".join(
                str(item.get(key) or "")
                for key in ["input", "query", "output", "text", "summary", "document"]
            )
        )
        if not text:
            continue
        raw_bytes = json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")
        rows.append(
            make_public_record(
                source_kind="meeting_transcript",
                title=f"QMSum {title}",
                text=text,
                filename=f"qmsum-{slugify(title, str(idx))}.json",
                source_uri=f"{url}#{idx}",
                license_name="Apache-2.0 for pszemraj/qmsum-cleaned dataset card; underlying meeting sources require care",
                collection="qmsum_cleaned",
                metadata={
                    "aliases": [title, "query-focused meeting summary", "meeting transcript"],
                    "primary_category": "mixed_real.meeting",
                    "categories": ["qmsum", "meeting_transcript", "meeting_summary"],
                },
                raw_bytes=raw_bytes,
            )
        )
    return rows


def fetch_interviews(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for file_row in datastorre_interview_files(limit=min(6, count)):
        data = request_bytes(file_row["url"], timeout=60)
        rows.append(
            make_public_record(
                source_kind="interview_transcript",
                title=Path(file_row["filename"]).stem,
                text=bytes_to_text(data, file_row["filename"]),
                filename=file_row["filename"],
                source_uri=file_row["url"],
                license_name=SOURCE_LICENSES["datastorre_interview"],
                collection="datastorre_faith_transition_interviews",
                metadata={
                    "aliases": [file_row["article_title"], Path(file_row["filename"]).stem, "qualitative interview"],
                    "primary_category": "mixed_real.interview",
                    "categories": ["interview_transcript", "qualitative_data", "datastorre"],
                    "source_article_title": file_row["article_title"],
                },
                raw_bytes=data,
            )
        )
        if len(rows) >= count:
            return rows
    remaining = count - len(rows)
    if remaining > 0:
        for file_row in figshare_files(FIGSHARE_INTERVIEW_ARTICLES, remaining, {".docx", ".pdf"}):
            data = request_bytes(str(file_row["url"]), timeout=60)
            rows.append(
                make_public_record(
                    source_kind="interview_transcript",
                    title=f"{file_row['article_title']} - {Path(file_row['filename']).stem}",
                    text=bytes_to_text(data, file_row["filename"]),
                    filename=file_row["filename"],
                    source_uri=str(file_row["url"]),
                    license_name=str(file_row.get("license") or SOURCE_LICENSES["figshare_interview"]),
                    collection=f"figshare_{file_row['article_id']}",
                    metadata={
                        "aliases": [file_row["article_title"], file_row["filename"], "qualitative interview"],
                        "primary_category": "mixed_real.interview",
                        "categories": ["interview_transcript", "qualitative_data", "figshare"],
                        "source_article_id": file_row["article_id"],
                        "source_article_title": file_row["article_title"],
                    },
                    raw_bytes=data,
                )
            )
            if len(rows) >= count:
                break
    return rows


def fetch_openwetware_pages(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for page in OPENWETWARE_PAGES[:count]:
        url = f"https://openwetware.org/wiki/{page}?action=raw"
        data = request_bytes(url, timeout=60)
        text = data.decode("utf-8", errors="ignore")
        rows.append(
            make_public_record(
                source_kind="lab_doc",
                title=f"OpenWetWare {page.replace('_', ' ')}",
                text=text,
                filename=f"{slugify(page, 'openwetware')}.wiki",
                source_uri=url,
                license_name=SOURCE_LICENSES["openwetware"],
                collection="openwetware_protocols",
                metadata={
                    "aliases": [page, "lab protocol", "openwetware"],
                    "primary_category": "mixed_real.lab_doc",
                    "categories": ["lab_doc", "protocol", "openwetware"],
                },
                raw_bytes=data,
            )
        )
    return rows


def fetch_lab_docs(count: int) -> list[dict[str, Any]]:
    rows = fetch_openwetware_pages(min(count, len(OPENWETWARE_PAGES)))
    remaining = count - len(rows)
    if remaining <= 0:
        return rows
    for file_row in figshare_files(FIGSHARE_LAB_ARTICLES, remaining, {".csv", ".xlsx", ".pdf"}):
        data = request_bytes(str(file_row["url"]), timeout=60)
        rows.append(
            make_public_record(
                source_kind="lab_doc",
                title=f"{file_row['article_title']} - {Path(file_row['filename']).stem}",
                text=bytes_to_text(data, file_row["filename"]),
                filename=file_row["filename"],
                source_uri=str(file_row["url"]),
                license_name=str(file_row.get("license") or SOURCE_LICENSES["figshare_lab"]),
                collection=f"figshare_lab_{file_row['article_id']}",
                metadata={
                    "aliases": [file_row["article_title"], file_row["filename"], "lab dataset", "field lab record"],
                    "primary_category": "mixed_real.lab_doc",
                    "categories": ["lab_doc", "lab_dataset", "figshare"],
                    "source_article_id": file_row["article_id"],
                    "source_article_title": file_row["article_title"],
                },
                raw_bytes=data,
            )
        )
        if len(rows) >= count:
            return rows
    return rows


def split_text_sections(text: str, max_section_tokens: int) -> list[tuple[str, str]]:
    text = clean_text(text)
    if not text:
        return []
    heading_parts = re.split(r"(?:^|\n)\s*(?:#{1,3}\s+|={2,}\s*)(.+?)(?:\n|$)", text)
    sections: list[tuple[str, str]] = []
    if len(heading_parts) >= 3:
        preface = clean_text(heading_parts[0])
        if preface:
            sections.append(("Document Overview", preface))
        for idx in range(1, len(heading_parts), 2):
            title = clean_text(heading_parts[idx])[:90] or f"Section {len(sections) + 1}"
            body = clean_text(heading_parts[idx + 1] if idx + 1 < len(heading_parts) else "")
            if body:
                sections.append((title, body))
    if not sections:
        words = text.split()
        for start in range(0, len(words), max_section_tokens):
            body = " ".join(words[start : start + max_section_tokens])
            if body:
                sections.append((f"Text Window {len(sections) + 1}", body))
    expanded: list[tuple[str, str]] = []
    for title, body in sections:
        words = body.split()
        if len(words) <= max_section_tokens:
            expanded.append((title, body))
            continue
        for start in range(0, len(words), max_section_tokens):
            expanded.append((f"{title} {len(expanded) + 1}", " ".join(words[start : start + max_section_tokens])))
    return expanded


def normalize_embedding_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        item = dict(row)
        if not isinstance(item.get("embedding"), str):
            item["embedding"] = json.dumps(item.get("embedding"), ensure_ascii=False)
        output.append(item)
    return output


def add_public_docs(
    records: list[dict[str, Any]],
    out_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    max_section_tokens: int,
    generated_at: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    structured_catalog: dict[str, Any] = {}
    raw_dir = out_dir / "raw_sources" / "public_mixed"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        raw_path = raw_dir / f"{record['source_sha256']}{safe_suffix(record['filename'])}"
        if not raw_path.exists():
            raw_path.write_bytes(record["raw_bytes"])
        metadata = dict(record["metadata"])
        metadata["source_pointer"] = {
            "source_id": record["source_id"],
            "source_sha256": record["source_sha256"],
            "raw_source_path": str(raw_path.resolve()),
        }
        documents.append(
            {
                "doc_id": record["doc_id"],
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "path": record["path"],
                "filename": record["filename"],
                "title": record["title"],
                "doc_type": record["doc_type"],
                "source_uri": record["source_uri"],
                "raw_source_path": str(raw_path.resolve()),
                "page_count": max(1, min(200, len(record["text"].split()) // 500 + 1)),
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        source_manifest.append(
            {
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "original_path": record["source_uri"],
                "stored_path": str(raw_path.resolve()),
                "original_filename": record["filename"],
                "doc_type": record["doc_type"],
                "file_size": raw_path.stat().st_size,
                "ingested_at_unix": generated_at,
                "extractor": "public_mixed_real_v2",
                "source_license": metadata.get("source_license"),
            }
        )
        catalog_record = {
            "title": record["title"],
            "abstract": record["text"][:3000],
            "authors": metadata.get("authors") or [],
            "primary_category": metadata.get("primary_category"),
            "categories": metadata.get("categories") or [],
            "arxiv_id": record["doc_id"],
        }
        catalog = make_catalog(catalog_record)
        for section_index, (section_title, section_text) in enumerate(split_text_sections(record["text"], max_section_tokens), start=1):
            section_id = stable_id(record["doc_id"], section_title, str(section_index), section_text[:100])
            section_path = f"{record['path']}/{slugify(section_title, f'section-{section_index}')}"
            section = {
                "section_id": section_id,
                "doc_id": record["doc_id"],
                "parent_section_id": None,
                "path": section_path,
                "title": section_title,
                "level": 1,
                "start_page": section_index,
                "end_page": section_index,
                "summary": short_summary(section_title, [section_text]),
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "raw_source_path": str(raw_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "mixed_real_v2_public_section",
                        "summary_model": "deterministic-extractive-v1",
                        "section_parser": "heading_or_window_v1",
                        "doc_type": record["doc_type"],
                        "synthetic": False,
                    },
                    ensure_ascii=False,
                ),
            }
            sections.append(section)
            for chunk_index, window in enumerate(token_windows(section_text, size=chunk_size, overlap=chunk_overlap)):
                chunk_text = clean_text(window.text)
                if not chunk_text:
                    continue
                chunks.append(
                    {
                        "chunk_id": stable_id(section_id, str(chunk_index), chunk_text[:100]),
                        "doc_id": record["doc_id"],
                        "section_id": section_id,
                        "path": section_path,
                        "page_start": section_index,
                        "page_end": section_index,
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                        "source_id": record["source_id"],
                        "source_sha256": record["source_sha256"],
                        "raw_source_path": str(raw_path.resolve()),
                        "metadata": json.dumps(
                            {
                                "token_start": window.token_start,
                                "token_end": window.token_end,
                                "source_pointer": {
                                    "source_id": record["source_id"],
                                    "source_sha256": record["source_sha256"],
                                    "section_id": section_id,
                                },
                                "doc_type": record["doc_type"],
                                "synthetic": False,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            summary_text = normalize_ws(
                " ".join(
                    [
                        record["title"],
                        section_title,
                        section["summary"],
                        metadata.get("primary_category", ""),
                        " ".join(metadata.get("categories") or []),
                        " ".join(metadata.get("aliases") or []),
                        make_summary_text(catalog_record, catalog),
                    ]
                )
            )[:3000]
            summary_id = stable_id(section_id, "summary", record["source_sha256"][:12])
            summaries.append(
                {
                    "summary_id": summary_id,
                    "section_id": section_id,
                    "doc_id": record["doc_id"],
                    "source_id": record["source_id"],
                    "source_sha256": record["source_sha256"],
                    "raw_source_path": str(raw_path.resolve()),
                    "path": section_path,
                    "title": section_title,
                    "level": 1,
                    "start_page": section_index,
                    "end_page": section_index,
                    "summary": section["summary"],
                    "summary_text": summary_text,
                    "key_entities": catalog["entities"],
                    "methods": catalog["methods"],
                    "datasets_tools_metrics": catalog["datasets_tools_metrics"],
                    "routing_phrases": dedupe_strings([*catalog["routing_phrases"], *(metadata.get("aliases") or [])], limit=80),
                    "summary_kind": "mixed_real_v2_summary",
                    "summary_model": "deterministic-extractive-v1",
                    "summary_provider": "deterministic",
                    "summary_target_words": 120,
                    "input_sha256": sha256_text(section_text),
                    "prompt_sha256": "",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {
                        "script": "src/build_mixed_real_v2_corpus.py",
                        "provider": "deterministic",
                        "model": "deterministic-extractive-v1",
                        "synthetic": False,
                    },
                    "prompt": "",
                }
            )
            embeddings.append(
                {
                    "embedding_id": stable_id(summary_id, "hashing", record["source_sha256"][:12]),
                    "summary_id": summary_id,
                    "section_id": section_id,
                    "doc_id": record["doc_id"],
                    "source_id": record["source_id"],
                    "source_sha256": record["source_sha256"],
                    "path": section_path,
                    "embedding": hashing_embedding(summary_text, 384),
                    "embedding_dim": 384,
                    "embedding_provider": "hashing",
                    "embedding_model": "hashing-tfidf-style-384",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {"script": "src/build_mixed_real_v2_corpus.py", "provider": "hashing"},
                }
            )
        hints = dedupe_strings(
            [
                record["title"],
                record["filename"],
                record["doc_type"],
                metadata.get("source_collection", ""),
                metadata.get("source_license", ""),
                *(metadata.get("aliases") or []),
                *(metadata.get("categories") or []),
                *catalog["core_problem"],
                *catalog["methods"],
                *catalog["entities"],
                *catalog["routing_phrases"],
            ],
            limit=100,
        )
        concept_hints[record["title"]] = hints
        concept_hints[record["doc_id"]] = hints
        structured_catalog[record["title"]] = {
            "doc_alias": record["title"],
            "title_abstract_intro": {
                "core_problem": catalog["core_problem"],
                "methods": catalog["methods"],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
            "method_contribution": {
                "core_problem": catalog["core_problem"][:4],
                "methods": catalog["methods"],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
            "datasets_tools_metrics_entities": {
                "core_problem": [],
                "methods": [],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
        }
    return documents, sections, chunks, summaries, embeddings, source_manifest, concept_hints, structured_catalog


def copy_paper_raw_sources(paper_docs: list[dict[str, Any]], out_dir: Path) -> None:
    raw_dir = out_dir / "raw_sources" / "paper"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for doc in paper_docs:
        raw = Path(str(doc.get("raw_source_path") or ""))
        if raw.exists():
            target = raw_dir / raw.name
            if not target.exists():
                shutil.copy2(raw, target)


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    generated_at = int(time.time())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paper_docs, paper_sections, paper_chunks, paper_summaries, paper_embeddings, paper_manifest, paper_concepts = select_papers(
        args.source_artifacts_dir,
        args.paper_count,
    )
    copy_paper_raw_sources(paper_docs, args.out_dir)
    meeting_records = fetch_meetings(args.meeting_count)
    public_records = [
        *meeting_records,
        *fetch_interviews(args.interview_count),
        *fetch_lab_docs(args.lab_doc_count),
    ]
    # If MeetingBank had fewer rows for any reason, fill with QMSum.
    meeting_count = sum(1 for row in public_records if row["doc_type"] == "meeting_transcript")
    if meeting_count < args.meeting_count:
        public_records.extend(fetch_qmsum_meetings(args.meeting_count - meeting_count))

    public_docs, public_sections, public_chunks, public_summaries, public_embeddings, public_manifest, public_hints, public_catalog = add_public_docs(
        public_records,
        args.out_dir,
        args.chunk_size,
        args.chunk_overlap,
        args.max_section_tokens,
        generated_at,
    )
    documents = [*paper_docs, *public_docs]
    sections = [*paper_sections, *public_sections]
    chunks = [*paper_chunks, *public_chunks]
    summaries = [*paper_summaries, *public_summaries]
    embeddings = [*paper_embeddings, *public_embeddings]
    source_manifest = [*paper_manifest, *public_manifest]

    write_tables(args.out_dir, documents, sections, chunks, summaries, normalize_embedding_rows(embeddings), source_manifest)

    concept_payload = {
        "generator": {
            "provider": "deterministic",
            "model": "mixed-real-v2-catalog-v1",
            "source_layers": ["papers", "meeting transcripts", "interview transcripts", "lab docs"],
            "generated_at_unix": generated_at,
            "script": "src/build_mixed_real_v2_corpus.py",
        },
        "catalog_schema_version": 2,
        "structured_catalog": {**(paper_concepts.get("structured_catalog") or {}), **public_catalog},
        "concept_hints": {**(paper_concepts.get("concept_hints") or {}), **public_hints},
        "provenance": {
            "paper_source_artifacts_dir": str(args.source_artifacts_dir),
            "paper_count": len(paper_docs),
            "meeting_count": sum(1 for row in public_docs if row["doc_type"] == "meeting_transcript"),
            "interview_count": sum(1 for row in public_docs if row["doc_type"] == "interview_transcript"),
            "lab_doc_count": sum(1 for row in public_docs if row["doc_type"] == "lab_doc"),
            "synthetic": False,
            "script": "src/build_mixed_real_v2_corpus.py",
        },
        "prompts": {},
    }
    (args.out_dir / "concept_hints.generated.json").write_text(json.dumps(concept_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    doc_type_counts: dict[str, int] = {}
    for doc in documents:
        doc_type = str(doc.get("doc_type") or "")
        doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1
    manifest = {
        "benchmark": "mixed_real_v2",
        "created_at_unix": generated_at,
        "script": "src/build_mixed_real_v2_corpus.py",
        "source_artifacts_dir": str(args.source_artifacts_dir),
        "out_dir": str(args.out_dir),
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "section_summaries": len(summaries),
        "doc_type_counts": doc_type_counts,
        "source_licenses": SOURCE_LICENSES,
        "build_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "This is a real public mixed corpus, but QA labels are deterministic silver labels.",
            "MeetingBank is non-commercial/share-alike; use as a research benchmark source, not a product fixture.",
            "OpenWetWare is share-alike; redistribution of derived text should preserve license obligations.",
        ],
    }
    (args.out_dir / "mixed_real_v2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build mixed_real_v2 from public papers, meeting transcripts, interviews, and lab docs.")
    parser.add_argument("--source-artifacts-dir", type=Path, default=Path("artifacts_fulltext_paperlib_100"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--paper-count", type=int, default=30)
    parser.add_argument("--meeting-count", type=int, default=12)
    parser.add_argument("--interview-count", type=int, default=10)
    parser.add_argument("--lab-doc-count", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--max-section-tokens", type=int, default=900)
    return parser.parse_args()


def main() -> None:
    manifest = build(parse_args())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
