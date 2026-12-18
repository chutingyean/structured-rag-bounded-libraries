from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib import request

import duckdb
import pandas as pd

try:
    from .chunking import normalize_ws, tokenize, token_windows
    from .generate_summary_embeddings import hashing_embedding
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, tokenize, token_windows
    from generate_summary_embeddings import hashing_embedding
    from ingest import stable_id


ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "RAG-Test paper-library boundary benchmark (local research prototype; contact: local)"
STOPWORDS = {
    "about",
    "across",
    "after",
    "also",
    "among",
    "analysis",
    "approach",
    "based",
    "between",
    "both",
    "can",
    "compare",
    "data",
    "different",
    "discusses",
    "evidence",
    "find",
    "from",
    "have",
    "into",
    "large",
    "learning",
    "model",
    "models",
    "paper",
    "papers",
    "present",
    "propose",
    "proposed",
    "provide",
    "retrieval",
    "show",
    "shows",
    "study",
    "system",
    "systems",
    "that",
    "their",
    "these",
    "this",
    "through",
    "using",
    "what",
    "which",
    "with",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def slugify(value: str, fallback: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return value[:90] or fallback


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_arxiv_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if args.cache_path.exists() and not args.refresh:
        rows = load_json(args.cache_path)
        if isinstance(rows, list) and len(rows) >= args.count:
            return rows[: args.count]
        if isinstance(rows, list):
            for row in rows:
                arxiv_id = row.get("arxiv_id")
                if not arxiv_id or arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)
                collected.append(row)

    start = len(collected)
    while len(collected) < args.count:
        batch_size = min(args.batch_size, args.count - len(collected) + 20)
        query_params = {
            "search_query": args.search_query,
            "start": start,
            "max_results": batch_size,
            "sortBy": args.sort_by,
            "sortOrder": args.sort_order,
        }
        url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(query_params)}"
        xml_text = fetch_url_text(url, timeout=args.timeout, retries=args.retries, retry_sleep=args.retry_sleep)
        batch = parse_arxiv_feed(xml_text)
        if not batch:
            break
        for row in batch:
            arxiv_id = row["arxiv_id"]
            if arxiv_id in seen_ids:
                continue
            seen_ids.add(arxiv_id)
            collected.append(row)
            if len(collected) >= args.count:
                break
        start += len(batch)
        if len(batch) < batch_size:
            break
        if args.sleep_seconds:
            time.sleep(args.sleep_seconds)

    if len(collected) < args.count:
        raise RuntimeError(f"Only fetched {len(collected)} arXiv records, expected {args.count}")
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    args.cache_path.write_text(json.dumps(collected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return collected[: args.count]


def fetch_url_text(url: str, timeout: int, retries: int, retry_sleep: float) -> str:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/atom+xml, application/xml;q=0.9, text/xml;q=0.8, */*;q=0.5",
    }
    last_error: Exception | None = None
    for attempt in range(max(1, retries) + 1):
        try:
            req = request.Request(url, headers=headers)
            with request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= retries:
                raise
            retry_after = exc.headers.get("Retry-After")
            sleep_for = float(retry_after) if retry_after and retry_after.isdigit() else retry_sleep * (attempt + 1)
            time.sleep(sleep_for)
        except URLError as exc:
            last_error = exc
            if attempt >= retries:
                raise
            time.sleep(retry_sleep * (attempt + 1))
    raise RuntimeError(f"Failed to fetch URL after retries: {url}") from last_error


def parse_arxiv_feed(xml_text: str) -> list[dict[str, Any]]:
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = text_of(entry, "atom:id", ns)
        arxiv_id = raw_id.rstrip("/").rsplit("/", 1)[-1]
        title = normalize_ws(text_of(entry, "atom:title", ns))
        abstract = normalize_ws(text_of(entry, "atom:summary", ns))
        published = text_of(entry, "atom:published", ns)
        updated = text_of(entry, "atom:updated", ns)
        authors = [
            normalize_ws(text_of(author, "atom:name", ns))
            for author in entry.findall("atom:author", ns)
            if normalize_ws(text_of(author, "atom:name", ns))
        ]
        categories = [
            category.attrib.get("term", "")
            for category in entry.findall("atom:category", ns)
            if category.attrib.get("term")
        ]
        primary_category = ""
        primary = entry.find("arxiv:primary_category", ns)
        if primary is not None:
            primary_category = primary.attrib.get("term", "")
        if not primary_category and categories:
            primary_category = categories[0]
        links = {
            link.attrib.get("title") or link.attrib.get("rel") or "link": link.attrib.get("href")
            for link in entry.findall("atom:link", ns)
            if link.attrib.get("href")
        }
        rows.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "published": published,
                "updated": updated,
                "primary_category": primary_category,
                "categories": categories,
                "abs_url": links.get("alternate") or raw_id,
                "pdf_url": links.get("pdf"),
            }
        )
    return rows


def text_of(node: ET.Element, path: str, ns: dict[str, str]) -> str:
    child = node.find(path, ns)
    return child.text if child is not None and child.text else ""


def build_artifacts(
    records: list[dict[str, Any]],
    artifacts_dir: Path,
    chunk_size: int = 180,
    chunk_overlap: int = 60,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_sources_dir = artifacts_dir / "raw_sources"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    structured_catalog: dict[str, dict[str, Any]] = {}
    generated_at = int(time.time())

    for idx, record in enumerate(records, start=1):
        raw_json = json.dumps(record, ensure_ascii=False, sort_keys=True)
        source_sha = sha256_text(raw_json)
        source_id = stable_id("arxiv", record["arxiv_id"], source_sha)
        doc_id = stable_id(record["arxiv_id"], record["title"], source_sha[:16])
        raw_source_path = raw_sources_dir / f"{source_sha}.json"
        if not raw_source_path.exists():
            raw_source_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        year = (record.get("published") or "undated")[:4]
        category = record.get("primary_category") or "unknown"
        title = record.get("title") or f"Untitled {idx}"
        abstract = record.get("abstract") or ""
        path = f"/paper_library/arxiv/{slugify(category, 'category')}/{year}/{slugify(title, doc_id)}"
        authors = record.get("authors") or []
        first_author = authors[0] if authors else ""
        aliases = [
            title,
            record["arxiv_id"],
            re.sub(r"v\d+$", "", record["arxiv_id"]),
            f"arXiv:{record['arxiv_id']}",
        ]
        if first_author:
            aliases.append(first_author)
            aliases.append(f"{first_author} et al.")
        metadata = {
            "aliases": aliases,
            "arxiv_id": record["arxiv_id"],
            "arxiv_ids": [record["arxiv_id"], re.sub(r"v\d+$", "", record["arxiv_id"])],
            "authors": authors,
            "primary_category": category,
            "categories": record.get("categories") or [],
            "published_at": record.get("published"),
            "updated_at": record.get("updated"),
            "source_collection": "arxiv_paper_library_silver",
            "source_pointer": {
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(raw_source_path.resolve()),
            },
        }
        documents.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "path": path,
                "filename": f"{record['arxiv_id'].replace('/', '_')}.json",
                "title": title,
                "doc_type": "arxiv_metadata_abstract",
                "source_uri": record.get("abs_url"),
                "raw_source_path": str(raw_source_path.resolve()),
                "page_count": 1,
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        source_manifest.append(
            {
                "source_id": source_id,
                "source_sha256": source_sha,
                "original_path": record.get("abs_url"),
                "stored_path": str(raw_source_path.resolve()),
                "original_filename": f"{record['arxiv_id']}.json",
                "doc_type": "arxiv_metadata_abstract",
                "ingested_at_unix": generated_at,
                "extractor": "arxiv_api",
            }
        )
        section_id = stable_id(doc_id, "abstract")
        section_text = make_document_text(record)
        summary_obj = make_catalog(record)
        summary_text = make_summary_text(record, summary_obj)
        section_path = f"{path}/Abstract"
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": section_path,
                "title": "Title and Abstract",
                "level": 1,
                "start_page": 1,
                "end_page": 1,
                "summary": summary_text,
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(raw_source_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "arxiv_title_abstract_catalog",
                        "summary_model": "deterministic-catalog-v1",
                        "arxiv_id": record["arxiv_id"],
                        "primary_category": category,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        windows = token_windows(section_text, size=chunk_size, overlap=chunk_overlap)
        for chunk_idx, window in enumerate(windows):
            chunk_id = stable_id(section_id, str(chunk_idx), window.text[:100])
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "path": section_path,
                    "page_start": 1,
                    "page_end": 1,
                    "chunk_index": chunk_idx,
                    "text": window.text,
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "raw_source_path": str(raw_source_path.resolve()),
                    "metadata": json.dumps(
                        {
                            "token_start": window.token_start,
                            "token_end": window.token_end,
                            "arxiv_id": record["arxiv_id"],
                            "primary_category": category,
                            "source_pointer": {
                                "source_id": source_id,
                                "source_sha256": source_sha,
                                "section_id": section_id,
                            },
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        summary_id = stable_id(section_id, "summary", source_sha[:12])
        summary_row = {
            "summary_id": summary_id,
            "section_id": section_id,
            "doc_id": doc_id,
            "source_id": source_id,
            "source_sha256": source_sha,
            "raw_source_path": str(raw_source_path.resolve()),
            "path": section_path,
            "title": "Title and Abstract",
            "level": 1,
            "start_page": 1,
            "end_page": 1,
            "summary": summary_obj["summary"],
            "summary_text": summary_text,
            "key_entities": summary_obj["entities"],
            "methods": summary_obj["methods"],
            "datasets_tools_metrics": summary_obj["datasets_tools_metrics"],
            "routing_phrases": summary_obj["routing_phrases"],
            "summary_kind": "deterministic_catalog_summary",
            "summary_model": "deterministic-catalog-v1",
            "summary_provider": "deterministic",
            "summary_target_words": 120,
            "input_sha256": sha256_text(section_text),
            "prompt_sha256": "",
            "generated_at_unix": generated_at,
            "cache_hit": False,
            "provenance": {
                "script": "src/build_paper_library_benchmark.py",
                "provider": "deterministic",
                "model": "deterministic-catalog-v1",
            },
            "prompt": "",
        }
        summaries.append(summary_row)
        embedding = hashing_embedding(summary_text, 384)
        embeddings.append(
            {
                "embedding_id": stable_id(summary_id, "hashing", sha256_text(json.dumps(embedding))),
                "summary_id": summary_id,
                "section_id": section_id,
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "path": section_path,
                "embedding": embedding,
                "embedding_dim": 384,
                "embedding_provider": "hashing",
                "embedding_model": "hashing-tfidf-style-384",
                "generated_at_unix": generated_at,
                "cache_hit": False,
                "provenance": {
                    "script": "src/build_paper_library_benchmark.py",
                    "provider": "hashing",
                    "model": "hashing-tfidf-style-384",
                },
            }
        )
        concept_alias = title
        hints = make_concept_hints(record, summary_obj)
        concept_hints[concept_alias] = hints
        concept_hints[record["arxiv_id"]] = hints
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

    write_artifact_tables(artifacts_dir, documents, sections, chunks, summaries, embeddings, source_manifest)
    catalog_payload = {
        "generator": {
            "provider": "deterministic",
            "model": "deterministic-catalog-v1",
            "source_layers": ["title", "abstract", "metadata"],
            "generated_at_unix": generated_at,
            "script": "src/build_paper_library_benchmark.py",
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
            "script": "src/build_paper_library_benchmark.py",
        },
        "prompts": {},
    }
    (artifacts_dir / "concept_hints.generated.json").write_text(
        json.dumps(catalog_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "section_summaries": len(summaries),
    }


def make_document_text(record: dict[str, Any]) -> str:
    return normalize_ws(
        "\n".join(
            [
                f"Title: {record.get('title')}",
                f"arXiv ID: {record.get('arxiv_id')}",
                f"Authors: {', '.join(record.get('authors') or [])}",
                f"Primary category: {record.get('primary_category')}",
                f"Categories: {', '.join(record.get('categories') or [])}",
                f"Published: {record.get('published')}",
                f"Abstract: {record.get('abstract')}",
            ]
        )
    )


def make_catalog(record: dict[str, Any]) -> dict[str, list[str] | str]:
    title = record.get("title") or ""
    abstract = record.get("abstract") or ""
    terms = salient_terms(f"{title} {abstract}", limit=20)
    title_terms = salient_terms(title, limit=8)
    entities = extract_entities(f"{title} {abstract}", record)
    methods = select_phrases(terms, ["retrieval", "rag", "generation", "reasoning", "alignment", "training", "agent", "ranking", "embedding"])
    datasets = extract_dataset_like(f"{title} {abstract}")
    metrics = select_phrases(terms, ["accuracy", "recall", "precision", "benchmark", "evaluation", "score"])
    systems = select_phrases(terms, ["system", "framework", "model", "agent", "pipeline", "architecture"])
    tools = select_phrases(terms, ["search", "retriever", "database", "graph", "index", "tool"])
    routing_phrases = dedupe_strings([*title_terms, *terms[:12], *entities[:8], record.get("primary_category") or ""])
    return {
        "summary": normalize_ws(f"{title}. {abstract}")[:1400],
        "core_problem": dedupe_strings([*title_terms, *terms[:8]]),
        "methods": dedupe_strings(methods or terms[:6]),
        "systems": dedupe_strings(systems),
        "datasets": dedupe_strings(datasets),
        "metrics": dedupe_strings(metrics),
        "tools": dedupe_strings(tools),
        "entities": dedupe_strings(entities),
        "datasets_tools_metrics": dedupe_strings([*datasets, *tools, *metrics, *systems]),
        "routing_phrases": routing_phrases,
    }


def make_summary_text(record: dict[str, Any], summary_obj: dict[str, Any]) -> str:
    parts = [
        record.get("title") or "",
        record.get("arxiv_id") or "",
        record.get("primary_category") or "",
        " ".join(record.get("categories") or []),
        ", ".join(record.get("authors") or []),
        str(summary_obj.get("summary") or ""),
        " ".join(summary_obj.get("core_problem") or []),
        " ".join(summary_obj.get("methods") or []),
        " ".join(summary_obj.get("datasets_tools_metrics") or []),
        " ".join(summary_obj.get("entities") or []),
        " ".join(summary_obj.get("routing_phrases") or []),
    ]
    return normalize_ws(" ".join(part for part in parts if part))


def make_concept_hints(record: dict[str, Any], summary_obj: dict[str, Any]) -> list[str]:
    values: list[str] = [
        record.get("title") or "",
        record.get("arxiv_id") or "",
        re.sub(r"v\d+$", "", record.get("arxiv_id") or ""),
        record.get("primary_category") or "",
        *record.get("categories", []),
        *(record.get("authors") or [])[:4],
    ]
    for field in [
        "core_problem",
        "methods",
        "systems",
        "datasets",
        "metrics",
        "tools",
        "entities",
        "routing_phrases",
    ]:
        values.extend(summary_obj.get(field) or [])
    values.extend(extract_sentences(record.get("abstract") or "", limit=2))
    return dedupe_strings(values, limit=80)


def salient_terms(text: str, limit: int) -> list[str]:
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for idx, token in enumerate(tokenize(text)):
        if len(token) < 4 or token in STOPWORDS:
            continue
        counts[token] = counts.get(token, 0) + 1
        first_seen.setdefault(token, idx)
    scored = sorted(counts.items(), key=lambda item: (-item[1], first_seen[item[0]], item[0]))
    return [term for term, _count in scored[:limit]]


def extract_entities(text: str, record: dict[str, Any]) -> list[str]:
    entities = re.findall(r"\b[A-Z][A-Za-z0-9+.-]{2,}(?:\s+[A-Z][A-Za-z0-9+.-]{2,}){0,3}\b", text or "")
    entities.extend((record.get("authors") or [])[:5])
    entities.extend(record.get("categories") or [])
    entities.append(record.get("arxiv_id") or "")
    return dedupe_strings(entities, limit=16)


def extract_dataset_like(text: str) -> list[str]:
    patterns = re.findall(
        r"\b(?:[A-Z][A-Za-z0-9_-]{2,}(?:Bench|QA|Eval|Set|Corpus|Data|Dataset)|[A-Z]{2,}[A-Za-z0-9_-]*)\b",
        text or "",
    )
    return dedupe_strings(patterns, limit=12)


def select_phrases(terms: list[str], anchors: list[str]) -> list[str]:
    selected = [term for term in terms if any(anchor in term for anchor in anchors)]
    if selected:
        return selected[:8]
    return [term for term in terms[:8] if term not in STOPWORDS]


def extract_sentences(text: str, limit: int = 4) -> list[str]:
    sentences = [
        normalize_ws(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+", text or "")
        if len(normalize_ws(sentence)) >= 60
    ]
    return sentences[:limit]


def dedupe_strings(values: list[Any], limit: int = 20) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = normalize_ws(str(value or "")).strip(" .,;:")
        key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def write_artifact_tables(
    artifacts_dir: Path,
    documents: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    embeddings: list[dict[str, Any]],
    source_manifest: list[dict[str, Any]],
) -> None:
    write_jsonl(artifacts_dir / "documents.jsonl", documents)
    write_jsonl(artifacts_dir / "sections.jsonl", sections)
    write_jsonl(artifacts_dir / "chunks.jsonl", chunks)
    write_jsonl(artifacts_dir / "section_summaries.jsonl", summaries)
    write_jsonl(artifacts_dir / "summary_embeddings.jsonl", embeddings)
    write_jsonl(artifacts_dir / "source_manifest.jsonl", source_manifest)
    docs_df = pd.DataFrame(documents)
    sections_df = pd.DataFrame(sections)
    chunks_df = pd.DataFrame(chunks)
    summaries_df = pd.DataFrame(summaries)
    embeddings_df = pd.DataFrame(embeddings)
    for df in (summaries_df, embeddings_df):
        for column in ("key_entities", "methods", "datasets_tools_metrics", "routing_phrases", "provenance", "embedding"):
            if column in df.columns:
                df[column] = df[column].apply(lambda value: json.dumps(value, ensure_ascii=False))
    docs_df.to_parquet(artifacts_dir / "documents.parquet", index=False)
    sections_df.to_parquet(artifacts_dir / "sections.parquet", index=False)
    chunks_df.to_parquet(artifacts_dir / "chunks.parquet", index=False)
    summaries_df.to_parquet(artifacts_dir / "section_summaries.parquet", index=False)
    embeddings_df.to_parquet(artifacts_dir / "summary_embeddings.parquet", index=False)
    db_path = artifacts_dir / "rag_benchmark.duckdb"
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


def build_questions(records: list[dict[str, Any]], out_path: Path, question_count: int) -> dict[str, Any]:
    usable = [record for record in records if extract_sentences(record.get("abstract") or "", limit=1)]
    if len(usable) < 10:
        raise RuntimeError("Not enough records with abstract sentences to build questions")
    questions: list[dict[str, Any]] = []
    single_count = max(1, int(question_count * 0.4))
    multi_count = max(1, int(question_count * 0.4))
    metadata_count = max(0, question_count - single_count - multi_count)

    single_records = spread_records(usable, single_count, offset_fraction=0.0)
    pair_records = spread_records(usable, multi_count * 2, offset_fraction=0.25)
    metadata_records = spread_records(usable, metadata_count, offset_fraction=0.5)

    for idx, record in enumerate(single_records, start=1):
        sentence = extract_sentences(record.get("abstract") or "", limit=1)[0]
        terms = evidence_terms(sentence)
        qphrase = query_phrase(record)
        questions.append(
            {
                "id": f"pl_single_{idx:03d}",
                "question": (
                    f"Within the arXiv paper library, find evidence from a paper about {qphrase}. "
                    "Return the supporting abstract evidence."
                ),
                "query_type": "single_doc_concept",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": terms,
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "paperlib_arxiv_silver",
            }
        )

    pair_pool = pair_records if len(pair_records) >= 2 else usable
    for idx in range(multi_count):
        left = pair_pool[(idx * 2) % len(pair_pool)]
        right = pair_pool[(idx * 2 + 1) % len(pair_pool)]
        left_sentence = extract_sentences(left.get("abstract") or "", limit=1)[0]
        right_sentence = extract_sentences(right.get("abstract") or "", limit=1)[0]
        questions.append(
            {
                "id": f"pl_multi_{idx + 1:03d}",
                "question": (
                    f"Compare two papers: one about {query_phrase(left)} and another about {query_phrase(right)}. "
                    "Retrieve one evidence point from each paper."
                ),
                "query_type": "multi_doc_comparison",
                "evidence_groups": [
                    {
                        "label": f"left:{left['arxiv_id']}:{left['title'][:70]}",
                        "terms": evidence_terms(left_sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(left),
                    },
                    {
                        "label": f"right:{right['arxiv_id']}:{right['title'][:70]}",
                        "terms": evidence_terms(right_sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(right),
                    },
                ],
                "source_benchmark": "paperlib_arxiv_silver",
            }
        )

    for idx, record in enumerate(metadata_records, start=1):
        sentence = extract_sentences(record.get("abstract") or "", limit=1)[0]
        author = (record.get("authors") or ["the authors"])[0]
        category = record.get("primary_category") or "its category"
        questions.append(
            {
                "id": f"pl_meta_{idx:03d}",
                "question": (
                    f"In the {category} papers, find evidence from a paper by {author} "
                    f"about {query_phrase(record)}."
                ),
                "query_type": "metadata_navigation",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": evidence_terms(sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "paperlib_arxiv_silver",
            }
        )

    questions = questions[:question_count]
    write_jsonl(out_path, questions)
    return {
        "questions": len(questions),
        "single_doc": sum(1 for row in questions if row["query_type"] == "single_doc_concept"),
        "multi_doc": sum(1 for row in questions if row["query_type"] == "multi_doc_comparison"),
        "metadata": sum(1 for row in questions if row["query_type"] == "metadata_navigation"),
    }


def build_hard_questions(records: list[dict[str, Any]], out_path: Path, question_count: int) -> dict[str, Any]:
    """Build harder silver questions for catalog-routing stress tests.

    The easy paperlib questions ask with phrases close to the gold abstract
    sentence. This variant uses folder/category/year and broad topic cues in the
    question, while evidence comes from a later abstract sentence when possible.
    It is still silver, but it creates more top-k crowding and metadata-routing
    pressure than the basic abstract benchmark.
    """
    usable = [record for record in records if hard_evidence_sentence(record)]
    if len(usable) < 10:
        raise RuntimeError("Not enough records with usable hard evidence sentences")
    questions: list[dict[str, Any]] = []
    multi_count = max(1, int(question_count * 0.55))
    metadata_count = max(1, int(question_count * 0.30))
    single_count = max(0, question_count - multi_count - metadata_count)

    pair_records = spread_records(usable, multi_count * 2, offset_fraction=0.17)
    metadata_records = spread_records(usable, metadata_count, offset_fraction=0.51)
    single_records = spread_records(usable, single_count, offset_fraction=0.79)

    for idx in range(multi_count):
        left = pair_records[(idx * 2) % len(pair_records)]
        right = pair_records[(idx * 2 + 1) % len(pair_records)]
        left_sentence = hard_evidence_sentence(left)
        right_sentence = hard_evidence_sentence(right)
        left_shelf = shelf_label(left)
        right_shelf = shelf_label(right)
        questions.append(
            {
                "id": f"hpl_multi_{idx + 1:03d}",
                "question": (
                    "Using the folder-style paper library metadata, compare two distinct papers. "
                    f"One should come from `{left_shelf}`, be associated with {author_navigation_hint(left)}, "
                    f"and have title cues `{title_cues(left)}` around {topic_bucket(left)}; "
                    f"the other should come from `{right_shelf}`, be associated with {author_navigation_hint(right)}, "
                    f"and have title cues `{title_cues(right)}` around {topic_bucket(right)}. "
                    "Retrieve the abstract-level claim or result evidence from both papers."
                ),
                "query_type": "hard_multi_doc_comparison",
                "evidence_groups": [
                    {
                        "label": f"left:{left['arxiv_id']}:{left['title'][:70]}",
                        "terms": evidence_terms(left_sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(left),
                    },
                    {
                        "label": f"right:{right['arxiv_id']}:{right['title'][:70]}",
                        "terms": evidence_terms(right_sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(right),
                    },
                ],
                "source_benchmark": "hard_paperlib_arxiv_silver",
            }
        )

    for idx, record in enumerate(metadata_records, start=1):
        sentence = hard_evidence_sentence(record)
        author_hint = author_navigation_hint(record)
        questions.append(
            {
                "id": f"hpl_meta_{idx:03d}",
                "question": (
                    f"In the `{shelf_label(record)}` shelf, use metadata navigation to find the paper "
                    f"associated with {author_hint}, title cues `{title_cues(record)}`, "
                    f"and the broad topic {topic_bucket(record)}. "
                    "Return the abstract-level result or claim evidence, not merely the title."
                ),
                "query_type": "hard_metadata_navigation",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": evidence_terms(sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "hard_paperlib_arxiv_silver",
            }
        )

    for idx, record in enumerate(single_records, start=1):
        sentence = hard_evidence_sentence(record)
        questions.append(
            {
                "id": f"hpl_single_{idx:03d}",
                "question": (
                    f"Within the research-paper library, locate a paper from `{shelf_label(record)}` "
                    f"with title cues `{title_cues(record)}` whose contribution is broadly about {topic_bucket(record)}. "
                    "Retrieve the abstract-level evidence sentence that states a result, claim, or contribution."
                ),
                "query_type": "hard_single_doc_concept",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": evidence_terms(sentence),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "hard_paperlib_arxiv_silver",
            }
        )

    questions = questions[:question_count]
    write_jsonl(out_path, questions)
    return {
        "questions": len(questions),
        "single_doc": sum(1 for row in questions if row["query_type"] == "hard_single_doc_concept"),
        "multi_doc": sum(1 for row in questions if row["query_type"] == "hard_multi_doc_comparison"),
        "metadata": sum(1 for row in questions if row["query_type"] == "hard_metadata_navigation"),
    }


def build_hard_v2_questions(records: list[dict[str, Any]], out_path: Path, question_count: int) -> dict[str, Any]:
    """Build a harder non-oracle paper-library benchmark.

    Compared with hard_v1, this removes exact title-cue strings from the prompt
    and increases multi-document comparison questions to three evidence groups.
    The question still includes folder/category/year and author metadata so it
    remains a routing benchmark rather than a blind semantic search benchmark.
    """
    usable = [record for record in records if hard_evidence_sentence(record)]
    if len(usable) < 20:
        raise RuntimeError("Not enough records with usable hard evidence sentences")
    questions: list[dict[str, Any]] = []
    multi_count = max(1, int(question_count * 0.60))
    metadata_count = max(1, int(question_count * 0.25))
    single_count = max(0, question_count - multi_count - metadata_count)

    triple_records = spread_records(usable, multi_count * 3, offset_fraction=0.13)
    metadata_records = spread_records(usable, metadata_count, offset_fraction=0.47)
    single_records = spread_records(usable, single_count, offset_fraction=0.83)

    for idx in range(multi_count):
        group_records = [
            triple_records[(idx * 3 + offset) % len(triple_records)]
            for offset in range(3)
        ]
        descriptors = []
        evidence_groups = []
        for group_idx, record in enumerate(group_records, start=1):
            descriptors.append(hard_v2_descriptor(record, group_idx))
            evidence_groups.append(
                {
                    "label": f"doc{group_idx}:{record['arxiv_id']}:{record['title'][:70]}",
                    "terms": evidence_terms(hard_evidence_sentence(record)),
                    "mode": "any",
                    "doc_id": stable_doc_id_for_record(record),
                }
            )
        questions.append(
            {
                "id": f"hplv2_multi3_{idx + 1:03d}",
                "question": (
                    "Using the folder-style research library, compare three distinct papers without relying on exact title lookup. "
                    f"One should come from {descriptors[0]}; "
                    f"another should come from {descriptors[1]}; "
                    f"a third should come from {descriptors[2]}. "
                    "Retrieve one abstract-level result, claim, or contribution evidence sentence from each paper."
                ),
                "query_type": "hard_v2_multi3_comparison",
                "evidence_groups": evidence_groups,
                "source_benchmark": "hard_v2_paperlib_arxiv_silver",
            }
        )

    for idx, record in enumerate(metadata_records, start=1):
        questions.append(
            {
                "id": f"hplv2_meta_{idx:03d}",
                "question": (
                    "Use metadata navigation rather than exact title lookup. "
                    f"Find the paper from {hard_v2_descriptor(record, 1)}. "
                    "Return its abstract-level result, claim, or contribution evidence sentence."
                ),
                "query_type": "hard_v2_metadata_navigation",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": evidence_terms(hard_evidence_sentence(record)),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "hard_v2_paperlib_arxiv_silver",
            }
        )

    for idx, record in enumerate(single_records, start=1):
        questions.append(
            {
                "id": f"hplv2_single_{idx:03d}",
                "question": (
                    "Locate a single research paper using folder metadata and conceptual cues, not exact title lookup. "
                    f"The target is from {hard_v2_descriptor(record, 1)}. "
                    "Retrieve the abstract-level evidence sentence that states a result, claim, or contribution."
                ),
                "query_type": "hard_v2_single_doc_concept",
                "evidence_groups": [
                    {
                        "label": f"{record['arxiv_id']}:{record['title'][:80]}",
                        "terms": evidence_terms(hard_evidence_sentence(record)),
                        "mode": "any",
                        "doc_id": stable_doc_id_for_record(record),
                    }
                ],
                "source_benchmark": "hard_v2_paperlib_arxiv_silver",
            }
        )

    questions = questions[:question_count]
    write_jsonl(out_path, questions)
    return {
        "questions": len(questions),
        "single_doc": sum(1 for row in questions if row["query_type"] == "hard_v2_single_doc_concept"),
        "multi_doc": sum(1 for row in questions if row["query_type"] == "hard_v2_multi3_comparison"),
        "metadata": sum(1 for row in questions if row["query_type"] == "hard_v2_metadata_navigation"),
        "evidence_groups": sum(len(row.get("evidence_groups") or []) for row in questions),
    }


def hard_v2_descriptor(record: dict[str, Any], group_idx: int) -> str:
    author_hint = author_navigation_hint(record)
    year = (record.get("published") or "undated")[:4]
    category = record.get("primary_category") or "unknown"
    conceptual = concept_cues_without_title(record, limit=5)
    if conceptual:
        concept_text = ", ".join(conceptual[:4])
    else:
        concept_text = topic_bucket(record)
    ordinal = ["the first routed target", "the second routed target", "the third routed target", "another routed target"]
    target_name = ordinal[group_idx - 1] if group_idx <= len(ordinal) else ordinal[-1]
    return (
        f"`/paper_library/arxiv/{slugify(category, 'category')}/{year}/`, "
        f"be associated with {author_hint}, and match {target_name} on conceptual cues "
        f"such as {concept_text} in the broader area of {topic_bucket(record)}"
    )


def concept_cues_without_title(record: dict[str, Any], limit: int = 5) -> list[str]:
    title_terms = set(salient_terms(record.get("title") or "", limit=20))
    abstract_terms = salient_terms(record.get("abstract") or "", limit=30)
    filtered = [
        term
        for term in abstract_terms
        if term not in title_terms and len(term) >= 5 and not re.fullmatch(r"\d+", term)
    ]
    if len(filtered) < 3:
        filtered = [
            term
            for term in abstract_terms
            if len(term) >= 5 and not re.fullmatch(r"\d+", term)
        ]
    return dedupe_strings(filtered, limit=limit)


def hard_evidence_sentence(record: dict[str, Any]) -> str:
    sentences = extract_sentences(record.get("abstract") or "", limit=12)
    if not sentences:
        return ""
    result_markers = [
        "show",
        "shows",
        "demonstrate",
        "demonstrates",
        "achieve",
        "achieves",
        "outperform",
        "outperforms",
        "improve",
        "improves",
        "results",
        "experiments",
        "evaluation",
        "we propose",
        "we introduce",
        "we present",
    ]
    later = sentences[1:] or sentences
    for sentence in reversed(later):
        lowered = sentence.lower()
        if any(marker in lowered for marker in result_markers):
            return sentence
    return later[-1]


def shelf_label(record: dict[str, Any]) -> str:
    year = (record.get("published") or "undated")[:4]
    category = record.get("primary_category") or "unknown"
    return f"/paper_library/arxiv/{slugify(category, 'category')}/{year}/"


def author_navigation_hint(record: dict[str, Any]) -> str:
    authors = record.get("authors") or []
    if not authors:
        return "the listed authors"
    first = str(authors[0])
    parts = [part for part in re.split(r"\s+", first) if part]
    if len(parts) >= 2:
        initials = "".join(part[0].upper() for part in parts[:-1] if part)
        return f"first author {initials}. {parts[-1]}"
    return f"author {first}"


def title_cues(record: dict[str, Any]) -> str:
    terms = salient_terms(record.get("title") or "", limit=6)
    if len(terms) >= 2:
        return " ".join(terms[:5])
    title = record.get("title") or record.get("arxiv_id") or ""
    title = re.sub(r"[^A-Za-z0-9]+", " ", title).strip()
    words = [word for word in title.split() if len(word) >= 3]
    return " ".join(words[:5]) or str(record.get("arxiv_id") or "untitled")


def topic_bucket(record: dict[str, Any]) -> str:
    text = f"{record.get('title') or ''} {record.get('abstract') or ''}".lower()
    buckets = [
        ("language-model agents and tool-using systems", ["agent", "agents", "tool", "memory", "llm", "language model"]),
        ("retrieval, ranking, or search infrastructure", ["retrieval", "retriever", "search", "ranking", "index", "database"]),
        ("vision, 3D geometry, or multimodal perception", ["image", "vision", "visual", "3d", "scene", "multimodal", "video"]),
        ("robot learning and embodied control", ["robot", "robotic", "manipulation", "visuomotor", "control", "policy"]),
        ("AI systems, hardware, or datacenter infrastructure", ["datacenter", "accelerator", "power", "hardware", "systems", "deployment"]),
        ("evaluation, benchmarks, or measurement", ["benchmark", "evaluation", "measure", "metric", "dataset", "experiments"]),
        ("social simulation, communication, or human behavior", ["social", "communication", "opinion", "dialogue", "human"]),
        ("security, privacy, or adversarial behavior", ["security", "privacy", "adversarial", "attack", "robust"]),
        ("scientific or domain-specific AI applications", ["medical", "science", "utility", "carbon", "energy", "billing"]),
    ]
    for label, markers in buckets:
        if any(marker in text for marker in markers):
            return label
    terms = salient_terms(f"{record.get('title') or ''} {record.get('abstract') or ''}", limit=4)
    return " ".join(terms[:3]) if terms else "its stated research problem"


def spread_records(records: list[dict[str, Any]], count: int, offset_fraction: float = 0.0) -> list[dict[str, Any]]:
    if count <= 0 or not records:
        return []
    n = len(records)
    if count >= n:
        offset = int(offset_fraction * n) % n
        return [records[(idx + offset) % n] for idx in range(count)]
    offset = int(offset_fraction * n) % n
    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    for idx in range(count):
        candidate = (int((idx + 0.5) * n / count) + offset) % n
        while candidate in used:
            candidate = (candidate + 1) % n
        used.add(candidate)
        selected.append(records[candidate])
    return selected


def stable_doc_id_for_record(record: dict[str, Any]) -> str:
    return stable_id(
        record["arxiv_id"],
        record["title"],
        sha256_text(json.dumps(record, ensure_ascii=False, sort_keys=True))[:16],
    )


def query_phrase(record: dict[str, Any]) -> str:
    title_terms = salient_terms(record.get("title") or "", limit=5)
    abstract_terms = salient_terms(record.get("abstract") or "", limit=8)
    terms = dedupe_strings([*title_terms, *abstract_terms], limit=6)
    if not terms:
        return record.get("title") or record.get("arxiv_id")
    return " ".join(terms[:5])


def evidence_terms(sentence: str) -> list[str]:
    sentence = normalize_ws(sentence)
    terms: list[str] = []
    if 30 <= len(sentence) <= 240:
        terms.append(sentence)
    clauses = [
        normalize_ws(part)
        for part in re.split(r",\s+|\s+and\s+|\s+which\s+", sentence)
        if len(normalize_ws(part)) >= 35
    ]
    terms.extend(clauses[:2])
    words = sentence.split()
    if len(words) >= 10:
        terms.append(" ".join(words[:16]))
        terms.append(" ".join(words[-16:]))
    return dedupe_strings(terms, limit=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paper-library silver boundary benchmark from arXiv metadata.")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--artifacts-prefix", type=Path, default=Path("artifacts_paperlib"))
    parser.add_argument(
        "--corpus-sizes",
        type=str,
        default="",
        help=(
            "Comma-separated corpus sizes to materialize, for example '100,200,400'. "
            "If omitted, keeps the historical 100/200 corpora and also materializes --count "
            "when --count is not 100 or 200."
        ),
    )
    parser.add_argument("--question-out", type=Path, default=Path("data/paperlib_boundary_questions.jsonl"))
    parser.add_argument("--question-count", type=int, default=100)
    parser.add_argument("--question-mode", choices=["basic", "hard", "hard_v2"], default="basic")
    parser.add_argument("--chunk-size", type=int, default=180)
    parser.add_argument("--chunk-overlap", type=int, default=60)
    parser.add_argument("--cache-path", type=Path, default=Path("data/arxiv_paperlib_cache.json"))
    parser.add_argument(
        "--search-query",
        type=str,
        default="cat:cs.CL OR cat:cs.AI OR cat:cs.IR",
    )
    parser.add_argument("--sort-by", type=str, default="submittedDate")
    parser.add_argument("--sort-order", type=str, default="descending")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--sleep-seconds", type=float, default=3.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=15.0)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args()


def parse_corpus_sizes(raw: str, count: int) -> list[int]:
    if raw.strip():
        sizes: list[int] = []
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                size = int(item)
            except ValueError as exc:
                raise ValueError(f"Invalid --corpus-sizes item: {item!r}") from exc
            if size <= 0:
                raise ValueError(f"Corpus sizes must be positive: {size}")
            sizes.append(size)
    else:
        sizes = [size for size in (100, 200) if size <= count]
        if count not in sizes:
            sizes.append(count)

    unique_sizes = sorted(dict.fromkeys(sizes))
    too_large = [size for size in unique_sizes if size > count]
    if too_large:
        raise ValueError(
            f"Requested corpus size(s) {too_large} exceed --count {count}. "
            "Increase --count or lower --corpus-sizes."
        )
    return unique_sizes


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    records = fetch_arxiv_records(args)
    corpus_sizes = parse_corpus_sizes(args.corpus_sizes, len(records))
    out: dict[str, Any] = {
        "source_records": len(records),
        "cache_path": str(args.cache_path),
        "corpus_sizes": corpus_sizes,
        "corpora": {},
    }
    for size in corpus_sizes:
        artifacts_dir = Path(f"{args.artifacts_prefix}_{size}")
        stats = build_artifacts(
            records[:size],
            artifacts_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        out["corpora"][str(size)] = {
            "artifacts_dir": str(artifacts_dir),
            **stats,
        }
    if args.question_mode == "hard":
        question_stats = build_hard_questions(records, args.question_out, args.question_count)
    elif args.question_mode == "hard_v2":
        question_stats = build_hard_v2_questions(records, args.question_out, args.question_count)
    else:
        question_stats = build_questions(records, args.question_out, args.question_count)
    out["questions"] = {
        "path": str(args.question_out),
        "mode": args.question_mode,
        **question_stats,
    }
    out["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
