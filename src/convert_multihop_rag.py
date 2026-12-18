from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .chunking import normalize_ws, token_windows
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, token_windows
    from ingest import stable_id


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def slugify(value: str, fallback: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return value[:80] or fallback


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fact_terms(fact: str, max_terms: int = 4) -> list[str]:
    """Create robust anchors for extracted news facts.

    MultiHop-RAG evaluates supporting facts by substring matching. The local
    evaluator can do the same, but using one long sentence is brittle under
    token window boundaries, so we split into shorter clauses and keep the most
    informative anchors.
    """

    fact = normalize_ws(fact)
    if not fact:
        return []
    parts = [
        normalize_ws(part)
        for part in re.split(r"(?<=[.;:!?])\s+|,\s+(?=(?:and|while|which|who|that|but)\b)", fact)
        if normalize_ws(part)
    ]
    anchors: list[str] = []
    if len(fact) <= 180:
        anchors.append(fact)
    for part in parts:
        if 24 <= len(part) <= 180:
            anchors.append(part)
    words = fact.split()
    if len(words) > 10:
        anchors.append(" ".join(words[:18]))
        anchors.append(" ".join(words[-18:]))
    anchors.append(fact[:180])

    seen: set[str] = set()
    unique: list[str] = []
    for anchor in anchors:
        normalized = anchor.lower()
        if len(anchor) < 16 or normalized in seen:
            continue
        unique.append(anchor)
        seen.add(normalized)
        if len(unique) >= max_terms:
            break
    return unique


def build_artifacts(
    corpus_path: Path,
    questions_path: Path,
    artifacts_dir: Path,
    out_questions: Path,
    raw_sources_dir: Path | None = None,
    chunk_size: int = 220,
    chunk_overlap: int = 80,
    limit_questions: int | None = None,
    skip_null: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    corpus = read_json(corpus_path)
    questions = read_json(questions_path)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_sources_dir = raw_sources_dir or artifacts_dir / "raw_sources"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)

    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    title_to_doc_id: dict[str, str] = {}

    for idx, item in enumerate(corpus):
        title = normalize_ws(str(item.get("title") or f"Untitled {idx + 1}"))
        body = normalize_ws(str(item.get("body") or ""))
        source = normalize_ws(str(item.get("source") or "unknown"))
        published_at = str(item.get("published_at") or "")
        url = str(item.get("url") or "")
        category = str(item.get("category") or "")
        source_sha = sha256_text(json.dumps(item, ensure_ascii=False, sort_keys=True))
        source_id = stable_id(source_sha, title)
        doc_id = stable_id(title, url, source_sha[:16])
        source_path = raw_sources_dir / f"{source_sha}.json"
        if not source_path.exists():
            source_path.write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        path = f"/multihop_rag/{slugify(source, 'source')}/{published_at[:10] or 'undated'}/{slugify(title, doc_id)}"
        metadata = {
            "aliases": [title, source, f"{source}: {title}"],
            "source": source,
            "author": item.get("author"),
            "category": category,
            "published_at": published_at,
            "url": url,
            "source_collection": "MultiHop-RAG",
            "source_pointer": {
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(source_path.resolve()),
            },
        }
        documents.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "path": path,
                "filename": f"{slugify(title, doc_id)}.json",
                "title": title,
                "doc_type": "json_news_article",
                "source_uri": url,
                "raw_source_path": str(source_path.resolve()),
                "page_count": 1,
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        section_id = stable_id(doc_id, "article")
        summary = normalize_ws(" ".join([title, source, category, body[:1200]]))
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": f"{path}/Article",
                "title": "Article",
                "level": 1,
                "start_page": 1,
                "end_page": 1,
                "summary": summary,
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(source_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "title_source_body_prefix",
                        "summary_model": "none",
                        "published_at": published_at,
                        "source": source,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        windows = token_windows(body, size=chunk_size, overlap=chunk_overlap) or []
        if not windows and body:
            windows = token_windows(body, size=max(chunk_size, len(body.split()) + 1), overlap=0)
        for chunk_idx, window in enumerate(windows):
            chunk_id = stable_id(section_id, str(chunk_idx), window.text[:100])
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "path": f"{path}/Article",
                    "page_start": 1,
                    "page_end": 1,
                    "chunk_index": chunk_idx,
                    "text": window.text,
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "raw_source_path": str(source_path.resolve()),
                    "metadata": json.dumps(
                        {
                            "token_start": window.token_start,
                            "token_end": window.token_end,
                            "published_at": published_at,
                            "source": source,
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
        title_to_doc_id[title] = doc_id
        concept_hints[title] = [
            title,
            source,
            category,
            published_at[:10],
            normalize_ws(body[:700]),
        ]

    question_rows: list[dict[str, Any]] = []
    q_iter = questions
    if skip_null:
        q_iter = [row for row in q_iter if row.get("question_type") != "null_query"]
    if limit_questions is not None:
        q_iter = q_iter[:limit_questions]
    for idx, item in enumerate(q_iter, start=1):
        evidence_groups: list[dict[str, Any]] = []
        for evidence_idx, evidence in enumerate(item.get("evidence_list") or [], start=1):
            title = normalize_ws(str(evidence.get("title") or ""))
            doc_id = title_to_doc_id.get(title)
            anchors = fact_terms(str(evidence.get("fact") or ""))
            label = f"evidence_{evidence_idx}"
            if title:
                label = f"{evidence_idx}:{title[:80]}"
            group: dict[str, Any] = {
                "label": label,
                "terms": anchors,
                "mode": "any",
            }
            if doc_id:
                group["doc_id"] = doc_id
            evidence_groups.append(group)
        question_rows.append(
            {
                "id": f"mhrag{idx:04d}",
                "question": str(item.get("query") or ""),
                "answer": item.get("answer"),
                "query_type": item.get("question_type"),
                "evidence_groups": evidence_groups,
                "source_benchmark": "MultiHop-RAG",
            }
        )

    pd.DataFrame(documents).to_parquet(artifacts_dir / "documents.parquet", index=False)
    pd.DataFrame(sections).to_parquet(artifacts_dir / "sections.parquet", index=False)
    pd.DataFrame(chunks).to_parquet(artifacts_dir / "chunks.parquet", index=False)
    write_jsonl(out_questions, question_rows)
    concept_payload = {
        "provenance": {
            "benchmark": "MultiHop-RAG",
            "catalog_generation": "deterministic_title_source_body_prefix",
            "corpus_path": str(corpus_path.resolve()),
            "question_path": str(questions_path.resolve()),
        },
        "concept_hints": concept_hints,
    }
    concept_path = artifacts_dir / "concept_hints.generated.json"
    concept_path.write_text(json.dumps(concept_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "benchmark": "MultiHop-RAG",
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "questions": len(question_rows),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "artifacts_dir": str(artifacts_dir),
        "questions_path": str(out_questions),
        "concept_hints_path": str(concept_path),
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MultiHop-RAG JSON into local retriever artifacts.")
    parser.add_argument("--benchmark-dir", type=Path, default=Path("benchmarks/MultiHop-RAG"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts_multihop_rag"))
    parser.add_argument("--out-questions", type=Path, default=Path("data/multihop_rag_questions.jsonl"))
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--limit-questions", type=int, default=None)
    parser.add_argument("--include-null", action="store_true")
    parser.add_argument("--reset", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.reset and args.artifacts_dir.exists():
        shutil.rmtree(args.artifacts_dir)
    manifest = build_artifacts(
        corpus_path=args.benchmark_dir / "dataset" / "corpus.json",
        questions_path=args.benchmark_dir / "dataset" / "MultiHopRAG.json",
        artifacts_dir=args.artifacts_dir,
        out_questions=args.out_questions,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        limit_questions=args.limit_questions,
        skip_null=not args.include_null,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
