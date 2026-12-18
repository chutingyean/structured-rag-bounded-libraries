from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .build_paper_library_benchmark import evidence_terms, title_cues
    from .chunking import normalize_ws
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from build_paper_library_benchmark import evidence_terms, title_cues
    from chunking import normalize_ws
    from retrievers.common import parse_metadata


@dataclass(frozen=True)
class LocalMixedDoc:
    doc_id: str
    title: str
    path: str
    doc_type: str
    filename: str
    authors: list[str]
    aliases: list[str]
    primary_category: str
    categories: list[str]
    material_type: str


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


def doc_from_row(row: dict[str, Any]) -> LocalMixedDoc:
    metadata = parse_metadata(row.get("metadata"))
    return LocalMixedDoc(
        doc_id=str(row.get("doc_id") or ""),
        title=str(row.get("title") or ""),
        path=str(row.get("path") or ""),
        doc_type=str(row.get("doc_type") or ""),
        filename=str(row.get("filename") or ""),
        authors=[str(item) for item in metadata.get("authors") or []],
        aliases=[str(item) for item in metadata.get("aliases") or []],
        primary_category=str(metadata.get("primary_category") or ""),
        categories=[str(item) for item in metadata.get("categories") or []],
        material_type=str(metadata.get("material_type") or row.get("doc_type") or ""),
    )


def shelf_label(path: str, depth: int = 4) -> str:
    parts = [part for part in str(path or "").split("/") if part]
    if len(parts) >= depth:
        return "/" + "/".join(parts[:depth]) + "/"
    if len(parts) > 1:
        return "/" + "/".join(parts[:-1]) + "/"
    return str(path or "")


def first_author_hint(doc: LocalMixedDoc) -> str:
    if doc.authors:
        parts = doc.authors[0].split()
        return f"first author {parts[-1] if parts else doc.authors[0]}"
    return "author Local Research Workspace"


def material_anchor(doc: LocalMixedDoc) -> str:
    for alias in doc.aliases:
        alias = alias.strip()
        if 4 <= len(alias) <= 90 and alias.lower() != doc.title.lower():
            return alias
    return doc.filename or doc.title


def split_sentences(text: str) -> list[str]:
    text = normalize_ws(text)
    if not text:
        return []
    text = re.sub(r"(?<=[a-z0-9\)])\.(?=[A-Z])", ". ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9]|We\b|The\b|This\b|In\b|For\b|On\b))", text)
    output: list[str] = []
    for part in parts:
        part = normalize_ws(part)
        if 70 <= len(part) <= 430:
            output.append(part)
    return output


def chunk_candidates(chunks: pd.DataFrame, doc_id: str) -> list[dict[str, Any]]:
    rows = chunks[chunks["doc_id"].astype(str) == doc_id].sort_values("chunk_index", kind="stable")
    candidates: list[dict[str, Any]] = []
    for row in rows.to_dict(orient="records"):
        text = str(row.get("text") or "")
        for sentence in split_sentences(text):
            terms = evidence_terms(sentence)
            if len(terms) < 3:
                continue
            candidates.append(
                {
                    "sentence": sentence,
                    "chunk_id": str(row.get("chunk_id") or ""),
                    "section_id": str(row.get("section_id") or ""),
                    "page_start": safe_int(row.get("page_start")),
                    "page_end": safe_int(row.get("page_end")),
                    "path": str(row.get("path") or ""),
                    "terms": terms,
                }
            )
    return candidates


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def spread_items(items: list[Any], count: int, offset: float = 0.0) -> list[Any]:
    if not items or count <= 0:
        return []
    if count >= len(items):
        return items[:]
    step = len(items) / count
    output: list[Any] = []
    used: set[int] = set()
    for idx in range(count):
        pos = int((idx + offset) * step) % len(items)
        while pos in used:
            pos = (pos + 1) % len(items)
        used.add(pos)
        output.append(items[pos])
    return output


def evidence_payload(doc: LocalMixedDoc, candidate: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    label_prefix = f"{prefix}:" if prefix else ""
    return {
        "label": f"{label_prefix}{doc.doc_type}:{doc.title[:72]}",
        "terms": candidate["terms"],
        "mode": "any",
        "doc_id": doc.doc_id,
        "source_chunk_id": candidate["chunk_id"],
        "source_section_id": candidate["section_id"],
        "section_role": "local_material" if not doc.doc_type.startswith("pdf") else "paper",
        "page_start": candidate["page_start"],
        "page_end": candidate["page_end"],
        "evidence_sentence": candidate["sentence"],
    }


def build_questions(artifacts_dir: Path, question_count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    docs_df = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks_df = pd.read_parquet(artifacts_dir / "chunks.parquet")
    docs = [doc_from_row(row) for row in docs_df.to_dict(orient="records")]
    papers = [doc for doc in docs if doc.doc_type.startswith("pdf")]
    materials = [doc for doc in docs if not doc.doc_type.startswith("pdf")]
    candidates_by_doc = {doc.doc_id: chunk_candidates(chunks_df, doc.doc_id) for doc in docs}
    papers = [doc for doc in papers if candidates_by_doc.get(doc.doc_id)]
    materials = [doc for doc in materials if candidates_by_doc.get(doc.doc_id)]
    if not papers or not materials:
        raise RuntimeError("Need both paper and local-material docs with evidence candidates")

    paper_count = max(1, int(question_count * 0.30))
    material_count = max(1, int(question_count * 0.35))
    cross_count = max(0, question_count - paper_count - material_count)
    questions: list[dict[str, Any]] = []

    for idx, doc in enumerate(spread_items(papers, paper_count, 0.11), start=1):
        candidate = candidates_by_doc[doc.doc_id][min(1, len(candidates_by_doc[doc.doc_id]) - 1)]
        questions.append(
            {
                "id": f"mlr_paper_{idx:03d}",
                "question": (
                    "In the local mixed research archive, for the paper, use "
                    f"`{shelf_label(doc.path)}`, {first_author_hint(doc)}, "
                    f"title cues `{title_cues({'title': doc.title})}`. "
                    "Retrieve one supporting evidence sentence from that paper."
                ),
                "query_type": "mixed_local_real_paper_only",
                "section_roles": ["paper"],
                "evidence_groups": [evidence_payload(doc, candidate, "paper")],
                "source_benchmark": "mixed_local_real_v1",
            }
        )

    for idx, doc in enumerate(spread_items(materials, material_count, 0.37), start=1):
        candidate = candidates_by_doc[doc.doc_id][min(1, len(candidates_by_doc[doc.doc_id]) - 1)]
        questions.append(
            {
                "id": f"mlr_material_{idx:03d}",
                "question": (
                    "In the local mixed research archive, for the research material, use "
                    f"`{shelf_label(doc.path)}`, material type {doc.material_type}, "
                    f"title cues `{title_cues({'title': doc.title})}`, and local anchor `{material_anchor(doc)}`. "
                    "Retrieve one supporting evidence sentence from that material."
                ),
                "query_type": "mixed_local_real_material_only",
                "section_roles": ["local_material"],
                "evidence_groups": [evidence_payload(doc, candidate, "material")],
                "source_benchmark": "mixed_local_real_v1",
            }
        )

    paper_pool = spread_items(papers, cross_count, 0.53)
    material_pool = spread_items(materials, cross_count, 0.79)
    for idx in range(cross_count):
        paper = paper_pool[idx % len(paper_pool)]
        material = material_pool[idx % len(material_pool)]
        paper_candidate = candidates_by_doc[paper.doc_id][min(1, len(candidates_by_doc[paper.doc_id]) - 1)]
        material_candidate = candidates_by_doc[material.doc_id][min(1, len(candidates_by_doc[material.doc_id]) - 1)]
        questions.append(
            {
                "id": f"mlr_cross_{idx + 1:03d}",
                "question": (
                    "Compare one paper and one research material in the local mixed archive. "
                    f"For the paper, use `{shelf_label(paper.path)}`, {first_author_hint(paper)}, "
                    f"title cues `{title_cues({'title': paper.title})}`. "
                    f"For the research material, use `{shelf_label(material.path)}`, material type {material.material_type}, "
                    f"title cues `{title_cues({'title': material.title})}`, and local anchor `{material_anchor(material)}`. "
                    "Retrieve one evidence sentence from each source."
                ),
                "query_type": "mixed_local_real_cross_type",
                "section_roles": ["paper", "local_material"],
                "evidence_groups": [
                    evidence_payload(paper, paper_candidate, "paper"),
                    evidence_payload(material, material_candidate, "material"),
                ],
                "source_benchmark": "mixed_local_real_v1",
            }
        )

    questions = questions[:question_count]
    stats = {
        "benchmark": "mixed_local_real_v1",
        "questions": len(questions),
        "paper_only": sum(1 for row in questions if row["query_type"] == "mixed_local_real_paper_only"),
        "material_only": sum(1 for row in questions if row["query_type"] == "mixed_local_real_material_only"),
        "cross_type": sum(1 for row in questions if row["query_type"] == "mixed_local_real_cross_type"),
        "evidence_groups": sum(len(row.get("evidence_groups") or []) for row in questions),
        "paper_docs": len(papers),
        "material_docs": len(materials),
        "docs_with_candidates": sum(1 for values in candidates_by_doc.values() if values),
        "limitations": [
            "Labels are deterministic silver evidence labels selected from real local documents.",
            "Human audit is still required before claiming human-verified correctness.",
        ],
    }
    return questions, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver QA labels for mixed_local_real_v1.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--question-count", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions, stats = build_questions(args.artifacts_dir, args.question_count)
    if len(questions) < args.question_count:
        raise RuntimeError(f"Only built {len(questions)} questions, requested {args.question_count}")
    write_jsonl(args.out, questions)
    manifest = {
        **stats,
        "created_at_unix": int(time.time()),
        "script": "src/build_mixed_local_real_qa.py",
        "artifacts_dir": str(args.artifacts_dir),
        "out": str(args.out),
        "question_count_requested": args.question_count,
    }
    manifest_path = args.manifest_out or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
