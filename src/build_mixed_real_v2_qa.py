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
class MixedDoc:
    doc_id: str
    title: str
    path: str
    doc_type: str
    filename: str
    authors: list[str]
    aliases: list[str]
    categories: list[str]
    license_name: str
    collection: str


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def doc_from_row(row: dict[str, Any]) -> MixedDoc:
    metadata = parse_metadata(row.get("metadata"))
    return MixedDoc(
        doc_id=str(row.get("doc_id") or ""),
        title=str(row.get("title") or ""),
        path=str(row.get("path") or ""),
        doc_type=str(row.get("doc_type") or ""),
        filename=str(row.get("filename") or ""),
        authors=[str(item) for item in metadata.get("authors") or []],
        aliases=[str(item) for item in metadata.get("aliases") or []],
        categories=[str(item) for item in metadata.get("categories") or []],
        license_name=str(metadata.get("source_license") or ""),
        collection=str(metadata.get("source_collection") or ""),
    )


def split_sentences(text: str) -> list[str]:
    text = normalize_ws(text)
    if not text:
        return []
    text = re.sub(r"(?<=[a-z0-9\)])\.(?=[A-Z])", ". ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9]|The\b|This\b|In\b|We\b|Participants?\b|Speaker\b))", text)
    output = []
    for part in parts:
        part = normalize_ws(part)
        if 70 <= len(part) <= 520:
            output.append(part)
    return output


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except Exception:
        return None


def chunk_candidates(chunks: pd.DataFrame, doc_id: str) -> list[dict[str, Any]]:
    rows = chunks[chunks["doc_id"].astype(str) == doc_id].sort_values("chunk_index", kind="stable")
    candidates: list[dict[str, Any]] = []
    for row in rows.to_dict(orient="records"):
        text = str(row.get("text") or "")
        sentences = split_sentences(text) or [normalize_ws(text)[:420]]
        for sentence in sentences:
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


def spread(items: list[Any], count: int, offset: float = 0.0) -> list[Any]:
    if not items or count <= 0:
        return []
    if count >= len(items):
        return items[:]
    step = len(items) / count
    used: set[int] = set()
    selected: list[Any] = []
    for idx in range(count):
        pos = int((idx + offset) * step) % len(items)
        while pos in used:
            pos = (pos + 1) % len(items)
        used.add(pos)
        selected.append(items[pos])
    return selected


def shelf_label(path: str, depth: int = 3) -> str:
    parts = [part for part in str(path or "").split("/") if part]
    if len(parts) >= depth:
        return "/" + "/".join(parts[:depth]) + "/"
    return "/" + "/".join(parts) + "/" if parts else ""


def first_author_hint(doc: MixedDoc) -> str:
    if doc.authors:
        parts = doc.authors[0].split()
        return f"first author {parts[-1] if parts else doc.authors[0]}"
    return f"source collection {doc.collection}"


def anchor(doc: MixedDoc) -> str:
    for value in [doc.title, doc.filename, *doc.aliases]:
        value = normalize_ws(value)
        if 4 <= len(value) <= 110:
            return value
    return doc.doc_id


def role_for_doc(doc: MixedDoc) -> str:
    if doc.doc_type == "pdf_fulltext":
        return "paper"
    return "local_material"


def evidence_payload(doc: MixedDoc, cand: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        "label": f"{prefix}:{doc.doc_type}:{doc.title[:72]}",
        "terms": cand["terms"],
        "mode": "any",
        "doc_id": doc.doc_id,
        "source_chunk_id": cand["chunk_id"],
        "source_section_id": cand["section_id"],
        "section_role": role_for_doc(doc),
        "page_start": cand["page_start"],
        "page_end": cand["page_end"],
        "evidence_sentence": cand["sentence"],
    }


def single_question(doc: MixedDoc, cand: dict[str, Any], idx: int) -> dict[str, Any]:
    if doc.doc_type == "pdf_fulltext":
        question = (
            "In mixed_real_v2, for the paper source, use "
            f"`{shelf_label(doc.path)}`, {first_author_hint(doc)}, "
            f"title cues `{title_cues({'title': doc.title})}`. "
            "Retrieve one supporting evidence sentence from that paper."
        )
        qtype = "mixed_real_v2_paper_only"
    else:
        question = (
            "In mixed_real_v2, for the public research material, use "
            f"`{shelf_label(doc.path)}`, document type {doc.doc_type}, "
            f"title cues `{title_cues({'title': doc.title})}`, source anchor `{anchor(doc)}`, "
            f"and collection `{doc.collection}`. Retrieve one supporting evidence sentence from that source."
        )
        qtype = f"mixed_real_v2_{doc.doc_type}_only"
    return {
        "id": f"mrv2_single_{idx:03d}",
        "question": question,
        "query_type": qtype,
        "section_roles": [role_for_doc(doc)],
        "evidence_groups": [evidence_payload(doc, cand, "single")],
        "source_benchmark": "mixed_real_v2",
    }


def cross_question(a: MixedDoc, a_cand: dict[str, Any], b: MixedDoc, b_cand: dict[str, Any], idx: int) -> dict[str, Any]:
    question = (
        "Compare two different source types in mixed_real_v2. "
        f"For the first source, use `{shelf_label(a.path)}`, document type {a.doc_type}, "
        f"title cues `{title_cues({'title': a.title})}`, and source anchor `{anchor(a)}`. "
        f"For the second source, use `{shelf_label(b.path)}`, document type {b.doc_type}, "
        f"title cues `{title_cues({'title': b.title})}`, and source anchor `{anchor(b)}`. "
        "Retrieve one evidence sentence from each source."
    )
    return {
        "id": f"mrv2_cross_{idx:03d}",
        "question": question,
        "query_type": "mixed_real_v2_cross_type",
        "section_roles": [role_for_doc(a), role_for_doc(b)],
        "evidence_groups": [
            evidence_payload(a, a_cand, "first"),
            evidence_payload(b, b_cand, "second"),
        ],
        "source_benchmark": "mixed_real_v2",
    }


def build_questions(artifacts_dir: Path, question_count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    docs_df = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks_df = pd.read_parquet(artifacts_dir / "chunks.parquet")
    docs = [doc_from_row(row) for row in docs_df.to_dict(orient="records")]
    cands = {doc.doc_id: chunk_candidates(chunks_df, doc.doc_id) for doc in docs}
    docs = [doc for doc in docs if cands.get(doc.doc_id)]
    by_type: dict[str, list[MixedDoc]] = {}
    for doc in docs:
        by_type.setdefault(doc.doc_type, []).append(doc)

    singles_per_type = max(2, question_count // 10)
    questions: list[dict[str, Any]] = []
    idx = 1
    for doc_type in ["pdf_fulltext", "meeting_transcript", "interview_transcript", "lab_doc"]:
        for doc in spread(by_type.get(doc_type, []), singles_per_type, offset=0.17):
            cand = cands[doc.doc_id][min(1, len(cands[doc.doc_id]) - 1)]
            questions.append(single_question(doc, cand, idx))
            idx += 1

    cross_needed = max(0, question_count - len(questions))
    cross_pairs = [
        ("pdf_fulltext", "meeting_transcript"),
        ("pdf_fulltext", "interview_transcript"),
        ("pdf_fulltext", "lab_doc"),
        ("meeting_transcript", "interview_transcript"),
        ("meeting_transcript", "lab_doc"),
        ("interview_transcript", "lab_doc"),
    ]
    for cross_idx in range(cross_needed):
        left_type, right_type = cross_pairs[cross_idx % len(cross_pairs)]
        left_pool = by_type.get(left_type, [])
        right_pool = by_type.get(right_type, [])
        if not left_pool or not right_pool:
            continue
        left = left_pool[cross_idx % len(left_pool)]
        right = right_pool[(cross_idx * 3 + 1) % len(right_pool)]
        left_cand = cands[left.doc_id][min(1, len(cands[left.doc_id]) - 1)]
        right_cand = cands[right.doc_id][min(1, len(cands[right.doc_id]) - 1)]
        questions.append(cross_question(left, left_cand, right, right_cand, cross_idx + 1))
        if len(questions) >= question_count:
            break

    questions = questions[:question_count]
    stats = {
        "benchmark": "mixed_real_v2",
        "questions": len(questions),
        "doc_type_counts": {k: len(v) for k, v in by_type.items()},
        "query_type_counts": {},
        "evidence_groups": sum(len(row.get("evidence_groups") or []) for row in questions),
        "limitations": [
            "Evidence labels are deterministic silver labels from public real documents.",
            "This is not human-annotated answer correctness.",
        ],
    }
    for row in questions:
        qtype = row["query_type"]
        stats["query_type_counts"][qtype] = stats["query_type_counts"].get(qtype, 0) + 1
    return questions, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver QA labels for mixed_real_v2.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--question-count", type=int, default=60)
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
        "script": "src/build_mixed_real_v2_qa.py",
        "artifacts_dir": str(args.artifacts_dir),
        "out": str(args.out),
    }
    manifest_path = args.manifest_out or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
