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
    from .build_fullpdf_qa_benchmark import (
        EvidenceCandidate,
        ROLE_LABELS,
        ROLE_ORDER,
        candidate_payload,
        extract_candidates,
        pick_available_role,
        spread_items,
    )
    from .build_paper_library_benchmark import evidence_terms, title_cues, topic_bucket
    from .chunking import normalize_ws
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from build_fullpdf_qa_benchmark import (
        EvidenceCandidate,
        ROLE_LABELS,
        ROLE_ORDER,
        candidate_payload,
        extract_candidates,
        pick_available_role,
        spread_items,
    )
    from build_paper_library_benchmark import evidence_terms, title_cues, topic_bucket
    from chunking import normalize_ws
    from retrievers.common import parse_metadata


@dataclass(frozen=True)
class MixedRecord:
    doc_id: str
    title: str
    path: str
    doc_type: str
    primary_category: str
    categories: list[str]
    authors: list[str]
    participant: str
    site: str
    project: str
    project_title: str
    region: str
    themes: list[str]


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


def record_from_doc(row: dict[str, Any]) -> MixedRecord:
    metadata = parse_metadata(row.get("metadata"))
    return MixedRecord(
        doc_id=str(row.get("doc_id") or ""),
        title=str(row.get("title") or ""),
        path=str(row.get("path") or ""),
        doc_type=str(row.get("doc_type") or ""),
        primary_category=str(metadata.get("primary_category") or ""),
        categories=[str(item) for item in metadata.get("categories") or []],
        authors=[str(item) for item in metadata.get("authors") or []],
        participant=str(metadata.get("participant") or ""),
        site=str(metadata.get("site") or ""),
        project=str(metadata.get("project") or ""),
        project_title=str(metadata.get("project_title") or ""),
        region=str(metadata.get("region") or ""),
        themes=[str(item) for item in metadata.get("themes") or []],
    )


def shelf_label(record: MixedRecord) -> str:
    parts = [part for part in record.path.split("/") if part]
    if len(parts) >= 4:
        return "/" + "/".join(parts[:4]) + "/"
    return record.path.rsplit("/", 1)[0] + "/"


def first_author_hint(record: MixedRecord) -> str:
    if record.authors:
        parts = record.authors[0].split()
        return f"first author {parts[-1] if parts else record.authors[0]}"
    if record.participant:
        return f"participant {record.participant}"
    return f"title cues `{title_cues({'title': record.title})}`"


def title_cue_for_record(record: MixedRecord) -> str:
    return title_cues({"title": record.title})


def topic_for_record(record: MixedRecord) -> str:
    if record.themes:
        return ", ".join(record.themes[:2])
    return topic_bucket({"title": record.title, "primary_category": record.primary_category})


def synthetic_candidate_payload(candidate: EvidenceCandidate, record: MixedRecord, prefix: str = "") -> dict[str, Any]:
    label_prefix = f"{prefix}:" if prefix else ""
    return {
        "label": f"{label_prefix}{record.doc_type}:{candidate.role}:{record.title[:70]}",
        "terms": evidence_terms(candidate.sentence),
        "mode": "any",
        "doc_id": candidate.doc_id,
        "source_chunk_id": candidate.chunk_id,
        "source_section_id": candidate.section_id,
        "section_role": candidate.role,
        "page_start": candidate.page_start,
        "page_end": candidate.page_end,
        "evidence_sentence": candidate.sentence,
    }


def sentence_for_doc(chunks: pd.DataFrame, doc_id: str) -> tuple[str, str, str, int | None, int | None]:
    doc_chunks = chunks[chunks["doc_id"].astype(str) == doc_id].sort_values("chunk_index", kind="stable")
    for row in doc_chunks.to_dict(orient="records"):
        text = normalize_ws(str(row.get("text") or ""))
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            sentence = normalize_ws(sentence)
            if 70 <= len(sentence) <= 420:
                return (
                    sentence,
                    str(row.get("chunk_id") or ""),
                    str(row.get("section_id") or ""),
                    safe_int(row.get("page_start")),
                    safe_int(row.get("page_end")),
                )
    if not doc_chunks.empty:
        row = doc_chunks.iloc[0].to_dict()
        return (
            normalize_ws(str(row.get("text") or ""))[:350],
            str(row.get("chunk_id") or ""),
            str(row.get("section_id") or ""),
            safe_int(row.get("page_start")),
            safe_int(row.get("page_end")),
        )
    return "", "", "", None, None


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def paper_payload(record: MixedRecord, chunks: pd.DataFrame, prefix: str = "") -> dict[str, Any]:
    sentence, chunk_id, section_id, page_start, page_end = sentence_for_doc(chunks, record.doc_id)
    label_prefix = f"{prefix}:" if prefix else ""
    return {
        "label": f"{label_prefix}paper:{record.title[:80]}",
        "terms": evidence_terms(sentence),
        "mode": "any",
        "doc_id": record.doc_id,
        "source_chunk_id": chunk_id,
        "source_section_id": section_id,
        "section_role": "paper",
        "page_start": page_start,
        "page_end": page_end,
        "evidence_sentence": sentence,
    }


def build_questions(artifacts_dir: Path, question_count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    documents = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    candidates_by_doc = extract_candidates(chunks)
    records = [record_from_doc(row) for row in documents.to_dict(orient="records")]
    papers = [record for record in records if str(record.doc_type).startswith("pdf")]
    synthetic = [record for record in records if not str(record.doc_type).startswith("pdf")]
    paper_count = max(1, int(question_count * 0.35))
    synthetic_count = max(1, int(question_count * 0.35))
    cross_count = max(0, question_count - paper_count - synthetic_count)

    questions: list[dict[str, Any]] = []
    for idx, record in enumerate(spread_items(papers, paper_count, 0.13), start=1):
        evidence = paper_payload(record, chunks)
        questions.append(
            {
                "id": f"mixed_paper_{idx:03d}",
                "question": (
                    "In the mixed research library, find a paper "
                    f"from `{shelf_label(record)}`, {first_author_hint(record)}, "
                    f"title cues `{title_cue_for_record(record)}`, and retrieve one supporting paper evidence sentence."
                ),
                "query_type": "mixed_paper_only",
                "section_roles": ["paper"],
                "evidence_groups": [evidence],
                "source_benchmark": "mixed_research_corpus_v1",
            }
        )

    synthetic_roles = ["introduction", "method", "results", "conclusion"]
    for idx, record in enumerate(spread_items(synthetic, synthetic_count, 0.37), start=1):
        role = pick_available_role(record.__dict__, synthetic_roles[(idx - 1) % len(synthetic_roles)], candidates_by_doc)
        if role is None:
            role = next(iter(candidates_by_doc.get(record.doc_id, {"introduction": []}).keys()), "introduction")
        candidate = (candidates_by_doc.get(record.doc_id, {}).get(role) or [None])[0]
        if candidate is None:
            evidence = paper_payload(record, chunks)
        else:
            evidence = synthetic_candidate_payload(candidate, record)
        questions.append(
            {
                "id": f"mixed_synth_{idx:03d}",
                "question": (
                    "In the mixed research library, use folder and metadata navigation to find "
                    f"`{record.project_title}` {record.doc_type} material from `{shelf_label(record)}` "
                    f"with {first_author_hint(record)}, site {record.site}, and themes {topic_for_record(record)}. "
                    f"Retrieve one {ROLE_LABELS.get(role, 'supporting')} evidence sentence."
                ),
                "query_type": "mixed_synthetic_only",
                "section_roles": [role],
                "evidence_groups": [evidence],
                "source_benchmark": "mixed_research_corpus_v1",
            }
        )

    paper_pool = spread_items(papers, cross_count, 0.51)
    synth_pool = spread_items(synthetic, cross_count, 0.71)
    for idx in range(cross_count):
        left = paper_pool[idx % len(paper_pool)]
        right = synth_pool[idx % len(synth_pool)]
        right_role = pick_available_role(right.__dict__, "method", candidates_by_doc) or "introduction"
        right_candidate = (candidates_by_doc.get(right.doc_id, {}).get(right_role) or [None])[0]
        questions.append(
            {
                "id": f"mixed_cross_{idx + 1:03d}",
                "question": (
                    "Compare one paper and one non-paper research material in the mixed library. "
                    f"For the paper, use `{shelf_label(left)}`, {first_author_hint(left)}, title cues `{title_cue_for_record(left)}`. "
                    f"For the research material, use `{shelf_label(right)}`, {first_author_hint(right)}, site {right.site}, and themes {topic_for_record(right)}. "
                    "Retrieve one evidence sentence from each source."
                ),
                "query_type": "mixed_cross_type_comparison",
                "section_roles": ["paper", right_role],
                "evidence_groups": [
                    paper_payload(left, chunks, "paper"),
                    synthetic_candidate_payload(right_candidate, right, "material") if right_candidate else paper_payload(right, chunks, "material"),
                ],
                "source_benchmark": "mixed_research_corpus_v1",
            }
        )

    questions = questions[:question_count]
    stats = {
        "questions": len(questions),
        "paper_only": sum(1 for row in questions if row["query_type"] == "mixed_paper_only"),
        "synthetic_only": sum(1 for row in questions if row["query_type"] == "mixed_synthetic_only"),
        "cross_type": sum(1 for row in questions if row["query_type"] == "mixed_cross_type_comparison"),
        "evidence_groups": sum(len(row.get("evidence_groups") or []) for row in questions),
        "paper_docs": len(papers),
        "synthetic_docs": len(synthetic),
        "candidate_docs": len(candidates_by_doc),
    }
    return questions, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build QA labels for the mixed research corpus.")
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
        "benchmark": "mixed_research_corpus_v1",
        "created_at_unix": int(time.time()),
        "script": "src/build_mixed_research_qa.py",
        "artifacts_dir": str(args.artifacts_dir),
        "out": str(args.out),
        "question_count_requested": args.question_count,
        **stats,
        "limitations": [
            "Non-paper materials are synthetic templates.",
            "Paper labels use deterministic sentence selection, not human labels.",
        ],
    }
    manifest_path = args.manifest_out or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
