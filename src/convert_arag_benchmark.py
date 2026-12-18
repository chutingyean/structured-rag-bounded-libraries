from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .chunking import normalize_ws
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from chunking import normalize_ws
    from ingest import stable_id


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_chunk(raw: str | dict[str, Any], index: int) -> dict[str, str]:
    if isinstance(raw, dict):
        chunk_id = str(raw.get("id") or raw.get("chunk_id") or index)
        text = str(raw.get("text") or raw.get("content") or "")
        return {"id": chunk_id, "text": normalize_ws(text)}
    text = str(raw)
    if ":" in text:
        prefix, body = text.split(":", 1)
        if prefix.strip():
            return {"id": prefix.strip(), "text": normalize_ws(body)}
    return {"id": str(index), "text": normalize_ws(text)}


def flatten_evidence(value: Any) -> list[str]:
    terms: list[str] = []
    if value is None or value == "":
        return terms
    if isinstance(value, str):
        cleaned = normalize_ws(value)
        if cleaned:
            terms.append(cleaned)
        return terms
    if isinstance(value, list):
        if value and all(not isinstance(item, (list, dict)) for item in value):
            joined = normalize_ws(" ".join(str(item) for item in value if str(item).strip()))
            if joined:
                terms.append(joined)
            for item in value:
                item_text = normalize_ws(str(item))
                if len(item_text) >= 3:
                    terms.append(item_text)
            return dedupe(terms)
        for item in value:
            terms.extend(flatten_evidence(item))
        return dedupe(terms)
    if isinstance(value, dict):
        for nested in value.values():
            terms.extend(flatten_evidence(nested))
        return dedupe(terms)
    text = normalize_ws(str(value))
    return [text] if text else []


def evidence_groups_for_question(item: dict[str, Any]) -> list[dict[str, Any]]:
    raw_evidence = item.get("evidence")
    groups: list[dict[str, Any]] = []
    if not raw_evidence:
        raw_evidence = item.get("evidence_relations") or item.get("evidence_triple")
    if not raw_evidence:
        return groups
    if isinstance(raw_evidence, list):
        for idx, ev in enumerate(raw_evidence, start=1):
            terms = useful_terms(flatten_evidence(ev))
            if terms:
                groups.append({"label": f"evidence_{idx}", "terms": terms, "mode": "all" if len(terms) <= 3 else "any"})
        return groups
    terms = useful_terms(flatten_evidence(raw_evidence))
    if terms:
        groups.append({"label": "evidence", "terms": terms, "mode": "any"})
    return groups


def useful_terms(terms: list[str], limit: int = 5) -> list[str]:
    scored: list[tuple[int, str]] = []
    for term in dedupe(terms):
        normalized = normalize_ws(term)
        if len(normalized) < 3:
            continue
        if len(normalized) > 220:
            words = normalized.split()
            normalized = " ".join(words[:24])
        score = len(re.findall(r"[A-Za-z0-9]+", normalized))
        if len(normalized) >= 12:
            score += 3
        scored.append((score, normalized))
    scored.sort(key=lambda item: (-item[0], len(item[1])))
    return dedupe([term for _score, term in scored[:limit]])


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        normalized = re.sub(r"\s+", " ", str(value).strip().lower())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(str(value).strip())
    return out


def build_artifacts(dataset_dir: Path, dataset_name: str, artifacts_dir: Path, out_questions: Path) -> dict[str, Any]:
    started = time.perf_counter()
    chunks_raw = read_json(dataset_dir / "chunks.json")
    questions_raw = read_json(dataset_dir / "questions.json")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_sources = artifacts_dir / "raw_sources"
    raw_sources.mkdir(parents=True, exist_ok=True)

    doc_id = stable_id("arag", dataset_name)
    source_id = stable_id("arag", dataset_name, "chunks")
    raw_path = raw_sources / "chunks.json"
    if not raw_path.exists():
        shutil.copy2(dataset_dir / "chunks.json", raw_path)

    documents = [
        {
            "doc_id": doc_id,
            "source_id": source_id,
            "source_sha256": stable_id(dataset_name, str(len(chunks_raw)), length=64),
            "path": f"/arag/{dataset_name}",
            "filename": "chunks.json",
            "title": f"A-RAG {dataset_name}",
            "doc_type": "json_chunks",
            "source_uri": str((dataset_dir / "chunks.json").resolve()),
            "raw_source_path": str(raw_path.resolve()),
            "page_count": len(chunks_raw),
            "metadata": json.dumps(
                {
                    "aliases": [dataset_name, f"A-RAG {dataset_name}"],
                    "source_collection": "A-RAG rag_test",
                    "dataset_name": dataset_name,
                },
                ensure_ascii=False,
            ),
        }
    ]

    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {dataset_name: [dataset_name, f"A-RAG {dataset_name} benchmark"]}
    for idx, raw in enumerate(chunks_raw):
        parsed = parse_chunk(raw, idx)
        chunk_id = str(parsed["id"])
        text = parsed["text"]
        section_id = stable_id(doc_id, chunk_id)
        path = f"/arag/{dataset_name}/chunk_{chunk_id}"
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": path,
                "title": f"Chunk {chunk_id}",
                "level": 1,
                "start_page": idx + 1,
                "end_page": idx + 1,
                "summary": normalize_ws(text[:1800]),
                "source_id": source_id,
                "source_sha256": documents[0]["source_sha256"],
                "raw_source_path": str(raw_path.resolve()),
                "metadata": json.dumps({"dataset_name": dataset_name, "chunk_id_original": chunk_id}, ensure_ascii=False),
            }
        )
        chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "section_id": section_id,
                "path": path,
                "page_start": idx + 1,
                "page_end": idx + 1,
                "chunk_index": idx,
                "text": text,
                "source_id": source_id,
                "source_sha256": documents[0]["source_sha256"],
                "raw_source_path": str(raw_path.resolve()),
                "metadata": json.dumps({"dataset_name": dataset_name, "chunk_id_original": chunk_id}, ensure_ascii=False),
            }
        )
        if idx < 20:
            concept_hints[dataset_name].append(text[:500])

    question_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(questions_raw, start=1):
        question_rows.append(
            {
                "id": str(item.get("id") or f"{dataset_name}_{idx:04d}"),
                "question": str(item.get("question") or ""),
                "answer": item.get("answer"),
                "query_type": item.get("question_type") or item.get("source") or dataset_name,
                "evidence_groups": evidence_groups_for_question(item),
                "source_benchmark": f"A-RAG/{dataset_name}",
            }
        )

    pd.DataFrame(documents).to_parquet(artifacts_dir / "documents.parquet", index=False)
    pd.DataFrame(sections).to_parquet(artifacts_dir / "sections.parquet", index=False)
    pd.DataFrame(chunks).to_parquet(artifacts_dir / "chunks.parquet", index=False)
    write_jsonl(out_questions, question_rows)
    concept_path = artifacts_dir / "concept_hints.generated.json"
    concept_path.write_text(
        json.dumps(
            {
                "provenance": {
                    "benchmark": f"A-RAG/{dataset_name}",
                    "catalog_generation": "deterministic_dataset_chunk_prefix",
                    "dataset_dir": str(dataset_dir.resolve()),
                },
                "concept_hints": concept_hints,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "benchmark": f"A-RAG/{dataset_name}",
        "chunks": len(chunks),
        "questions": len(question_rows),
        "questions_with_evidence": sum(1 for row in question_rows if row["evidence_groups"]),
        "artifacts_dir": str(artifacts_dir),
        "questions_path": str(out_questions),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert A-RAG rag_test dataset to local artifacts.")
    parser.add_argument("--dataset", required=True, choices=["musique", "hotpotqa", "2wikimultihop", "medical", "novel"])
    parser.add_argument("--source-root", type=Path, default=Path("benchmarks/arag_rag_test"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--out-questions", type=Path, default=None)
    parser.add_argument("--reset", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = args.artifacts_dir or Path(f"artifacts_arag_{args.dataset}")
    out_questions = args.out_questions or Path(f"data/arag_{args.dataset}_questions.jsonl")
    if args.reset and artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    manifest = build_artifacts(args.source_root / args.dataset, args.dataset, artifacts_dir, out_questions)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
