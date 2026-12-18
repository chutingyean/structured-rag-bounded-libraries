from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze selected-evidence misses against retrieval details.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--selected-eval", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--method", type=str, default="research_graph_deeper_role_read")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    retrieval = {
        (str(row.get("method")), str(row.get("question_id"))): row
        for row in read_jsonl(args.retrieved_contexts)
    }
    selected = {
        (str(row.get("method")), str(row.get("question_id"))): row
        for row in read_jsonl(args.selected_evidence)
    }
    selected_eval = [
        row for row in read_jsonl(args.selected_eval) if str(row.get("method")) == args.method
    ]

    rows: list[dict[str, Any]] = []
    buckets: dict[str, int] = {}
    for eval_row in selected_eval:
        question_id = str(eval_row.get("question_id"))
        key = (args.method, question_id)
        retrieval_row = retrieval.get(key, {})
        selected_row = selected.get(key, {})
        retrieved_chunks = {str(item.get("chunk_id")) for item in retrieval_row.get("retrieved") or []}
        selected_chunks = {str(item.get("chunk_id")) for item in selected_row.get("selected_evidence") or []}
        for check in eval_row.get("checks") or []:
            if check.get("source_chunk_supported"):
                continue
            source_chunk_id = str(check.get("source_chunk_id") or "")
            source_section_id = str(check.get("source_section_id") or "")
            in_retrieved = source_chunk_id in retrieved_chunks
            in_selected_doc = str(check.get("selected_doc_id") or "") == str(
                (questions.get(question_id, {}).get("evidence_groups") or [{}])[0].get("doc_id") or ""
            )
            if not in_retrieved:
                bucket = "retrieval_miss"
            elif source_chunk_id not in selected_chunks:
                bucket = "picker_miss_retrieved_chunk_present"
            else:
                bucket = "eval_or_sentence_miss"
            buckets[bucket] = buckets.get(bucket, 0) + 1
            rows.append(
                {
                    "question_id": question_id,
                    "query_type": eval_row.get("query_type"),
                    "bucket": bucket,
                    "source_chunk_id": source_chunk_id,
                    "source_section_id": source_section_id,
                    "gold_chunk_in_retrieved": in_retrieved,
                    "gold_chunk_in_selected": source_chunk_id in selected_chunks,
                    "selected_doc_id": check.get("selected_doc_id"),
                    "selected_chunk_id": check.get("selected_chunk_id"),
                    "selected_page": check.get("selected_page"),
                    "selected_score": check.get("selected_score"),
                    "best_score": check.get("best_score"),
                    "best_quote": " ".join(str(check.get("best_quote") or "").split())[:300],
                    "question": questions.get(question_id, {}).get("question"),
                }
            )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "question_id",
            "query_type",
            "bucket",
            "source_chunk_id",
            "source_section_id",
            "gold_chunk_in_retrieved",
            "gold_chunk_in_selected",
            "selected_doc_id",
            "selected_chunk_id",
            "selected_page",
            "selected_score",
            "best_score",
            "best_quote",
            "question",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Selected Evidence Miss Analysis",
        "",
        f"Method: `{args.method}`",
        "",
        "## Buckets",
        "",
    ]
    for bucket, count in sorted(buckets.items()):
        lines.append(f"- `{bucket}`: {count}")
    lines.extend(["", "## Sample Misses", ""])
    for row in rows[:25]:
        lines.append(
            f"- `{row['question_id']}` `{row['query_type']}` `{row['bucket']}` "
            f"gold_in_retrieved={row['gold_chunk_in_retrieved']} selected_chunk={row.get('selected_chunk_id')} "
            f"quote={row.get('best_quote')}"
        )
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"miss_rows": len(rows), "buckets": buckets}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
