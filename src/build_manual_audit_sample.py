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


PREFERRED_IDS = [
    "fpdf_multi_005",
    "fpdf_multi_011",
    "fpdf_multi_012",
    "fpdf_multi_015",
    "fpdf_multi_023",
    "fpdf_multi_035",
    "fpdf_single_010",
    "fpdf_single_001",
    "fpdf_meta_019",
]


def first_quote(claim: dict[str, Any]) -> str:
    for quote in claim.get("source_quotes") or []:
        if isinstance(quote, str) and quote.strip():
            return " ".join(quote.split())
    return ""


def citation_summary(claim: dict[str, Any]) -> dict[str, Any]:
    citations = claim.get("deterministic_citations") or []
    if not citations:
        return {}
    item = citations[0]
    return {
        "selected_evidence_id": item.get("evidence_id"),
        "selected_doc_id": item.get("doc_id"),
        "selected_chunk_id": item.get("chunk_id"),
        "selected_page": item.get("page_start"),
        "selected_path": item.get("path"),
        "selected_score": item.get("score"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a manual audit CSV/MD scaffold for citation answers.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--source-verification", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--method", type=str, default="research_graph_deeper_role_read")
    parser.add_argument("--limit", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    answers = [
        row for row in read_jsonl(args.answers) if str(row.get("method")) == args.method
    ]
    verification = {
        (str(row.get("question_id")), str(row.get("method"))): row
        for row in read_jsonl(args.source_verification)
    }

    by_id = {str(row.get("question_id")): row for row in answers}
    selected_ids: list[str] = []
    for question_id in PREFERRED_IDS:
        if question_id in by_id and question_id not in selected_ids:
            selected_ids.append(question_id)
    for row in answers:
        question_id = str(row.get("question_id"))
        if question_id not in selected_ids:
            selected_ids.append(question_id)
        if len(selected_ids) >= args.limit:
            break
    selected_ids = selected_ids[: args.limit]

    rows: list[dict[str, Any]] = []
    for question_id in selected_ids:
        answer = by_id[question_id]
        question = questions.get(question_id, {})
        verify = verification.get((question_id, args.method), {})
        checks = verify.get("group_checks") or []
        best_support = max((float(check.get("best_score") or 0.0) for check in checks), default=0.0)
        source_supported = any(check.get("source_span_supported") for check in checks)
        silver_supported = any(check.get("silver_sentence_supported") for check in checks)
        claims = answer.get("claims") or []
        if not claims:
            claims = [{"claim": "", "source_quotes": []}]
        for claim_index, claim in enumerate(claims, start=1):
            if not isinstance(claim, dict):
                continue
            row = {
                "question_id": question_id,
                "method": args.method,
                "query_type": answer.get("query_type") or question.get("query_type"),
                "claim_index": claim_index,
                "question": question.get("question") or answer.get("question"),
                "claim": " ".join(str(claim.get("claim") or "").split()),
                "source_quote": first_quote(claim),
                "automated_source_span_supported_any_group": source_supported,
                "automated_silver_sentence_supported_any_group": silver_supported,
                "automated_best_group_score": best_support,
                "manual_claim_supported": "",
                "manual_quote_relevant": "",
                "manual_notes": "",
                **citation_summary(claim),
            }
            rows.append(row)
            break

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "question_id",
        "method",
        "query_type",
        "claim_index",
        "question",
        "claim",
        "source_quote",
        "selected_evidence_id",
        "selected_doc_id",
        "selected_chunk_id",
        "selected_page",
        "selected_score",
        "selected_path",
        "automated_source_span_supported_any_group",
        "automated_silver_sentence_supported_any_group",
        "automated_best_group_score",
        "manual_claim_supported",
        "manual_quote_relevant",
        "manual_notes",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Manual Citation Audit Scaffold",
        "",
        "This table is auto-filled from deterministic citation transfer outputs. Manual fields are intentionally blank.",
        "",
        "| question_id | query_type | source supported | silver supported | claim | quote | manual notes |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        claim = str(row.get("claim") or "").replace("|", "\\|")[:180]
        quote = str(row.get("source_quote") or "").replace("|", "\\|")[:180]
        lines.append(
            f"| {row.get('question_id')} | {row.get('query_type')} | "
            f"{row.get('automated_source_span_supported_any_group')} | "
            f"{row.get('automated_silver_sentence_supported_any_group')} | "
            f"{claim} | {quote} |  |"
        )
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "method": args.method}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
