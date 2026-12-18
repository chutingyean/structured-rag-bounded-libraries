from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .apply_deterministic_citations import compact_claim_text
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from apply_deterministic_citations import compact_claim_text
    from eval_answer_generation import read_jsonl, write_jsonl


def sorted_evidence(clause: dict[str, Any], max_quotes_per_clause: int) -> list[dict[str, Any]]:
    evidence = [item for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    if any(item.get("packing_rank") is not None for item in evidence):
        evidence.sort(key=lambda item: int(item.get("packing_rank") or 10**6))
    else:
        evidence.sort(
            key=lambda item: (
                float(item.get("score") or 0.0),
                -int(item.get("retrieval_rank") or 10**6),
            ),
            reverse=True,
        )
    return evidence[: max(1, max_quotes_per_clause)]


def context_block(item: dict[str, Any]) -> str:
    return (
        f"[evidence_id={item.get('evidence_id')} clause_id={item.get('clause_id')} "
        f"doc_id={item.get('doc_id')} chunk_id={item.get('chunk_id')} "
        f"page={item.get('page_start')} score={item.get('score')}]\n"
        f"{str(item.get('quote') or '').strip()}"
    )


def convert_row(row: dict[str, Any], question: dict[str, Any], max_quotes_per_clause: int) -> dict[str, Any]:
    claims: list[dict[str, Any]] = []
    context_blocks: list[str] = []
    for clause in row.get("clauses") or []:
        evidence = sorted_evidence(clause, max_quotes_per_clause=max_quotes_per_clause)
        if not evidence:
            continue
        role = str(clause.get("section_role") or "evidence")
        first_quote = str(evidence[0].get("quote") or "").strip()
        claims.append(
            {
                "claim": compact_claim_text(f"{role} evidence: {first_quote}"),
                "source_quotes": [str(item.get("quote") or "").strip() for item in evidence],
                "deterministic_citations": [
                    {
                        "evidence_id": item.get("evidence_id"),
                        "clause_id": item.get("clause_id"),
                        "doc_id": item.get("doc_id"),
                        "chunk_id": item.get("chunk_id"),
                        "path": item.get("path"),
                        "page_start": item.get("page_start"),
                        "page_end": item.get("page_end"),
                        "display_section_role": item.get("display_section_role"),
                        "display_section_title": item.get("display_section_title"),
                        "display_page": item.get("display_page"),
                        "display_locator": item.get("display_locator"),
                        "locator_confidence": item.get("locator_confidence"),
                        "is_title_or_abstract_like": item.get("is_title_or_abstract_like"),
                        "is_caption_like": item.get("is_caption_like"),
                        "score": item.get("score"),
                        "retrieval_rank": item.get("retrieval_rank"),
                        "section_role": item.get("section_role"),
                    }
                    for item in evidence
                ],
            }
        )
        context_blocks.extend(context_block(item) for item in evidence)

    answer = " ".join(claim["claim"] for claim in claims[:3]) if claims else "Insufficient evidence"
    return {
        "question_id": row.get("question_id"),
        "method": row.get("method"),
        "query_type": row.get("query_type") or question.get("query_type"),
        "context_source": "selected_evidence_deterministic_claims",
        "citation_transfer_mode": "selected_evidence_to_answers",
        "question": row.get("question") or question.get("question"),
        "answer": answer,
        "claims": claims,
        "source_quotes": [
            quote
            for claim in claims
            for quote in (claim.get("source_quotes") or [])
            if isinstance(quote, str)
        ],
        "context": "\n\n".join(context_blocks),
        "selected_evidence_count": int(row.get("selected_evidence_count") or 0),
        "deterministic_selected_evidence_count": sum(
            len(claim.get("deterministic_citations") or []) for claim in claims
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert selected evidence JSONL into deterministic claim+quote answer rows.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-quotes-per-clause", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    rows = [
        convert_row(
            row=row,
            question=questions.get(str(row.get("question_id")), {}),
            max_quotes_per_clause=max(1, args.max_quotes_per_clause),
        )
        for row in read_jsonl(args.selected_evidence)
    ]
    write_jsonl(args.out, rows)
    summary = {
        "rows": len(rows),
        "methods": sorted({str(row.get("method")) for row in rows}),
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in rows) / len(rows) if rows else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in rows) / len(rows) if rows else 0.0,
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
