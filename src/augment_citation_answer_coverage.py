from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def citation_key(citation: dict[str, Any]) -> tuple[str, str]:
    return (str(citation.get("chunk_id") or ""), str(citation.get("evidence_id") or ""))


def sorted_evidence(clause: dict[str, Any]) -> list[dict[str, Any]]:
    items = [item for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    if any(item.get("packing_rank") is not None for item in items):
        items.sort(key=lambda item: int(item.get("packing_rank") or 10**6))
    else:
        items.sort(
            key=lambda item: (float(item.get("score") or 0.0), -int(item.get("retrieval_rank") or 10**6)),
            reverse=True,
        )
    return items


def build_evidence_index(selected_row: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_clause: dict[str, list[dict[str, Any]]] = {}
    for clause in selected_row.get("clauses") or []:
        clause_id = str(clause.get("clause_id") or "")
        by_clause[clause_id] = sorted_evidence(clause)
    return by_clause


def citation_from_evidence(item: dict[str, Any]) -> dict[str, Any]:
    return {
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


def augment_claim(claim: dict[str, Any], by_clause: dict[str, list[dict[str, Any]]], min_citations: int) -> tuple[dict[str, Any], int]:
    citations = [dict(item) for item in claim.get("deterministic_citations") or []]
    quote_by_key: dict[tuple[str, str], str] = {}
    for citation, quote in zip(citations, claim.get("source_quotes") or []):
        quote_by_key[citation_key(citation)] = str(quote or "")
    clause_ids = [str(citation.get("clause_id") or "") for citation in citations if citation.get("clause_id")]
    if not clause_ids:
        return claim, 0
    target_clause = clause_ids[0]
    seen = {citation_key(citation) for citation in citations}
    added = 0
    for item in by_clause.get(target_clause, []):
        if len(citations) >= min_citations:
            break
        key = citation_key(item)
        if key in seen:
            continue
        citations.append(citation_from_evidence(item))
        quote_by_key[citation_key(citations[-1])] = str(item.get("quote") or "").strip()
        seen.add(key)
        added += 1
    source_quotes = [quote_by_key.get(citation_key(citation), "") for citation in citations]
    output = {
        **claim,
        "deterministic_citations": citations,
        "source_quotes": [quote for quote in source_quotes if quote],
        "coverage_guard": {
            "min_citations": min_citations,
            "added_citations": added,
            "target_clause": target_clause,
        },
    }
    return output, added


def augment_row(answer_row: dict[str, Any], selected_row: dict[str, Any] | None, min_citations: int) -> tuple[dict[str, Any], int]:
    if selected_row is None:
        return answer_row, 0
    by_clause = build_evidence_index(selected_row)
    claims: list[dict[str, Any]] = []
    added_total = 0
    for claim in answer_row.get("claims") or []:
        augmented, added = augment_claim(claim, by_clause, min_citations=min_citations)
        claims.append(augmented)
        added_total += added
    output = {
        **answer_row,
        "composer": str(answer_row.get("composer") or "") + "+citation_coverage_guard_v1",
        "claims": claims,
        "source_quotes": [
            quote
            for claim in claims
            for quote in (claim.get("source_quotes") or [])
            if isinstance(quote, str)
        ],
        "citation_coverage_guard": {
            "min_citations": min_citations,
            "added_citations": added_total,
        },
    }
    return output, added_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add deterministic citation coverage to citation-aware composer outputs.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-citations", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = {
        (str(row.get("question_id") or ""), str(row.get("method") or "")): row
        for row in read_jsonl(args.selected_evidence)
    }
    outputs: list[dict[str, Any]] = []
    added = 0
    for row in read_jsonl(args.answers):
        key = (str(row.get("question_id") or ""), str(row.get("method") or ""))
        output, row_added = augment_row(row, selected.get(key), min_citations=max(1, args.min_citations))
        outputs.append(output)
        added += row_added
    write_jsonl(args.out, outputs)
    summary = {
        "rows": len(outputs),
        "min_citations": args.min_citations,
        "added_citations": added,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
