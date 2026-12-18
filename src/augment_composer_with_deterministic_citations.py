from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .eval_citation_aware_composer import build_citation_pack
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_citation_aware_composer import build_citation_pack


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment composer answers with deterministic clause citation coverage.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-quotes-per-clause", type=int, default=5)
    parser.add_argument("--mode", choices=["append_coverage_claims", "merge_first_claim"], default="append_coverage_claims")
    return parser.parse_args()


def coverage_claims(evidence_row: dict[str, Any], max_quotes_per_clause: int) -> list[dict[str, Any]]:
    _, citation_map = build_citation_pack(evidence_row, max_quotes_per_clause=max_quotes_per_clause)
    by_clause: dict[str, list[dict[str, Any]]] = {}
    for citation in citation_map.values():
        by_clause.setdefault(str(citation.get("clause_id") or "clause_1"), []).append(citation)
    claims: list[dict[str, Any]] = []
    for clause_id, citations in sorted(by_clause.items()):
        if not citations:
            continue
        first = citations[0]
        role = str(first.get("section_role") or "evidence")
        quote = str(first.get("quote") or "").strip()
        claims.append(
            {
                "claim": f"{role} evidence is available for {clause_id}.",
                "source_quotes": [str(item.get("quote") or "").strip() for item in citations],
                "citation_ids": [str(item.get("citation_id")) for item in citations],
                "deterministic_citations": [
                    {key: value for key, value in item.items() if key != "quote"} for item in citations
                ],
                "coverage_quote_preview": quote[:240],
            }
        )
    return claims


def main() -> None:
    args = parse_args()
    answers = read_jsonl(args.answers)
    evidence = {
        (str(row.get("method")), str(row.get("question_id"))): row
        for row in read_jsonl(args.selected_evidence)
    }
    outputs: list[dict[str, Any]] = []
    for answer in answers:
        key = (str(answer.get("method")), str(answer.get("question_id")))
        cov_claims = coverage_claims(evidence.get(key, {}), max_quotes_per_clause=max(1, args.max_quotes_per_clause))
        original_claims = [claim for claim in answer.get("claims") or [] if isinstance(claim, dict)]
        if args.mode == "merge_first_claim" and original_claims and cov_claims:
            merged = dict(original_claims[0])
            merged["source_quotes"] = list(merged.get("source_quotes") or []) + list(cov_claims[0].get("source_quotes") or [])
            merged["deterministic_citations"] = list(merged.get("deterministic_citations") or []) + list(
                cov_claims[0].get("deterministic_citations") or []
            )
            claims = [merged] + original_claims[1:] + cov_claims[1:]
        else:
            claims = original_claims + cov_claims
        context_blocks: list[str] = []
        for claim in claims:
            for citation, quote in zip(claim.get("deterministic_citations") or [], claim.get("source_quotes") or []):
                context_blocks.append(
                    f"[citation_id={citation.get('citation_id')} evidence_id={citation.get('evidence_id')} "
                    f"doc_id={citation.get('doc_id')} chunk_id={citation.get('chunk_id')} "
                    f"page={citation.get('page_start')}]\n{quote}"
                )
        output = {
            **answer,
            "composer": str(answer.get("composer") or "") + "+deterministic_coverage",
            "citation_augmentation_mode": args.mode,
            "claims": claims,
            "source_quotes": [
                quote
                for claim in claims
                for quote in (claim.get("source_quotes") or [])
                if isinstance(quote, str)
            ],
            "context": "\n\n".join(context_blocks),
            "deterministic_coverage_claim_count": len(cov_claims),
        }
        outputs.append(output)
    write_jsonl(args.out, outputs)
    summary = {
        "rows": len(outputs),
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
