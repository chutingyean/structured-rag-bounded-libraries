from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .retrievers.common import normalize_for_match
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from retrievers.common import normalize_for_match


def tokenize_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", normalize_for_match(text))
        if token
        not in {
            "the",
            "and",
            "for",
            "with",
            "from",
            "that",
            "this",
            "paper",
            "using",
            "retrieve",
            "evidence",
            "sentence",
            "full",
            "pdf",
            "research",
            "library",
        }
    }


def find_claims_for_clause(answer_row: dict[str, Any], clause: dict[str, Any]) -> list[dict[str, Any]]:
    claims = [claim for claim in answer_row.get("claims") or [] if isinstance(claim, dict)]
    if not claims:
        return []
    clause_terms = tokenize_terms(str(clause.get("clause") or ""))
    if not clause_terms:
        return claims
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, claim in enumerate(claims):
        claim_text = str(claim.get("claim") or "")
        claim_terms = tokenize_terms(claim_text)
        score = len(clause_terms & claim_terms)
        scored.append((score, -index, claim))
    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    best_score = scored[0][0] if scored else 0
    if best_score <= 0:
        return claims[:1]
    return [item[2] for item in scored if item[0] == best_score]


def best_evidence_for_clause(clause: dict[str, Any], max_quotes_per_clause: int) -> list[dict[str, Any]]:
    evidence = [item for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    evidence.sort(
        key=lambda item: (
            float(item.get("score") or 0.0),
            -int(item.get("retrieval_rank") or 10**6),
        ),
        reverse=True,
    )
    return evidence[: max(1, max_quotes_per_clause)]


def compact_claim_text(text: str) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= 240:
        return text
    return text[:237].rstrip() + "..."


def transfer_row(
    answer_row: dict[str, Any],
    evidence_row: dict[str, Any],
    max_quotes_per_clause: int,
    mode: str,
) -> dict[str, Any]:
    transferred_claims: list[dict[str, Any]] = []
    used_claim_ids: set[int] = set()
    clauses = evidence_row.get("clauses") or []
    for clause in clauses:
        selected = best_evidence_for_clause(clause, max_quotes_per_clause=max_quotes_per_clause)
        if not selected:
            continue
        matched_claims = find_claims_for_clause(answer_row, clause)
        if mode == "augment_llm" and matched_claims:
            base_claim = matched_claims[0]
            try:
                used_claim_ids.add(id(base_claim))
            except TypeError:
                pass
            claim_text = str(base_claim.get("claim") or "").strip() or str(answer_row.get("answer") or "").strip()
        else:
            role = str(clause.get("section_role") or "evidence")
            quote_preview = compact_claim_text(str(selected[0].get("quote") or ""))
            claim_text = f"{role} evidence: {quote_preview}"
        source_quotes = [str(item.get("quote") or "").strip() for item in selected if str(item.get("quote") or "").strip()]
        transferred_claims.append(
            {
                "claim": compact_claim_text(claim_text),
                "source_quotes": source_quotes,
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
                    for item in selected
                ],
            }
        )

    if mode == "augment_llm":
        for claim in answer_row.get("claims") or []:
            if not isinstance(claim, dict) or id(claim) in used_claim_ids:
                continue
            if claim.get("source_quotes"):
                transferred_claims.append(claim)

    answer = str(answer_row.get("answer") or "").strip()
    if not answer and transferred_claims:
        answer = " ".join(claim["claim"] for claim in transferred_claims[:3])
    context_blocks: list[str] = []
    for claim in transferred_claims:
        for citation, quote in zip(
            claim.get("deterministic_citations") or [],
            claim.get("source_quotes") or [],
        ):
            context_blocks.append(
                f"[evidence_id={citation.get('evidence_id')} doc_id={citation.get('doc_id')} "
                f"chunk_id={citation.get('chunk_id')} page={citation.get('page_start')} "
                f"score={citation.get('score')}]\n{quote}"
            )
    output = {
        **answer_row,
        "context_source": "selected_evidence_deterministic_citations",
        "citation_transfer_mode": mode,
        "answer": answer or "Insufficient evidence",
        "claims": transferred_claims,
        "source_quotes": [
            quote
            for claim in transferred_claims
            for quote in (claim.get("source_quotes") or [])
            if isinstance(quote, str)
        ],
        "deterministic_selected_evidence_count": sum(
            len(claim.get("deterministic_citations") or []) for claim in transferred_claims
        ),
        "context": "\n\n".join(context_blocks),
    }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach selected-evidence citations to structured answers deterministically.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["augment_llm", "evidence_claims"], default="augment_llm")
    parser.add_argument("--max-quotes-per-clause", type=int, default=1)
    return parser.parse_args()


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
        evidence_row = evidence.get(key)
        if evidence_row:
            outputs.append(
                transfer_row(
                    answer_row=answer,
                    evidence_row=evidence_row,
                    max_quotes_per_clause=max(1, args.max_quotes_per_clause),
                    mode=args.mode,
                )
            )
        else:
            outputs.append({**answer, "citation_transfer_mode": "missing_selected_evidence"})
    write_jsonl(args.out, outputs)
    summary = {
        "rows": len(outputs),
        "mode": args.mode,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_deterministic_citations": sum(int(row.get("deterministic_selected_evidence_count") or 0) for row in outputs)
        / len(outputs)
        if outputs
        else 0.0,
    }
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
