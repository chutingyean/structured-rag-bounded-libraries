from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def is_supplement(item: dict[str, Any]) -> bool:
    return bool(item.get("supplement_source") or item.get("harness_sentence_id_verified"))


def bad_surface(item: dict[str, Any]) -> bool:
    role = str(item.get("display_section_role") or "").lower()
    title = str(item.get("display_section_title") or "").lower()
    if role in {"references", "front_matter"}:
        return True
    if "references" in title:
        return True
    if item.get("is_caption_like") is True:
        return True
    return False


def joint_label(item: dict[str, Any]) -> str:
    verdict = item.get("joint_verifier_verdict") or {}
    if isinstance(verdict, dict):
        return str(verdict.get("label") or "")
    return ""


def section_label(item: dict[str, Any]) -> str:
    verdict = item.get("section_role_verdict") or {}
    if isinstance(verdict, dict):
        return str(verdict.get("label") or "")
    return ""


def item_score(item: dict[str, Any], selected_count: int) -> float:
    try:
        score = float(item.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    label = joint_label(item)
    if label == "match":
        score += 0.45
    elif label == "partial_match":
        score += 0.15
    if section_label(item) == "match":
        score += 0.15
    if is_supplement(item):
        score += 0.25 if selected_count < 2 else 0.08
    if bad_surface(item):
        score -= 0.85
    try:
        packing_rank = int(item.get("packing_rank") or 10**6)
    except (TypeError, ValueError):
        packing_rank = 10**6
    score -= min(packing_rank, 50) * 0.01
    return score


def sort_items(items: list[dict[str, Any]], selected_count: int = 0) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda item: (
            item_score(item, selected_count=selected_count),
            -int(item.get("retrieval_rank") or 10**6),
        ),
        reverse=True,
    )


def dedupe_key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("chunk_id") or ""), " ".join(str(item.get("quote") or "").split()).lower())


def citation_from_item(item: dict[str, Any], citation_id: str) -> dict[str, Any]:
    return {
        "citation_id": citation_id,
        "evidence_id": item.get("evidence_id"),
        "clause_id": item.get("clause_id"),
        "doc_id": item.get("doc_id"),
        "chunk_id": item.get("chunk_id"),
        "section_id": item.get("section_id"),
        "path": item.get("path"),
        "page_start": item.get("page_start"),
        "page_end": item.get("page_end"),
        "display_section_role": item.get("display_section_role"),
        "display_section_title": item.get("display_section_title"),
        "display_page": item.get("display_page"),
        "display_locator": item.get("display_locator"),
        "locator_confidence": item.get("locator_confidence"),
        "section_metadata_reasons": item.get("section_metadata_reasons"),
        "is_title_or_abstract_like": item.get("is_title_or_abstract_like"),
        "is_caption_like": item.get("is_caption_like"),
        "section_role_verdict": item.get("section_role_verdict"),
        "doc_target_verdict": item.get("doc_target_verdict"),
        "joint_verifier_verdict": item.get("joint_verifier_verdict"),
        "score": item.get("score"),
        "retrieval_rank": item.get("retrieval_rank"),
        "packing_rank": item.get("packing_rank"),
        "section_role": item.get("section_role"),
        "quote": str(item.get("quote") or "").strip(),
    }


def select_clause_citations(
    clause: dict[str, Any],
    min_citations: int,
    max_citations: int,
) -> list[dict[str, Any]]:
    items = [dict(item) for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    clean_primary = [item for item in items if not is_supplement(item) and not bad_surface(item)]
    clean_supp = [item for item in items if is_supplement(item) and not bad_surface(item)]
    fallback = [item for item in items if not bad_surface(item)]
    if not fallback:
        fallback = items

    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(item: dict[str, Any]) -> None:
        if len(selected) >= max_citations:
            return
        key = dedupe_key(item)
        if key in seen:
            return
        seen.add(key)
        selected.append(item)

    for item in sort_items([item for item in clean_primary if joint_label(item) == "match"]):
        add(item)
        if len(selected) >= 1:
            break
    for item in sort_items(clean_supp, selected_count=len(selected)):
        add(item)
        if len(selected) >= 2:
            break
    for item in sort_items(clean_primary + clean_supp, selected_count=len(selected)):
        add(item)
        if len(selected) >= min_citations:
            break
    for item in sort_items(fallback, selected_count=len(selected)):
        add(item)
        if len(selected) >= min_citations:
            break
    for item in sort_items(fallback, selected_count=len(selected)):
        if len(selected) >= max_citations:
            break
        # Extra citations are useful mainly for multi-hop clauses and weak evidence,
        # but avoid padding with very poor surfaces.
        if item_score(item, selected_count=len(selected)) < 0.8 and len(selected) >= min_citations:
            continue
        add(item)

    return [citation_from_item(item, f"C{i}") for i, item in enumerate(selected, start=1)]


def role_label(role: str) -> str:
    return {
        "introduction": "background",
        "method": "method",
        "results": "results",
        "conclusion": "conclusion",
    }.get(role, role or "evidence")


def make_claim(clause: dict[str, Any], citations: list[dict[str, Any]]) -> dict[str, Any]:
    role = role_label(str(clause.get("section_role") or ""))
    quote = str((citations[0] if citations else {}).get("quote") or "").strip()
    if quote:
        claim_text = f"{role} evidence: {quote}"
    else:
        claim_text = f"{role} evidence is unavailable."
    return {
        "claim": " ".join(claim_text.split()),
        "citation_ids": [str(citation.get("citation_id")) for citation in citations],
        "source_quotes": [str(citation.get("quote") or "") for citation in citations],
        "deterministic_citations": [
            {key: value for key, value in citation.items() if key != "quote"} for citation in citations
        ],
    }


def context_for_clause(clause: dict[str, Any], citations: list[dict[str, Any]]) -> str:
    lines = [
        f"[{clause.get('clause_id')} role={clause.get('section_role')}]",
        f"Clause: {clause.get('clause')}",
    ]
    for citation in citations:
        lines.append(
            f"[{citation.get('citation_id')} evidence_id={citation.get('evidence_id')} "
            f"doc_id={citation.get('doc_id')} chunk_id={citation.get('chunk_id')} "
            f"page={citation.get('page_start')} display_role={citation.get('display_section_role')} "
            f"locator={citation.get('display_locator')} score={citation.get('score')}]\n"
            f"{citation.get('quote')}"
        )
    return "\n".join(lines)


def convert_row(row: dict[str, Any], min_citations: int, max_citations: int) -> dict[str, Any]:
    claims: list[dict[str, Any]] = []
    contexts: list[str] = []
    selector_rows: list[dict[str, Any]] = []
    query_type = str(row.get("query_type") or "")
    row_min = min_citations
    row_max = max_citations
    if "multi" in query_type:
        row_min = max(row_min, 4)
        row_max = max(row_max, 5)
    for clause in row.get("clauses") or []:
        dyn = clause.get("dynamic_packing") or {}
        clause_min = row_min
        clause_max = row_max
        if dyn.get("weak"):
            clause_min = max(clause_min, 4 if "multi" in query_type else 3)
            clause_max = max(clause_max, 5 if "multi" in query_type else 4)
        citations = select_clause_citations(clause, min_citations=clause_min, max_citations=clause_max)
        if not citations:
            continue
        claims.append(make_claim(clause, citations))
        contexts.append(context_for_clause(clause, citations))
        selector_rows.append(
            {
                "clause_id": clause.get("clause_id"),
                "section_role": clause.get("section_role"),
                "selected_citation_count": len(citations),
                "min_citations": clause_min,
                "max_citations": clause_max,
                "citation_ids": [citation.get("citation_id") for citation in citations],
                "evidence_ids": [citation.get("evidence_id") for citation in citations],
                "supplement_count": sum(1 for citation in citations if str(citation.get("evidence_id") or "").endswith("_supp_ev1") or "supp" in str(citation.get("evidence_id") or "")),
            }
        )
    answer = " ".join(str(claim.get("claim") or "") for claim in claims) if claims else "Insufficient evidence"
    return {
        "question_id": row.get("question_id"),
        "method": row.get("method"),
        "query_type": row.get("query_type"),
        "question": row.get("question"),
        "context_source": "citation_id_selector_v1",
        "composer": "deterministic_citation_id_selector_v1",
        "answer": answer,
        "claims": claims,
        "source_quotes": [
            quote
            for claim in claims
            for quote in (claim.get("source_quotes") or [])
            if isinstance(quote, str)
        ],
        "context": "\n\n".join(contexts),
        "citation_id_selector": {
            "min_citations": min_citations,
            "max_citations": max_citations,
            "clauses": selector_rows,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select citation IDs per clause before answer composition.")
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-citations", type=int, default=3)
    parser.add_argument("--max-citations", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [
        convert_row(row, min_citations=max(1, args.min_citations), max_citations=max(args.min_citations, args.max_citations))
        for row in read_jsonl(args.selected_evidence)
    ]
    write_jsonl(args.out, rows)
    summary = {
        "rows": len(rows),
        "min_citations": args.min_citations,
        "max_citations": args.max_citations,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in rows) / len(rows) if rows else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in rows) / len(rows) if rows else 0.0,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
