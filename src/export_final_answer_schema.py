from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


SCHEMA_VERSION = "structured_rag_answer_v1"


def citation_record(citation: dict[str, Any], quote: str | None = None) -> dict[str, Any]:
    return {
        "citation_id": citation.get("citation_id"),
        "evidence_id": citation.get("evidence_id"),
        "clause_id": citation.get("clause_id"),
        "doc_id": citation.get("doc_id"),
        "chunk_id": citation.get("chunk_id"),
        "path": citation.get("path"),
        "page_start": citation.get("page_start"),
        "page_end": citation.get("page_end"),
        "display_section_role": citation.get("display_section_role"),
        "display_section_title": citation.get("display_section_title"),
        "display_page": citation.get("display_page"),
        "display_locator": citation.get("display_locator"),
        "locator_confidence": citation.get("locator_confidence"),
        "is_title_or_abstract_like": citation.get("is_title_or_abstract_like"),
        "is_caption_like": citation.get("is_caption_like"),
        "score": citation.get("score"),
        "retrieval_rank": citation.get("retrieval_rank"),
        "quote": quote,
    }


def supported_claims(row: dict[str, Any]) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for index, claim in enumerate(row.get("claims") or [], start=1):
        citations = claim.get("deterministic_citations") or []
        quotes = claim.get("source_quotes") or []
        outputs.append(
            {
                "claim_id": f"claim_{index}",
                "claim": claim.get("claim"),
                "status": "supported",
                "claim_guard": claim.get("claim_guard"),
                "section_role_repair": claim.get("section_role_repair"),
                "citations": [
                    citation_record(citation, str(quotes[i]) if i < len(quotes) else None)
                    for i, citation in enumerate(citations)
                    if isinstance(citation, dict)
                ],
            }
        )
    return outputs


def section_warnings(row: dict[str, Any]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for index, claim in enumerate(row.get("claims") or [], start=1):
        for warning in claim.get("section_role_warnings") or []:
            warnings.append(
                {
                    "claim_id": f"claim_{index}",
                    "warning_type": "section_role_uncertain",
                    "audit_section_role_match": warning.get("audit_section_role_match"),
                    "audit_claim_supported": warning.get("audit_claim_supported"),
                    "audit_quote_relevant": warning.get("audit_quote_relevant"),
                    "audit_rationales": warning.get("audit_rationales"),
                }
            )
    return warnings


def coverage_pack(row: dict[str, Any]) -> list[dict[str, Any]]:
    citations = row.get("coverage_citations") or []
    quotes = row.get("coverage_quotes") or []
    output: list[dict[str, Any]] = []
    for index, citation in enumerate(citations, start=1):
        if not isinstance(citation, dict):
            continue
        output.append(
            {
                "coverage_id": f"coverage_{index}",
                **citation_record(citation, str(quotes[index - 1]) if index - 1 < len(quotes) else None),
            }
        )
    return output


def convert_row(row: dict[str, Any]) -> dict[str, Any]:
    claims = supported_claims(row)
    coverage = coverage_pack(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "question_id": row.get("question_id"),
        "method": row.get("method"),
        "query_type": row.get("query_type"),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "supported_claims": claims,
        "section_role_warnings": section_warnings(row),
        "coverage_evidence_pack": coverage,
        "diagnostics": {
            "composer": row.get("composer"),
            "context_source": row.get("context_source"),
            "claim_count": len(claims),
            "coverage_quote_count": len(coverage),
            "claim_guard_model": row.get("claim_guard_model"),
            "section_role_repair_model": row.get("section_role_repair_model"),
            "section_role_repair_gated": row.get("section_role_repair_gated"),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export final structured answer schema with supported claims and coverage pack.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [convert_row(row) for row in read_jsonl(args.answers)]
    write_jsonl(args.out, rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "rows": len(rows),
        "avg_supported_claims": sum(len(row["supported_claims"]) for row in rows) / len(rows) if rows else 0.0,
        "avg_section_role_warnings": sum(len(row["section_role_warnings"]) for row in rows) / len(rows) if rows else 0.0,
        "avg_coverage_evidence": sum(len(row["coverage_evidence_pack"]) for row in rows) / len(rows) if rows else 0.0,
        "out": str(args.out),
    }
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
