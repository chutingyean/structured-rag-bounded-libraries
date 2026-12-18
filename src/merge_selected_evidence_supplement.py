from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def evidence_key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("chunk_id") or ""), " ".join(str(item.get("quote") or "").split()).lower())


def clause_key(clause: dict[str, Any]) -> str:
    return str(clause.get("clause_id") or f"clause_{int(clause.get('clause_index') or 0) + 1}")


def by_question_method(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(row.get("question_id") or ""), str(row.get("method") or "")): row for row in rows}


def merge_clause(
    primary_clause: dict[str, Any],
    supplement_clause: dict[str, Any] | None,
    max_supplement_per_clause: int,
    max_total_per_clause: int,
) -> dict[str, Any]:
    output = dict(primary_clause)
    selected = [dict(item) for item in primary_clause.get("selected_evidence") or []]
    seen = {evidence_key(item) for item in selected}
    added = 0
    if supplement_clause:
        supplement_items = sorted(
            [dict(item) for item in supplement_clause.get("selected_evidence") or []],
            key=lambda item: (float(item.get("score") or 0.0), -int(item.get("retrieval_rank") or 10**6)),
            reverse=True,
        )
        for item in supplement_items:
            if added >= max_supplement_per_clause:
                break
            if len(selected) >= max_total_per_clause:
                break
            key = evidence_key(item)
            if key in seen:
                continue
            item["evidence_id"] = f"{clause_key(primary_clause)}_supp_ev{added + 1}"
            item["selection_mode"] = "v5_deterministic_plus_llm_sentence_supplement"
            item["supplement_source"] = "v5_scoped_llm_sentence_harness"
            selected.append(item)
            seen.add(key)
            added += 1
    output["selected_evidence"] = selected
    output["selected_count"] = len(selected)
    output["supplement_added_count"] = added
    return output


def merge_row(
    primary: dict[str, Any],
    supplement: dict[str, Any] | None,
    max_supplement_per_clause: int,
    max_total_per_clause: int,
) -> dict[str, Any]:
    supplement_clauses = {clause_key(clause): clause for clause in (supplement or {}).get("clauses") or []}
    clauses = [
        merge_clause(
            primary_clause=clause,
            supplement_clause=supplement_clauses.get(clause_key(clause)),
            max_supplement_per_clause=max_supplement_per_clause,
            max_total_per_clause=max_total_per_clause,
        )
        for clause in primary.get("clauses") or []
    ]
    selected = [item for clause in clauses for item in clause.get("selected_evidence") or []]
    output = {
        **primary,
        "picker": "v5_deterministic_plus_llm_sentence_supplement",
        "selection_mode": "v5_deterministic_plus_llm_sentence_supplement",
        "clauses": clauses,
        "selected_evidence": selected,
        "selected_evidence_count": len(selected),
        "merge_supplement": {
            "primary_selection_mode": primary.get("selection_mode"),
            "supplement_selection_mode": (supplement or {}).get("selection_mode"),
            "max_supplement_per_clause": max_supplement_per_clause,
            "max_total_per_clause": max_total_per_clause,
            "supplement_added_count": sum(int(clause.get("supplement_added_count") or 0) for clause in clauses),
        },
    }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge deterministic selected evidence with a supplemental evidence run.")
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-supplement-per-clause", type=int, default=2)
    parser.add_argument("--max-total-per-clause", type=int, default=9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    primary_rows = read_jsonl(args.primary)
    supplement_by_key = by_question_method(read_jsonl(args.supplement))
    outputs = [
        merge_row(
            primary=row,
            supplement=supplement_by_key.get((str(row.get("question_id") or ""), str(row.get("method") or ""))),
            max_supplement_per_clause=max(0, args.max_supplement_per_clause),
            max_total_per_clause=max(1, args.max_total_per_clause),
        )
        for row in primary_rows
    ]
    out = args.out_dir / "selected_evidence.jsonl"
    write_jsonl(out, outputs)
    summary = {
        "rows": len(outputs),
        "primary": str(args.primary),
        "supplement": str(args.supplement),
        "max_supplement_per_clause": args.max_supplement_per_clause,
        "max_total_per_clause": args.max_total_per_clause,
        "selected_evidence": sum(int(row.get("selected_evidence_count") or 0) for row in outputs),
        "avg_selected_evidence": (
            sum(int(row.get("selected_evidence_count") or 0) for row in outputs) / len(outputs)
            if outputs
            else 0.0
        ),
        "supplement_added_count": sum(
            int((row.get("merge_supplement") or {}).get("supplement_added_count") or 0) for row in outputs
        ),
        "output": str(out),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
