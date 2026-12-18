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
    return bool(
        item.get("supplement_source")
        or item.get("harness_sentence_id_verified")
        or str(item.get("selection_mode") or "").startswith("v5_scoped_llm")
    )


def has_joint_match(item: dict[str, Any]) -> bool:
    verdict = item.get("joint_verifier_verdict") or {}
    if isinstance(verdict, dict) and verdict.get("label") == "match":
        return True
    doc = item.get("doc_target_verdict") or {}
    section = item.get("section_role_verdict") or {}
    if isinstance(doc, dict) and isinstance(section, dict):
        return doc.get("label") == "match" and section.get("label") == "match"
    return False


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


def quote_key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("chunk_id") or ""), " ".join(str(item.get("quote") or "").split()).lower())


def evidence_sort_key(item: dict[str, Any], prefer_supplement: bool = False) -> tuple[float, int, float, int]:
    supplement_bonus = 0.25 if prefer_supplement and is_supplement(item) else 0.0
    joint_bonus = 0.18 if has_joint_match(item) else 0.0
    surface_penalty = -0.35 if bad_surface(item) else 0.0
    try:
        score = float(item.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    try:
        retrieval_rank = int(item.get("retrieval_rank") or 10**6)
    except (TypeError, ValueError):
        retrieval_rank = 10**6
    return (score + supplement_bonus + joint_bonus + surface_penalty, -retrieval_rank, 1.0 if is_supplement(item) else 0.0, -len(str(item.get("quote") or "")))


def dedupe_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for item in items:
        key = quote_key(item)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def clause_confidence(clause: dict[str, Any]) -> dict[str, Any]:
    items = [item for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    primary = [item for item in items if not is_supplement(item)]
    supplement = [item for item in items if is_supplement(item)]
    primary_good = [item for item in primary if not bad_surface(item) and has_joint_match(item)]
    supplement_good = [item for item in supplement if not bad_surface(item)]
    primary_chunks = {str(item.get("chunk_id") or "") for item in primary_good if item.get("chunk_id")}
    supplement_chunks = {str(item.get("chunk_id") or "") for item in supplement_good if item.get("chunk_id")}
    overlap_chunks = primary_chunks & supplement_chunks
    agreement = bool(overlap_chunks)
    bad_primary_top = any(bad_surface(item) for item in primary[:3])
    weak = False
    reasons: list[str] = []
    # The weak signal is deliberately conservative. A single-clause query should
    # stay q5 unless there is a real risk that the V5 backbone is brittle.
    if not primary_good:
        weak = True
        reasons.append("no_primary_joint_matches")
    if not agreement and supplement_good and not primary_good:
        weak = True
        reasons.append("no_primary_support_and_llm_disagreement")
    if bad_primary_top:
        weak = True
        reasons.append("bad_surface_in_primary_top3")
    return {
        "evidence_count": len(items),
        "primary_count": len(primary),
        "supplement_count": len(supplement),
        "primary_good_count": len(primary_good),
        "supplement_good_count": len(supplement_good),
        "agreement": agreement,
        "overlap_chunks": sorted(overlap_chunks),
        "weak": weak,
        "weak_reasons": reasons,
    }


def choose_budget(row: dict[str, Any], clause_stats: list[dict[str, Any]]) -> tuple[int, list[str]]:
    query_type = str(row.get("query_type") or "")
    clause_count = len(clause_stats)
    weak_count = sum(1 for stat in clause_stats if stat.get("weak"))
    has_supplement = any(int(stat.get("supplement_count") or 0) > 0 for stat in clause_stats)
    reasons: list[str] = []
    budget = 5
    if clause_count > 1 or "multi" in query_type:
        budget = 9
        reasons.append("multi_doc_or_multi_clause")
    elif weak_count:
        budget = 7
        reasons.append("weak_clause")
    else:
        reasons.append("high_confidence_single_clause")
    if "metadata" in query_type and has_supplement and weak_count:
        budget = max(budget, 7)
        reasons.append("weak_metadata_with_llm_supplement")
    if weak_count >= 2:
        budget = 9
        reasons.append("multiple_weak_clauses")
    return budget, reasons


def pack_clause(clause: dict[str, Any], budget: int, weak: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    items = dedupe_evidence([dict(item) for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()])
    primary = [item for item in items if not is_supplement(item)]
    supplement = [item for item in items if is_supplement(item)]
    primary.sort(key=lambda item: evidence_sort_key(item, prefer_supplement=False), reverse=True)
    supplement.sort(key=lambda item: evidence_sort_key(item, prefer_supplement=True), reverse=True)

    packed: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(item: dict[str, Any]) -> None:
        key = quote_key(item)
        if key in seen or len(packed) >= budget:
            return
        seen.add(key)
        packed.append(item)

    # Preserve V5 as the backbone. For weak clauses, reserve early room for one
    # clean LLM-selected sentence without letting it replace the V5 backbone.
    if weak and supplement:
        for item in primary[: max(2, min(4, budget - 1))]:
            add(item)
        for item in supplement[:2]:
            add(item)
        for item in primary:
            add(item)
        for item in supplement[2:]:
            add(item)
    else:
        for item in primary:
            add(item)
        for item in supplement:
            add(item)

    output_clause = dict(clause)
    for rank, item in enumerate(packed, start=1):
        item["packing_rank"] = rank
        item["packing_policy"] = "confidence_gated_dynamic_answer_packing_v1"
    output_clause["selected_evidence"] = packed
    output_clause["selected_count"] = len(packed)
    stat = clause_confidence(clause)
    stat.update(
        {
            "packed_count": len(packed),
            "budget": budget,
            "supplement_packed_count": sum(1 for item in packed if is_supplement(item)),
            "primary_packed_count": sum(1 for item in packed if not is_supplement(item)),
        }
    )
    output_clause["dynamic_packing"] = stat
    return output_clause, stat


def pack_row(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    input_clause_stats = [clause_confidence(clause) for clause in row.get("clauses") or []]
    budget, budget_reasons = choose_budget(row, input_clause_stats)
    packed_clauses: list[dict[str, Any]] = []
    packed_stats: list[dict[str, Any]] = []
    for clause, stat in zip(row.get("clauses") or [], input_clause_stats):
        packed_clause, packed_stat = pack_clause(clause, budget=budget, weak=bool(stat.get("weak")))
        packed_clauses.append(packed_clause)
        packed_stats.append(packed_stat)
    selected = [item for clause in packed_clauses for item in clause.get("selected_evidence") or []]
    row_summary = {
        "budget_per_clause": budget,
        "budget_reasons": budget_reasons,
        "clause_count": len(packed_clauses),
        "weak_clause_count": sum(1 for stat in packed_stats if stat.get("weak")),
        "packed_evidence_count": len(selected),
        "supplement_packed_count": sum(int(stat.get("supplement_packed_count") or 0) for stat in packed_stats),
        "primary_packed_count": sum(int(stat.get("primary_packed_count") or 0) for stat in packed_stats),
        "clause_stats": packed_stats,
    }
    output = {
        **row,
        "picker": "confidence_gated_dynamic_answer_packing_v1",
        "selection_mode": "confidence_gated_dynamic_answer_packing_v1",
        "clauses": packed_clauses,
        "selected_evidence": selected,
        "selected_evidence_count": len(selected),
        "dynamic_answer_packing": row_summary,
    }
    return output, row_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply confidence-gated dynamic answer packing to selected evidence rows.")
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []
    packing_rows: list[dict[str, Any]] = []
    for row in read_jsonl(args.selected_evidence):
        packed, summary = pack_row(row)
        outputs.append(packed)
        packing_rows.append(
            {
                "question_id": packed.get("question_id"),
                "method": packed.get("method"),
                "query_type": packed.get("query_type"),
                **summary,
            }
        )
    out = args.out_dir / "selected_evidence.jsonl"
    write_jsonl(out, outputs)
    write_jsonl(args.out_dir / "packing_decisions.jsonl", packing_rows)
    summary = {
        "rows": len(outputs),
        "selected_evidence": sum(int(row.get("selected_evidence_count") or 0) for row in outputs),
        "avg_selected_evidence": (
            sum(int(row.get("selected_evidence_count") or 0) for row in outputs) / len(outputs)
            if outputs
            else 0.0
        ),
        "budget_counts": {
            str(budget): sum(1 for row in packing_rows if int(row.get("budget_per_clause") or 0) == budget)
            for budget in sorted({int(row.get("budget_per_clause") or 0) for row in packing_rows})
        },
        "weak_clause_rows": sum(1 for row in packing_rows if int(row.get("weak_clause_count") or 0) > 0),
        "supplement_packed_count": sum(int(row.get("supplement_packed_count") or 0) for row in packing_rows),
        "primary_packed_count": sum(int(row.get("primary_packed_count") or 0) for row in packing_rows),
        "output": str(out),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
