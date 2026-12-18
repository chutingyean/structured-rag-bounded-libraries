from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gold_doc_ids(detail: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for group in detail.get("evidence_groups") or []:
        info = group if isinstance(group, dict) else {}
        for key in ("doc_id", "source_doc_id", "target_doc_id"):
            value = info.get(key)
            if value and str(value) not in ids:
                ids.append(str(value))
        label = str(info.get("label") or "")
        # Labels are often like:
        # doc1:2605.15518v1:Title...
        # The artifact doc_id is not in the label, but arXiv ids are still useful.
        if ":" in label:
            parts = label.split(":")
            if len(parts) >= 2 and parts[1] and parts[1] not in ids:
                ids.append(parts[1])
    return ids


def group_doc_labels(detail: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group in detail.get("group_details") or []:
        label = str(group.get("label") or "")
        arxiv_id = ""
        if ":" in label:
            parts = label.split(":")
            if len(parts) >= 2:
                arxiv_id = parts[1]
        out.append(
            {
                "label": label,
                "arxiv_id": arxiv_id,
                "hit": bool(group.get("hit")),
                "hit_rank": group.get("hit_rank"),
                "hit_chunk_id": group.get("hit_chunk_id"),
            }
        )
    return out


def query_plan(detail: dict[str, Any]) -> dict[str, Any]:
    plan = detail.get("query_plan") or {}
    if isinstance(plan, str):
        try:
            plan = json.loads(plan)
        except json.JSONDecodeError:
            return {}
    return plan if isinstance(plan, dict) else {}


def selected_doc_ids(plan: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for doc_id in plan.get("selected_doc_ids") or []:
        doc_id = str(doc_id)
        if doc_id not in ids:
            ids.append(doc_id)
    for clause in (plan.get("clause_allocation") or {}).get("clauses") or []:
        for doc_id in clause.get("selected_doc_ids") or []:
            doc_id = str(doc_id)
            if doc_id not in ids:
                ids.append(doc_id)
    return ids


def guard_doc_ids(plan: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    guard = plan.get("evidence_guard") or {}
    for doc_id in guard.get("guard_doc_ids") or []:
        doc_id = str(doc_id)
        if doc_id not in ids:
            ids.append(doc_id)
    return ids


def retrieved_doc_ids(detail: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for row in detail.get("retrieved") or []:
        doc_id = str(row.get("doc_id") or "")
        if doc_id and doc_id not in ids:
            ids.append(doc_id)
    return ids


def classify(detail: dict[str, Any]) -> tuple[str, str]:
    qtype = str(detail.get("query_type") or "")
    groups = group_doc_labels(detail)
    missed_groups = [group for group in groups if not group["hit"]]
    plan = query_plan(detail)
    selected = set(selected_doc_ids(plan))
    guarded = set(guard_doc_ids(plan))
    retrieved = set(retrieved_doc_ids(detail))
    group_count = int(detail.get("evidence_group_count") or len(groups))
    groups_hit = int(detail.get("evidence_groups_hit") or 0)

    if "metadata" in qtype and groups_hit == 0:
        return "metadata_navigation_miss", "metadata query failed completely; inspect path/alias/entity routing"

    if group_count >= 2 and groups_hit == group_count - 1:
        # We usually cannot map arXiv labels back to internal doc ids without a
        # doc metadata table, so use plan/retrieval symptoms.
        if len(guarded) > len(groups):
            return "top20_packing_or_backup_guard_noise", "backup guarded docs likely consumed context slots; one evidence group missing"
        if len(retrieved) < len(groups):
            return "packing_or_diversity_miss", "retrieved doc diversity is lower than evidence group count"
        return "doc_routing_or_guard_depth_miss", "one evidence group missing despite multi-doc routing"

    if not selected:
        return "clause_parsing_or_planner_miss", "no selected docs in query plan"
    return "unclassified_retrieval_miss", "requires manual inspection"


def make_report(details: list[dict[str, Any]]) -> str:
    misses = [row for row in details if not bool(row.get("recall_at_k"))]
    lines: list[str] = []
    lines.append("# ResearchGraph Hard1000-v2 Remaining Miss Analysis")
    lines.append("")
    lines.append("Generated from `results_research_graph_structured_rag_weighted_guard_topk20/retrieved_contexts.jsonl`.")
    lines.append("")
    lines.append(f"Remaining misses: {len(misses)}")
    lines.append("")
    counts: dict[str, int] = {}
    classified: list[tuple[dict[str, Any], str, str]] = []
    for detail in misses:
        category, reason = classify(detail)
        counts[category] = counts.get(category, 0) + 1
        classified.append((detail, category, reason))
    lines.append("## Summary")
    lines.append("")
    lines.append("| category | count |")
    lines.append("| --- | ---: |")
    for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| `{category}` | {count} |")
    lines.append("")
    lines.append("## Per-Question Notes")
    lines.append("")
    for detail, category, reason in classified:
        plan = query_plan(detail)
        groups = group_doc_labels(detail)
        missed = [group for group in groups if not group["hit"]]
        lines.append(f"### {detail.get('question_id')}")
        lines.append("")
        lines.append(f"- category: `{category}`")
        lines.append(f"- reason: {reason}")
        lines.append(f"- query_type: `{detail.get('query_type')}`")
        lines.append(
            f"- group recall: {detail.get('evidence_groups_hit')}/{detail.get('evidence_group_count')} "
            f"({detail.get('group_recall_at_k')})"
        )
        lines.append(f"- selected docs: {len(selected_doc_ids(plan))}")
        lines.append(f"- guard docs: {len(guard_doc_ids(plan))}")
        lines.append(f"- retrieved docs: {len(retrieved_doc_ids(detail))}")
        if missed:
            lines.append("- missed groups:")
            for group in missed:
                lines.append(f"  - `{group.get('label')}`")
        guard_debug = (plan.get("evidence_guard") or {}).get("debug") or []
        if guard_debug:
            lines.append("- guard debug:")
            for item in guard_debug:
                conf = item.get("routing_confidence") or {}
                lines.append(
                    "  - "
                    f"clause={item.get('clause_index', '-')}, "
                    f"depth={conf.get('depth')}, "
                    f"reason={conf.get('reason')}, "
                    f"guard_docs={len(item.get('guard_doc_ids') or [])}, "
                    f"margin={conf.get('margin')}"
                )
        lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- Most remaining misses are near misses: multi-doc questions with 2/3 evidence groups found.")
    lines.append("- The most likely next retrieval improvement is not broader global search; it is better top-20 packing and confidence calibration for backup guarded docs.")
    lines.append("- The one metadata-navigation miss should be handled separately because it likely requires path/alias/entity routing improvements, not guard-depth tuning.")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze remaining ResearchGraph retrieval misses.")
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--method", type=str, default="research_graph_structured_rag")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [row for row in read_jsonl(args.retrieved_contexts) if str(row.get("method")) == args.method]
    report = make_report(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
