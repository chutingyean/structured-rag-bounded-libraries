from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze recall divergence and pruning errors.")
    parser.add_argument("--metrics", type=Path, default=Path("results_hard50/retrieval_metrics.csv"))
    parser.add_argument("--details", type=Path, default=Path("results_hard50/retrieved_contexts.jsonl"))
    parser.add_argument("--baseline", type=str, default="hybrid")
    parser.add_argument("--proposed", type=str, default="tree_routed")
    parser.add_argument("--out", type=Path, default=Path("results_hard50/failure_analysis.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.metrics)
    details = read_jsonl(args.details)
    details_by_key = {(row["question_id"], row["method"]): row for row in details}
    pivot = metrics.pivot(index="question_id", columns="method", values="recall_at_k")

    baseline_hit_proposed_miss = pivot[
        (pivot.get(args.baseline) == 1) & (pivot.get(args.proposed) == 0)
    ].index.tolist()
    proposed_hit_baseline_miss = pivot[
        (pivot.get(args.baseline) == 0) & (pivot.get(args.proposed) == 1)
    ].index.tolist()
    both_miss = pivot[
        (pivot.get(args.baseline) == 0) & (pivot.get(args.proposed) == 0)
    ].index.tolist()

    lines = [
        "# Failure Analysis",
        "",
        f"Baseline: `{args.baseline}`",
        f"Proposed: `{args.proposed}`",
        "",
        "## Divergence Counts",
        "",
        f"- Baseline hit / proposed miss: {len(baseline_hit_proposed_miss)}",
        f"- Proposed hit / baseline miss: {len(proposed_hit_baseline_miss)}",
        f"- Both miss: {len(both_miss)}",
        "",
        "## Baseline Hit / Proposed Miss",
        "",
    ]

    for qid in baseline_hit_proposed_miss:
        row = details_by_key.get((qid, args.proposed), {})
        groups = row.get("group_details", [])
        missed = [g["label"] for g in groups if not g.get("hit")]
        top_paths = []
        for item in row.get("retrieved", [])[:5]:
            top_paths.append(str(item.get("path")))
        lines.extend(
            [
                f"### {qid}",
                "",
                row.get("question", ""),
                "",
                f"- Query type: `{row.get('query_type')}`",
                f"- Group recall: `{row.get('group_recall_at_k')}`",
                f"- Candidate count: `{row.get('candidate_count')}`",
                f"- Missed groups: `{', '.join(missed)}`",
                f"- Query plan: `{row.get('query_plan')}`",
                "- Top paths:",
            ]
        )
        for path in top_paths:
            lines.append(f"  - `{path}`")
        lines.append("")

    if proposed_hit_baseline_miss:
        lines.extend(["## Proposed Hit / Baseline Miss", ""])
        for qid in proposed_hit_baseline_miss:
            row = details_by_key.get((qid, args.proposed), {})
            lines.extend([f"- `{qid}`: {row.get('question', '')}"])
        lines.append("")

    if both_miss:
        lines.extend(["## Both Miss", ""])
        for qid in both_miss:
            row = details_by_key.get((qid, args.proposed), {})
            lines.extend([f"- `{qid}`: {row.get('question', '')}"])
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
