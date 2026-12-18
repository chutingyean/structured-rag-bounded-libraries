from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    headers = list(df.columns)
    rows = []
    for _, row in df.iterrows():
        values = []
        for col in headers:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append(values)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(v.replace("|", "\\|") for v in row) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a concise markdown report from retrieval metrics.")
    parser.add_argument("--summary", type=Path, default=Path("results/retrieval_summary.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("results/retrieval_metrics.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/report.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    metrics = pd.read_csv(args.metrics)
    baseline = summary[summary["method"] == "hybrid"]
    proposed = summary[summary["method"] == "tree_routed"]
    tree_methods = summary[summary["method"].astype(str).str.startswith("tree_routed")]
    if proposed.empty and not tree_methods.empty:
        proposed = tree_methods.sort_values(
            ["recall_at_k", "search_candidate_count" if "search_candidate_count" in tree_methods.columns else "candidate_count"],
            ascending=[False, True],
        ).head(1)

    lines = [
        "# Retriever Benchmark Report",
        "",
        "## Summary",
        "",
        markdown_table(summary),
        "",
    ]

    if not baseline.empty and not proposed.empty:
        b = baseline.iloc[0]
        p = proposed.iloc[0]
        recall_delta = p["recall_at_k"] - b["recall_at_k"]
        precision_delta = p["context_precision"] - b["context_precision"]
        candidate_col = "search_candidate_count" if "search_candidate_count" in summary.columns else "candidate_count"
        scoped_col = "scoped_candidate_count" if "scoped_candidate_count" in summary.columns else "candidate_count"
        candidate_reduction = 1 - (p[candidate_col] / b[candidate_col]) if b[candidate_col] else 0
        scoped_reduction = 1 - (p[scoped_col] / b[scoped_col]) if b[scoped_col] else 0
        latency_delta = p["latency_ms"] - b["latency_ms"]
        token_delta = (
            p["tokens_read"] - b["tokens_read"]
            if "tokens_read" in summary.columns
            else 0
        )
        tool_delta = (
            p["estimated_tool_calls"] - b["estimated_tool_calls"]
            if "estimated_tool_calls" in summary.columns
            else 0
        )

        lines.extend(
            [
                "## Go/No-Go Check Against Hybrid",
                "",
                f"- Proposed method checked: `{p['method']}`",
                f"- Recall@k delta: {recall_delta:+.3f}",
                f"- Context precision delta: {precision_delta:+.3f}",
                f"- Scoped candidate reduction: {pct(scoped_reduction)}",
                f"- Total search candidate reduction: {pct(candidate_reduction)}",
                f"- Token-read delta: {token_delta:+.1f}",
                f"- Estimated tool-call delta: {tool_delta:+.1f}",
                f"- Latency delta: {latency_delta:+.1f} ms",
                "",
                "Suggested first-pass go signal:",
                "",
                "- Recall@10 is not worse than hybrid, or improves on target query types.",
                "- Context precision improves by 10-20% on 30-50 real questions.",
                "- Candidate count or token context drops by at least 30%.",
                "",
            ]
        )

    if not baseline.empty and not tree_methods.empty:
        b = baseline.iloc[0]
        comparison_rows = []
        for _, p in tree_methods.iterrows():
            row = {
                "method": p["method"],
                "recall_delta_vs_hybrid": p["recall_at_k"] - b["recall_at_k"],
                "context_precision_delta_vs_hybrid": p["context_precision"] - b["context_precision"],
                "scoped_candidate_reduction": (
                    1 - p.get("scoped_candidate_count", p["candidate_count"])
                    / b.get("scoped_candidate_count", b["candidate_count"])
                ),
                "search_candidate_reduction": (
                    1 - p.get("search_candidate_count", p["candidate_count"])
                    / b.get("search_candidate_count", b["candidate_count"])
                ),
            }
            if "tokens_read" in summary.columns:
                row["tokens_read_delta_vs_hybrid"] = p["tokens_read"] - b["tokens_read"]
            if "estimated_tool_calls" in summary.columns:
                row["tool_call_delta_vs_hybrid"] = p["estimated_tool_calls"] - b["estimated_tool_calls"]
            comparison_rows.append(row)
        lines.extend(
            [
                "## Tree-Routed Variants vs Hybrid",
                "",
                markdown_table(pd.DataFrame(comparison_rows)),
                "",
            ]
        )

    if "query_type" in metrics.columns:
        by_type = (
            metrics.groupby(["query_type", "method"])
            .agg(
                questions=("question_id", "count"),
                recall_at_k=("recall_at_k", "mean"),
                mrr=("mrr", "mean"),
                context_precision=("context_precision", "mean"),
                candidate_count=("candidate_count", "mean"),
                tokens_read=("tokens_read", "mean"),
                wasted_context_ratio=("wasted_context_ratio", "mean"),
                estimated_tool_calls=("estimated_tool_calls", "mean"),
                temporal_doc_reuse_ratio=("temporal_doc_reuse_ratio", "mean"),
                spatial_page_reuse_ratio=("spatial_page_reuse_ratio", "mean"),
            )
            .reset_index()
        )
        lines.extend(["## By Query Type", "", markdown_table(by_type), ""])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
