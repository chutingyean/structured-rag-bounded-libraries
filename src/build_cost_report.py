from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dir_size_mb(path: Path) -> float:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total / (1024 * 1024)


def artifacts_stats(name: str, artifacts_dir: Path) -> dict[str, Any]:
    documents = pd.read_parquet(artifacts_dir / "documents.parquet")
    sections = pd.read_parquet(artifacts_dir / "sections.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    raw_dir = artifacts_dir / "raw_sources"
    raw_count = len(list(raw_dir.glob("*"))) if raw_dir.exists() else 0
    return {
        "corpus": name,
        "artifacts_dir": str(artifacts_dir),
        "documents": int(len(documents)),
        "sections": int(len(sections)),
        "chunks": int(len(chunks)),
        "raw_sources": raw_count,
        "artifact_size_mb": round(dir_size_mb(artifacts_dir), 2),
        "avg_chunks_per_doc": round(len(chunks) / len(documents), 2) if len(documents) else 0.0,
        "avg_sections_per_doc": round(len(sections) / len(documents), 2) if len(documents) else 0.0,
    }


def add_query_stats(row: dict[str, Any], retrieval_summary: Path, det_summary: Path, method: str) -> dict[str, Any]:
    retrieval_rows = {item["method"]: item for item in read_csv_rows(retrieval_summary)}
    det = read_json(det_summary)
    r = retrieval_rows.get(method, {})
    d = det.get(method, {})
    row.update(
        {
            "method": method,
            "retrieval_group_recall": r.get("group_recall_at_k", ""),
            "retrieval_all_groups_hit": r.get("all_groups_hit", ""),
            "retrieval_latency_ms": r.get("latency_ms", ""),
            "candidate_count": r.get("candidate_count", ""),
            "scoped_candidate_count": r.get("scoped_candidate_count", ""),
            "answer_context_tokens": r.get("answer_context_tokens", ""),
            "det_q5_source_span_recall": d.get("source_span_group_recall", ""),
            "det_q5_avg_quotes": d.get("avg_quotes", ""),
        }
    )
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cost and query-time summary table.")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = [
        {
            "name": "PaperLib-100 full-PDF",
            "artifacts": Path("artifacts_fulltext_paperlib_100"),
            "retrieval": Path("results_fullpdf_paperlib_100_qa_v1_deeper_role_topk20/retrieval_summary.csv"),
            "det": Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"),
        },
        {
            "name": "PaperLib-200 full-PDF",
            "artifacts": Path("artifacts_fulltext_paperlib_200"),
            "retrieval": Path("results_fullpdf_paperlib_200_qa_v1_deeper_role_topk20/retrieval_summary.csv"),
            "det": Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"),
        },
    ]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        base = artifacts_stats(spec["name"], spec["artifacts"])
        rows.append(add_query_stats(dict(base), spec["retrieval"], spec["det"], "research_graph_deeper_role_read"))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Build And Query Cost Report",
        "",
        "| corpus | docs | sections | chunks | size MB | method | group recall | det q5 span | latency ms | candidates | avg evidence quotes |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['corpus']} | {row['documents']} | {row['sections']} | {row['chunks']} | "
            f"{row['artifact_size_mb']} | `{row['method']}` | {float(row['retrieval_group_recall']):.3f} | "
            f"{float(row['det_q5_source_span_recall']):.3f} | {float(row['retrieval_latency_ms']):.2f} | "
            f"{float(row['candidate_count']):.2f} | {float(row['det_q5_avg_quotes']):.2f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- This table reports artifact sizes and query-time metrics from existing reproducible outputs.",
            "- It does not claim a precise wall-clock ingestion breakdown for every build substage.",
            "- LLM calls are not required for the current strongest retrieval/citation-layer result.",
        ]
    )
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "out_csv": str(args.out_csv), "out_md": str(args.out_md)}, indent=2))


if __name__ == "__main__":
    main()
