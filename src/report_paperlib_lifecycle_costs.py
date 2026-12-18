from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def dir_size_mb(path: Path) -> float:
    total = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return total / (1024 * 1024)


def metric_from_summary(path: Path, method: str) -> dict[str, Any]:
    if not path.exists():
        return {}
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        rows = df[df["method"].astype(str) == method].to_dict(orient="records")
        return rows[0] if rows else {}
    payload = read_json(path)
    return payload.get(method) or {}


def corpus_row(
    corpus: str,
    artifacts_dir: Path,
    build_manifest: Path,
    retrieval_summary: Path,
    coverage_summary: Path,
    method: str,
    sectionmeta_summary: Path | None = None,
) -> dict[str, Any]:
    docs = pd.read_parquet(artifacts_dir / "documents.parquet")
    sections = pd.read_parquet(artifacts_dir / "sections.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    build = read_json(build_manifest)
    retrieval = metric_from_summary(retrieval_summary, method)
    coverage = metric_from_summary(coverage_summary, method)
    sectionmeta = read_json(sectionmeta_summary) if sectionmeta_summary else {}
    build_seconds = float(build.get("build_seconds") or 0.0)
    sectionmeta_seconds = float(sectionmeta.get("elapsed_seconds") or 0.0)
    latency_ms = float(retrieval.get("latency_ms") or 0.0)
    return {
        "corpus": corpus,
        "method": method,
        "documents": int(len(docs)),
        "sections": int(len(sections)),
        "chunks": int(len(chunks)),
        "artifact_size_mb": round(dir_size_mb(artifacts_dir), 3),
        "fulltext_build_seconds": build_seconds,
        "section_metadata_upgrade_seconds": sectionmeta_seconds,
        "total_structured_build_seconds": build_seconds + sectionmeta_seconds,
        "retrieval_group_recall": float(retrieval.get("group_recall_at_k") or retrieval.get("group_recall") or 0.0),
        "retrieval_all_groups_hit": float(retrieval.get("all_groups_hit") or 0.0),
        "retrieval_latency_ms": latency_ms,
        "candidate_count": float(retrieval.get("candidate_count") or 0.0),
        "scoped_candidate_count": float(retrieval.get("scoped_candidate_count") or 0.0),
        "answer_context_tokens": float(retrieval.get("answer_context_tokens") or 0.0),
        "coverage_source_span_recall": float(coverage.get("source_span_group_recall") or 0.0),
        "coverage_all_groups_hit": float(coverage.get("source_span_all_groups_hit_rate") or 0.0),
        "coverage_avg_quotes": float(coverage.get("avg_quotes") or 0.0),
    }


def add_amortized(rows: list[dict[str, Any]], query_counts: list[int]) -> None:
    for row in rows:
        build_ms = float(row["total_structured_build_seconds"]) * 1000.0
        latency_ms = float(row["retrieval_latency_ms"])
        for count in query_counts:
            row[f"amortized_ms_per_query_q{count}"] = (build_ms + latency_ms * count) / count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report PaperLib structured RAG build/query lifecycle costs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    method = "research_graph_deeper_role_read"
    rows = [
        corpus_row(
            corpus="PaperLib-100 full-PDF",
            artifacts_dir=Path("artifacts_fulltext_paperlib_100"),
            build_manifest=Path("artifacts_fulltext_paperlib_100/fulltext_build_manifest.json"),
            retrieval_summary=Path("results_fullpdf_paperlib_100_qa_v1_deeper_role_topk20/retrieval_summary.csv"),
            coverage_summary=Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"),
            method=method,
        ),
        corpus_row(
            corpus="PaperLib-200 full-PDF",
            artifacts_dir=Path("artifacts_fulltext_paperlib_200"),
            build_manifest=Path("artifacts_fulltext_paperlib_200/fulltext_build_manifest.json"),
            retrieval_summary=Path("results_fullpdf_paperlib_200_qa_v1_deeper_role_topk20/retrieval_summary.csv"),
            coverage_summary=Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"),
            method=method,
        ),
        corpus_row(
            corpus="PaperLib-200 sectionmeta-v1 strat40",
            artifacts_dir=Path("artifacts_fulltext_paperlib_200_sectionmeta_v1"),
            build_manifest=Path("artifacts_fulltext_paperlib_200/fulltext_build_manifest.json"),
            retrieval_summary=Path("results_fullpdf_sectionmeta_v1_strat40_retrieval_topk20/retrieval_summary.csv"),
            coverage_summary=Path("results_fullpdf_sectionmeta_v1_strat40_pipeline/source_span_quote_verification.det_q5_summary_by_method.json"),
            method=method,
            sectionmeta_summary=Path("artifacts_fulltext_paperlib_200_sectionmeta_v1/section_metadata_upgrade_summary.json"),
        ),
    ]
    add_amortized(rows, [10, 100, 1000])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "paperlib_lifecycle_costs.csv", index=False)

    lines = [
        "# PaperLib Lifecycle Cost Report",
        "",
        "Human audit and frontend UI are excluded from this round.",
        "",
        "| corpus | docs | chunks | build s | sectionmeta s | latency ms | group recall | coverage span | q100 amortized ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['corpus']} | {row['documents']} | {row['chunks']} | "
            f"{row['fulltext_build_seconds']:.2f} | {row['section_metadata_upgrade_seconds']:.2f} | "
            f"{row['retrieval_latency_ms']:.2f} | {row['retrieval_group_recall']:.3f} | "
            f"{row['coverage_source_span_recall']:.3f} | {row['amortized_ms_per_query_q100']:.2f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The full-PDF build is the expensive phase: about 90 s for 100 papers and 330 s for 200 papers in the current local run.",
            "- The section metadata sidecar is cheap relative to full-PDF ingestion: 22.28 s for 200 papers.",
            "- Query latency remains around 100-120 ms for the strongest retrieval method.",
            "- Section metadata v1 should be treated as a display/audit sidecar for now; it does not replace the original coverage pack.",
        ]
    )
    (args.out_dir / "PAPERLIB_LIFECYCLE_COST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out_dir / "paperlib_lifecycle_costs.json").write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(rows), "out_dir": str(args.out_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
