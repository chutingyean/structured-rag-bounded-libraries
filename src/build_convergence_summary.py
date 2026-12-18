from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {row["method"]: row for row in rows}


def metric(payload: dict[str, Any], method: str, name: str) -> float | str:
    row = payload.get(method) or {}
    value = row.get(name)
    if isinstance(value, (int, float)):
        return float(value)
    return "" if value is None else str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build convergence summary tables from known experiment outputs.")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = ["hybrid", "research_graph_structured_rag", "research_graph_deeper_role_read"]

    # The merged JSONL has no summary CSV; use the original summaries for the rows we need.
    retrieval_100_hybrid = read_csv_summary(Path("results_fullpdf_paperlib_100_qa_v1_topk20/retrieval_summary.csv"))
    retrieval_100_deeper = read_csv_summary(Path("results_fullpdf_paperlib_100_qa_v1_deeper_role_topk20/retrieval_summary.csv"))
    retrieval_200_hybrid = read_csv_summary(Path("results_fullpdf_paperlib_200_qa_v1_topk20/retrieval_summary.csv"))
    retrieval_200_deeper = read_csv_summary(Path("results_fullpdf_paperlib_200_qa_v1_deeper_role_topk20/retrieval_summary.csv"))

    picker100_v1 = read_json(Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/selected_evidence_eval_summary_by_method.json"))
    picker200_v1 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/selected_evidence_eval_summary_by_method.json"))
    picker100_v2 = read_json(Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/selected_evidence_dynamic_guard_allmethods_eval_summary_by_method.json"))
    picker200_v2 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/selected_evidence_dynamic_guard_allmethods_eval_summary_by_method.json"))
    strat_picker_v1 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v1/selected_evidence_eval_rerun_summary_by_method.json"))
    strat_picker_v2 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v2_dynamic_guard/selected_evidence_eval_summary_by_method.json"))
    strat_llm_v1 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v1_clausecover/source_span_quote_verification_summary_by_method.json"))
    strat_llm_v2 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v2_dynamic_guard_clausecover_allmethods/source_span_quote_verification_summary_by_method.json"))
    strat_det_q5 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v2_dynamic_guard/source_span_quote_verification.evidence_claims_q5_contextfixed_summary_by_method.json"))
    strat_det_q7 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_evidence_picker_v2_dynamic_guard/source_span_quote_verification.evidence_claims_q7_contextfixed_summary_by_method.json"))
    full_det100_q5 = read_json(Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"))
    full_det200_q5 = read_json(Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json"))

    rows: list[dict[str, Any]] = []
    for method in methods:
        r100 = retrieval_100_deeper.get(method) or retrieval_100_hybrid.get(method) or {}
        r200 = retrieval_200_deeper.get(method) or retrieval_200_hybrid.get(method) or {}
        rows.append(
            {
                "method": method,
                "paperlib100_retrieval_group_recall": r100.get("group_recall_at_k", ""),
                "paperlib100_retrieval_all_groups": r100.get("all_groups_hit", ""),
                "paperlib100_latency_ms": r100.get("latency_ms", ""),
                "paperlib100_picker_v1_source_chunk": metric(picker100_v1, method, "source_chunk_group_recall"),
                "paperlib100_picker_v2_source_chunk": metric(picker100_v2, method, "source_chunk_group_recall"),
                "paperlib100_picker_v2_silver": metric(picker100_v2, method, "silver_sentence_group_recall"),
                "paperlib100_picker_v2_avg_evidence": metric(picker100_v2, method, "avg_selected_evidence"),
                "paperlib100_det_q5_source_span": metric(full_det100_q5, method, "source_span_group_recall"),
                "paperlib200_retrieval_group_recall": r200.get("group_recall_at_k", ""),
                "paperlib200_retrieval_all_groups": r200.get("all_groups_hit", ""),
                "paperlib200_latency_ms": r200.get("latency_ms", ""),
                "paperlib200_picker_v1_source_chunk": metric(picker200_v1, method, "source_chunk_group_recall"),
                "paperlib200_picker_v2_source_chunk": metric(picker200_v2, method, "source_chunk_group_recall"),
                "paperlib200_picker_v2_silver": metric(picker200_v2, method, "silver_sentence_group_recall"),
                "paperlib200_picker_v2_avg_evidence": metric(picker200_v2, method, "avg_selected_evidence"),
                "paperlib200_det_q5_source_span": metric(full_det200_q5, method, "source_span_group_recall"),
                "strat40_picker_v1_source_chunk": metric(strat_picker_v1, method, "source_chunk_group_recall"),
                "strat40_picker_v2_source_chunk": metric(strat_picker_v2, method, "source_chunk_group_recall"),
                "strat40_llm_v1_source_span": metric(strat_llm_v1, method, "source_span_group_recall"),
                "strat40_llm_v2_source_span": metric(strat_llm_v2, method, "source_span_group_recall"),
                "strat40_det_q5_source_span": metric(strat_det_q5, method, "source_span_group_recall"),
                "strat40_det_q7_source_span": metric(strat_det_q7, method, "source_span_group_recall"),
            }
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value: Any) -> str:
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return str(value)

    lines = [
        "# Structured RAG Convergence Summary",
        "",
        "| method | P100 retrieval group | P100 picker v2 chunk | P100 det q5 span | P200 retrieval group | P200 picker v2 chunk | P200 det q5 span | strat40 picker v2 chunk | strat40 LLM v2 span | strat40 det q5 span | strat40 det q7 span |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['method']}` | {fmt(row['paperlib100_retrieval_group_recall'])} | "
            f"{fmt(row['paperlib100_picker_v2_source_chunk'])} | "
            f"{fmt(row['paperlib100_det_q5_source_span'])} | "
            f"{fmt(row['paperlib200_retrieval_group_recall'])} | "
            f"{fmt(row['paperlib200_picker_v2_source_chunk'])} | "
            f"{fmt(row['paperlib200_det_q5_source_span'])} | "
            f"{fmt(row['strat40_picker_v2_source_chunk'])} | "
            f"{fmt(row['strat40_llm_v2_source_span'])} | "
            f"{fmt(row['strat40_det_q5_source_span'])} | "
            f"{fmt(row['strat40_det_q7_source_span'])} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `picker v2` is `dynamic_guard` with up to 7 candidates per clause and an adaptive chunk-diverse budget.",
            "- `LLM v2 span` measures free-form LLM citation from selected evidence only.",
            "- `det q5/q7 span` measures deterministic citation transfer; it is a citation coverage mode, not unconstrained answer-generation accuracy.",
        ]
    )
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "out_csv": str(args.out_csv), "out_md": str(args.out_md)}, indent=2))


if __name__ == "__main__":
    main()
