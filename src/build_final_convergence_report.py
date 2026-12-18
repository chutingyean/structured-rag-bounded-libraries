from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def method_metric(path: Path, method: str, metric: str) -> Any:
    return read_json(path).get(method, {}).get(metric, "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final convergence report markdown.")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    p100_det = Path("results_fullpdf_paperlib_100_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json")
    p200_det = Path("results_fullpdf_paperlib_200_qa_v1_selected_evidence_pipeline/source_span_quote_verification.det_q5_full_summary_by_method.json")
    p100_para_det = Path("results_fullpdf_paperlib_100_qa_v1_paraphrase_det_dynamic_guard/source_span_quote_verification.det_q5_summary_by_method.json")
    p200_para_det = Path("results_fullpdf_paperlib_200_qa_v1_paraphrase_det_dynamic_guard/source_span_quote_verification.det_q5_summary_by_method.json")
    composer_aug = Path("results_fullpdf_paperlib_200_qa_v1_answer_stratified40_composer_v1/source_span_quote_verification.augmented_q5_summary_by_method.json")
    cost_md = Path("results_fullpdf_convergence_final/build_query_cost_report.md").read_text(encoding="utf-8")
    methods = ["hybrid", "research_graph_structured_rag", "research_graph_deeper_role_read"]

    lines = [
        "# Structured RAG Final Convergence Report",
        "",
        "## Current Converged Architecture",
        "",
        "```text",
        "bounded full-PDF research library",
        "-> research_graph_deeper_role_read",
        "-> evidence_picker_v2 dynamic_guard",
        "-> deterministic q5 citation layer",
        "-> optional citation-aware composer + deterministic coverage",
        "-> source-span verifier",
        "```",
        "",
        "## Main Same-Setting Result",
        "",
        "| method | PaperLib-100 det q5 source-span | PaperLib-200 det q5 source-span |",
        "| --- | ---: | ---: |",
    ]
    for method in methods:
        lines.append(
            f"| `{method}` | {fmt(method_metric(p100_det, method, 'source_span_group_recall'))} | "
            f"{fmt(method_metric(p200_det, method, 'source_span_group_recall'))} |"
        )

    lines.extend(
        [
            "",
            "## Deterministic Paraphrase Robustness",
            "",
            "| method | PaperLib-100 original | PaperLib-100 paraphrase | PaperLib-200 original | PaperLib-200 paraphrase |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in methods:
        lines.append(
            f"| `{method}` | {fmt(method_metric(p100_det, method, 'source_span_group_recall'))} | "
            f"{fmt(method_metric(p100_para_det, method, 'source_span_group_recall'))} | "
            f"{fmt(method_metric(p200_det, method, 'source_span_group_recall'))} | "
            f"{fmt(method_metric(p200_para_det, method, 'source_span_group_recall'))} |"
        )

    lines.extend(
        [
            "",
            "## Answer-Layer Closure",
            "",
            "Citation-aware composer v1 by itself ensures valid citation IDs and exact quote support, but selects too few citations. The usable answer-layer mode is composer v1 plus deterministic coverage claims.",
            "",
            "| method | strat40 composer+coverage source-span | strat40 composer+coverage silver |",
            "| --- | ---: | ---: |",
        ]
    )
    for method in methods:
        lines.append(
            f"| `{method}` | {fmt(method_metric(composer_aug, method, 'source_span_group_recall'))} | "
            f"{fmt(method_metric(composer_aug, method, 'silver_sentence_group_recall'))} |"
        )

    lines.extend(
        [
            "",
            "## Cost",
            "",
            cost_md,
            "",
            "## Mixed-Corpus Feasibility Note",
            "",
            "The current benchmark is strongest on full-PDF paper libraries. The method should transfer to mixed research libraries only when the library preserves structure and provenance:",
            "",
            "- immutable raw source storage;",
            "- path/folder/category metadata;",
            "- section or segment boundaries;",
            "- source spans such as page, timestamp, interview speaker, or paragraph id;",
            "- stable document-level aliases and catalog entries.",
            "",
            "It should not be presented as a generic open-discovery retriever. Open discovery remains a candidate-compression problem where strong dense/hybrid retrieval is still necessary.",
            "",
            "## Final Claim",
            "",
            "In bounded 100-200 document full-PDF research libraries, the structured retrieval stack reliably improves compact source-span evidence coverage over flat hybrid retrieval, with robust deterministic paraphrase behavior and query latency around 100 ms for the strongest method.",
            "",
            "## Remaining Risks",
            "",
            "- Manual audit is scaffolded but not filled by a human.",
            "- Mixed corpus is argued by design but not yet benchmarked.",
            "- RAPTOR/PageIndex are related-work baselines, not same-setting reproduced baselines here.",
            "- Free-form LLM citation selection alone is not sufficient; deterministic citation coverage remains necessary.",
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
