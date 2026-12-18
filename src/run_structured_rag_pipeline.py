from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_step(name: str, command: list[str]) -> None:
    print(f"\n== {name} ==")
    print(" ".join(command))
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the converged Structured RAG retrieval -> evidence -> citation pipeline.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="hybrid,research_graph_structured_rag,research_graph_deeper_role_read")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--evidence-candidates-per-clause", type=int, default=7)
    parser.add_argument("--citation-quotes-per-clause", type=int, default=5)
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--retrieved-contexts", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    retrieved_contexts = args.retrieved_contexts or args.out_dir / "retrieved_contexts.jsonl"
    if not args.skip_retrieval:
        run_step(
            "retrieval",
            [
                python,
                "src/eval_retrieval.py",
                "--questions",
                str(args.questions),
                "--artifacts-dir",
                str(args.artifacts_dir),
                "--methods",
                args.methods,
                "--top-k",
                str(args.top_k),
                "--out-dir",
                str(args.out_dir),
            ],
        )
    elif not retrieved_contexts.exists():
        raise FileNotFoundError(f"--skip-retrieval was set but {retrieved_contexts} does not exist")

    selected_evidence = args.out_dir / "selected_evidence.jsonl"
    run_step(
        "evidence_picker_dynamic_guard",
        [
            python,
            "src/evidence_picker_v1.py",
            "--questions",
            str(args.questions),
            "--retrieved-contexts",
            str(retrieved_contexts),
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--methods",
            args.methods,
            "--out",
            str(selected_evidence),
            "--candidates-per-clause",
            str(args.evidence_candidates_per_clause),
            "--selection-mode",
            "dynamic_guard",
            "--min-score",
            "0.18",
        ],
    )
    run_step(
        "selected_evidence_eval",
        [
            python,
            "src/eval_selected_evidence.py",
            "--questions",
            str(args.questions),
            "--selected-evidence",
            str(selected_evidence),
            "--out",
            str(args.out_dir / "selected_evidence_eval.jsonl"),
        ],
    )
    deterministic_answers = args.out_dir / "deterministic_evidence_claims_q5.jsonl"
    run_step(
        "deterministic_citation_answers",
        [
            python,
            "src/selected_evidence_to_answers.py",
            "--questions",
            str(args.questions),
            "--selected-evidence",
            str(selected_evidence),
            "--out",
            str(deterministic_answers),
            "--max-quotes-per-clause",
            str(args.citation_quotes_per_clause),
        ],
    )
    run_step(
        "source_span_verification",
        [
            python,
            "src/verify_source_span_quotes.py",
            "--questions",
            str(args.questions),
            "--answers",
            str(deterministic_answers),
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--out",
            str(args.out_dir / "source_span_quote_verification.det_q5.jsonl"),
            "--summary-prefix",
            str(args.out_dir / "source_span_quote_verification.det_q5"),
        ],
    )
    summary = {
        "questions": str(args.questions),
        "artifacts_dir": str(args.artifacts_dir),
        "methods": args.methods,
        "top_k": args.top_k,
        "evidence_candidates_per_clause": args.evidence_candidates_per_clause,
        "citation_quotes_per_clause": args.citation_quotes_per_clause,
        "outputs": {
            "retrieved_contexts": str(retrieved_contexts),
            "selected_evidence": str(selected_evidence),
            "selected_evidence_eval": str(args.out_dir / "selected_evidence_eval.jsonl"),
            "deterministic_answers": str(deterministic_answers),
            "source_span_verification": str(args.out_dir / "source_span_quote_verification.det_q5.jsonl"),
        },
    }
    (args.out_dir / "pipeline_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
