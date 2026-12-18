from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach deterministic evidence-pack coverage quotes to claim-guarded answers.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--coverage-answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coverage = {
        (str(row.get("method")), str(row.get("question_id"))): row
        for row in read_jsonl(args.coverage_answers)
    }
    outputs: list[dict[str, Any]] = []
    for answer in read_jsonl(args.answers):
        key = (str(answer.get("method")), str(answer.get("question_id")))
        coverage_row = coverage.get(key, {})
        coverage_claims = coverage_row.get("claims") or []
        coverage_quotes = [
            quote
            for claim in coverage_claims
            for quote in (claim.get("source_quotes") or [])
            if isinstance(quote, str)
        ]
        coverage_citations = [
            citation
            for claim in coverage_claims
            for citation in (claim.get("deterministic_citations") or [])
            if isinstance(citation, dict)
        ]
        outputs.append(
            {
                **answer,
                "coverage_source": str(args.coverage_answers),
                "coverage_quotes": coverage_quotes,
                "coverage_citations": coverage_citations,
                "coverage_quote_count": len(coverage_quotes),
            }
        )
    write_jsonl(args.out, outputs)
    summary = {
        "rows": len(outputs),
        "avg_claim_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_coverage_quotes": sum(len(row.get("coverage_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "answers": str(args.out),
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
