from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def provider_counts(judgments: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in judgments:
        meta = row.get("meta") or {}
        counts[str(meta.get("provider") or "unknown")] += 1
    return dict(sorted(counts.items()))


def rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if not n:
        return {
            "claim_supported_rate": 0.0,
            "quote_relevant_rate": 0.0,
            "section_role_match_rate": 0.0,
        }
    return {
        "claim_supported_rate": sum(1 for row in rows if row.get("audit_claim_supported_majority") is True) / n,
        "quote_relevant_rate": sum(1 for row in rows if row.get("audit_quote_relevant_majority") is True) / n,
        "section_role_match_rate": sum(1 for row in rows if row.get("audit_section_role_match_majority") is True) / n,
    }


def summarize_by_query(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("query_type") or "")].append(row)
    return {key: {"rows": len(bucket), **rates(bucket)} for key, bucket in sorted(buckets.items())}


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0"}:
        return False
    return None


def model_pair_agreement(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in judgments:
        key = str(row.get("audit_id") or f"{row.get('question_id')}::{row.get('claim_index')}")
        by_item[key].append(row)
    comparable = [items for items in by_item.values() if len(items) >= 2]
    out: dict[str, Any] = {"comparable_items": len(comparable)}
    for metric in ["claim_supported", "quote_relevant", "section_role_match"]:
        total = 0
        agree = 0
        for items in comparable:
            vals = [
                parse_bool((item.get("judgment") or {}).get(metric))
                for item in items
            ]
            vals = [v for v in vals if v is not None]
            if len(vals) < 2:
                continue
            total += 1
            if len(set(vals)) == 1:
                agree += 1
        out[f"{metric}_raw_agreement"] = agree / total if total else 0.0
    return out


def render_markdown(summary: dict[str, Any]) -> str:
    provider_lines = "\n".join(
        f"| {provider} | {count} |" for provider, count in summary["provider_counts"].items()
    )
    query_lines = "\n".join(
        f"| {key} | {val['rows']} | {val['claim_supported_rate']:.3f} | "
        f"{val['quote_relevant_rate']:.3f} | {val['section_role_match_rate']:.3f} |"
        for key, val in summary["by_query_type"].items()
    )
    return f"""# Multi-Model LLM Adjudication Report

Status: `{summary['status']}`

This is a multi-model LLM adjudication report, not human annotation.

## Summary

| metric | value |
| --- | ---: |
| rows | {summary['rows']} |
| requested judge calls | {summary['requested_judge_calls']} |
| provider failures | {summary['failures']} |
| claim supported rate | {summary['claim_supported_rate']:.3f} |
| quote relevant rate | {summary['quote_relevant_rate']:.3f} |
| section role match rate | {summary['section_role_match_rate']:.3f} |
| avg confidence | {summary['avg_confidence']:.3f} |
| claim raw agreement | {summary['agreement']['claim_supported_raw_agreement']:.3f} |
| quote raw agreement | {summary['agreement']['quote_relevant_raw_agreement']:.3f} |
| section role raw agreement | {summary['agreement']['section_role_match_raw_agreement']:.3f} |

## Provider Counts

| provider | judgments |
| --- | ---: |
{provider_lines}

## By Query Type

| query_type | rows | claim support | quote relevance | section role |
| --- | ---: | ---: | ---: | ---: |
{query_lines}

## Reporting Boundary

If `status` is not `valid`, do not use the rates as LLM adjudication evidence. Provider failures mean at least one requested LLM judge was unavailable and fallback judgments may be present.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a clean report for multi-model LLM adjudication outputs.")
    parser.add_argument("--audit-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate_rows = read_jsonl(args.audit_dir / "manual_audit_model_adjudicated.jsonl")
    if not aggregate_rows:
        csv_path = args.audit_dir / "manual_audit_model_adjudicated.csv"
        if csv_path.exists():
            import csv

            with csv_path.open("r", encoding="utf-8", newline="") as f:
                aggregate_rows = list(csv.DictReader(f))
            for row in aggregate_rows:
                for key in [
                    "audit_claim_supported_majority",
                    "audit_quote_relevant_majority",
                    "audit_section_role_match_majority",
                ]:
                    row[key] = parse_bool(row.get(key))
    judgments = read_jsonl(args.audit_dir / "audit_judgments.jsonl")
    failures = read_jsonl(args.audit_dir / "audit_failures.jsonl")
    base_summary = read_json(args.audit_dir / "manual_audit_model_adjudicated_summary.json")
    n = len(aggregate_rows)
    avg_conf = sum(float(row.get("audit_avg_confidence") or 0.0) for row in aggregate_rows) / n if n else 0.0
    summary = {
        "rows": n,
        "models": base_summary.get("models") or [],
        "requested_judge_calls": len(judgments),
        "failures": len(failures),
        "status": "valid" if len(failures) == 0 and all((row.get("meta") or {}).get("provider") != "heuristic" for row in judgments) else "invalid_has_provider_failures_or_fallback",
        **rates(aggregate_rows),
        "avg_confidence": avg_conf,
        "provider_counts": provider_counts(judgments),
        "agreement": model_pair_agreement(judgments),
        "by_query_type": summarize_by_query(aggregate_rows),
    }
    (args.audit_dir / "LLM_ADJUDICATION_REPORT.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.audit_dir / "LLM_ADJUDICATION_REPORT.md").write_text(
        render_markdown(summary),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
