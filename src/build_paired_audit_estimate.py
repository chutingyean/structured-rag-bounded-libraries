from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_bool(value: Any) -> bool | None:
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return None


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_merge_actions(path: Path) -> dict[tuple[str, str, int], str]:
    actions: dict[tuple[str, str, int], str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                claim_index = int(row.get("claim_index") or 0)
            except (TypeError, ValueError):
                continue
            actions[(str(row.get("question_id") or ""), str(row.get("method") or ""), claim_index)] = str(row.get("merge_action") or "")
    return actions


def key_for(row: dict[str, Any]) -> tuple[str, str, int]:
    try:
        claim_index = int(row.get("claim_index") or 0)
    except (TypeError, ValueError):
        claim_index = 0
    return str(row.get("question_id") or ""), str(row.get("method") or ""), claim_index


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(field: str, bucket: list[dict[str, Any]]) -> float:
        if not bucket:
            return 0.0
        return sum(1 for row in bucket if parse_bool(row.get(field)) is True) / len(bucket)

    by_query_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_query_type[str(row.get("query_type") or "")].append(row)
    return {
        "rows": len(rows),
        "claim_supported_rate": rate("audit_claim_supported_majority", rows),
        "quote_relevant_rate": rate("audit_quote_relevant_majority", rows),
        "section_role_match_rate": rate("audit_section_role_match_majority", rows),
        "by_query_type": {
            key: {
                "rows": len(bucket),
                "claim_supported_rate": rate("audit_claim_supported_majority", bucket),
                "quote_relevant_rate": rate("audit_quote_relevant_majority", bucket),
                "section_role_match_rate": rate("audit_section_role_match_majority", bucket),
            }
            for key, bucket in sorted(by_query_type.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a paired audit estimate: preserve unchanged claim labels and use new labels only for replaced claims.")
    parser.add_argument("--original-audit-csv", type=Path, required=True)
    parser.add_argument("--new-audit-csv", type=Path, required=True)
    parser.add_argument("--merge-decisions", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original = {key_for(row): row for row in read_csv_rows(args.original_audit_csv)}
    new = {key_for(row): row for row in read_csv_rows(args.new_audit_csv)}
    actions = read_merge_actions(args.merge_decisions)
    rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = defaultdict(int)
    for key, original_row in sorted(original.items()):
        action = actions.get(key, "unchanged")
        if action == "replaced" and key in new:
            row = dict(new[key])
            row["paired_audit_source"] = "new_replaced_claim"
        else:
            row = dict(original_row)
            row["paired_audit_source"] = "original_unchanged_or_warning"
        row["paired_merge_action"] = action
        source_counts[row["paired_audit_source"]] += 1
        rows.append(row)

    summary = {
        **summarize(rows),
        "source_counts": dict(source_counts),
        "merge_action_counts": {
            action: sum(1 for value in actions.values() if value == action)
            for action in sorted(set(actions.values()))
        },
    }
    write_csv_rows(args.out_csv, rows)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
