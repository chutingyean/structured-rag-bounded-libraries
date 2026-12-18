from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter JSONL benchmark questions.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id-regex", type=str, default=None)
    parser.add_argument("--question-regex", type=str, default=None)
    parser.add_argument("--exclude-query-type-regex", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    id_pattern = re.compile(args.id_regex) if args.id_regex else None
    question_pattern = re.compile(args.question_regex, flags=re.IGNORECASE) if args.question_regex else None
    exclude_type_pattern = (
        re.compile(args.exclude_query_type_regex, flags=re.IGNORECASE)
        if args.exclude_query_type_regex
        else None
    )
    kept = []
    for row in rows:
        if id_pattern and not id_pattern.search(str(row.get("id") or "")):
            continue
        if question_pattern and not question_pattern.search(str(row.get("question") or "")):
            continue
        if exclude_type_pattern and exclude_type_pattern.search(str(row.get("query_type") or "")):
            continue
        kept.append(row)
        if args.limit and len(kept) >= args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"input": str(args.input), "out": str(args.out), "kept": len(kept)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
