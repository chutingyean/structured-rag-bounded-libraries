from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter/merge retrieval context JSONL files by method.")
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wanted = {item.strip() for item in args.methods.split(",") if item.strip()}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in args.input:
        for row in read_jsonl(path):
            key = (str(row.get("method")), str(row.get("question_id")))
            if wanted and key[0] not in wanted:
                continue
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    write_jsonl(args.out, rows)
    methods: dict[str, int] = {}
    for row in rows:
        method = str(row.get("method"))
        methods[method] = methods.get(method, 0) + 1
    print({"rows": len(rows), "methods": methods})


if __name__ == "__main__":
    main()
