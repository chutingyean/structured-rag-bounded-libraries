from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge JSONL files.")
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in args.input:
        rows.extend(read_jsonl(path))
    write_jsonl(args.out, rows)
    print({"rows": len(rows)})


if __name__ == "__main__":
    main()
