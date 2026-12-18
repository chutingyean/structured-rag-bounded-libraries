from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_bucket(row: dict[str, Any], seed: str) -> float:
    key = f"{seed}:{row.get('id') or row.get('question') or ''}"
    digest = hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic benchmark dev/test JSONL splits.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dev-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=str, default="litsearch-v1")
    parser.add_argument("--prefix", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    dev: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: str(item.get("id") or "")):
        if stable_bucket(row, args.seed) < args.dev_ratio:
            dev.append(row)
        else:
            test.append(row)

    prefix = args.prefix or args.input.stem
    write_jsonl(args.out_dir / f"{prefix}_dev.jsonl", dev)
    write_jsonl(args.out_dir / f"{prefix}_test.jsonl", test)

    summary = {
        "input": str(args.input),
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
        "total": len(rows),
        "dev": len(dev),
        "test": len(test),
        "dev_query_types": Counter(str(row.get("query_type") or "") for row in dev),
        "test_query_types": Counter(str(row.get("query_type") or "") for row in test),
    }
    (args.out_dir / f"{prefix}_split_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
