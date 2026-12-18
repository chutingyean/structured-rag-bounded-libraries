from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


ACCEPTED_LABELS = {"AL", "BE", "MVA", "SEDC"}


def load_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_result(path: Path) -> dict[str, Any]:
    rows = load_json(path)
    counts = Counter(str(row.get("label") or "") for row in rows)
    accepted = sum(counts[label] for label in ACCEPTED_LABELS)
    total = len(rows)
    return {
        "source_file": str(path),
        "questions": total,
        "accepted": accepted,
        "accuracy": accepted / total if total else 0.0,
        "accepted_labels": ",".join(sorted(ACCEPTED_LABELS)),
        **{f"label_{label}": counts[label] for label in sorted(counts)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute public Mafin2.5-FinanceBench headline score from "
            "released result JSON labels. This does not rerun PageIndex/Mafin retrieval."
        )
    )
    parser.add_argument("--repo-dir", type=Path, default=Path("REF/Mafin2.5-FinanceBench"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_mafin_reproduction"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_files = sorted(args.repo_dir.glob("result_*.json"))
    if not result_files:
        raise FileNotFoundError(f"No result_*.json files found in {args.repo_dir}")
    summaries = [summarize_result(path) for path in result_files]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summaries)
    df.to_csv(args.out_dir / "mafin_reproduction_summary.csv", index=False)
    (args.out_dir / "mafin_reproduction_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(df.to_string(index=False))
    print(
        "\nNote: this reproduces the published label-based score from released outputs. "
        "The repository does not include the full PageIndex/Mafin retrieval pipeline or source document database."
    )


if __name__ == "__main__":
    main()
