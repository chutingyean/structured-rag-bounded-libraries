from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ACCEPTED_LABELS = {"AL", "BE", "MVA", "SEDC"}


def read_json(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(path: Path) -> dict[str, Any]:
    rows = read_json(path)
    counts = Counter(str(row.get("label") or "") for row in rows)
    total = len(rows)
    accepted = sum(counts[label] for label in ACCEPTED_LABELS)
    strict = counts["AL"]
    return {
        "file": str(path),
        "rows": total,
        "accepted_labels": ",".join(sorted(ACCEPTED_LABELS)),
        "accepted_count": accepted,
        "accepted_accuracy": accepted / total if total else 0.0,
        "strict_al_count": strict,
        "strict_al_accuracy": strict / total if total else 0.0,
        "label_AL": counts["AL"],
        "label_BE": counts["BE"],
        "label_MVA": counts["MVA"],
        "label_NAL": counts["NAL"],
        "label_SEDC": counts["SEDC"],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_report(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Mafin2.5-FinanceBench Public Result Reproduction",
        "",
        "This reproduces the public label-based score from released result JSON files.",
        "It does not rerun the private/full PageIndex-Mafin retrieval pipeline or the FinanceBench document database.",
        "",
        "| file | rows | accepted labels | accepted accuracy | strict AL accuracy | AL | BE | MVA | SEDC | NAL |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {Path(str(row['file'])).name} | {row['rows']} | {row['accepted_labels']} | "
            f"{row['accepted_accuracy']:.4f} | {row['strict_al_accuracy']:.4f} | "
            f"{row['label_AL']} | {row['label_BE']} | {row['label_MVA']} | "
            f"{row['label_SEDC']} | {row['label_NAL']} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The advertised 98.7% corresponds to accepting `AL`, `BE`, `MVA`, and `SEDC` as valid.",
            "- Strict `AL` only is 90.7% for both released files.",
            "- This is a valid external published-result reproduction, but not an independent rerun of PageIndex retrieval.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce public Mafin2.5-FinanceBench released-result scores.")
    parser.add_argument("--repo-dir", type=Path, default=Path("REF/Mafin2.5-FinanceBench"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_official_baselines/mafin_public_reproduction"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_files = sorted(args.repo_dir.glob("result_*.json"))
    if not result_files:
        raise FileNotFoundError(f"No result_*.json files found under {args.repo_dir}")
    rows = [summarize(path) for path in result_files]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_dir / "summary.csv", rows)
    (args.out_dir / "MAFIN_PUBLIC_REPRODUCTION.md").write_text(render_report(rows), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
