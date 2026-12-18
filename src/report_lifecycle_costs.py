from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


QUERY_COUNTS = [10, 100, 1000, 10000]
STRUCTURED_METHODS = {
    "organized_litsearch_soft",
    "organized_litsearch_citation",
    "organized_litsearch_adaptive",
    "organized_litsearch_clause_guard",
    "organized_litsearch_direct_guard",
}
FLAT_DIRECT_METHODS = {"semble_direct"}
FLAT_INMEMORY_METHODS = {"vector", "bm25", "hybrid"}


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if isinstance(value, float) and math.isnan(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def first_number(*values: Any, default: float = 0.0) -> float:
    for value in values:
        parsed = as_float(value, default=float("nan"))
        if not math.isnan(parsed):
            return parsed
    return default


def method_family(method: str) -> str:
    if method in STRUCTURED_METHODS:
        return "structured_kb"
    if method in FLAT_DIRECT_METHODS:
        return "flat_direct_search"
    if method in FLAT_INMEMORY_METHODS:
        return "flat_inmemory_rag"
    return "other"


def method_build_seconds(
    method: str,
    flat_conversion_seconds: float,
    flat_semble_build_seconds: float,
    organized_build_seconds: float,
) -> tuple[float, float]:
    """Return (incremental_build_seconds, raw_to_kb_build_seconds).

    Incremental build excludes the already converted artifact corpus. Raw-to-KB build includes
    conversion from the LitSearch raw corpus when available. In-memory flat methods are given
    only the shared conversion cost because their current benchmark does not persist index
    construction timing.
    """
    if method in STRUCTURED_METHODS:
        return organized_build_seconds, flat_conversion_seconds + organized_build_seconds
    if method in FLAT_DIRECT_METHODS:
        return flat_semble_build_seconds, flat_conversion_seconds + flat_semble_build_seconds
    if method in FLAT_INMEMORY_METHODS:
        return 0.0, flat_conversion_seconds
    return 0.0, flat_conversion_seconds


def read_summary_rows(flat_summary: Path, organized_summary: Path) -> pd.DataFrame:
    frames = []
    if flat_summary.exists():
        frames.append(pd.read_csv(flat_summary))
    if organized_summary.exists():
        frames.append(pd.read_csv(organized_summary))
    if not frames:
        raise FileNotFoundError("No retrieval summary files were found.")
    summary = pd.concat(frames, ignore_index=True)
    return summary.drop_duplicates(subset=["method"], keep="last")


def build_lifecycle_table(
    flat_manifest: Path,
    organized_manifest: Path,
    flat_summary: Path,
    organized_summary: Path,
    out_dir: Path,
    flat_semble_manifest: Path | None = None,
) -> dict[str, Any]:
    flat = read_json(flat_manifest)
    organized = read_json(organized_manifest)
    flat_semble = read_json(flat_semble_manifest)
    summary = read_summary_rows(flat_summary, organized_summary)

    organized_timings = organized.get("timings") or {}
    flat_conversion_seconds = first_number(
        flat.get("elapsed_seconds"),
        (flat.get("timings") or {}).get("total_build_seconds"),
    )
    flat_semble_build_seconds = first_number(
        flat_semble.get("build_seconds"),
        flat_semble.get("elapsed_seconds"),
        (flat.get("timings") or {}).get("semble_corpus_build"),
    )
    organized_build_seconds = first_number(
        organized_timings.get("total_build_seconds"),
        organized.get("elapsed_seconds"),
    )

    rows = []
    for _, row in summary.iterrows():
        method = str(row["method"])
        query_ms = as_float(row.get("latency_ms"))
        incremental_build, raw_total_build = method_build_seconds(
            method=method,
            flat_conversion_seconds=flat_conversion_seconds,
            flat_semble_build_seconds=flat_semble_build_seconds,
            organized_build_seconds=organized_build_seconds,
        )
        item = {
            "method": method,
            "family": method_family(method),
            "build_incremental_seconds": incremental_build,
            "build_raw_total_seconds": raw_total_build,
            "query_latency_ms": query_ms,
            "recall_at_20": as_float(row.get("recall_at_k")),
            "group_recall_at_20": as_float(row.get("group_recall_at_k")),
            "mrr": as_float(row.get("mrr")),
            "context_precision": as_float(row.get("context_precision")),
            "candidate_count": as_float(row.get("candidate_count")),
            "scoped_candidate_count": as_float(row.get("scoped_candidate_count")),
            "search_candidate_count": as_float(row.get("search_candidate_count")),
            "tokens_read": as_float(row.get("tokens_read")),
            "answer_context_tokens": as_float(row.get("answer_context_tokens")),
        }
        for q_count in QUERY_COUNTS:
            item[f"amortized_incremental_ms_q{q_count}"] = (
                incremental_build * 1000.0 + query_ms * q_count
            ) / q_count
            item[f"amortized_raw_total_ms_q{q_count}"] = (
                raw_total_build * 1000.0 + query_ms * q_count
            ) / q_count
        rows.append(item)

    lifecycle_df = pd.DataFrame(rows).sort_values(["family", "method"])

    break_even_rows = []
    baselines = ["semble_direct", "hybrid"]
    by_method = lifecycle_df.set_index("method").to_dict(orient="index")
    for structured_method in sorted(STRUCTURED_METHODS):
        s = by_method.get(structured_method)
        if not s:
            continue
        for baseline in baselines:
            b = by_method.get(baseline)
            if not b:
                continue
            for build_mode in ["incremental", "raw_total"]:
                build_col = f"build_{build_mode}_seconds"
                build_delta_ms = (s[build_col] - b[build_col]) * 1000.0
                query_saving_ms = b["query_latency_ms"] - s["query_latency_ms"]
                break_even = build_delta_ms / query_saving_ms if query_saving_ms > 0 else None
                break_even_rows.append(
                    {
                        "structured_method": structured_method,
                        "baseline": baseline,
                        "build_mode": build_mode,
                        "build_delta_ms": build_delta_ms,
                        "query_saving_ms": query_saving_ms,
                        "break_even_queries": break_even,
                        "structured_recall": s["recall_at_20"],
                        "baseline_recall": b["recall_at_20"],
                        "recall_delta": s["recall_at_20"] - b["recall_at_20"],
                        "structured_group_recall": s["group_recall_at_20"],
                        "baseline_group_recall": b["group_recall_at_20"],
                        "group_recall_delta": s["group_recall_at_20"] - b["group_recall_at_20"],
                    }
                )
    break_even_df = pd.DataFrame(break_even_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    lifecycle_df.to_csv(out_dir / "lifecycle_costs.csv", index=False)
    break_even_df.to_csv(out_dir / "break_even.csv", index=False)
    payload = {
        "flat_manifest": str(flat_manifest),
        "flat_semble_manifest": str(flat_semble_manifest) if flat_semble_manifest else None,
        "organized_manifest": str(organized_manifest),
        "flat_conversion_seconds": flat_conversion_seconds,
        "flat_semble_build_seconds": flat_semble_build_seconds,
        "organized_incremental_build_seconds": organized_build_seconds,
        "organized_raw_total_build_seconds": flat_conversion_seconds + organized_build_seconds,
        "organized_storage_bytes": int(organized.get("storage_bytes") or 0),
        "notes": [
            "Raw-total build adds the shared LitSearch conversion time to each method.",
            "Incremental build excludes the already converted artifact corpus.",
            "Flat hybrid/vector/BM25 persisted index build time is not recorded in this benchmark, so its incremental build is conservatively set to 0.",
            "Break-even is undefined when the structured method is slower per query than the baseline.",
        ],
        "rows": rows,
        "break_even": break_even_rows,
    }
    (out_dir / "lifecycle_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report build/query lifecycle costs and break-even points.")
    parser.add_argument("--flat-manifest", type=Path, required=True)
    parser.add_argument("--flat-semble-manifest", type=Path)
    parser.add_argument("--organized-manifest", type=Path, required=True)
    parser.add_argument("--flat-summary", type=Path, required=True)
    parser.add_argument("--organized-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_lifecycle_table(
        flat_manifest=args.flat_manifest,
        flat_semble_manifest=args.flat_semble_manifest,
        organized_manifest=args.organized_manifest,
        flat_summary=args.flat_summary,
        organized_summary=args.organized_summary,
        out_dir=args.out_dir,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
