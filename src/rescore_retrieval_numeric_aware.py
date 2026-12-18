from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .retrievers.common import normalize_for_match
except ImportError:  # pragma: no cover
    from retrievers.common import normalize_for_match


MONEY_TERM_RE = re.compile(
    r"\$?\s*\(?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*\)?\s*(?P<unit>billion|bn|million|mn|m)?",
    re.IGNORECASE,
)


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


def parse_page_range(path: str | None) -> tuple[int | None, int | None]:
    path = path or ""
    match = re.search(r"\bPages?\s+(\d+)(?:\s*-\s*(\d+))?", path, flags=re.IGNORECASE)
    if not match:
        return None, None
    start = int(match.group(1))
    end = int(match.group(2) or match.group(1))
    return start, end


def load_artifact_text_index(artifacts_dir: Path) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet").replace({float("nan"): None})
    records = chunks.to_dict(orient="records")
    by_chunk_id = {str(row["chunk_id"]): str(row.get("text") or "") for row in records}
    by_doc_id: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        row = dict(row)
        path_start, path_end = parse_page_range(str(row.get("path") or ""))
        row["_path_page_start"] = path_start
        row["_path_page_end"] = path_end
        by_doc_id.setdefault(str(row.get("doc_id") or ""), []).append(row)
    for rows in by_doc_id.values():
        rows.sort(key=lambda r: (int(r.get("page_start") or 10**9), int(r.get("chunk_index") or 0)))
    return by_chunk_id, by_doc_id


def resolve_full_text(
    row: dict[str, Any],
    by_chunk_id: dict[str, str],
    by_doc_id: dict[str, list[dict[str, Any]]],
    pageindex_page_texts: dict[str, str] | None = None,
) -> str:
    chunk_id = str(row.get("chunk_id") or "")
    if pageindex_page_texts and chunk_id in pageindex_page_texts:
        return pageindex_page_texts[chunk_id]
    if chunk_id in by_chunk_id:
        return by_chunk_id[chunk_id]

    doc_id = str(row.get("doc_id") or "")
    page = safe_int(row.get("page_start"))
    if doc_id and page is not None:
        candidates = []
        for chunk in by_doc_id.get(doc_id, []):
            chunk_page = safe_int(chunk.get("page_start"))
            page_start = safe_int(chunk.get("_path_page_start")) or chunk_page
            page_end = safe_int(chunk.get("_path_page_end")) or safe_int(chunk.get("page_end")) or chunk_page
            if chunk_page == page or (
                page_start is not None and page_end is not None and page_start <= page <= page_end
            ):
                candidates.append(chunk)
        if candidates:
            seen: set[str] = set()
            texts: list[str] = []
            for chunk in candidates:
                cid = str(chunk.get("chunk_id") or "")
                if cid in seen:
                    continue
                seen.add(cid)
                texts.append(str(chunk.get("text") or ""))
            return "\n".join(texts)

    return str(row.get("text") or row.get("text_preview") or "")


def safe_int(value: Any) -> int | None:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return int(value)
    except Exception:
        return None


def parse_money_term(term: str) -> tuple[float, str | None] | None:
    if not term:
        return None
    lowered = term.lower()
    if "$" not in lowered and not any(unit in lowered for unit in ("million", "billion", " bn", " mn")):
        return None
    match = MONEY_TERM_RE.search(term)
    if not match:
        return None
    value = float(match.group("num").replace(",", ""))
    unit = (match.group("unit") or "").lower() or None
    if unit in {"billion", "bn"}:
        return value * 1000.0, "millions"
    if unit in {"million", "mn", "m"}:
        return value, "millions"
    return value, "raw_dollars"


def money_values_in_text(text: str, target_unit: str | None) -> list[float]:
    values: list[float] = []
    normalized = text.replace("\u00a0", " ")
    table_in_millions = bool(re.search(r"\(\s*\$?\s*in\s+millions\b|\bin\s+millions\b", normalized, re.I))

    explicit_re = re.compile(
        r"\$\s*\(?\s*(\d[\d,]*(?:\.\d+)?)\s*\)?\s*(billion|bn|million|mn|m)?",
        re.IGNORECASE,
    )
    for match in explicit_re.finditer(normalized):
        value = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").lower()
        if unit in {"billion", "bn"}:
            values.append(value * 1000.0)
        elif unit in {"million", "mn", "m"}:
            values.append(value)
        elif table_in_millions and target_unit == "millions":
            values.append(value)
        else:
            values.append(value)

    if table_in_millions and target_unit == "millions":
        # Financial tables often omit repeated dollar signs after row labels:
        # "Sports 247 (103) nm" under "($ in millions)" equals "$247 million".
        for match in re.finditer(r"(?<![\w.])\(?\d[\d,]*(?:\.\d+)?\)?(?![\w.])", normalized):
            token = match.group(0)
            value = float(token.strip("()").replace(",", ""))
            values.append(value)
    return values


def numeric_equivalent_hit(text: str, term: str) -> bool:
    parsed = parse_money_term(term)
    if not parsed:
        return False
    target, unit = parsed
    values = money_values_in_text(text, unit)
    if not values:
        return False

    if unit == "raw_dollars":
        tolerance = max(0.02, abs(target) * 0.01)
    else:
        tolerance = max(1.0, abs(target) * 0.05)
    return any(abs(value - target) <= tolerance for value in values)


def numeric_aware_term_hit(text: str, term: str) -> bool:
    if not term:
        return False
    if normalize_for_match(term) in normalize_for_match(text):
        return True
    return numeric_equivalent_hit(text, term)


def evidence_hit_numeric_aware(text: str, terms: list[str], mode: str = "any") -> bool:
    if not terms:
        return False
    hits = [numeric_aware_term_hit(text, term) for term in terms if term]
    return all(hits) if mode == "all" else any(hits)


def group_hit_numeric_aware(
    row: dict[str, Any],
    terms: list[str],
    mode: str,
    group: dict[str, Any] | None,
    by_chunk_id: dict[str, str],
    by_doc_id: dict[str, list[dict[str, Any]]],
    pageindex_page_texts: dict[str, str] | None = None,
) -> tuple[bool, str]:
    if mode == "doc_id":
        target_doc_id = str((group or {}).get("doc_id") or "")
        return bool(target_doc_id and str(row.get("doc_id") or "") == target_doc_id), ""
    text = resolve_full_text(row, by_chunk_id, by_doc_id, pageindex_page_texts)
    return evidence_hit_numeric_aware(text, terms, mode), text


def evaluate_groups_numeric_aware(
    retrieved: list[dict[str, Any]],
    evidence_groups: list[dict[str, Any] | list[str]],
    by_chunk_id: dict[str, str],
    by_doc_id: dict[str, list[dict[str, Any]]],
    pageindex_page_texts: dict[str, str] | None = None,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    if not evidence_groups:
        return {
            "group_count": 0,
            "groups_hit": 0,
            "group_recall": 0.0,
            "group_mrr": 0.0,
            "group_context_precision": 0.0,
            "all_groups_hit": False,
            "evidence_chunk_ids": set(),
            "details": details,
        }

    for idx, group in enumerate(evidence_groups):
        if isinstance(group, dict):
            terms = group.get("terms") or group.get("evidence_terms") or []
            mode = group.get("mode", "any")
            label = group.get("label", f"group_{idx + 1}")
            group_info = group
        else:
            terms = group
            mode = "any"
            label = f"group_{idx + 1}"
            group_info = None
        hit_rank = None
        hit_chunk_id = None
        hit_doc_id = None
        for row in retrieved:
            hit, _text = group_hit_numeric_aware(
                row,
                terms,
                mode,
                group_info,
                by_chunk_id,
                by_doc_id,
                pageindex_page_texts,
            )
            if hit:
                hit_rank = row.get("rank")
                hit_chunk_id = row.get("chunk_id")
                hit_doc_id = row.get("doc_id")
                break
        details.append(
            {
                "label": label,
                "terms": terms,
                "mode": mode,
                "doc_id": group_info.get("doc_id") if group_info else None,
                "hit": hit_rank is not None,
                "hit_rank": hit_rank,
                "hit_chunk_id": hit_chunk_id,
                "hit_doc_id": hit_doc_id,
            }
        )

    any_group_hit_chunks = set()
    for row in retrieved:
        for item in details:
            hit, _text = group_hit_numeric_aware(
                row,
                item["terms"],
                item["mode"],
                item,
                by_chunk_id,
                by_doc_id,
                pageindex_page_texts,
            )
            if hit:
                any_group_hit_chunks.add(row.get("chunk_id"))
                break

    groups_hit = sum(1 for item in details if item["hit"])
    group_count = len(details)
    reciprocal_ranks = [1.0 / item["hit_rank"] for item in details if item["hit_rank"]]
    return {
        "group_count": group_count,
        "groups_hit": groups_hit,
        "group_recall": groups_hit / group_count if group_count else 0.0,
        "group_mrr": sum(reciprocal_ranks) / group_count if group_count else 0.0,
        "group_context_precision": len(any_group_hit_chunks) / len(retrieved) if retrieved else 0.0,
        "all_groups_hit": groups_hit == group_count,
        "evidence_chunk_ids": any_group_hit_chunks,
        "details": details,
    }


def rescore_result_dir(
    result_dir: Path,
    by_chunk_id: dict[str, str],
    by_doc_id: dict[str, list[dict[str, Any]]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    details_path = result_dir / "retrieved_contexts.jsonl"
    rows = read_jsonl(details_path)
    pageindex_page_texts = load_pageindex_page_texts(result_dir, rows)
    rescored: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        retrieved = item.get("retrieved") or []
        evidence_groups = item.get("evidence_groups") or []
        group_results = evaluate_groups_numeric_aware(
            retrieved,
            evidence_groups,
            by_chunk_id,
            by_doc_id,
            pageindex_page_texts,
        )

        item["strict_recall_at_k"] = item.get("recall_at_k")
        item["strict_group_recall_at_k"] = item.get("group_recall_at_k")
        item["strict_all_groups_hit"] = item.get("all_groups_hit")
        item["strict_mrr"] = item.get("mrr")
        item["strict_context_precision"] = item.get("context_precision")
        item["scoring_mode"] = "numeric_aware_v1"
        item["hit"] = bool(group_results["all_groups_hit"])
        item["recall_at_k"] = 1 if group_results["all_groups_hit"] else 0
        item["mrr"] = group_results["group_mrr"]
        item["context_precision"] = group_results["group_context_precision"]
        item["evidence_group_count"] = group_results["group_count"]
        item["evidence_groups_hit"] = group_results["groups_hit"]
        item["group_recall_at_k"] = group_results["group_recall"]
        item["all_groups_hit"] = group_results["all_groups_hit"]
        item["group_details"] = group_results["details"]
        item["evidence_chunk_count"] = len(group_results["evidence_chunk_ids"])
        item["non_evidence_chunk_count"] = max(len(retrieved) - item["evidence_chunk_count"], 0)
        item["wasted_context_ratio"] = (
            item["non_evidence_chunk_count"] / len(retrieved) if retrieved else 0.0
        )
        tokens_read = float(item.get("tokens_read") or 0)
        item["tokens_per_evidence_chunk"] = (
            tokens_read / item["evidence_chunk_count"] if item["evidence_chunk_count"] else tokens_read
        )
        rescored.append(item)

        metric_rows.append(
            {
                key: value
                for key, value in item.items()
                if key not in {"query_plan", "evidence_terms", "evidence_groups", "group_details", "retrieved"}
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(result_dir / "retrieval_metrics.numeric_aware.csv", index=False)
    write_jsonl(result_dir / "retrieved_contexts.numeric_aware.jsonl", rescored)
    summary_df = summarize(metrics_df)
    summary_df.to_csv(result_dir / "retrieval_summary.numeric_aware.csv", index=False)
    manifest = {
        "scoring_mode": "numeric_aware_v1",
        "source": str(details_path),
        "pageindex_page_texts_loaded": len(pageindex_page_texts),
        "notes": [
            "Strict lexical evidence scoring is preserved in retrieval_summary.csv.",
            "This rescoring only adds deterministic numeric equivalence for finance/table evidence.",
            "Dollar values with explicit million/billion units are compared in millions.",
            "Tables marked '($ in millions)' allow bare values such as '247' to match '$247 million'.",
            "A 5% tolerance is used for million/billion-scale conversions; raw per-share dollars use 1% or $0.02.",
        ],
    }
    (result_dir / "numeric_aware_rescore_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return summary_df, rescored


def load_pageindex_page_texts(result_dir: Path, rows: list[dict[str, Any]]) -> dict[str, str]:
    page_chunk_ids: set[str] = set()
    for item in rows:
        for row in item.get("retrieved") or []:
            chunk_id = str(row.get("chunk_id") or "")
            if chunk_id.startswith("pageindex:") and ":page:" in chunk_id:
                page_chunk_ids.add(chunk_id)
    if not page_chunk_ids:
        return {}

    manifest_path = result_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    workspace = manifest.get("workspace")
    if not workspace:
        return {}
    workspace_path = Path(workspace)
    if not workspace_path.is_absolute():
        workspace_path = Path.cwd() / workspace_path
    try:
        ref = Path("REF/PageIndex").resolve()
        if str(ref) not in sys.path:
            sys.path.insert(0, str(ref))
        from pageindex import PageIndexClient  # type: ignore

        client = PageIndexClient(workspace=workspace_path)
    except Exception:
        return {}

    page_texts: dict[str, str] = {}
    for chunk_id in sorted(page_chunk_ids):
        match = re.match(r"pageindex:(?P<client_doc_id>[^:]+):page:(?P<page>\d+)$", chunk_id)
        if not match:
            continue
        client_doc_id = match.group("client_doc_id")
        page_num = int(match.group("page"))
        try:
            payload = json.loads(client.get_page_content(client_doc_id, str(page_num)))
        except Exception:
            continue
        if not isinstance(payload, list):
            continue
        texts = [
            str(page.get("content") or "")
            for page in payload
            if isinstance(page, dict) and safe_int(page.get("page")) == page_num
        ]
        if texts:
            page_texts[chunk_id] = "\n".join(texts)
    return page_texts


def summarize(metrics_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "recall_at_k",
        "mrr",
        "latency_ms",
        "context_precision",
        "group_recall_at_k",
        "all_groups_hit",
        "packed_context_hit",
        "candidate_count",
        "scoped_candidate_count",
        "fallback_candidate_count",
        "search_candidate_count",
        "tokens_read",
        "answer_context_tokens",
        "evidence_chunk_count",
        "non_evidence_chunk_count",
        "wasted_context_ratio",
        "estimated_tool_calls",
        "tokens_per_evidence_chunk",
        "strict_recall_at_k",
        "strict_group_recall_at_k",
        "strict_all_groups_hit",
    ]
    aggregations = {col: (col, "mean") for col in numeric_cols if col in metrics_df.columns}
    summary = metrics_df.groupby("method", dropna=False).agg(questions=("question_id", "count"), **aggregations)
    return summary.reset_index()


def load_strict_label_map(strict_comparison_csv: Path | None) -> dict[tuple[str, str], str]:
    if not strict_comparison_csv or not strict_comparison_csv.exists():
        return {}
    df = pd.read_csv(strict_comparison_csv)
    mapping: dict[tuple[str, str], str] = {}
    for _, row in df.iterrows():
        source = Path(str(row.get("source") or "")).parent.as_posix().lower()
        method = str(row.get("method") or "")
        label = str(row.get("comparison_label") or method)
        mapping[(source, method)] = label
    return mapping


def write_combined_comparison(
    summaries: list[tuple[Path, pd.DataFrame]],
    strict_comparison_csv: Path | None,
    output_path: Path,
) -> None:
    label_map = load_strict_label_map(strict_comparison_csv)
    rows: list[dict[str, Any]] = []
    for result_dir, summary in summaries:
        source_path = result_dir / "retrieval_summary.numeric_aware.csv"
        source_key = result_dir.as_posix().lower()
        for _, row in summary.iterrows():
            method = str(row["method"])
            record = row.to_dict()
            record["comparison_label"] = label_map.get((source_key, method), method)
            record["source"] = str(source_path)
            rows.append(record)
    ordered = [
        "comparison_label",
        "method",
        "questions",
        "recall_at_k",
        "group_recall_at_k",
        "strict_recall_at_k",
        "strict_group_recall_at_k",
        "mrr",
        "latency_ms",
        "context_precision",
        "candidate_count",
        "tokens_read",
        "answer_context_tokens",
        "estimated_tool_calls",
        "source",
    ]
    df = pd.DataFrame(rows)
    cols = [col for col in ordered if col in df.columns] + [col for col in df.columns if col not in ordered]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministically rescore finance retrieval outputs.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--result-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--strict-comparison-csv", type=Path)
    parser.add_argument("--comparison-output", type=Path)
    args = parser.parse_args()

    by_chunk_id, by_doc_id = load_artifact_text_index(args.artifacts_dir)
    summaries: list[tuple[Path, pd.DataFrame]] = []
    for result_dir in args.result_dirs:
        summary, _rescored = rescore_result_dir(result_dir, by_chunk_id, by_doc_id)
        summaries.append((result_dir, summary))
        print(f"\n[{result_dir}]")
        print(summary.to_string(index=False))
    if args.comparison_output:
        write_combined_comparison(summaries, args.strict_comparison_csv, args.comparison_output)
        print(f"\nwrote {args.comparison_output}")


if __name__ == "__main__":
    main()
