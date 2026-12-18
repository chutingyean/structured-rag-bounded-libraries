from __future__ import annotations

import argparse
import difflib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .retrievers.common import normalize_for_match
    from .verify_quotes import best_fuzzy_ratio
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from retrievers.common import normalize_for_match
    from verify_quotes import best_fuzzy_ratio


def sentence_ratio(a: str, b: str) -> float:
    a_norm = normalize_for_match(a)
    b_norm = normalize_for_match(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm in b_norm or b_norm in a_norm:
        return 1.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def group_best(selected: list[dict[str, Any]], group: dict[str, Any]) -> dict[str, Any]:
    source_chunk_id = str(group.get("source_chunk_id") or "")
    source_section_id = str(group.get("source_section_id") or "")
    evidence_sentence = str(group.get("evidence_sentence") or "")
    terms = [str(term) for term in group.get("terms") or [] if isinstance(term, str)]

    best: dict[str, Any] = {
        "source_chunk_hit": False,
        "source_section_hit": False,
        "evidence_sentence_ratio": 0.0,
        "best_term_ratio": 0.0,
        "best_quote": "",
        "best_score": 0.0,
    }
    for evidence in selected:
        quote = str(evidence.get("quote") or "")
        source_chunk_hit = str(evidence.get("chunk_id") or "") == source_chunk_id if source_chunk_id else False
        source_section_hit = False
        # Selected evidence records do not currently store section_id. Source-section support is approximated by exact
        # source chunk unless the picker is extended with section_id.
        evidence_ratio = sentence_ratio(quote, evidence_sentence)
        term_ratio = max((sentence_ratio(quote, term) for term in terms), default=0.0)
        score = max(1.0 if source_chunk_hit or source_section_hit else 0.0, evidence_ratio, term_ratio)
        if score > float(best["best_score"]):
            best = {
                "source_chunk_hit": source_chunk_hit,
                "source_section_hit": source_section_hit,
                "evidence_sentence_ratio": evidence_ratio,
                "best_term_ratio": term_ratio,
                "best_quote": quote,
                "best_score": score,
                "selected_chunk_id": evidence.get("chunk_id"),
                "selected_doc_id": evidence.get("doc_id"),
                "selected_page": evidence.get("page_start"),
                "selected_score": evidence.get("score"),
            }
    return best


def evaluate_row(row: dict[str, Any], question: dict[str, Any], sentence_threshold: float) -> dict[str, Any]:
    selected = row.get("selected_evidence") or []
    groups = question.get("evidence_groups") or []
    checks = []
    for group in groups:
        best = group_best(selected, group)
        source_chunk_supported = bool(best["source_chunk_hit"] or best["source_section_hit"])
        silver_sentence_supported = (
            float(best["evidence_sentence_ratio"]) >= sentence_threshold
            or float(best["best_term_ratio"]) >= sentence_threshold
        )
        checks.append(
            {
                "label": group.get("label"),
                "section_role": group.get("section_role"),
                "source_chunk_id": group.get("source_chunk_id"),
                "source_section_id": group.get("source_section_id"),
                "source_chunk_supported": source_chunk_supported,
                "silver_sentence_supported": silver_sentence_supported,
                **best,
            }
        )
    source_hits = sum(1 for check in checks if check["source_chunk_supported"])
    silver_hits = sum(1 for check in checks if check["silver_sentence_supported"])
    return {
        "question_id": row.get("question_id"),
        "method": row.get("method"),
        "query_type": row.get("query_type"),
        "selected_evidence_count": int(row.get("selected_evidence_count") or 0),
        "group_count": len(groups),
        "source_chunk_groups_hit": source_hits,
        "source_chunk_group_recall": source_hits / len(groups) if groups else 0.0,
        "source_chunk_all_groups_hit": source_hits == len(groups) if groups else False,
        "silver_sentence_groups_hit": silver_hits,
        "silver_sentence_group_recall": silver_hits / len(groups) if groups else 0.0,
        "silver_sentence_all_groups_hit": silver_hits == len(groups) if groups else False,
        "checks": checks,
    }


def summarize(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    groups: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        key = tuple(str(row.get(field) or "") for field in keys)
        stats = groups[key]
        stats["rows"] += 1
        stats["groups"] += int(row.get("group_count") or 0)
        stats["source_hits"] += int(row.get("source_chunk_groups_hit") or 0)
        stats["source_all"] += 1 if row.get("source_chunk_all_groups_hit") else 0
        stats["silver_hits"] += int(row.get("silver_sentence_groups_hit") or 0)
        stats["silver_all"] += 1 if row.get("silver_sentence_all_groups_hit") else 0
        stats["selected"] += int(row.get("selected_evidence_count") or 0)
    output: dict[str, Any] = {}
    for key, stats in sorted(groups.items()):
        rows_n = stats["rows"]
        groups_n = stats["groups"]
        output["|".join(key)] = {
            "rows": int(rows_n),
            "groups": int(groups_n),
            "source_chunk_group_recall": stats["source_hits"] / groups_n if groups_n else 0.0,
            "source_chunk_all_groups_hit_rate": stats["source_all"] / rows_n if rows_n else 0.0,
            "silver_sentence_group_recall": stats["silver_hits"] / groups_n if groups_n else 0.0,
            "silver_sentence_all_groups_hit_rate": stats["silver_all"] / rows_n if rows_n else 0.0,
            "avg_selected_evidence": stats["selected"] / rows_n if rows_n else 0.0,
        }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate selected evidence candidates against gold source chunks.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-prefix", type=Path, default=None)
    parser.add_argument("--sentence-threshold", type=float, default=0.72)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    selected_rows = read_jsonl(args.selected_evidence)
    rows = [
        evaluate_row(row, questions.get(str(row.get("question_id")), {}), args.sentence_threshold)
        for row in selected_rows
    ]
    write_jsonl(args.out, rows)
    prefix = args.summary_prefix or args.out.with_suffix("")
    by_method = summarize(rows, ["method"])
    by_method_query_type = summarize(rows, ["method", "query_type"])
    Path(str(prefix) + "_summary_by_method.json").write_text(
        json.dumps(by_method, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    Path(str(prefix) + "_summary_by_method_query_type.json").write_text(
        json.dumps(by_method_query_type, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(by_method, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
