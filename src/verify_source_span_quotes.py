from __future__ import annotations

import argparse
import difflib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .retrievers.common import normalize_for_match
    from .verify_quotes import best_fuzzy_ratio
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from retrievers.common import normalize_for_match
    from verify_quotes import best_fuzzy_ratio


def extract_quotes(row: dict[str, Any], quote_mode: str = "claims") -> list[str]:
    quotes: list[str] = []
    if quote_mode == "coverage":
        for quote in row.get("coverage_quotes", []) or []:
            if isinstance(quote, str):
                quotes.append(quote)
        return quotes
    if quote_mode == "top_level":
        for quote in row.get("source_quotes", []) or []:
            if isinstance(quote, str):
                quotes.append(quote)
        return quotes
    claims = row.get("claims", []) or []
    if claims:
        for claim in claims:
            for quote in claim.get("source_quotes", []) or []:
                if isinstance(quote, str):
                    quotes.append(quote)
    else:
        for quote in row.get("source_quotes", []) or []:
            if isinstance(quote, str):
                quotes.append(quote)
    return quotes


def sentence_similarity(a: str, b: str) -> float:
    a_norm = normalize_for_match(a)
    b_norm = normalize_for_match(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm in b_norm or b_norm in a_norm:
        return 1.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def best_quote_against_group(quote: str, group: dict[str, Any], chunk_texts: dict[str, str], section_texts: dict[str, str]) -> dict[str, Any]:
    source_chunk_id = str(group.get("source_chunk_id") or "")
    source_section_id = str(group.get("source_section_id") or "")
    evidence_sentence = str(group.get("evidence_sentence") or "")
    terms = [str(term) for term in group.get("terms") or [] if isinstance(term, str)]
    chunk_text = chunk_texts.get(source_chunk_id, "")
    section_text = section_texts.get(source_section_id, "")

    exact_chunk = bool(quote and chunk_text and quote in chunk_text)
    exact_section = bool(quote and section_text and quote in section_text)
    fuzzy_chunk = best_fuzzy_ratio(quote, chunk_text) if chunk_text else 0.0
    fuzzy_section = best_fuzzy_ratio(quote, section_text) if section_text else 0.0
    evidence_sentence_ratio = sentence_similarity(quote, evidence_sentence)
    term_ratios = [sentence_similarity(quote, term) for term in terms]
    best_term_ratio = max(term_ratios) if term_ratios else 0.0
    return {
        "exact_chunk": exact_chunk,
        "exact_section": exact_section,
        "fuzzy_chunk": fuzzy_chunk,
        "fuzzy_section": fuzzy_section,
        "evidence_sentence_ratio": evidence_sentence_ratio,
        "best_term_ratio": best_term_ratio,
        "source_chunk_id": source_chunk_id,
        "source_section_id": source_section_id,
    }


def verify_answer_row(
    answer: dict[str, Any],
    question: dict[str, Any],
    chunk_texts: dict[str, str],
    section_texts: dict[str, str],
    fuzzy_threshold: float,
    sentence_threshold: float,
    quote_mode: str,
) -> dict[str, Any]:
    quotes = extract_quotes(answer, quote_mode=quote_mode)
    groups = question.get("evidence_groups") or []
    group_checks: list[dict[str, Any]] = []
    for group in groups:
        best: dict[str, Any] | None = None
        best_quote = ""
        for quote in quotes:
            check = best_quote_against_group(quote, group, chunk_texts, section_texts)
            score = max(
                1.0 if check["exact_chunk"] or check["exact_section"] else 0.0,
                check["fuzzy_chunk"],
                check["fuzzy_section"],
                check["evidence_sentence_ratio"],
                check["best_term_ratio"],
            )
            check["best_score"] = score
            if best is None or score > float(best.get("best_score") or 0.0):
                best = check
                best_quote = quote
        best = best or {
            "exact_chunk": False,
            "exact_section": False,
            "fuzzy_chunk": 0.0,
            "fuzzy_section": 0.0,
            "evidence_sentence_ratio": 0.0,
            "best_term_ratio": 0.0,
            "best_score": 0.0,
            "source_chunk_id": group.get("source_chunk_id"),
            "source_section_id": group.get("source_section_id"),
        }
        source_span_supported = (
            bool(best["exact_chunk"])
            or bool(best["exact_section"])
            or float(best["fuzzy_chunk"]) >= fuzzy_threshold
            or float(best["fuzzy_section"]) >= fuzzy_threshold
        )
        silver_sentence_supported = (
            float(best["evidence_sentence_ratio"]) >= sentence_threshold
            or float(best["best_term_ratio"]) >= sentence_threshold
        )
        group_checks.append(
            {
                "label": group.get("label"),
                "section_role": group.get("section_role"),
                "source_chunk_id": group.get("source_chunk_id"),
                "source_section_id": group.get("source_section_id"),
                "best_quote": best_quote,
                "source_span_supported": source_span_supported,
                "silver_sentence_supported": silver_sentence_supported,
                **best,
            }
        )

    source_hits = sum(1 for item in group_checks if item["source_span_supported"])
    silver_hits = sum(1 for item in group_checks if item["silver_sentence_supported"])
    return {
        "question_id": answer.get("question_id"),
        "method": answer.get("method"),
        "query_type": answer.get("query_type"),
        "context_source": answer.get("context_source"),
        "quote_mode": quote_mode,
        "quote_count": len(quotes),
        "claim_count": len(answer.get("claims") or []),
        "group_count": len(groups),
        "source_span_groups_hit": source_hits,
        "source_span_group_recall": source_hits / len(groups) if groups else 0.0,
        "source_span_all_groups_hit": source_hits == len(groups) if groups else False,
        "silver_sentence_groups_hit": silver_hits,
        "silver_sentence_group_recall": silver_hits / len(groups) if groups else 0.0,
        "silver_sentence_all_groups_hit": silver_hits == len(groups) if groups else False,
        "group_checks": group_checks,
    }


def summarize(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    groups: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        key = tuple(str(row.get(field) or "") for field in keys)
        stats = groups[key]
        stats["rows"] += 1
        stats["groups"] += int(row.get("group_count") or 0)
        stats["source_hits"] += int(row.get("source_span_groups_hit") or 0)
        stats["source_all"] += 1 if row.get("source_span_all_groups_hit") else 0
        stats["silver_hits"] += int(row.get("silver_sentence_groups_hit") or 0)
        stats["silver_all"] += 1 if row.get("silver_sentence_all_groups_hit") else 0
        stats["quotes"] += int(row.get("quote_count") or 0)
        stats["claims"] += int(row.get("claim_count") or 0)

    output: dict[str, Any] = {}
    for key, stats in sorted(groups.items()):
        rows_n = stats["rows"]
        groups_n = stats["groups"]
        output["|".join(key)] = {
            "rows": int(rows_n),
            "groups": int(groups_n),
            "source_span_group_recall": stats["source_hits"] / groups_n if groups_n else 0.0,
            "source_span_all_groups_hit_rate": stats["source_all"] / rows_n if rows_n else 0.0,
            "silver_sentence_group_recall": stats["silver_hits"] / groups_n if groups_n else 0.0,
            "silver_sentence_all_groups_hit_rate": stats["silver_all"] / rows_n if rows_n else 0.0,
            "avg_quotes": stats["quotes"] / rows_n if rows_n else 0.0,
            "avg_claims": stats["claims"] / rows_n if rows_n else 0.0,
        }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify whether answer quotes point back to gold source chunks/sections.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-prefix", type=Path, default=None)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.8)
    parser.add_argument("--sentence-threshold", type=float, default=0.72)
    parser.add_argument("--quote-mode", choices=["claims", "top_level", "coverage"], default="claims")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    answers = read_jsonl(args.answers)
    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    sections = pd.read_parquet(args.artifacts_dir / "sections.parquet")
    chunk_texts = dict(zip(chunks["chunk_id"].astype(str), chunks["text"].fillna("").astype(str)))
    section_texts = dict(zip(sections["section_id"].astype(str), sections["summary"].fillna("").astype(str)))

    rows = [
        verify_answer_row(
            answer=answer,
            question=questions.get(str(answer.get("question_id")), {}),
            chunk_texts=chunk_texts,
            section_texts=section_texts,
            fuzzy_threshold=args.fuzzy_threshold,
            sentence_threshold=args.sentence_threshold,
            quote_mode=args.quote_mode,
        )
        for answer in answers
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
