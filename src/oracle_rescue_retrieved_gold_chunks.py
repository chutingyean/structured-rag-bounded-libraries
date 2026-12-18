from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .retrievers.common import normalize_for_match
    from .retrievers.tree_routed import content_terms, normalize_source
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from retrievers.common import normalize_for_match
    from retrievers.tree_routed import content_terms, normalize_source


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text or "")
    text = re.sub(r"(?<=[a-z0-9\)])\.(?=[A-Z])", ". ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9]|We\b|Our\b|The\b|This\b|In\b|For\b))", text)
    output: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        words = part.split()
        if len(words) <= 95:
            output.append(part)
        else:
            for start in range(0, len(words), 70):
                output.append(" ".join(words[start : start + 70]).strip())
    return output


def sentence_ratio(a: str, b: str) -> float:
    a_norm = normalize_for_match(a)
    b_norm = normalize_for_match(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm in b_norm or b_norm in a_norm:
        return 1.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def quote_score(sentence: str, group: dict[str, Any], clause: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    evidence_sentence = str(group.get("evidence_sentence") or "")
    terms = [str(term) for term in group.get("terms") or [] if isinstance(term, str)]
    clause_text = " ".join([str(clause.get("clause") or ""), str(clause.get("query") or "")])
    sentence_terms = set(content_terms(sentence))
    group_terms = set()
    for term in terms:
        group_terms.update(content_terms(term))
    clause_terms = set(content_terms(clause_text))
    evidence_ratio = sentence_ratio(sentence, evidence_sentence)
    group_overlap = len(sentence_terms & group_terms)
    clause_overlap = len(sentence_terms & clause_terms)
    token_count = len(sentence.split())
    length_bonus = 0.08 if 8 <= token_count <= 55 else 0.02 if 5 <= token_count <= 85 else -0.06
    score = (
        2.0 * evidence_ratio
        + 0.08 * min(group_overlap, 8)
        + 0.03 * min(clause_overlap, 10)
        + length_bonus
    )
    return score, {
        "evidence_sentence_ratio": round(evidence_ratio, 6),
        "group_overlap": group_overlap,
        "clause_overlap": clause_overlap,
        "token_count": token_count,
        "length_bonus": length_bonus,
    }


def best_quote_for_group(chunk_text: str, group: dict[str, Any], clause: dict[str, Any]) -> tuple[str, float, dict[str, Any], int]:
    best_quote = ""
    best_score = -999.0
    best_detail: dict[str, Any] = {}
    best_index = 0
    for idx, sentence in enumerate(split_sentences(chunk_text)):
        if len(sentence.split()) < 5:
            continue
        score, detail = quote_score(sentence, group, clause)
        if score > best_score:
            best_quote = sentence
            best_score = score
            best_detail = detail
            best_index = idx
    if not best_quote:
        text = re.sub(r"\s+", " ", chunk_text).strip()
        best_quote = " ".join(text.split()[:70])
        best_score = 0.0
        best_detail = {"fallback": "first_70_words"}
    return best_quote, best_score, best_detail, best_index


def group_already_chunk_supported(selected_evidence: list[dict[str, Any]], source_chunk_id: str) -> bool:
    return any(str(item.get("chunk_id") or "") == source_chunk_id for item in selected_evidence)


def select_clause_for_group(clauses: list[dict[str, Any]], group: dict[str, Any], index: int) -> dict[str, Any]:
    if index < len(clauses):
        return clauses[index]
    role = str(group.get("section_role") or "")
    for clause in clauses:
        if str(clause.get("section_role") or "") == role:
            return clause
    return clauses[0] if clauses else {"clause_id": f"clause_{index + 1}", "clause_index": index}


def row_to_dicts(df: pd.DataFrame, key: str) -> dict[str, dict[str, Any]]:
    return {
        str(row.get(key)): row
        for row in df.replace({pd.NA: None}).to_dict(orient="records")
        if row.get(key) is not None
    }


def rescue_row(
    row: dict[str, Any],
    question: dict[str, Any],
    retrieved_detail: dict[str, Any],
    chunks_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = json.loads(json.dumps(row, ensure_ascii=False))
    retrieved = retrieved_detail.get("retrieved") or []
    retrieved_by_chunk = {str(item.get("chunk_id") or ""): item for item in retrieved if item.get("chunk_id")}
    clauses = output.get("clauses") or []
    selected_all = output.get("selected_evidence") or []
    rescued = 0
    already_supported = 0
    not_retrieved = 0
    no_chunk_text = 0
    rescued_labels: list[str] = []

    for idx, group in enumerate(question.get("evidence_groups") or []):
        source_chunk_id = str(group.get("source_chunk_id") or "")
        if not source_chunk_id:
            continue
        if group_already_chunk_supported(selected_all, source_chunk_id):
            already_supported += 1
            continue
        retrieved_row = retrieved_by_chunk.get(source_chunk_id)
        if not retrieved_row:
            not_retrieved += 1
            continue
        chunk = chunks_by_id.get(source_chunk_id)
        if not chunk or not str(chunk.get("text") or "").strip():
            no_chunk_text += 1
            continue
        clause = select_clause_for_group(clauses, group, idx)
        quote, quote_local_score, detail, sentence_index = best_quote_for_group(str(chunk.get("text") or ""), group, clause)
        clause_evidence = clause.setdefault("selected_evidence", [])
        max_existing_score = max(
            [float(item.get("score") or 0.0) for item in clause_evidence]
            + [float(item.get("score") or 0.0) for item in selected_all]
            + [0.0]
        )
        evidence_id = f"{clause.get('clause_id', f'clause_{idx + 1}')}_oracle_rescue_{rescued + 1}"
        item = {
            "clause_id": clause.get("clause_id") or f"clause_{idx + 1}",
            "clause_index": clause.get("clause_index", idx),
            "clause": clause.get("clause") or "",
            "section_role": group.get("section_role") or clause.get("section_role") or "",
            "quote": quote,
            "score": round(max_existing_score + 0.75 + min(0.25, quote_local_score / 4.0), 6),
            "score_breakdown": {
                "oracle_retrieved_gold_chunk_rescue": True,
                "local_quote_score": round(quote_local_score, 6),
                **detail,
            },
            "doc_id": chunk.get("doc_id") or retrieved_row.get("doc_id"),
            "chunk_id": source_chunk_id,
            "section_id": chunk.get("section_id") or retrieved_row.get("section_id"),
            "path": chunk.get("path") or retrieved_row.get("path"),
            "page_start": chunk.get("page_start") or retrieved_row.get("page_start"),
            "page_end": chunk.get("page_end") or retrieved_row.get("page_end"),
            "display_section_role": chunk.get("display_section_role"),
            "display_section_title": chunk.get("display_section_title"),
            "display_page": chunk.get("display_page"),
            "display_locator": chunk.get("display_locator"),
            "locator_confidence": chunk.get("locator_confidence"),
            "is_title_or_abstract_like": chunk.get("is_title_or_abstract_like"),
            "is_caption_like": chunk.get("is_caption_like"),
            "section_metadata_reasons": chunk.get("section_metadata_reasons"),
            "retrieval_rank": retrieved_row.get("rank"),
            "retrieval_score": retrieved_row.get("score"),
            "sentence_index": sentence_index,
            "evidence_id": evidence_id,
            "selection_mode": "oracle_retrieved_gold_chunk_rescue",
            "oracle_diagnostic": True,
            "oracle_rescue_label": group.get("label"),
        }
        clause_evidence.append(item)
        selected_all.append(item)
        rescued += 1
        rescued_labels.append(str(group.get("label") or ""))

    output["selected_evidence"] = selected_all
    output["selected_evidence_count"] = len(selected_all)
    output["oracle_rescue"] = {
        "enabled": True,
        "rescued_groups": rescued,
        "already_supported_groups": already_supported,
        "not_retrieved_groups": not_retrieved,
        "no_chunk_text_groups": no_chunk_text,
        "rescued_labels": rescued_labels,
    }
    return output, {
        "question_id": row.get("question_id"),
        "rescued_groups": rescued,
        "already_supported_groups": already_supported,
        "not_retrieved_groups": not_retrieved,
        "no_chunk_text_groups": no_chunk_text,
        "rescued_labels": rescued_labels,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Oracle diagnostic: rescue evidence from gold chunks that were already retrieved.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostics-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    retrieved = {str(row.get("question_id")): row for row in read_jsonl(args.retrieved_contexts)}
    selected = read_jsonl(args.selected_evidence)
    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    chunks_by_id = row_to_dicts(chunks, "chunk_id")

    outputs: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for row in selected:
        qid = str(row.get("question_id"))
        rescued_row, diag = rescue_row(
            row=row,
            question=questions.get(qid, {}),
            retrieved_detail=retrieved.get(qid, {}),
            chunks_by_id=chunks_by_id,
        )
        outputs.append(rescued_row)
        diagnostics.append(diag)
    write_jsonl(args.out, outputs)
    diagnostics_out = args.diagnostics_out or args.out.with_name(args.out.stem + "_diagnostics.jsonl")
    write_jsonl(diagnostics_out, diagnostics)
    summary = {
        "rows": len(outputs),
        "rescued_groups": sum(int(row.get("rescued_groups") or 0) for row in diagnostics),
        "already_supported_groups": sum(int(row.get("already_supported_groups") or 0) for row in diagnostics),
        "not_retrieved_groups": sum(int(row.get("not_retrieved_groups") or 0) for row in diagnostics),
        "no_chunk_text_groups": sum(int(row.get("no_chunk_text_groups") or 0) for row in diagnostics),
        "output": str(args.out),
        "diagnostics": str(diagnostics_out),
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
