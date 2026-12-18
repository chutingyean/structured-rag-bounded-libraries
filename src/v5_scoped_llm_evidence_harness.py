from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import request

import pandas as pd

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .eval_citation_aware_composer import extract_response_text
    from .eval_structured_answer_generation import load_cache, save_cache
    from .evidence_picker_v1 import (
        build_clause_specs,
        candidate_score,
        doc_target_verdict,
        first_present,
        split_sentences,
    )
    from .retrievers.common import normalize_for_match
    from .retrievers.tree_routed import normalize_source
    from .verify_quotes import best_fuzzy_ratio
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_citation_aware_composer import extract_response_text
    from eval_structured_answer_generation import load_cache, save_cache
    from evidence_picker_v1 import (
        build_clause_specs,
        candidate_score,
        doc_target_verdict,
        first_present,
        split_sentences,
    )
    from retrievers.common import normalize_for_match
    from retrievers.tree_routed import normalize_source
    from verify_quotes import best_fuzzy_ratio


SYSTEM_PROMPT = """You are a scoped evidence-selection harness for research QA.

You receive one question, clause specs, and a small pack of retrieved chunks that has already been narrowed by a verifier.

Your only job is to select exact evidence sentences from the provided sentence candidates. Do not answer the question. Do not use outside knowledge.

Return strict JSON only:
{
  "clauses": [
    {
      "clause_id": "clause_1",
      "selected_sentences": [
        {
          "sentence_id": "sentence id from the pack",
          "reason": "brief reason"
        }
      ]
    }
  ]
}

Rules:
- Use only sentence_id values from the sentence pack.
- Prefer 1-3 sentences per clause.
- Select as many useful sentences as needed up to the per-clause maximum requested by the user prompt.
- Match the requested document, title/path cue, and section role if specified.
- If the clause asks for method/results/introduction/conclusion evidence, avoid references, bibliography, captions, title pages, author lists, and unrelated background.
- If no sentence contains usable evidence for a clause, return an empty selected_sentences list for that clause.
- Do not include rejected_sentence_ids or any rejected list.
- Keep reasons short.
- Never produce claims or final answers.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def effective_wire_api(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if model.lower().startswith("gpt-5"):
        return "responses"
    return "chat"


def cache_key(model: str, question_id: str, prompt: str, wire_api: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "wire_api": wire_api,
                "question_id": question_id,
                "system": sha256_text(SYSTEM_PROMPT),
                "prompt": sha256_text(prompt),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def truncate_words(text: str, max_words: int) -> str:
    words = re.sub(r"\s+", " ", text or "").strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def parse_metadata_reasons(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
        return [value]
    return []


def extract_raw_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def chunk_meta_maps(chunks: pd.DataFrame) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    rows = chunks.replace({pd.NA: None}).to_dict(orient="records")
    texts: dict[str, str] = {}
    meta: dict[str, dict[str, Any]] = {}
    for row in rows:
        chunk_id = str(row.get("chunk_id") or "")
        if not chunk_id:
            continue
        texts[chunk_id] = str(row.get("text") or "")
        meta[chunk_id] = row
    return texts, meta


def retrieval_rank_int(row: dict[str, Any]) -> int:
    try:
        return max(1, int(row.get("rank") or row.get("retrieval_rank") or 10**6))
    except (TypeError, ValueError):
        return 10**6


def best_sentence_score(spec: dict[str, Any], row: dict[str, Any], chunk_text: str) -> tuple[float, str, dict[str, Any]]:
    best_score = -999.0
    best_sentence = ""
    best_breakdown: dict[str, Any] = {}
    for sentence in split_sentences(chunk_text):
        score, breakdown = candidate_score(spec, row, sentence, chunk_text, body_role_mode="off")
        if score > best_score:
            best_score = float(score)
            best_sentence = sentence
            best_breakdown = breakdown
    return best_score, best_sentence, best_breakdown


def sentence_candidates_for_chunk(
    spec: dict[str, Any],
    row: dict[str, Any],
    chunk_id: str,
    chunk_text: str,
    max_sentences: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for sentence_index, sentence in enumerate(split_sentences(chunk_text), start=1):
        sentence = " ".join(sentence.split())
        if not sentence:
            continue
        score, breakdown = candidate_score(spec, row, sentence, chunk_text, body_role_mode="off")
        candidates.append(
            {
                "chunk_id": chunk_id,
                "sentence_index": sentence_index,
                "sentence": sentence,
                "sentence_score": round(float(score), 6),
                "sentence_score_breakdown": breakdown,
            }
        )
    candidates.sort(key=lambda item: float(item.get("sentence_score") or 0.0), reverse=True)
    if max_sentences > 0:
        candidates = candidates[:max_sentences]
    candidates.sort(key=lambda item: int(item.get("sentence_index") or 0))
    return candidates


def chunk_scope_score(spec: dict[str, Any], retrieved_row: dict[str, Any], meta: dict[str, Any], chunk_text: str) -> tuple[float, dict[str, Any]]:
    row = dict(retrieved_row)
    for key, value in meta.items():
        row.setdefault(key, value)
    best_score, best_sentence, best_breakdown = best_sentence_score(spec, row, chunk_text)
    doc_verdict = doc_target_verdict(spec, {**row, "quote": best_sentence})
    display_role = str(first_present(row, meta, "display_section_role") or "")
    requested_role = str(spec.get("section_role") or "")
    rank = retrieval_rank_int(row)
    rank_score = max(0.0, 0.40 * (1.0 - (rank - 1) / 20.0))
    role_bonus = 0.0
    if requested_role and display_role == requested_role:
        role_bonus = 0.18
    elif requested_role in {"method", "results", "conclusion"} and display_role in {"references", "front_matter"}:
        role_bonus = -0.30
    elif display_role == "references":
        role_bonus = -0.20
    doc_score = float(doc_verdict.get("score") or 0.0)
    if doc_verdict.get("label") == "reject":
        doc_score -= 0.80
    score = best_score + doc_score + rank_score + role_bonus
    return score, {
        "best_sentence_score": round(best_score, 6),
        "best_sentence": best_sentence,
        "best_breakdown": best_breakdown,
        "doc_target_verdict": doc_verdict,
        "rank_score": round(rank_score, 6),
        "role_bonus": role_bonus,
        "scope_score": round(score, 6),
    }


def build_scoped_pack(
    detail: dict[str, Any],
    question: dict[str, Any],
    chunk_texts: dict[str, str],
    chunk_meta: dict[str, dict[str, Any]],
    chunks_per_clause: int,
    max_chunk_words: int,
    sentences_per_chunk: int,
    max_sentence_words: int,
) -> tuple[list[dict[str, Any]], str]:
    specs = build_clause_specs(detail, question)
    retrieved = detail.get("retrieved") or []
    packs: list[dict[str, Any]] = []
    lines: list[str] = []
    for spec in specs:
        scored: list[dict[str, Any]] = []
        for retrieved_row in retrieved:
            chunk_id = str(retrieved_row.get("chunk_id") or "")
            if not chunk_id:
                continue
            meta = chunk_meta.get(chunk_id) or {}
            chunk_text = chunk_texts.get(chunk_id) or str(retrieved_row.get("text") or retrieved_row.get("text_preview") or "")
            if not chunk_text.strip():
                continue
            scope_score, scope_detail = chunk_scope_score(spec, retrieved_row, meta, chunk_text)
            doc_label = str((scope_detail.get("doc_target_verdict") or {}).get("label") or "")
            if doc_label == "reject" and retrieval_rank_int(retrieved_row) > 8:
                continue
            display_role = str(first_present(retrieved_row, meta, "display_section_role") or "")
            if display_role == "references" and str(spec.get("section_role") or "") != "references":
                continue
            scored.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": retrieved_row.get("doc_id") or meta.get("doc_id"),
                    "path": retrieved_row.get("path") or meta.get("path"),
                    "page_start": retrieved_row.get("page_start") or meta.get("page_start"),
                    "page_end": retrieved_row.get("page_end") or meta.get("page_end"),
                    "display_section_role": first_present(retrieved_row, meta, "display_section_role"),
                    "display_section_title": first_present(retrieved_row, meta, "display_section_title"),
                    "display_locator": first_present(retrieved_row, meta, "display_locator"),
                    "retrieval_rank": retrieved_row.get("rank"),
                    "retrieval_score": retrieved_row.get("score"),
                    "scope_score": round(scope_score, 6),
                    "scope_detail": scope_detail,
                    "text": chunk_text,
                }
            )
        scored.sort(key=lambda item: (float(item.get("scope_score") or 0.0), -retrieval_rank_int(item)), reverse=True)
        selected = scored[: max(1, chunks_per_clause)]
        sentence_counter = 1
        sentence_candidates: list[dict[str, Any]] = []
        for item in selected:
            chunk_row = dict(item)
            for sentence_item in sentence_candidates_for_chunk(
                spec=spec,
                row=chunk_row,
                chunk_id=str(item.get("chunk_id") or ""),
                chunk_text=str(item.get("text") or ""),
                max_sentences=max(1, sentences_per_chunk),
            ):
                sentence_id = f"{spec.get('clause_id')}_s{sentence_counter:03d}"
                sentence_counter += 1
                sentence_candidates.append(
                    {
                        **sentence_item,
                        "sentence_id": sentence_id,
                        "doc_id": item.get("doc_id"),
                        "path": item.get("path"),
                        "page_start": item.get("page_start"),
                        "page_end": item.get("page_end"),
                        "display_section_role": item.get("display_section_role"),
                        "display_section_title": item.get("display_section_title"),
                        "display_locator": item.get("display_locator"),
                        "retrieval_rank": item.get("retrieval_rank"),
                        "retrieval_score": item.get("retrieval_score"),
                        "scope_score": item.get("scope_score"),
                        "scope_detail": item.get("scope_detail"),
                    }
                )
        pack = {
            "clause_id": spec.get("clause_id"),
            "clause_index": spec.get("clause_index"),
            "clause": spec.get("clause"),
            "section_role": spec.get("section_role"),
            "query": spec.get("query"),
            "chunks": selected,
            "sentence_candidates": sentence_candidates,
        }
        packs.append(pack)
        lines.append(f"[{spec.get('clause_id')} role={spec.get('section_role')}]")
        lines.append(f"Clause: {spec.get('clause')}")
        for item in selected:
            lines.append(
                f"[chunk_id={item['chunk_id']} doc_id={item.get('doc_id')} rank={item.get('retrieval_rank')} "
                f"scope_score={item.get('scope_score')} page={item.get('page_start')} "
                f"display_role={item.get('display_section_role')} locator={item.get('display_locator')}]\n"
            )
            chunk_sentences = [
                sent
                for sent in sentence_candidates
                if str(sent.get("chunk_id") or "") == str(item.get("chunk_id") or "")
            ]
            for sent in chunk_sentences:
                lines.append(
                    f"[sentence_id={sent.get('sentence_id')} sentence_score={sent.get('sentence_score')} "
                    f"chunk_id={sent.get('chunk_id')} sentence_index={sent.get('sentence_index')}]\n"
                    f"{truncate_words(str(sent.get('sentence') or ''), max_sentence_words)}"
                )
        lines.append("")
    return packs, "\n".join(lines).strip()


def call_chat(
    model: str,
    base_url: str,
    api_key: str,
    prompt: str,
    timeout: int,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_output_tokens,
        "response_format": {"type": "json_object"},
    }
    req = request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    return response["choices"][0]["message"].get("content", ""), response.get("usage") or {}, int((time.perf_counter() - started) * 1000)


def call_responses(
    model: str,
    base_url: str,
    api_key: str,
    prompt: str,
    timeout: int,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    payload = {
        "model": model,
        "instructions": SYSTEM_PROMPT,
        "input": prompt,
        "max_output_tokens": max_output_tokens,
    }
    req = request.Request(
        base_url.rstrip("/") + "/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    return extract_response_text(response), response.get("usage") or {}, int((time.perf_counter() - started) * 1000)


def best_quote_match(quote: str, chunk_text: str) -> dict[str, Any]:
    quote_norm = normalize_for_match(quote)
    chunk_norm = normalize_for_match(chunk_text)
    exact = bool(quote and chunk_text and quote in chunk_text)
    contained_norm = bool(quote_norm and chunk_norm and quote_norm in chunk_norm)
    fuzzy = best_fuzzy_ratio(quote, chunk_text) if chunk_text else 0.0
    return {
        "exact_match": exact,
        "normalized_contained": contained_norm,
        "fuzzy_ratio": fuzzy,
        "accepted": bool(exact or contained_norm or fuzzy >= 0.80),
    }


def normalize_selected_items(parsed: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for clause in parsed.get("clauses") or []:
        if not isinstance(clause, dict):
            continue
        clause_id = str(clause.get("clause_id") or "")
        selected: list[dict[str, Any]] = []
        for item in clause.get("selected_sentences") or []:
            if not isinstance(item, dict):
                continue
            selected.append(
                {
                    "sentence_id": str(item.get("sentence_id") or ""),
                    "reason": str(item.get("reason") or ""),
                }
            )
        for item in clause.get("selected_quotes") or []:
            if not isinstance(item, dict):
                continue
            selected.append(
                {
                    "chunk_id": str(item.get("chunk_id") or ""),
                    "quote": " ".join(str(item.get("quote") or "").split()),
                    "reason": str(item.get("reason") or ""),
                }
            )
        output[clause_id] = selected
    return output


def build_evidence_row(
    detail: dict[str, Any],
    question: dict[str, Any],
    packs: list[dict[str, Any]],
    selected_by_clause: dict[str, list[dict[str, Any]]],
    raw_answer: str,
    parsed: dict[str, Any],
    usage: dict[str, Any],
    latency_ms: int,
    model: str,
) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []
    rejected = 0
    invalid = 0
    for pack in packs:
        clause_id = str(pack.get("clause_id") or "")
        chunks = {str(item.get("chunk_id")): item for item in pack.get("chunks") or []}
        sentences = {str(item.get("sentence_id")): item for item in pack.get("sentence_candidates") or []}
        selected_evidence: list[dict[str, Any]] = []
        for item in selected_by_clause.get(clause_id, []):
            sentence_id = item.get("sentence_id") or ""
            sentence_item = sentences.get(sentence_id) if sentence_id else None
            chunk_id = str((sentence_item or {}).get("chunk_id") or item.get("chunk_id") or "")
            quote = str((sentence_item or {}).get("sentence") or item.get("quote") or "")
            chunk = chunks.get(chunk_id)
            if not chunk:
                invalid += 1
                continue
            if sentence_id and not sentence_item:
                invalid += 1
                continue
            match = {"exact_match": True, "normalized_contained": True, "fuzzy_ratio": 1.0, "accepted": True}
            if not sentence_item:
                match = best_quote_match(quote, str(chunk.get("text") or ""))
            if not match["accepted"]:
                rejected += 1
                continue
            score = float(chunk.get("scope_score") or 0.0)
            if sentence_item:
                score += float(sentence_item.get("sentence_score") or 0.0)
            evidence = {
                "clause_id": clause_id,
                "clause_index": pack.get("clause_index"),
                "clause": pack.get("clause"),
                "section_role": pack.get("section_role") or "",
                "quote": quote,
                "score": score,
                "score_breakdown": {
                    "llm_scoped_evidence_selector": True,
                    "llm_reason": item.get("reason") or "",
                    "sentence_id": sentence_id,
                    "sentence_score": (sentence_item or {}).get("sentence_score"),
                    "sentence_score_breakdown": (sentence_item or {}).get("sentence_score_breakdown"),
                    "quote_match": match,
                    "scope_detail": chunk.get("scope_detail"),
                },
                "doc_id": chunk.get("doc_id"),
                "chunk_id": chunk_id,
                "section_id": None,
                "path": chunk.get("path"),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "display_section_role": chunk.get("display_section_role"),
                "display_section_title": chunk.get("display_section_title"),
                "display_locator": chunk.get("display_locator"),
                "retrieval_rank": chunk.get("retrieval_rank"),
                "retrieval_score": chunk.get("retrieval_score"),
                "evidence_id": f"{clause_id}_llm_ev{len(selected_evidence) + 1}",
                "selection_mode": "v5_scoped_llm_evidence_harness",
                "llm_evidence_selector_model": model,
                "harness_quote_verified": True,
                "harness_sentence_id_verified": bool(sentence_item),
            }
            selected_evidence.append(evidence)
            all_selected.append(evidence)
        clauses.append(
            {
                "clause_id": clause_id,
                "clause_index": pack.get("clause_index"),
                "clause": pack.get("clause"),
                "section_role": pack.get("section_role"),
                "candidate_chunk_count": len(chunks),
                "selected_count": len(selected_evidence),
                "selected_evidence": selected_evidence,
            }
        )
    return {
        "question_id": detail.get("question_id"),
        "method": detail.get("method"),
        "query_type": detail.get("query_type") or question.get("query_type"),
        "question": detail.get("question") or question.get("question"),
        "picker": "v5_scoped_llm_evidence_harness",
        "selection_mode": "v5_scoped_llm_evidence_harness",
        "model": model,
        "clauses": clauses,
        "selected_evidence": all_selected,
        "selected_evidence_count": len(all_selected),
        "harness": {
            "invalid_chunk_quotes": invalid,
            "rejected_unmatched_quotes": rejected,
            "raw_answer": raw_answer,
            "parsed": parsed,
            "usage": usage,
            "latency_ms": latency_ms,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Use V5-style scoped chunks, then let an LLM select exact evidence quotes under a verifier harness.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="research_graph_deeper_role_read")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=config_value("MODEL") or "gpt-4.1-mini")
    parser.add_argument("--base-url", type=str, default=config_value("BASE_URL") or "https://api.openai.com/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--chunks-per-clause", type=int, default=8)
    parser.add_argument("--max-chunk-words", type=int, default=260)
    parser.add_argument("--sentences-per-chunk", type=int, default=8)
    parser.add_argument("--max-sentence-words", type=int, default=95)
    parser.add_argument("--target-sentences-per-clause", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=1200)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--question-ids", type=str, default="")
    parser.add_argument("--cache-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or src/local_provider_config.py API_KEY.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_path or args.out_dir / "v5_scoped_llm_evidence_cache.json"
    cache = load_cache(cache_path)
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    details = read_jsonl(args.retrieved_contexts)
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    if methods:
        details = [row for row in details if str(row.get("method")) in methods]
    question_ids = {item.strip() for item in args.question_ids.split(",") if item.strip()}
    if question_ids:
        details = [row for row in details if str(row.get("question_id")) in question_ids]
    if args.limit > 0:
        details = details[: args.limit]

    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    chunk_texts, chunk_meta = chunk_meta_maps(chunks)
    wire_api = effective_wire_api(args.model, args.wire_api)
    outputs: list[dict[str, Any]] = []
    run_meta: list[dict[str, Any]] = []
    for index, detail in enumerate(details, start=1):
        qid = str(detail.get("question_id") or "")
        question = questions.get(qid, {})
        packs, scoped_context = build_scoped_pack(
            detail=detail,
            question=question,
            chunk_texts=chunk_texts,
            chunk_meta=chunk_meta,
            chunks_per_clause=max(1, args.chunks_per_clause),
            max_chunk_words=max(80, args.max_chunk_words),
            sentences_per_chunk=max(1, args.sentences_per_chunk),
            max_sentence_words=max(20, args.max_sentence_words),
        )
        prompt = f"""Question ID: {qid}

Question:
{detail.get('question') or question.get('question')}

Select up to {max(1, args.target_sentences_per_clause)} useful sentence_id values for each clause. If there are multiple plausible sentences, include them instead of choosing only one.

Scoped chunk pack:
{scoped_context}

Return JSON now."""
        key = cache_key(args.model, qid, prompt, wire_api)
        if key in cache:
            raw_answer = str(cache[key].get("raw_answer") or "")
            usage = cache[key].get("usage") or {}
            latency_ms = int(cache[key].get("latency_ms") or 0)
            cache_hit = True
        else:
            if wire_api == "responses":
                raw_answer, usage, latency_ms = call_responses(
                    model=args.model,
                    base_url=args.base_url,
                    api_key=api_key,
                    prompt=prompt,
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
            else:
                raw_answer, usage, latency_ms = call_chat(
                    model=args.model,
                    base_url=args.base_url,
                    api_key=api_key,
                    prompt=prompt,
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
            cache[key] = {
                "raw_answer": raw_answer,
                "usage": usage,
                "latency_ms": latency_ms,
                "model": args.model,
                "wire_api": wire_api,
                "question_id": qid,
            }
            save_cache(cache_path, cache)
            cache_hit = False
        try:
            parsed = extract_raw_json(raw_answer)
            if not isinstance(parsed, dict):
                parsed = {}
        except Exception:
            parsed = {}
        selected_by_clause = normalize_selected_items(parsed)
        row = build_evidence_row(
            detail=detail,
            question=question,
            packs=packs,
            selected_by_clause=selected_by_clause,
            raw_answer=raw_answer,
            parsed=parsed,
            usage=usage,
            latency_ms=latency_ms,
            model=args.model,
        )
        outputs.append(row)
        run_meta.append(
            {
                "index": index,
                "question_id": qid,
                "selected_evidence_count": row.get("selected_evidence_count"),
                "invalid_chunk_quotes": (row.get("harness") or {}).get("invalid_chunk_quotes"),
                "rejected_unmatched_quotes": (row.get("harness") or {}).get("rejected_unmatched_quotes"),
                "latency_ms": latency_ms,
                "cache_hit": cache_hit,
            }
        )
        print(json.dumps(run_meta[-1], ensure_ascii=False))

    out = args.out_dir / "selected_evidence.jsonl"
    write_jsonl(out, outputs)
    write_jsonl(args.out_dir / "run_meta.jsonl", run_meta)
    summary = {
        "rows": len(outputs),
        "model": args.model,
        "wire_api": wire_api,
        "chunks_per_clause": args.chunks_per_clause,
        "max_chunk_words": args.max_chunk_words,
        "sentences_per_chunk": args.sentences_per_chunk,
        "max_sentence_words": args.max_sentence_words,
        "target_sentences_per_clause": args.target_sentences_per_clause,
        "selected_evidence": sum(int(row.get("selected_evidence_count") or 0) for row in outputs),
        "avg_selected_evidence": (
            sum(int(row.get("selected_evidence_count") or 0) for row in outputs) / len(outputs)
            if outputs
            else 0.0
        ),
        "invalid_chunk_quotes": sum(int((row.get("harness") or {}).get("invalid_chunk_quotes") or 0) for row in outputs),
        "rejected_unmatched_quotes": sum(int((row.get("harness") or {}).get("rejected_unmatched_quotes") or 0) for row in outputs),
        "output": str(out),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
