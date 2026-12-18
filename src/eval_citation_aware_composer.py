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

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .chunking import tokenize
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .eval_structured_answer_generation import extract_json, load_cache, save_cache
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_structured_answer_generation import extract_json, load_cache, save_cache


SYSTEM_PROMPT = """You are a citation-aware research answer composer.

Use only the provided citation pack. Return strict JSON only:

{
  "answer": "concise answer",
  "claims": [
    {
      "claim": "one atomic claim supported by cited evidence",
      "citation_ids": ["C1"]
    }
  ]
}

Rules:
- Cite only citation_ids that appear in the citation pack.
- Every claim must include one or more citation_ids.
- Each claim should normally include 2-4 citation_ids when multiple relevant citations are available for that clause.
- Do not copy citation quotes unless needed; use them only as evidence.
- Prefer covering each question clause with at least one claim.
- For comparison questions, produce one claim per compared clause/paper when evidence is available.
- Prefer citations whose joint_verifier_verdict label is "match".
- Reject or avoid citations whose doc_target_verdict or section_role_verdict is "reject" or "mismatch" when any non-rejected alternative exists.
- If the question contains a target path/title cue, the cited quote must come from that target document, not merely a related paper.
- If the citation pack is insufficient, return {"answer":"Insufficient evidence","claims":[]}.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def cache_key(model: str, question: str, context: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "question": question,
                "context": sha256_text(context),
                "system_prompt": sha256_text(SYSTEM_PROMPT),
            },
            sort_keys=True,
        )
    )


def selected_for_clause(clause: dict[str, Any], max_quotes_per_clause: int) -> list[dict[str, Any]]:
    evidence = [item for item in clause.get("selected_evidence") or [] if str(item.get("quote") or "").strip()]
    if any(item.get("packing_rank") is not None for item in evidence):
        evidence.sort(key=lambda item: int(item.get("packing_rank") or 10**6))
    else:
        evidence.sort(
            key=lambda item: (
                float(item.get("score") or 0.0),
                -int(item.get("retrieval_rank") or 10**6),
            ),
            reverse=True,
        )
    return evidence[: max(1, max_quotes_per_clause)]


def build_citation_pack(evidence_row: dict[str, Any], max_quotes_per_clause: int) -> tuple[str, dict[str, dict[str, Any]]]:
    citation_map: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    counter = 1
    for clause in evidence_row.get("clauses") or []:
        clause_id = str(clause.get("clause_id") or f"clause_{counter}")
        clause_text = str(clause.get("clause") or "")
        role = str(clause.get("section_role") or "")
        lines.append(f"[{clause_id} role={role}]")
        lines.append(f"Clause: {clause_text}")
        for item in selected_for_clause(clause, max_quotes_per_clause=max_quotes_per_clause):
            citation_id = f"C{counter}"
            counter += 1
            quote = str(item.get("quote") or "").strip()
            citation = {
                "citation_id": citation_id,
                "evidence_id": item.get("evidence_id"),
                "clause_id": item.get("clause_id"),
                "doc_id": item.get("doc_id"),
                "chunk_id": item.get("chunk_id"),
                "section_id": item.get("section_id"),
                "path": item.get("path"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
                "display_section_role": item.get("display_section_role"),
                "display_section_title": item.get("display_section_title"),
                "display_page": item.get("display_page"),
                "display_locator": item.get("display_locator"),
                "locator_confidence": item.get("locator_confidence"),
                "section_metadata_reasons": item.get("section_metadata_reasons"),
                "is_title_or_abstract_like": item.get("is_title_or_abstract_like"),
                "is_caption_like": item.get("is_caption_like"),
                "section_role_verdict": item.get("section_role_verdict"),
                "doc_target_verdict": item.get("doc_target_verdict"),
                "joint_verifier_verdict": item.get("joint_verifier_verdict"),
                "pre_section_role_score": item.get("pre_section_role_score"),
                "pre_joint_verifier_score": item.get("pre_joint_verifier_score"),
                "score": item.get("score"),
                "retrieval_rank": item.get("retrieval_rank"),
                "section_role": item.get("section_role"),
                "quote": quote,
            }
            citation_map[citation_id] = citation
            lines.append(
                f"[{citation_id} evidence_id={citation['evidence_id']} doc_id={citation['doc_id']} "
                f"chunk_id={citation['chunk_id']} section_id={citation.get('section_id')} page={citation['page_start']} "
                f"display_role={citation.get('display_section_role')} locator={citation.get('display_locator')} "
                f"section_role_verdict={citation.get('section_role_verdict')} "
                f"doc_target_verdict={citation.get('doc_target_verdict')} "
                f"joint_verifier_verdict={citation.get('joint_verifier_verdict')} "
                f"score={citation['score']}]\n{quote}"
            )
        lines.append("")
    return "\n".join(lines).strip(), citation_map


def chat_json(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    user_prompt = f"""Question:
{question}

Citation pack:
{context}

Return JSON:"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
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
    with request.urlopen(req, timeout=240) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return response["choices"][0]["message"].get("content", ""), response.get("usage") or {}, elapsed_ms


def extract_response_text(response: dict[str, Any]) -> str:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    parts: list[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if not isinstance(content, dict):
                continue
            if content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "\n".join(parts).strip()


def responses_json(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    max_output_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    user_prompt = f"""Question:
{question}

Citation pack:
{context}

Return JSON:"""
    payload = {
        "model": model,
        "instructions": SYSTEM_PROMPT,
        "input": user_prompt,
        "max_output_tokens": max_output_tokens,
    }
    req = request.Request(
        base_url.rstrip("/") + "/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=240) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return extract_response_text(response), response.get("usage") or {}, elapsed_ms


def effective_wire_api(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if model.lower().startswith("gpt-5"):
        return "responses"
    return "chat"


def normalize_citation_ids(value: Any) -> list[str]:
    ids: list[str] = []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ids
    for item in value:
        match = re.search(r"C\d+", str(item))
        if match:
            ids.append(match.group(0))
    seen: set[str] = set()
    output: list[str] = []
    for citation_id in ids:
        if citation_id not in seen:
            seen.add(citation_id)
            output.append(citation_id)
    return output


def attach_quotes(parsed: dict[str, Any], citation_map: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    claims: list[dict[str, Any]] = []
    invalid_ids: list[str] = []
    for claim in parsed.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        citation_ids = normalize_citation_ids(claim.get("citation_ids") or claim.get("citations") or claim.get("source_ids"))
        valid = [citation_id for citation_id in citation_ids if citation_id in citation_map]
        invalid_ids.extend([citation_id for citation_id in citation_ids if citation_id not in citation_map])
        if not valid:
            continue
        citations = [citation_map[citation_id] for citation_id in valid]
        claims.append(
            {
                "claim": " ".join(str(claim.get("claim") or "").split()),
                "citation_ids": valid,
                "source_quotes": [citation["quote"] for citation in citations],
                "deterministic_citations": [
                    {key: value for key, value in citation.items() if key != "quote"} for citation in citations
                ],
            }
        )
    return claims, invalid_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose answers from selected evidence using citation IDs.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--max-quotes-per-clause", type=int, default=5)
    parser.add_argument("--max-output-tokens", type=int, default=700)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {str(row.get("id")): row for row in read_jsonl(args.questions)}
    rows = read_jsonl(args.selected_evidence)
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    if methods:
        rows = [row for row in rows if str(row.get("method")) in methods]
    if args.limit is not None:
        rows = rows[: args.limit]

    model = args.model or os.environ.get("ANSWER_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    base_url = args.base_url or os.environ.get("ANSWER_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    wire_api = effective_wire_api(model, args.wire_api)
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = load_cache(args.out_dir / "composer_cache.json")
    outputs: list[dict[str, Any]] = []
    for row in rows:
        question_id = str(row.get("question_id"))
        question_row = questions.get(question_id, {})
        question = str(row.get("question") or question_row.get("question") or "")
        context, citation_map = build_citation_pack(row, max_quotes_per_clause=args.max_quotes_per_clause)
        key = sha256_text(json.dumps({"wire_api": wire_api, "base": cache_key(model, question, context)}, sort_keys=True))
        if key in cache:
            raw_answer = str(cache[key].get("raw_answer") or "")
            usage = cache[key].get("usage") or {}
            latency_ms = int(cache[key].get("latency_ms") or 0)
            cache_hit = True
        else:
            if wire_api == "responses":
                raw_answer, usage, latency_ms = responses_json(
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    question=question,
                    context=context,
                    max_output_tokens=args.max_output_tokens,
                )
            else:
                raw_answer, usage, latency_ms = chat_json(
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    question=question,
                    context=context,
                    max_output_tokens=args.max_output_tokens,
                )
            cache[key] = {"raw_answer": raw_answer, "usage": usage, "latency_ms": latency_ms}
            save_cache(args.out_dir / "composer_cache.json", cache)
            cache_hit = False
        parsed = extract_json(raw_answer)
        claims, invalid_ids = attach_quotes(parsed, citation_map)
        answer = str(parsed.get("answer") or "").strip()
        if not claims:
            answer = "Insufficient evidence"
        outputs.append(
            {
                "question_id": question_id,
                "method": row.get("method"),
                "query_type": row.get("query_type") or question_row.get("query_type"),
                "context_source": "citation_pack",
                "composer": "citation_aware_composer_v1",
                "question": question,
                "answer": answer,
                "claims": claims,
                "source_quotes": [
                    quote
                    for claim in claims
                    for quote in (claim.get("source_quotes") or [])
                    if isinstance(quote, str)
                ],
                "context": context,
                "context_tokens": len(tokenize(context)),
                "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                "latency_ms": latency_ms,
                "model": model,
                "wire_api": wire_api,
                "cache_hit": cache_hit,
                "citation_count": len(citation_map),
                "invalid_citation_ids": invalid_ids,
                "raw_answer": raw_answer,
            }
        )

    write_jsonl(args.out_dir / "structured_answers.jsonl", outputs)
    summary = {
        "rows": len(outputs),
        "methods": sorted({str(row.get("method")) for row in outputs}),
        "avg_context_tokens": sum(int(row.get("context_tokens") or 0) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "invalid_citation_ids": sum(len(row.get("invalid_citation_ids") or []) for row in outputs),
    }
    (args.out_dir / "structured_answer_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
