from __future__ import annotations

import argparse
import csv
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
    from .eval_citation_aware_composer import build_citation_pack, extract_response_text
    from .eval_structured_answer_generation import extract_json, load_cache, save_cache
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_citation_aware_composer import build_citation_pack, extract_response_text
    from eval_structured_answer_generation import extract_json, load_cache, save_cache


SYSTEM_PROMPT = """You are a coverage-preserving citation claim composer for a research QA benchmark.

You receive a question and a citation pack. Each citation has an ID and an exact quote.

Return strict JSON only:
{
  "answer": "concise answer synthesized only from accepted claims",
  "claims": [
    {
      "claim": "one narrow atomic claim directly supported by the cited quote",
      "citation_ids": ["C1"]
    }
  ],
  "rejected_citation_ids": ["C2"]
}

Rules:
- Use only citation IDs that appear in the citation pack.
- Prefer one narrow claim per useful citation, so evidence coverage is preserved.
- A claim must be fully supported by the cited quote, not merely topically related.
- If a citation is only a title, author list, caption, bibliography, table heading, or unrelated background, reject it.
- If the question asks for method/results/introduction/conclusion evidence, reject citations that clearly do not match the requested role.
- Prefer citations whose joint_verifier_verdict label is "match".
- Reject or avoid citations whose doc_target_verdict or section_role_verdict is "reject" or "mismatch" when any non-rejected alternative exists.
- If the question contains a target path/title cue, the cited quote must come from that target document, not merely a related paper.
- Keep claims short, factual, and close to the quote.
- Do not invent details absent from the quote.
- If no citation is useful, return {"answer":"Insufficient evidence","claims":[],"rejected_citation_ids":[...]}.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def cache_key(model: str, question: str, context: str, wire_api: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "wire_api": wire_api,
                "system": sha256_text(SYSTEM_PROMPT),
                "question": question,
                "context": sha256_text(context),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def effective_wire_api(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if model.lower().startswith("gpt-5"):
        return "responses"
    return "chat"


def chat_json(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    timeout: int,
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
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return response["choices"][0]["message"].get("content", ""), response.get("usage") or {}, elapsed_ms


def responses_json(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    timeout: int,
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
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return extract_response_text(response), response.get("usage") or {}, elapsed_ms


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
    output: list[str] = []
    seen: set[str] = set()
    for citation_id in ids:
        if citation_id not in seen:
            seen.add(citation_id)
            output.append(citation_id)
    return output


def attach_claims(parsed: dict[str, Any], citation_map: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    claims: list[dict[str, Any]] = []
    invalid_ids: list[str] = []
    used_ids: set[str] = set()
    for claim in parsed.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        citation_ids = normalize_citation_ids(claim.get("citation_ids") or claim.get("citations"))
        valid = [citation_id for citation_id in citation_ids if citation_id in citation_map]
        invalid_ids.extend([citation_id for citation_id in citation_ids if citation_id not in citation_map])
        if not valid:
            continue
        used_ids.update(valid)
        citations = [citation_map[citation_id] for citation_id in valid]
        claims.append(
            {
                "claim": " ".join(str(claim.get("claim") or "").split()),
                "citation_ids": valid,
                "source_quotes": [str(citation.get("quote") or "") for citation in citations],
                "deterministic_citations": [
                    {key: value for key, value in citation.items() if key != "quote"} for citation in citations
                ],
            }
        )
    rejected = normalize_citation_ids(parsed.get("rejected_citation_ids") or parsed.get("rejected") or [])
    rejected = [citation_id for citation_id in rejected if citation_id in citation_map]
    omitted = [citation_id for citation_id in citation_map if citation_id not in used_ids and citation_id not in rejected]
    return claims, invalid_ids, rejected + omitted


def audit_rows_from_answers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        for index, claim in enumerate(row.get("claims") or [], start=1):
            citations = claim.get("deterministic_citations") or []
            quotes = [str(quote) for quote in claim.get("source_quotes") or []]
            outputs.append(
                {
                    "question_id": row.get("question_id"),
                    "method": row.get("method"),
                    "query_type": row.get("query_type"),
                    "claim_index": index,
                    "question": row.get("question"),
                    "claim": claim.get("claim"),
                    "source_quote": "\n".join(
                        f"[{claim.get('citation_ids', [f'C{i+1}'])[i] if i < len(claim.get('citation_ids', [])) else f'C{i+1}'}] {quote}"
                        for i, quote in enumerate(quotes)
                    ),
                    "selected_path": "; ".join(str(citation.get("path") or "") for citation in citations),
                    "selected_page": "; ".join(str(citation.get("page_start") or "") for citation in citations),
                    "automated_source_span_supported_any_group": "",
                    "automated_silver_sentence_supported_any_group": "",
                }
            )
    return outputs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "question_id", "method", "query_type", "claim_index", "question", "claim", "source_quote",
        "selected_path", "selected_page", "automated_source_span_supported_any_group",
        "automated_silver_sentence_supported_any_group",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build coverage-preserving citation-ID claims from selected evidence.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--max-quotes-per-clause", type=int, default=5)
    parser.add_argument("--max-output-tokens", type=int, default=1400)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--limit", type=int, default=None)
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
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")
    wire_api = effective_wire_api(model, args.wire_api)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "coverage_claim_cache.json"
    cache = load_cache(cache_path)

    outputs: list[dict[str, Any]] = []
    for row in rows:
        question_id = str(row.get("question_id"))
        question_row = questions.get(question_id, {})
        question = str(row.get("question") or question_row.get("question") or "")
        context, citation_map = build_citation_pack(row, max_quotes_per_clause=args.max_quotes_per_clause)
        key = cache_key(model, question, context, wire_api)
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
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
            else:
                raw_answer, usage, latency_ms = chat_json(
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    question=question,
                    context=context,
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
            cache[key] = {"raw_answer": raw_answer, "usage": usage, "latency_ms": latency_ms}
            save_cache(cache_path, cache)
            cache_hit = False
        parsed = extract_json(raw_answer)
        claims, invalid_ids, rejected_ids = attach_claims(parsed, citation_map)
        answer = str(parsed.get("answer") or "").strip()
        if not claims:
            answer = "Insufficient evidence"
        outputs.append(
            {
                "question_id": question_id,
                "method": row.get("method"),
                "query_type": row.get("query_type") or question_row.get("query_type"),
                "context_source": "coverage_preserving_citation_pack",
                "composer": "coverage_preserving_claims_v1",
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
                "accepted_citation_count": sum(len(claim.get("citation_ids") or []) for claim in claims),
                "rejected_citation_ids": rejected_ids,
                "invalid_citation_ids": invalid_ids,
                "raw_answer": raw_answer,
            }
        )

    answers_path = args.out_dir / "structured_answers.coverage_preserving.jsonl"
    write_jsonl(answers_path, outputs)
    audit_csv = args.out_dir / "coverage_preserving_audit_scaffold.csv"
    write_csv(audit_csv, audit_rows_from_answers(outputs))
    summary = {
        "rows": len(outputs),
        "methods": sorted({str(row.get("method")) for row in outputs}),
        "model": model,
        "wire_api": wire_api,
        "avg_context_tokens": sum(int(row.get("context_tokens") or 0) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_citations_available": sum(int(row.get("citation_count") or 0) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_citations_accepted": sum(int(row.get("accepted_citation_count") or 0) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_claims": sum(len(row.get("claims") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "invalid_citation_ids": sum(len(row.get("invalid_citation_ids") or []) for row in outputs),
        "answers": str(answers_path),
        "audit_csv": str(audit_csv),
    }
    (args.out_dir / "coverage_preserving_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
