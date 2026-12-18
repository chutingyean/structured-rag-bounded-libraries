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
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .eval_structured_answer_generation import extract_json, load_cache, save_cache
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_structured_answer_generation import extract_json, load_cache, save_cache


SYSTEM_PROMPT = """You are a strict claim support verifier and repairer.

You receive a research question, one generated claim, and the exact citation quotes attached to that claim.

Return strict JSON only:
{
  "action": "keep|rewrite|reject",
  "supported": true,
  "final_claim": "atomic claim directly supported by the selected citation quotes",
  "citation_ids": ["C1"],
  "confidence": 0.0,
  "rationale": "brief reason"
}

Rules:
- Use only the provided citation quotes.
- keep: the original claim is fully supported by the cited quotes.
- rewrite: the original claim is too broad, but a narrower claim is directly supported by one or more quotes.
- reject: no useful claim can be directly supported.
- final_claim must be narrow and factual; it must not add interpretation absent from the quotes.
- citation_ids must be selected from the provided citation IDs only.
- Be conservative. Topical relevance is not enough for support.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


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


def cache_key(model: str, question: str, claim: dict[str, Any], wire_api: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "wire_api": wire_api,
                "system": sha256_text(SYSTEM_PROMPT),
                "question": question,
                "claim": claim.get("claim"),
                "citation_ids": claim.get("citation_ids"),
                "quotes": claim.get("source_quotes"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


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


def citation_map_from_claim(claim: dict[str, Any]) -> dict[str, dict[str, Any]]:
    citations = claim.get("deterministic_citations") or []
    quotes = claim.get("source_quotes") or []
    output: dict[str, dict[str, Any]] = {}
    for index, citation in enumerate(citations):
        if not isinstance(citation, dict):
            continue
        citation_id = str(citation.get("citation_id") or f"C{index + 1}")
        quote = str(quotes[index] if index < len(quotes) else "")
        output[citation_id] = {**citation, "citation_id": citation_id, "quote": quote}
    if not output:
        for index, quote in enumerate(quotes):
            citation_id = f"C{index + 1}"
            output[citation_id] = {"citation_id": citation_id, "quote": str(quote)}
    return output


def verifier_prompt(question: str, claim: dict[str, Any], citations: dict[str, dict[str, Any]]) -> str:
    citation_lines: list[str] = []
    for citation_id, citation in citations.items():
        citation_lines.append(
            f"[{citation_id} doc_id={citation.get('doc_id')} chunk_id={citation.get('chunk_id')} "
            f"path={citation.get('path')} page={citation.get('page_start')} "
            f"display_role={citation.get('display_section_role')} locator={citation.get('display_locator')}]\n"
            f"{citation.get('quote') or ''}"
        )
    return f"""Question:
{question}

Original claim:
{claim.get('claim') or ''}

Citation quotes:
{chr(10).join(citation_lines)}

Return JSON:"""


def call_chat(
    model: str,
    base_url: str,
    api_key: str,
    prompt: str,
    timeout: int,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    text = response["choices"][0]["message"].get("content", "")
    return normalize_decision(extract_json(text)), {
        "provider": "chat",
        "usage": response.get("usage") or {},
        "latency_ms": elapsed_ms,
        "raw_answer": text,
    }


def call_responses(
    model: str,
    base_url: str,
    api_key: str,
    prompt: str,
    timeout: int,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    text = extract_response_text(response)
    return normalize_decision(extract_json(text)), {
        "provider": "responses",
        "usage": response.get("usage") or {},
        "latency_ms": elapsed_ms,
        "raw_answer": text,
        "response_status": response.get("status"),
    }


def normalize_decision(payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action") or "").strip().lower()
    if action not in {"keep", "rewrite", "reject"}:
        supported = bool(payload.get("supported"))
        action = "keep" if supported else "reject"
    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "action": action,
        "supported": action == "keep" or bool(payload.get("supported")),
        "final_claim": " ".join(str(payload.get("final_claim") or payload.get("claim") or "").split())[:1000],
        "citation_ids": normalize_citation_ids(payload.get("citation_ids") or payload.get("citations")),
        "confidence": confidence,
        "rationale": " ".join(str(payload.get("rationale") or payload.get("reason") or "").split())[:600],
    }


def effective_wire_api(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    if model.lower().startswith("gpt-5"):
        return "responses"
    return "chat"


def verify_claim(
    question: str,
    claim: dict[str, Any],
    model: str,
    base_url: str,
    api_key: str,
    wire_api: str,
    cache: dict[str, Any],
    timeout: int,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    key = cache_key(model, question, claim, wire_api)
    if key in cache:
        return cache[key]["decision"], cache[key]["meta"], True
    citations = citation_map_from_claim(claim)
    prompt = verifier_prompt(question, claim, citations)
    if wire_api == "responses":
        decision, meta = call_responses(model, base_url, api_key, prompt, timeout, max_output_tokens)
    else:
        decision, meta = call_chat(model, base_url, api_key, prompt, timeout, max_output_tokens)
    cache[key] = {"decision": decision, "meta": meta}
    return decision, meta, False


def build_final_claim(
    original_claim: dict[str, Any],
    decision: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any] | None:
    citations = citation_map_from_claim(original_claim)
    selected_ids = [citation_id for citation_id in decision.get("citation_ids") or [] if citation_id in citations]
    if not selected_ids and decision.get("action") in {"keep", "rewrite"}:
        selected_ids = list(citations)[:1]
    if decision.get("action") == "reject" or not selected_ids:
        return None
    final_claim = str(decision.get("final_claim") or "").strip()
    if not final_claim:
        final_claim = str(original_claim.get("claim") or "").strip()
    selected = [citations[citation_id] for citation_id in selected_ids]
    return {
        "claim": final_claim,
        "citation_ids": selected_ids,
        "source_quotes": [str(item.get("quote") or "") for item in selected],
        "deterministic_citations": [
            {key: value for key, value in item.items() if key != "quote"} for item in selected
        ],
        "claim_guard": {
            "original_claim": original_claim.get("claim"),
            "action": decision.get("action"),
            "supported": decision.get("supported"),
            "confidence": decision.get("confidence"),
            "rationale": decision.get("rationale"),
            "verifier_model": row.get("verifier_model"),
        },
    }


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
                    "selected_display_role": "; ".join(str(citation.get("display_section_role") or "") for citation in citations),
                    "selected_display_locator": "; ".join(str(citation.get("display_locator") or "") for citation in citations),
                    "selected_locator_confidence": "; ".join(str(citation.get("locator_confidence") or "") for citation in citations),
                    "automated_source_span_supported_any_group": "",
                    "automated_silver_sentence_supported_any_group": "",
                }
            )
    return outputs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "question_id", "method", "query_type", "claim_index", "question", "claim", "source_quote",
        "selected_path", "selected_page", "selected_display_role", "selected_display_locator",
        "selected_locator_confidence", "automated_source_span_supported_any_group",
        "automated_silver_sentence_supported_any_group",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify, rewrite, or reject citation-ID constrained claims.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-output-tokens", type=int, default=450)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.answers)
    if args.limit is not None:
        rows = rows[: args.limit]
    model = args.model or os.environ.get("VERIFY_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    base_url = args.base_url or os.environ.get("VERIFY_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")
    wire_api = effective_wire_api(model, args.wire_api)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "claim_guard_cache.json"
    cache = load_cache(cache_path)

    outputs: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for row in rows:
        final_claims: list[dict[str, Any]] = []
        for claim_index, claim in enumerate(row.get("claims") or [], start=1):
            if not isinstance(claim, dict):
                continue
            decision, meta, cache_hit = verify_claim(
                question=str(row.get("question") or ""),
                claim=claim,
                model=model,
                base_url=base_url,
                api_key=api_key,
                wire_api=wire_api,
                cache=cache,
                timeout=args.timeout,
                max_output_tokens=args.max_output_tokens,
            )
            save_cache(cache_path, cache)
            decision_row = {
                "question_id": row.get("question_id"),
                "method": row.get("method"),
                "claim_index": claim_index,
                "original_claim": claim.get("claim"),
                "decision": decision,
                "meta": {key: value for key, value in meta.items() if key != "raw_answer"},
                "cache_hit": cache_hit,
            }
            decisions.append(decision_row)
            final_claim = build_final_claim(
                original_claim=claim,
                decision=decision,
                row={"verifier_model": model},
            )
            if final_claim is not None:
                final_claims.append(final_claim)

        output = {
            **row,
            "composer": str(row.get("composer") or "") + "+claim_guard_v1",
            "claim_guard_model": model,
            "claim_guard_wire_api": wire_api,
            "original_claim_count": len(row.get("claims") or []),
            "claims": final_claims,
            "answer": " ".join(str(claim.get("claim") or "") for claim in final_claims) if final_claims else "Insufficient evidence",
            "source_quotes": [
                quote
                for claim in final_claims
                for quote in (claim.get("source_quotes") or [])
                if isinstance(quote, str)
            ],
            "claim_guard_kept": sum(1 for claim in final_claims if claim.get("claim_guard", {}).get("action") == "keep"),
            "claim_guard_rewritten": sum(1 for claim in final_claims if claim.get("claim_guard", {}).get("action") == "rewrite"),
            "claim_guard_rejected": max(0, len(row.get("claims") or []) - len(final_claims)),
        }
        outputs.append(output)

    write_jsonl(args.out_dir / "structured_answers.claim_guarded.jsonl", outputs)
    write_jsonl(args.out_dir / "claim_guard_decisions.jsonl", decisions)
    audit_csv = args.out_dir / "claim_guarded_audit_scaffold.csv"
    write_csv(audit_csv, audit_rows_from_answers(outputs))

    original_claims = sum(int(row.get("original_claim_count") or 0) for row in outputs)
    final_claims_n = sum(len(row.get("claims") or []) for row in outputs)
    summary = {
        "rows": len(outputs),
        "model": model,
        "wire_api": wire_api,
        "original_claims": original_claims,
        "final_claims": final_claims_n,
        "kept": sum(int(row.get("claim_guard_kept") or 0) for row in outputs),
        "rewritten": sum(int(row.get("claim_guard_rewritten") or 0) for row in outputs),
        "rejected": original_claims - final_claims_n,
        "avg_final_claims": final_claims_n / len(outputs) if outputs else 0.0,
        "avg_quotes": sum(len(row.get("source_quotes") or []) for row in outputs) / len(outputs) if outputs else 0.0,
        "audit_csv": str(audit_csv),
    }
    (args.out_dir / "claim_guard_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
