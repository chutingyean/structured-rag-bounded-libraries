from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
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
    from .evidence_picker_v1 import body_role_hard_reject, looks_like_caption, looks_like_title_or_abstract, page_number
    from .retrievers.semble_search import infer_section_role
    from .retrievers.tree_routed import normalize_source
    from .verify_rewrite_citation_claims import (
        audit_rows_from_answers,
        build_final_claim,
        citation_map_from_claim,
        effective_wire_api,
        normalize_citation_ids,
        verify_claim,
        write_csv,
    )
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from eval_structured_answer_generation import extract_json, load_cache, save_cache
    from evidence_picker_v1 import body_role_hard_reject, looks_like_caption, looks_like_title_or_abstract, page_number
    from retrievers.semble_search import infer_section_role
    from retrievers.tree_routed import normalize_source
    from verify_rewrite_citation_claims import (
        audit_rows_from_answers,
        build_final_claim,
        citation_map_from_claim,
        effective_wire_api,
        normalize_citation_ids,
        verify_claim,
        write_csv,
    )


SYSTEM_PROMPT = """You are a section-role repair composer for a research QA system.

You receive a question, one answer claim that failed section-role audit, and a small replacement citation pack.

Return strict JSON only:
{
  "action": "replace|reject",
  "claim": "one atomic factual claim supported by the replacement citation",
  "citation_ids": ["C1"],
  "confidence": 0.0,
  "rationale": "brief reason"
}

Rules:
- Use only the provided replacement citation quotes.
- Cite only citation_ids that appear in the replacement citation pack.
- The new claim must answer the same clause as the failed claim.
- The new claim must match the requested section role, such as introduction/background, method/approach, results/evaluation, or conclusion/limitations.
- If the question asks for paper-body evidence, avoid title, author, abstract, contribution-summary, figure/table-caption, or front-page-only evidence.
- If no replacement citation directly supports a section-correct claim, return {"action":"reject","claim":"","citation_ids":[]}.
- Be conservative. Topical relevance is not enough.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def parse_bool(value: Any) -> bool | None:
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return None


def read_audit_flags(
    path: Path,
    include_quote_mismatch: bool,
    include_claim_mismatch: bool,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    flagged: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                claim_index = int(row.get("claim_index") or 0)
            except ValueError:
                continue
            role_match = parse_bool(row.get("audit_section_role_match_majority"))
            quote_relevant = parse_bool(row.get("audit_quote_relevant_majority"))
            claim_supported = parse_bool(row.get("audit_claim_supported_majority"))
            should_repair = role_match is False
            if include_quote_mismatch:
                should_repair = should_repair or quote_relevant is False
            if include_claim_mismatch:
                should_repair = should_repair or claim_supported is False
            if not should_repair:
                continue
            key = (str(row.get("question_id") or ""), str(row.get("method") or ""), claim_index)
            flagged[key] = row
    return flagged


def selected_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(row.get("question_id") or ""), str(row.get("method") or "")): row for row in rows}


def claim_clause_ids(claim: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for citation in claim.get("deterministic_citations") or []:
        clause_id = str(citation.get("clause_id") or "")
        if clause_id and clause_id not in ids:
            ids.append(clause_id)
    return ids


def claim_doc_ids(claim: dict[str, Any]) -> set[str]:
    return {
        str(citation.get("doc_id") or "")
        for citation in claim.get("deterministic_citations") or []
        if citation.get("doc_id")
    }


def role_from_claim_or_clause(claim: dict[str, Any], clause: dict[str, Any]) -> str:
    for citation in claim.get("deterministic_citations") or []:
        role = infer_section_role(str(citation.get("section_role") or ""))
        if role:
            return role
    return infer_section_role(str(clause.get("section_role") or "")) or str(clause.get("section_role") or "")


def candidate_role_filter(spec: dict[str, Any], candidate: dict[str, Any]) -> bool:
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    page = page_number(candidate.get("page_start"))
    quote = str(candidate.get("quote") or "")
    display_role = str(candidate.get("display_section_role") or "")
    if bool(candidate.get("is_caption_like")):
        return False
    if display_role == "abstract" and role in {"method", "results", "conclusion"}:
        return False
    if bool(candidate.get("is_title_or_abstract_like")) and role in {"method", "results", "conclusion"}:
        return False
    if body_role_hard_reject(spec, candidate):
        return False
    if looks_like_caption(quote):
        return False
    if role in {"method", "results", "conclusion"} and page is not None and page <= 2:
        return False
    if role == "introduction" and page is not None and page <= 1 and looks_like_title_or_abstract(quote, page):
        return False
    if role == "introduction" and page is not None and page <= 2:
        lowered = normalize_source(quote)
        if "introduction" not in lowered[:350]:
            return False
    return True


def replacement_candidates(
    evidence_row: dict[str, Any],
    claim: dict[str, Any],
    max_candidates: int,
) -> list[dict[str, Any]]:
    original_quotes = {
        normalize_source(str(quote))
        for quote in claim.get("source_quotes") or []
        if str(quote).strip()
    }
    target_clause_ids = set(claim_clause_ids(claim))
    original_docs = claim_doc_ids(claim)
    clauses = evidence_row.get("clauses") or []
    if target_clause_ids:
        clauses = [clause for clause in clauses if str(clause.get("clause_id") or "") in target_clause_ids]
    if not clauses:
        clauses = evidence_row.get("clauses") or []

    candidates: list[dict[str, Any]] = []
    for clause in clauses:
        role = role_from_claim_or_clause(claim, clause)
        spec = {
            "clause": clause.get("clause") or evidence_row.get("question") or "",
            "section_role": role,
        }
        for item in clause.get("selected_evidence") or []:
            quote = str(item.get("quote") or "").strip()
            quote_key = normalize_source(quote)
            if not quote or quote_key in original_quotes:
                continue
            if not candidate_role_filter(spec, item):
                continue
            page = page_number(item.get("page_start"))
            score = float(item.get("score") or 0.0)
            if str(item.get("doc_id") or "") in original_docs:
                score += 0.22
            if page is not None and page >= 3:
                score += 0.10
            if page is not None and page >= 8:
                score += 0.04
            if role in {"method", "results", "conclusion"} and page is not None and page <= 2:
                score -= 0.40
            candidate = {
                **item,
                "repair_clause": clause.get("clause"),
                "repair_section_role": role,
                "repair_score": round(score, 6),
            }
            candidates.append(candidate)

    candidates.sort(
        key=lambda item: (
            float(item.get("repair_score") or 0.0),
            float(item.get("score") or 0.0),
            -int(item.get("retrieval_rank") or 10**6),
        ),
        reverse=True,
    )
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for candidate in candidates:
        key = normalize_source(str(candidate.get("quote") or ""))
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(candidate)
        if len(output) >= max_candidates:
            break
    return output


def citation_pack(candidates: list[dict[str, Any]]) -> tuple[str, dict[str, dict[str, Any]]]:
    citation_map: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    for index, item in enumerate(candidates, start=1):
        citation_id = f"C{index}"
        citation = {
            "citation_id": citation_id,
            "evidence_id": item.get("evidence_id"),
            "clause_id": item.get("clause_id"),
            "doc_id": item.get("doc_id"),
            "chunk_id": item.get("chunk_id"),
            "path": item.get("path"),
            "page_start": item.get("page_start"),
            "page_end": item.get("page_end"),
            "display_section_role": item.get("display_section_role"),
            "display_section_title": item.get("display_section_title"),
            "display_page": item.get("display_page"),
            "display_locator": item.get("display_locator"),
            "locator_confidence": item.get("locator_confidence"),
            "is_title_or_abstract_like": item.get("is_title_or_abstract_like"),
            "is_caption_like": item.get("is_caption_like"),
            "score": item.get("score"),
            "repair_score": item.get("repair_score"),
            "retrieval_rank": item.get("retrieval_rank"),
            "section_role": item.get("section_role") or item.get("repair_section_role"),
            "quote": str(item.get("quote") or "").strip(),
        }
        citation_map[citation_id] = citation
        lines.append(
            f"[{citation_id} role={citation['section_role']} doc_id={citation['doc_id']} "
            f"chunk_id={citation['chunk_id']} page={citation['page_start']} "
            f"display_role={citation.get('display_section_role')} locator={citation.get('display_locator')} "
            f"score={citation['score']}]\n"
            f"{citation['quote']}"
        )
    return "\n\n".join(lines), citation_map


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


def composer_prompt(question: str, claim: dict[str, Any], audit_row: dict[str, Any], context: str) -> str:
    return f"""Question:
{question}

Failed claim:
{claim.get('claim') or ''}

Audit signal:
claim_supported={audit_row.get('audit_claim_supported_majority')}
quote_relevant={audit_row.get('audit_quote_relevant_majority')}
section_role_match={audit_row.get('audit_section_role_match_majority')}
rationales={audit_row.get('audit_rationales') or ''}

Replacement citation pack:
{context}

Return JSON:"""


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


def normalize_repair_payload(payload: dict[str, Any], citation_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    action = str(payload.get("action") or "").strip().lower()
    if action not in {"replace", "reject"}:
        action = "replace" if payload.get("claim") else "reject"
    citation_ids = [citation_id for citation_id in normalize_citation_ids(payload.get("citation_ids")) if citation_id in citation_map]
    if action == "replace" and not citation_ids:
        citation_ids = list(citation_map)[:1]
    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "action": action,
        "claim": " ".join(str(payload.get("claim") or "").split())[:1000],
        "citation_ids": citation_ids,
        "confidence": confidence,
        "rationale": " ".join(str(payload.get("rationale") or payload.get("reason") or "").split())[:600],
    }


def repair_cache_key(model: str, wire_api: str, question: str, claim: dict[str, Any], context: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "wire_api": wire_api,
                "system": sha256_text(SYSTEM_PROMPT),
                "question": question,
                "claim": claim.get("claim"),
                "context": sha256_text(context),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    )


def compose_replacement(
    question: str,
    claim: dict[str, Any],
    audit_row: dict[str, Any],
    citation_context: str,
    citation_map: dict[str, dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    wire_api: str,
    cache: dict[str, Any],
    cache_path: Path,
    timeout: int,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    key = repair_cache_key(model, wire_api, question, claim, citation_context)
    if key in cache:
        payload = normalize_repair_payload(cache[key]["payload"], citation_map)
        return payload, cache[key].get("meta") or {}, True
    prompt = composer_prompt(question, claim, audit_row, citation_context)
    if wire_api == "responses":
        raw_answer, usage, latency_ms = call_responses(model, base_url, api_key, prompt, timeout, max_output_tokens)
    else:
        raw_answer, usage, latency_ms = call_chat(model, base_url, api_key, prompt, timeout, max_output_tokens)
    parsed = extract_json(raw_answer)
    payload = normalize_repair_payload(parsed, citation_map)
    meta = {
        "usage": usage,
        "latency_ms": latency_ms,
        "raw_answer": raw_answer,
    }
    cache[key] = {"payload": payload, "meta": meta}
    save_cache(cache_path, cache)
    return payload, meta, False


def claim_from_repair_payload(payload: dict[str, Any], citation_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if payload.get("action") == "reject" or not payload.get("claim"):
        return None
    selected_ids = [citation_id for citation_id in payload.get("citation_ids") or [] if citation_id in citation_map]
    if not selected_ids:
        return None
    selected = [citation_map[citation_id] for citation_id in selected_ids]
    return {
        "claim": payload["claim"],
        "citation_ids": selected_ids,
        "source_quotes": [str(item.get("quote") or "") for item in selected],
        "deterministic_citations": [
            {key: value for key, value in item.items() if key != "quote"} for item in selected
        ],
    }


def answer_text(claims: list[dict[str, Any]]) -> str:
    if not claims:
        return "Insufficient evidence"
    return " ".join(str(claim.get("claim") or "") for claim in claims if claim.get("claim")).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair audited section-role mismatch claims with replacement citation evidence.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--selected-evidence", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--composer-model", type=str, default=None)
    parser.add_argument("--guard-model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-output-tokens", type=int, default=450)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--include-quote-mismatch", action="store_true")
    parser.add_argument("--include-claim-mismatch", action="store_true")
    parser.add_argument("--keep-unrepaired", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    composer_model = args.composer_model or os.environ.get("ANSWER_MODEL") or config_value("MODEL") or "gpt-5.4"
    guard_model = args.guard_model or os.environ.get("VERIFY_MODEL") or config_value("MODEL") or "gpt-5.5"
    base_url = args.base_url or os.environ.get("ANSWER_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")
    composer_wire = effective_wire_api(composer_model, args.wire_api)
    guard_wire = effective_wire_api(guard_model, args.wire_api)

    answers = read_jsonl(args.answers)
    if args.limit is not None:
        answers = answers[: args.limit]
    evidence_by_key = selected_index(read_jsonl(args.selected_evidence))
    flagged = read_audit_flags(
        args.audit_csv,
        include_quote_mismatch=args.include_quote_mismatch,
        include_claim_mismatch=args.include_claim_mismatch,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    repair_cache_path = args.out_dir / "section_role_repair_cache.json"
    guard_cache_path = args.out_dir / "claim_guard_cache.json"
    repair_cache = load_cache(repair_cache_path)
    guard_cache = load_cache(guard_cache_path)

    outputs: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    stats = {
        "rows": 0,
        "input_claims": 0,
        "flagged_claims": 0,
        "replacement_candidates": 0,
        "replaced_claims": 0,
        "dropped_claims": 0,
        "kept_unrepaired_claims": 0,
        "composer_rejects": 0,
        "guard_rejects": 0,
        "output_claims": 0,
    }

    for row in answers:
        stats["rows"] += 1
        key_base = (str(row.get("question_id") or ""), str(row.get("method") or ""))
        evidence_row = evidence_by_key.get(key_base)
        repaired_claims: list[dict[str, Any]] = []
        for claim_index, claim in enumerate(row.get("claims") or [], start=1):
            stats["input_claims"] += 1
            flag_key = (key_base[0], key_base[1], claim_index)
            audit_row = flagged.get(flag_key)
            if not audit_row or not isinstance(claim, dict):
                repaired_claims.append(claim)
                continue

            stats["flagged_claims"] += 1
            candidates = replacement_candidates(
                evidence_row=evidence_row or {},
                claim=claim,
                max_candidates=max(1, args.max_candidates),
            )
            stats["replacement_candidates"] += len(candidates)
            decision_row: dict[str, Any] = {
                "question_id": row.get("question_id"),
                "method": row.get("method"),
                "claim_index": claim_index,
                "original_claim": claim.get("claim"),
                "audit": {
                    "claim_supported": audit_row.get("audit_claim_supported_majority"),
                    "quote_relevant": audit_row.get("audit_quote_relevant_majority"),
                    "section_role_match": audit_row.get("audit_section_role_match_majority"),
                    "rationales": audit_row.get("audit_rationales"),
                },
                "candidate_count": len(candidates),
            }
            replacement_final: dict[str, Any] | None = None
            if candidates:
                context, citation_map = citation_pack(candidates)
                repair_payload, repair_meta, repair_cache_hit = compose_replacement(
                    question=str(row.get("question") or ""),
                    claim=claim,
                    audit_row=audit_row,
                    citation_context=context,
                    citation_map=citation_map,
                    model=composer_model,
                    base_url=base_url,
                    api_key=api_key,
                    wire_api=composer_wire,
                    cache=repair_cache,
                    cache_path=repair_cache_path,
                    timeout=args.timeout,
                    max_output_tokens=args.max_output_tokens,
                )
                replacement_claim = claim_from_repair_payload(repair_payload, citation_map)
                decision_row["repair_payload"] = repair_payload
                decision_row["repair_meta"] = {key: value for key, value in repair_meta.items() if key != "raw_answer"}
                decision_row["repair_cache_hit"] = repair_cache_hit
                if replacement_claim is None:
                    stats["composer_rejects"] += 1
                else:
                    guard_decision, guard_meta, guard_cache_hit = verify_claim(
                        question=str(row.get("question") or ""),
                        claim=replacement_claim,
                        model=guard_model,
                        base_url=base_url,
                        api_key=api_key,
                        wire_api=guard_wire,
                        cache=guard_cache,
                        timeout=args.timeout,
                        max_output_tokens=args.max_output_tokens,
                    )
                    save_cache(guard_cache_path, guard_cache)
                    replacement_final = build_final_claim(
                        original_claim=replacement_claim,
                        decision=guard_decision,
                        row={"verifier_model": guard_model},
                    )
                    decision_row["guard_decision"] = guard_decision
                    decision_row["guard_meta"] = {key: value for key, value in guard_meta.items() if key != "raw_answer"}
                    decision_row["guard_cache_hit"] = guard_cache_hit
                    if replacement_final is not None:
                        replacement_final["section_role_repair"] = {
                            "original_claim": claim.get("claim"),
                            "original_citations": claim.get("deterministic_citations") or [],
                            "audit_section_role_match": audit_row.get("audit_section_role_match_majority"),
                            "composer_model": composer_model,
                            "guard_model": guard_model,
                            "repair_rationale": repair_payload.get("rationale"),
                        }
                        stats["replaced_claims"] += 1
                    else:
                        stats["guard_rejects"] += 1

            if replacement_final is not None:
                repaired_claims.append(replacement_final)
                decision_row["final_action"] = "replaced"
            elif args.keep_unrepaired:
                repaired_claims.append(claim)
                stats["kept_unrepaired_claims"] += 1
                decision_row["final_action"] = "kept_unrepaired"
            else:
                stats["dropped_claims"] += 1
                decision_row["final_action"] = "dropped"
            decisions.append(decision_row)

        stats["output_claims"] += len(repaired_claims)
        outputs.append(
            {
                **row,
                "composer": str(row.get("composer") or "") + "+section_role_repair_v1",
                "section_role_repair_model": composer_model,
                "section_role_repair_guard_model": guard_model,
                "claims": repaired_claims,
                "answer": answer_text(repaired_claims),
                "source_quotes": [
                    quote
                    for claim in repaired_claims
                    for quote in (claim.get("source_quotes") or [])
                    if isinstance(quote, str)
                ],
                "section_role_repair_flagged_claims": sum(
                    1
                    for index in range(1, len(row.get("claims") or []) + 1)
                    if (key_base[0], key_base[1], index) in flagged
                ),
            }
        )

    write_jsonl(args.out_dir / "structured_answers.section_role_repaired.jsonl", outputs)
    write_jsonl(args.out_dir / "section_role_repair_decisions.jsonl", decisions)
    write_csv(args.out_dir / "section_role_repaired_audit_scaffold.csv", audit_rows_from_answers(outputs))
    summary = {
        **stats,
        "composer_model": composer_model,
        "guard_model": guard_model,
        "composer_wire_api": composer_wire,
        "guard_wire_api": guard_wire,
        "avg_output_claims": stats["output_claims"] / stats["rows"] if stats["rows"] else 0.0,
        "avg_replacement_candidates_per_flagged": (
            stats["replacement_candidates"] / stats["flagged_claims"] if stats["flagged_claims"] else 0.0
        ),
        "audit_csv": str(args.out_dir / "section_role_repaired_audit_scaffold.csv"),
    }
    (args.out_dir / "section_role_repair_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
