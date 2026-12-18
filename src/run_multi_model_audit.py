from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib import parse
from urllib import request

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None


SYSTEM_PROMPT = """You are an evidence audit judge for a research QA benchmark.

Given a question, a generated claim, and a source quote, decide whether:

1. claim_supported: the quote directly supports the claim.
2. quote_relevant: the quote is relevant to the requested evidence in the question.
3. section_role_match: the quote appears to match the requested role, such as introduction/background, method/approach, results, or conclusion/limitations, if a role is requested.

Return strict JSON only:
{
  "claim_supported": true,
  "quote_relevant": true,
  "section_role_match": true,
  "confidence": 0.0,
  "rationale": "brief reason"
}

Be conservative. If the quote is only topically related but does not support the claim, claim_supported must be false.

Metadata note:
- Some benchmark artifacts use synthetic paths like "front-matter-continued" for every PDF page.
- Do not reject section_role_match solely because selected_path contains "front-matter" when selected_page is later in the document.
- Use the quote content, requested role, selected_page, selected_display_role, and selected_display_locator together.
- If selected_display_role is present with moderate/high selected_locator_confidence, treat it as stronger metadata than the synthetic selected_path.
- If selected_page is 1-2 and the quote is title/author/abstract/contribution-summary text while the question asks for paper body evidence, section_role_match should be false.
"""


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def cache_key(model: str, row: dict[str, str], wire_api: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "wire_api": wire_api,
                "system": sha256_text(SYSTEM_PROMPT),
                "question_id": row.get("question_id"),
                "claim": row.get("claim"),
                "quote": row.get("source_quote"),
                "question": row.get("question"),
                "selected_path": row.get("selected_path"),
                "selected_page": row.get("selected_page"),
                "selected_display_role": row.get("selected_display_role"),
                "selected_display_locator": row.get("selected_display_locator"),
                "selected_locator_confidence": row.get("selected_locator_confidence"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    )


def parse_model_spec(model: str) -> tuple[str, str]:
    if model.startswith("gemini:"):
        return "gemini", model.split(":", 1)[1]
    if model.startswith("google:"):
        return "gemini", model.split(":", 1)[1]
    if model.startswith("heuristic:"):
        return "heuristic", model
    return "openai_compatible", model


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def user_prompt(row: dict[str, str]) -> str:
    return f"""Question:
{row.get('question') or ''}

Claim:
{row.get('claim') or ''}

Source quote:
{row.get('source_quote') or ''}

Source metadata:
- selected_path: {row.get('selected_path') or ''}
- selected_page: {row.get('selected_page') or ''}
- selected_display_role: {row.get('selected_display_role') or ''}
- selected_display_locator: {row.get('selected_display_locator') or ''}
- selected_locator_confidence: {row.get('selected_locator_confidence') or ''}
- automated_source_span_supported_any_group: {row.get('automated_source_span_supported_any_group') or ''}
- automated_silver_sentence_supported_any_group: {row.get('automated_silver_sentence_supported_any_group') or ''}

Return JSON:"""


def call_openai_compatible(
    model: str,
    base_url: str,
    api_key: str,
    row: dict[str, str],
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(row)},
        ],
        "temperature": 0,
        "max_tokens": 350,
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
    content = response["choices"][0]["message"].get("content", "")
    parsed = normalize_judgment(extract_json(content))
    meta = {
        "provider": "openai-compatible",
        "model": model,
        "latency_ms": elapsed_ms,
        "usage": response.get("usage") or {},
        "raw_answer": content,
    }
    return parsed, meta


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


def call_responses_compatible(
    model: str,
    base_url: str,
    api_key: str,
    row: dict[str, str],
    timeout: int,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "instructions": SYSTEM_PROMPT,
        "input": user_prompt(row),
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
    content = extract_response_text(response)
    parsed = normalize_judgment(extract_json(content))
    meta = {
        "provider": "openai-compatible-responses",
        "model": model,
        "latency_ms": elapsed_ms,
        "usage": response.get("usage") or {},
        "raw_answer": content,
        "response_status": response.get("status"),
    }
    return parsed, meta


def extract_gemini_text(response: dict[str, Any]) -> str:
    parts: list[str] = []
    for candidate in response.get("candidates") or []:
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts).strip()


def call_gemini_generate_content(
    model: str,
    api_key: str,
    row: dict[str, str],
    timeout: int,
    max_output_tokens: int,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "systemInstruction": {
            "parts": [
                {"text": SYSTEM_PROMPT},
            ],
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt(row)},
                ],
            },
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }
    url = f"{base_url.rstrip('/')}/models/{parse.quote(model, safe='')}:generateContent"
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    content = extract_gemini_text(response)
    parsed = normalize_judgment(extract_json(content))
    meta = {
        "provider": "gemini",
        "model": model,
        "latency_ms": elapsed_ms,
        "usage": response.get("usageMetadata") or {},
        "raw_answer": content,
        "finish_reason": ((response.get("candidates") or [{}])[0] or {}).get("finishReason"),
    }
    return parsed, meta


def effective_wire_api(model: str, requested: str, provider: str = "openai_compatible") -> str:
    if provider == "gemini":
        return "gemini"
    if provider == "heuristic":
        return "heuristic"
    if requested != "auto":
        return requested
    if model.lower().startswith("gpt-5"):
        return "responses"
    return "chat"


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "yes", "y", "1", "supported", "relevant"}


def normalize_judgment(payload: dict[str, Any]) -> dict[str, Any]:
    confidence = payload.get("confidence", 0.0)
    try:
        confidence_f = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence_f = 0.0
    return {
        "claim_supported": normalize_bool(payload.get("claim_supported")),
        "quote_relevant": normalize_bool(payload.get("quote_relevant")),
        "section_role_match": normalize_bool(payload.get("section_role_match")),
        "confidence": confidence_f,
        "rationale": " ".join(str(payload.get("rationale") or payload.get("reason") or "").split())[:500],
    }


def fallback_heuristic_judge(row: dict[str, str], model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    quote = normalize_text(row.get("source_quote") or "")
    claim = normalize_text(row.get("claim") or "")
    question = normalize_text(row.get("question") or "")
    path = normalize_text(row.get("selected_path") or "")
    claim_terms = content_terms(claim)
    quote_terms = content_terms(quote)
    overlap = len(claim_terms & quote_terms) / max(1, min(len(claim_terms), len(quote_terms)))
    role = requested_role(question)
    role_match = not role or role in path or any(marker in quote for marker in role_markers(role))
    supported = bool(quote and claim and (claim in quote or quote in claim or overlap >= 0.55))
    relevant = bool(quote and (overlap >= 0.35 or role_match))
    return (
        {
            "claim_supported": supported,
            "quote_relevant": relevant,
            "section_role_match": role_match,
            "confidence": round(min(0.95, 0.45 + overlap / 2.0), 3),
            "rationale": f"heuristic overlap={overlap:.3f}, requested_role={role or 'none'}",
        },
        {
            "provider": "heuristic",
            "model": model,
            "latency_ms": 0,
            "usage": {},
            "raw_answer": "",
        },
    )


def normalize_text(text: str) -> str:
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text or "")
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text.lower())
    return " ".join(text.split())


def content_terms(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "that", "with", "from", "this", "evidence", "method", "results",
        "introduction", "conclusion", "paper", "claim", "source", "quote", "using", "retrieve",
    }
    return {token for token in normalize_text(text).split() if len(token) >= 3 and token not in stop}


def requested_role(question: str) -> str:
    q = normalize_text(question)
    if "introduction" in q or "background" in q:
        return "introduction"
    if "method" in q or "approach" in q:
        return "method"
    if "experiment" in q or "result" in q or "evaluation" in q:
        return "results"
    if "conclusion" in q or "limitation" in q:
        return "conclusion"
    return ""


def role_markers(role: str) -> list[str]:
    return {
        "introduction": ["introduction", "background", "motivation", "problem", "challenge"],
        "method": ["method", "approach", "framework", "algorithm", "we propose", "we introduce"],
        "results": ["results", "experiment", "evaluation", "outperform", "accuracy", "recall"],
        "conclusion": ["conclusion", "future work", "limitation", "we conclude", "in summary"],
    }.get(role, [])


def majority(values: list[bool]) -> bool:
    return sum(1 for value in values if value) >= (len(values) // 2 + 1)


def aggregate(row: dict[str, str], judgments: list[dict[str, Any]]) -> dict[str, Any]:
    claim_votes = [bool(item["judgment"].get("claim_supported")) for item in judgments]
    quote_votes = [bool(item["judgment"].get("quote_relevant")) for item in judgments]
    role_votes = [bool(item["judgment"].get("section_role_match")) for item in judgments]
    avg_conf = sum(float(item["judgment"].get("confidence") or 0.0) for item in judgments) / len(judgments)
    agreement = {
        "claim_supported": Counter(claim_votes).most_common(1)[0][1] / len(claim_votes),
        "quote_relevant": Counter(quote_votes).most_common(1)[0][1] / len(quote_votes),
        "section_role_match": Counter(role_votes).most_common(1)[0][1] / len(role_votes),
    }
    return {
        **row,
        "audit_claim_supported_majority": majority(claim_votes),
        "audit_quote_relevant_majority": majority(quote_votes),
        "audit_section_role_match_majority": majority(role_votes),
        "audit_avg_confidence": round(avg_conf, 4),
        "audit_claim_supported_agreement": round(agreement["claim_supported"], 4),
        "audit_quote_relevant_agreement": round(agreement["quote_relevant"], 4),
        "audit_section_role_match_agreement": round(agreement["section_role_match"], 4),
        "audit_judge_count": len(judgments),
        "audit_models": ";".join(str(item["model"]) for item in judgments),
        "audit_rationales": " || ".join(
            f"{item['model']}: {item['judgment'].get('rationale') or ''}" for item in judgments
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-model audit over manual citation audit scaffold.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated judge models. Prefix heuristic judges with heuristic:, e.g. gpt-4.1-mini,heuristic:lexical.",
    )
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--gemini-api-key-env", type=str, default="GEMINI_API_KEY")
    parser.add_argument("--gemini-base-url", type=str, default="https://generativelanguage.googleapis.com/v1beta")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--wire-api", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--max-output-tokens", type=int, default=350)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.input_csv)
    if args.limit is not None:
        rows = rows[: args.limit]
    default_model = os.environ.get("AUDIT_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    model_names = [item.strip() for item in (args.models or default_model).split(",") if item.strip()]
    base_url = args.base_url or os.environ.get("AUDIT_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    gemini_api_key = (
        os.environ.get(args.gemini_api_key_env)
        or os.environ.get("GOOGLE_API_KEY")
        or config_value("GEMINI_API_KEY")
        or config_value("GOOGLE_API_KEY")
        or ""
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "audit_cache.json"
    cache = load_cache(cache_path)

    judgment_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for row in rows:
        row_judgments: list[dict[str, Any]] = []
        for model in model_names:
            provider, provider_model = parse_model_spec(model)
            wire_api = effective_wire_api(provider_model, args.wire_api, provider=provider)
            key = cache_key(model, row, wire_api)
            if key in cache:
                judgment = cache[key]["judgment"]
                meta = cache[key]["meta"]
                cache_hit = True
            else:
                cache_hit = False
                should_cache = True
                if provider == "heuristic":
                    judgment, meta = fallback_heuristic_judge(row, model)
                elif provider == "gemini":
                    if not gemini_api_key:
                        raise ValueError(
                            f"Missing Gemini API key. Set {args.gemini_api_key_env}, GOOGLE_API_KEY, "
                            "or src/local_provider_config.py GEMINI_API_KEY."
                        )
                    last_error: str | None = None
                    for attempt in range(max(1, args.retries + 1)):
                        try:
                            judgment, meta = call_gemini_generate_content(
                                model=provider_model,
                                api_key=gemini_api_key,
                                row=row,
                                timeout=args.timeout,
                                max_output_tokens=args.max_output_tokens,
                                base_url=args.gemini_base_url,
                            )
                            break
                        except Exception as exc:  # noqa: BLE001
                            last_error = str(exc)
                            if attempt >= args.retries:
                                failures.append(
                                    {
                                        "question_id": row.get("question_id"),
                                        "model": model,
                                        "error": last_error,
                                    }
                                )
                                judgment, meta = fallback_heuristic_judge(row, f"heuristic:fallback_for_{model}")
                                should_cache = False
                                break
                            time.sleep(1.5 * (attempt + 1))
                else:
                    if not api_key:
                        raise ValueError(f"Missing API key. Set {args.api_key_env} or src/local_provider_config.py.")
                    last_error: str | None = None
                    for attempt in range(max(1, args.retries + 1)):
                        try:
                            if wire_api == "responses":
                                judgment, meta = call_responses_compatible(
                                    model=provider_model,
                                    base_url=base_url,
                                    api_key=api_key,
                                    row=row,
                                    timeout=args.timeout,
                                    max_output_tokens=args.max_output_tokens,
                                )
                            else:
                                judgment, meta = call_openai_compatible(
                                    model=provider_model,
                                    base_url=base_url,
                                    api_key=api_key,
                                    row=row,
                                    timeout=args.timeout,
                                )
                            break
                        except Exception as exc:  # noqa: BLE001
                            last_error = str(exc)
                            if attempt >= args.retries:
                                failures.append(
                                    {
                                        "question_id": row.get("question_id"),
                                        "model": model,
                                        "error": last_error,
                                    }
                                )
                                judgment, meta = fallback_heuristic_judge(row, f"heuristic:fallback_for_{model}")
                                should_cache = False
                                break
                            time.sleep(1.5 * (attempt + 1))
                if should_cache:
                    cache[key] = {"judgment": judgment, "meta": meta}
                    save_cache(cache_path, cache)

            item = {
                "audit_id": row.get("audit_id"),
                "question_id": row.get("question_id"),
                "method": row.get("method"),
                "claim_index": row.get("claim_index"),
                "model": model,
                "wire_api": wire_api,
                "cache_hit": cache_hit,
                "judgment": judgment,
                "meta": {key: value for key, value in meta.items() if key != "raw_answer"},
            }
            row_judgments.append(item)
            judgment_rows.append(item)
        aggregate_rows.append(aggregate(row, row_judgments))

    write_jsonl(args.out_dir / "audit_judgments.jsonl", judgment_rows)
    write_jsonl(args.out_dir / "audit_failures.jsonl", failures)

    fieldnames = list(aggregate_rows[0].keys()) if aggregate_rows else []
    write_csv(args.out_dir / "manual_audit_model_adjudicated.csv", aggregate_rows, fieldnames)

    summary = summarize(aggregate_rows, model_names, failures)
    (args.out_dir / "manual_audit_model_adjudicated_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "MANUAL_AUDIT_MODEL_ADJUDICATED.md").write_text(
        render_markdown(summary, aggregate_rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def summarize(rows: list[dict[str, Any]], models: list[str], failures: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    def rate(name: str) -> float:
        return sum(1 for row in rows if row.get(name) in {True, "True", "true"}) / n if n else 0.0

    by_query_type: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("query_type") or "")].append(row)
    for key, bucket in buckets.items():
        denom = len(bucket)
        by_query_type[key] = {
            "rows": denom,
            "claim_supported_rate": sum(1 for row in bucket if row.get("audit_claim_supported_majority") is True) / denom,
            "quote_relevant_rate": sum(1 for row in bucket if row.get("audit_quote_relevant_majority") is True) / denom,
            "section_role_match_rate": sum(1 for row in bucket if row.get("audit_section_role_match_majority") is True) / denom,
        }
    return {
        "rows": n,
        "models": models,
        "failures": len(failures),
        "status": "valid" if len(failures) == 0 else "invalid_has_provider_failures",
        "claim_supported_rate": rate("audit_claim_supported_majority"),
        "quote_relevant_rate": rate("audit_quote_relevant_majority"),
        "section_role_match_rate": rate("audit_section_role_match_majority"),
        "avg_confidence": sum(float(row.get("audit_avg_confidence") or 0.0) for row in rows) / n if n else 0.0,
        "avg_claim_agreement": sum(float(row.get("audit_claim_supported_agreement") or 0.0) for row in rows) / n if n else 0.0,
        "by_query_type": by_query_type,
    }


def render_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Multi-Model Manual Audit Adjudication",
        "",
        "This is an LLM-judge scaffold audit, not a replacement for human review.",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| rows | {summary['rows']} |",
        f"| claim supported rate | {summary['claim_supported_rate']:.3f} |",
        f"| quote relevant rate | {summary['quote_relevant_rate']:.3f} |",
        f"| section role match rate | {summary['section_role_match_rate']:.3f} |",
        f"| avg confidence | {summary['avg_confidence']:.3f} |",
        f"| avg claim agreement | {summary['avg_claim_agreement']:.3f} |",
        f"| judge failures | {summary['failures']} |",
        "",
        "## Rows",
        "",
        "| question_id | supported | relevant | role match | confidence | claim | quote |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        claim = str(row.get("claim") or "").replace("|", "\\|")[:140]
        quote = str(row.get("source_quote") or "").replace("|", "\\|")[:140]
        lines.append(
            f"| {row.get('question_id')} | {row.get('audit_claim_supported_majority')} | "
            f"{row.get('audit_quote_relevant_majority')} | {row.get('audit_section_role_match_majority')} | "
            f"{float(row.get('audit_avg_confidence') or 0.0):.2f} | {claim} | {quote} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
