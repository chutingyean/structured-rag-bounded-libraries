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
from urllib.error import HTTPError, URLError

import pandas as pd

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .chunking import tokenize
    from .eval_answer_generation import read_jsonl, write_jsonl
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from eval_answer_generation import read_jsonl, write_jsonl


SYSTEM_PROMPT = """You are a careful research assistant.

Use only the retrieved context. Return strict JSON only, with this schema:

{
  "answer": "concise answer",
  "claims": [
    {
      "claim": "one atomic claim",
      "source_quotes": ["short exact quote from retrieved context"]
    }
  ]
}

Rules:
- Every claim must include at least one short source quote copied from context.
- Keep quotes short and verbatim where possible.
- If evidence is insufficient, set answer to "Insufficient evidence" and claims to [].
"""


SYSTEM_PROMPT_WITH_EVIDENCE_CLAUSE_COVER = """You are a careful research assistant.

Use only the selected evidence candidates. Return strict JSON only, with this schema:

{
  "answer": "concise answer",
  "claims": [
    {
      "claim": "one atomic claim",
      "source_quotes": ["short exact quote copied from selected evidence candidates"]
    }
  ]
}

Rules:
- Every claim must include at least one short source quote copied exactly from selected evidence candidates.
- Cover every clause that has selected evidence candidates.
- For multi-clause questions, produce at least one claim per clause unless the clause evidence is insufficient.
- Keep each claim narrow enough that its source quote fully supports it.
- Do not cite text that is not in the selected evidence candidates.
- If the selected evidence is insufficient, set answer to "Insufficient evidence" and claims to [].
"""


SYSTEM_PROMPT_WITH_EVIDENCE_TOPSCORE = """You are a careful research assistant.

Use only the selected evidence candidates. Return strict JSON only, with this schema:

{
  "answer": "concise answer",
  "claims": [
    {
      "claim": "one atomic claim",
      "source_quotes": ["short exact quote copied from selected evidence candidates"]
    }
  ]
}

Rules:
- Every claim must include at least one short source quote copied exactly from selected evidence candidates.
- Cover every clause that has selected evidence candidates.
- For multi-clause questions, produce at least one claim per clause unless the clause evidence is insufficient.
- For each clause, prefer the highest-scored evidence candidate that directly supports the claim; use lower-ranked candidates only when they are more specific.
- Keep each claim narrow enough that its source quote fully supports it.
- Do not cite text that is not in the selected evidence candidates.
- If the selected evidence is insufficient, set answer to "Insufficient evidence" and claims to [].
"""


EVIDENCE_PROMPTS = {
    "clause_cover": SYSTEM_PROMPT_WITH_EVIDENCE_CLAUSE_COVER,
    "topscore": SYSTEM_PROMPT_WITH_EVIDENCE_TOPSCORE,
}


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cache_key(model: str, question: str, context: str, system_prompt: str) -> str:
    return sha256_text(
        json.dumps(
            {
                "model": model,
                "question": question,
                "context": sha256_text(context),
                "system_prompt": sha256_text(system_prompt),
            },
            sort_keys=True,
        )
    )


def clean_provider_text(text: str) -> str:
    return "".join(
        ch if ch in {"\n", "\t"} or ord(ch) >= 32 else " "
        for ch in str(text or "")
    )


def build_context(detail: dict[str, Any], chunk_texts: dict[str, str], max_context_tokens: int) -> str:
    parts: list[str] = []
    total_tokens = 0
    for row in detail.get("retrieved") or []:
        chunk_id = str(row.get("chunk_id") or "")
        text = chunk_texts.get(chunk_id) or str(row.get("text") or row.get("text_preview") or "")
        block = (
            f"[chunk_id={chunk_id} doc_id={row.get('doc_id')} path={row.get('path')} "
            f"rank={row.get('rank')}]\n{text}"
        )
        block_tokens = len(tokenize(block))
        if parts and total_tokens + block_tokens > max_context_tokens:
            break
        if not parts and block_tokens > max_context_tokens:
            words = block.split()
            block = " ".join(words[:max_context_tokens])
            block_tokens = len(tokenize(block))
        parts.append(block)
        total_tokens += block_tokens
    return "\n\n".join(parts)


def build_selected_evidence_context(evidence_row: dict[str, Any], max_context_tokens: int) -> str:
    parts: list[str] = []
    total_tokens = 0
    clauses = evidence_row.get("clauses") or []
    if not clauses and evidence_row.get("selected_evidence"):
        clauses = [{"clause_id": "clause_1", "clause": "", "section_role": "", "selected_evidence": evidence_row.get("selected_evidence") or []}]
    for clause in clauses:
        header = (
            f"[{clause.get('clause_id')} role={clause.get('section_role') or ''}]\n"
            f"Clause: {clause.get('clause') or ''}"
        )
        clause_parts = [header]
        for evidence in clause.get("selected_evidence") or []:
            quote = str(evidence.get("quote") or "").strip()
            if not quote:
                continue
            clause_parts.append(
                f"[evidence_id={evidence.get('evidence_id')} doc_id={evidence.get('doc_id')} "
                f"chunk_id={evidence.get('chunk_id')} page={evidence.get('page_start')} "
                f"score={evidence.get('score')}]\n{quote}"
            )
        block = "\n".join(clause_parts)
        block_tokens = len(tokenize(block))
        if parts and total_tokens + block_tokens > max_context_tokens:
            break
        parts.append(block)
        total_tokens += block_tokens
    return "\n\n".join(parts)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {"answer": text, "claims": []}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"answer": text, "claims": []}
    if not isinstance(payload, dict):
        return {"answer": str(payload), "claims": []}
    claims = payload.get("claims")
    if not isinstance(claims, list):
        payload["claims"] = []
    return payload


def chat_json(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    max_output_tokens: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[str, dict[str, Any], int]:
    user_prompt = f"""Question:
{question}

Retrieved context:
{context}

Return JSON:"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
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
    last_error = ""
    for attempt in range(5):
        try:
            with request.urlopen(req, timeout=240) as resp:
                response = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return response["choices"][0]["message"].get("content", ""), response.get("usage") or {}, elapsed_ms
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = f"HTTP {exc.code}: {body[:1000]}"
            if exc.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(last_error) from exc
        except URLError as exc:
            last_error = str(exc)
        if attempt < 4:
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(last_error or "Answer generation request failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate structured claim+quote answers from retrieved contexts.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--max-context-tokens", type=int, default=4000)
    parser.add_argument("--max-output-tokens", type=int, default=600)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selected-evidence", type=Path, default=None)
    parser.add_argument(
        "--evidence-prompt-mode",
        choices=sorted(EVIDENCE_PROMPTS),
        default="clause_cover",
        help="Prompt variant used when --selected-evidence is provided.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {row.get("id"): row for row in read_jsonl(args.questions)}
    details = read_jsonl(args.retrieved_contexts)
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    if methods:
        details = [row for row in details if str(row.get("method")) in methods]
    if args.limit is not None:
        selected: list[dict[str, Any]] = []
        seen_counts: dict[str, int] = {}
        for row in details:
            method = str(row.get("method"))
            count = seen_counts.get(method, 0)
            if count >= args.limit:
                continue
            selected.append(row)
            seen_counts[method] = count + 1
        details = selected

    selected_evidence_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if args.selected_evidence:
        for row in read_jsonl(args.selected_evidence):
            selected_evidence_by_key[(str(row.get("method")), str(row.get("question_id")))] = row

    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    chunk_texts = dict(zip(chunks["chunk_id"].astype(str), chunks["text"].fillna("").astype(str)))

    model = args.model or os.environ.get("ANSWER_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    base_url = args.base_url or os.environ.get("ANSWER_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "structured_answer_cache.json"
    cache = load_cache(cache_path)
    outputs: list[dict[str, Any]] = []
    for detail in details:
        question_id = detail.get("question_id")
        question_row = questions.get(question_id, {})
        question = str(detail.get("question") or question_row.get("question") or "")
        evidence_row = selected_evidence_by_key.get((str(detail.get("method")), str(question_id)))
        if evidence_row:
            context = build_selected_evidence_context(evidence_row, args.max_context_tokens)
            context_source = "selected_evidence"
            system_prompt = EVIDENCE_PROMPTS[args.evidence_prompt_mode]
        else:
            context = build_context(detail, chunk_texts, args.max_context_tokens)
            context_source = "retrieved_context"
            system_prompt = SYSTEM_PROMPT
        question = clean_provider_text(question)
        context = clean_provider_text(context)
        key = cache_key(model, question, context, system_prompt)
        if key in cache:
            raw_answer = str(cache[key].get("raw_answer") or "")
            usage = cache[key].get("usage") or {}
            latency_ms = int(cache[key].get("latency_ms") or 0)
            cache_hit = True
        else:
            raw_answer, usage, latency_ms = chat_json(
                model=model,
                base_url=base_url,
                api_key=api_key,
                question=question,
                context=context,
                max_output_tokens=args.max_output_tokens,
                system_prompt=system_prompt,
            )
            cache[key] = {"raw_answer": raw_answer, "usage": usage, "latency_ms": latency_ms}
            save_cache(cache_path, cache)
            cache_hit = False
        parsed = extract_json(raw_answer)
        outputs.append(
            {
                "question_id": question_id,
                "method": detail.get("method"),
                "query_type": detail.get("query_type") or question_row.get("query_type"),
                "answer_smoke_selection_note": question_row.get("answer_smoke_selection_note"),
                "context_source": context_source,
                "evidence_prompt_mode": args.evidence_prompt_mode if evidence_row else None,
                "selected_evidence_count": int(evidence_row.get("selected_evidence_count") or 0) if evidence_row else 0,
                "question": question,
                "answer": parsed.get("answer"),
                "claims": parsed.get("claims") or [],
                "source_quotes": [
                    quote
                    for claim in parsed.get("claims") or []
                    for quote in (claim.get("source_quotes") or [])
                    if isinstance(quote, str)
                ],
                "context": context,
                "context_tokens": len(tokenize(context)),
                "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                "latency_ms": latency_ms,
                "model": model,
                "cache_hit": cache_hit,
            }
        )

    write_jsonl(args.out_dir / "structured_answers.jsonl", outputs)
    summary = {
        "rows": len(outputs),
        "methods": sorted({str(row.get("method")) for row in outputs}),
        "avg_context_tokens": sum(row["context_tokens"] for row in outputs) / len(outputs) if outputs else 0.0,
        "avg_quotes": sum(len(row["source_quotes"]) for row in outputs) / len(outputs) if outputs else 0.0,
    }
    (args.out_dir / "structured_answer_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
