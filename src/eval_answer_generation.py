from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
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
    from .chunking import tokenize
except ImportError:  # pragma: no cover
    from chunking import tokenize


SYSTEM_PROMPT = """You are a careful question-answering assistant.

Use only the provided retrieved context. Give a concise answer. If the answer is
not supported by the context, say "Insufficient evidence".
"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


def normalize_answer(text: Any) -> str:
    text = "" if text is None else str(text)

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def contain_match(pred_answer: str, gold_answer: Any) -> int:
    pred = normalize_answer(pred_answer)
    if isinstance(gold_answer, list):
        golds = gold_answer
    else:
        golds = [gold_answer]
    for gold in golds:
        normalized_gold = normalize_answer(gold)
        if normalized_gold and normalized_gold in pred:
            return 1
    return 0


def make_context(detail: dict[str, Any], max_chars: int) -> str:
    parts: list[str] = []
    total = 0
    for row in detail.get("retrieved") or []:
        text = str(row.get("text") or row.get("text_preview") or "")
        block = (
            f"[chunk_id={row.get('chunk_id')} doc={row.get('doc_id')} "
            f"path={row.get('path')} page={row.get('page_start')}]\n{text}"
        )
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def make_context_from_chunk_map(
    detail: dict[str, Any],
    chunk_texts: dict[str, str],
    max_chars: int,
) -> str:
    parts: list[str] = []
    total = 0
    for row in detail.get("retrieved") or []:
        chunk_id = str(row.get("chunk_id") or "")
        text = chunk_texts.get(chunk_id) or str(row.get("text") or row.get("text_preview") or "")
        block = (
            f"[chunk_id={row.get('chunk_id')} doc={row.get('doc_id')} "
            f"path={row.get('path')} page={row.get('page_start')}]\n{text}"
        )
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def is_generated_catalog_tree(detail: dict[str, Any]) -> bool:
    method = str(detail.get("method") or "")
    query_plan = detail.get("query_plan") or {}
    if isinstance(query_plan, str):
        try:
            query_plan = json.loads(query_plan)
        except json.JSONDecodeError:
            query_plan = {}
    planner_mode = str((query_plan or {}).get("planner_mode") or "")
    return method.startswith("tree_routed") and (
        "generated_catalog" in method or planner_mode.startswith("generated_catalog")
    )


def query_focused_token_window(text: str, question: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return text
    tokens = str(text or "").split()
    if len(tokens) <= max_tokens:
        return text
    query_terms = {
        term
        for term in question.lower().replace("-", " ").split()
        if len(term) >= 4
    }
    best_index = 0
    best_score = -1
    window = max_tokens
    stride = max(1, window // 3)
    lowered = [token.lower().strip(".,;:()[]{}\"'") for token in tokens]
    for start in range(0, len(tokens), stride):
        chunk_terms = set(lowered[start : start + window])
        score = len(query_terms & chunk_terms)
        if score > best_score:
            best_score = score
            best_index = start
        if start + window >= len(tokens):
            break
    start = max(0, min(best_index, len(tokens) - window))
    return " ".join(tokens[start : start + window])


def make_method_packed_context_from_chunk_map(
    detail: dict[str, Any],
    chunk_texts: dict[str, str],
    question: str,
    max_chars: int,
    tree_snippet_tokens: int,
    tree_token_budget: int,
    tree_strategy: str,
) -> tuple[str, str]:
    if not is_generated_catalog_tree(detail):
        return make_context_from_chunk_map(detail, chunk_texts, max_chars), "full_context_cap"

    if tree_strategy == "full_chunk_budget":
        parts: list[str] = []
        total_tokens = 0
        for row in detail.get("retrieved") or []:
            chunk_id = str(row.get("chunk_id") or "")
            text = chunk_texts.get(chunk_id) or str(row.get("text") or row.get("text_preview") or "")
            block = (
                f"[chunk_id={row.get('chunk_id')} doc={row.get('doc_id')} "
                f"path={row.get('path')} page={row.get('page_start')} "
                f"packed=tree_full_chunk_budget_{tree_token_budget}_tokens]\n{text}"
            )
            block_tokens = len(tokenize(block))
            if parts and total_tokens + block_tokens > tree_token_budget:
                break
            if not parts and block_tokens > tree_token_budget:
                remaining = max(tree_token_budget - 40, 1)
                text = query_focused_token_window(text, question, remaining)
                block = (
                    f"[chunk_id={row.get('chunk_id')} doc={row.get('doc_id')} "
                    f"path={row.get('path')} page={row.get('page_start')} "
                    f"packed=tree_first_chunk_window_{remaining}_tokens]\n{text}"
                )
                block_tokens = len(tokenize(block))
            parts.append(block)
            total_tokens += block_tokens
        return "\n\n".join(parts), f"tree_full_chunk_budget_{tree_token_budget}_tokens"

    parts: list[str] = []
    for row in detail.get("retrieved") or []:
        chunk_id = str(row.get("chunk_id") or "")
        text = chunk_texts.get(chunk_id) or str(row.get("text") or row.get("text_preview") or "")
        packed_text = query_focused_token_window(text, question, tree_snippet_tokens)
        block = (
            f"[chunk_id={row.get('chunk_id')} doc={row.get('doc_id')} "
            f"path={row.get('path')} page={row.get('page_start')} "
            f"packed=tree_query_window_{tree_snippet_tokens}_tokens]\n{packed_text}"
        )
        parts.append(block)
    return "\n\n".join(parts), f"tree_query_window_{tree_snippet_tokens}_tokens_per_chunk"


def cache_key(model: str, question: str, context: str) -> str:
    payload = json.dumps(
        {"model": model, "question": question, "context_hash": sha256_text(context)},
        sort_keys=True,
        ensure_ascii=False,
    )
    return sha256_text(payload)


def chat(
    model: str,
    base_url: str,
    api_key: str,
    question: str,
    context: str,
    max_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    user_prompt = f"""Question:
{question}

Retrieved context:
{context}

Answer:"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    req = request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=180) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return response["choices"][0]["message"].get("content", ""), response.get("usage", {}), elapsed_ms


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


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(str(row.get("method")), []).append(row)
    summary: list[dict[str, Any]] = []
    for method, items in sorted(by_method.items()):
        count = len(items)
        summary.append(
            {
                "method": method,
                "questions": count,
                "contain_accuracy": sum(int(item.get("contain_accuracy") or 0) for item in items) / count if count else 0.0,
                "avg_latency_ms": sum(float(item.get("latency_ms") or 0) for item in items) / count if count else 0.0,
                "avg_context_tokens": sum(float(item.get("context_tokens") or 0) for item in items) / count if count else 0.0,
                "avg_prompt_tokens": sum(float(item.get("prompt_tokens") or 0) for item in items) / count if count else 0.0,
                "avg_completion_tokens": sum(float(item.get("completion_tokens") or 0) for item in items) / count if count else 0.0,
            }
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate answers from retrieved contexts and compute Cont-Acc.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument(
        "--context-mode",
        choices=["full_context", "method_packed"],
        default="full_context",
        help=(
            "full_context reloads full chunk text and applies max-context-chars. "
            "method_packed preserves method-specific answer-context budgets, "
            "currently using query-focused snippets for generated-catalog tree routing."
        ),
    )
    parser.add_argument(
        "--method-packed-tree-snippet-tokens",
        type=int,
        default=400,
        help="Per-retrieved-chunk token window for generated-catalog tree_routed in method_packed mode.",
    )
    parser.add_argument(
        "--method-packed-tree-token-budget",
        type=int,
        default=4000,
        help="Total answer-context token budget for generated-catalog tree_routed in method_packed mode.",
    )
    parser.add_argument(
        "--method-packed-tree-strategy",
        choices=["full_chunk_budget", "query_window"],
        default="full_chunk_budget",
        help=(
            "Packing strategy for generated-catalog tree_routed in method_packed mode. "
            "full_chunk_budget keeps complete ranked chunks until the token budget is reached; "
            "query_window keeps a fixed query-focused window from every retrieved chunk."
        ),
    )
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {row.get("id"): row for row in read_jsonl(args.questions)}
    details = read_jsonl(args.retrieved_contexts)
    chunk_texts: dict[str, str] = {}
    if args.artifacts_dir is not None:
        chunks_path = args.artifacts_dir / "chunks.parquet"
        if chunks_path.exists():
            chunks = pd.read_parquet(chunks_path)
            chunk_texts = dict(zip(chunks["chunk_id"].astype(str), chunks["text"].fillna("").astype(str)))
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

    model = args.model or os.environ.get("ANSWER_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    base_url = args.base_url or os.environ.get("ANSWER_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "answer_generation_cache.json"
    cache = load_cache(cache_path)
    outputs: list[dict[str, Any]] = []

    for detail in details:
        question_id = detail.get("question_id")
        question_row = questions.get(question_id, {})
        question = str(detail.get("question") or question_row.get("question") or "")
        gold_answer = question_row.get("answer")
        context_source = "text_preview"
        if chunk_texts and args.context_mode == "method_packed":
            context, context_source = make_method_packed_context_from_chunk_map(
                detail,
                chunk_texts,
                question,
                args.max_context_chars,
                args.method_packed_tree_snippet_tokens,
                args.method_packed_tree_token_budget,
                args.method_packed_tree_strategy,
            )
        elif chunk_texts:
            context = make_context_from_chunk_map(detail, chunk_texts, args.max_context_chars)
            context_source = "full_context_cap"
        else:
            context = make_context(detail, args.max_context_chars)
        key = cache_key(model, question, context)
        cached = cache.get(key)
        if cached:
            pred_answer = str(cached.get("pred_answer") or "")
            usage = cached.get("usage") or {}
            latency_ms = int(cached.get("latency_ms") or 0)
            cache_hit = True
        else:
            pred_answer, usage, latency_ms = chat(
                model=model,
                base_url=base_url,
                api_key=api_key,
                question=question,
                context=context,
                max_tokens=args.max_output_tokens,
            )
            cache[key] = {"pred_answer": pred_answer, "usage": usage, "latency_ms": latency_ms}
            cache_hit = False
            save_cache(cache_path, cache)

        outputs.append(
            {
                "question_id": question_id,
                "method": detail.get("method"),
                "question": question,
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "contain_accuracy": contain_match(pred_answer, gold_answer),
                "context_tokens": len(tokenize(context)),
                "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
                "latency_ms": latency_ms,
                "model": model,
                "context_mode": args.context_mode,
                "context_source": context_source,
                "cache_hit": cache_hit,
            }
        )

    write_jsonl(args.out_dir / "answers.jsonl", outputs)
    summary = summarize(outputs)
    (args.out_dir / "answer_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
