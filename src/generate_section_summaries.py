from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib import request

import duckdb
import pandas as pd

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .chunking import normalize_ws, tokenize
    from .generate_concept_hints import extract_first_json_object
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, tokenize
    from generate_concept_hints import extract_first_json_object


DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "::".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:length]


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()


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


def load_section_inputs(artifacts_dir: Path) -> list[dict[str, Any]]:
    sections = pd.read_parquet(artifacts_dir / "sections.parquet")
    chunk_rows = read_jsonl(artifacts_dir / "chunks.jsonl")
    chunks_by_section: dict[str, list[dict[str, Any]]] = {}
    for row in chunk_rows:
        chunks_by_section.setdefault(str(row.get("section_id")), []).append(row)

    rows: list[dict[str, Any]] = []
    for _, section in sections.iterrows():
        section_id = str(section["section_id"])
        chunks = chunks_by_section.get(section_id, [])
        chunks.sort(key=lambda row: int(row.get("chunk_index") or 0))
        text = normalize_ws(" ".join(str(row.get("text") or "") for row in chunks))
        rows.append(
            {
                "section_id": section_id,
                "doc_id": str(section["doc_id"]),
                "source_id": str(section.get("source_id") or ""),
                "source_sha256": str(section.get("source_sha256") or ""),
                "raw_source_path": str(section.get("raw_source_path") or ""),
                "path": str(section.get("path") or ""),
                "title": str(section.get("title") or ""),
                "level": int(section.get("level") or 1),
                "start_page": int(section.get("start_page") or 0),
                "end_page": int(section.get("end_page") or 0),
                "text": text,
                "extractive_summary": str(section.get("summary") or ""),
            }
        )
    return rows


def prompt_for_section(row: dict[str, Any], target_words: int) -> str:
    excerpt = row["text"][: int(row.get("max_input_chars") or 9000)]
    return f"""You are generating a reproducible section summary for a retrieval index.

Return ONLY a strict JSON object. Do not include markdown.

Required schema:
{{
  "summary": "one concise {target_words}-word technical summary",
  "key_entities": [],
  "methods": [],
  "datasets_tools_metrics": [],
  "routing_phrases": []
}}

Rules:
- Preserve exact technical terms from the source when possible.
- Do not add claims not supported by the source text.
- The summary will be embedded for retrieval, so include distinctive concepts, entities, methods, datasets, tools, and metrics.
- Keep list items short.
- Use English if the source is English; use the source language if not.

Section metadata:
- section_id: {row["section_id"]}
- path: {row["path"]}
- page range: {row["start_page"]}-{row["end_page"]}

Source text:
{excerpt}
"""


def parse_summary_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(extract_first_json_object(text))
    if not isinstance(parsed, dict):
        raise ValueError("Summary response must be a JSON object")
    return parsed


def call_gemini(prompt: str, model: str, base_url: str, api_key: str, timeout: int) -> tuple[dict[str, Any], dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    candidates = response.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini response had no candidates: {response}")
    parts = candidates[0].get("content", {}).get("parts") or []
    content = "".join(str(part.get("text") or "") for part in parts)
    return parse_summary_object(content), {
        "latency_ms": elapsed_ms,
        "usage": response.get("usageMetadata", {}),
        "response_id": response.get("responseId"),
        "finish_reason": candidates[0].get("finishReason"),
    }


def call_openai_compatible(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return strict JSON only. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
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
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    content = response["choices"][0]["message"]["content"]
    return parse_summary_object(content), {
        "latency_ms": elapsed_ms,
        "usage": response.get("usage", {}),
        "response_id": response.get("id"),
    }


def deterministic_summary(row: dict[str, Any], target_words: int) -> tuple[dict[str, Any], dict[str, Any]]:
    tokens = tokenize(row["text"])
    first = " ".join(tokens[: max(target_words * 2, 80)])
    entities = sorted(set(re.findall(r"\b[A-Z][A-Za-z0-9.-]{2,}\b", row["text"])))[:12]
    return {
        "summary": normalize_ws(first),
        "key_entities": entities,
        "methods": [],
        "datasets_tools_metrics": [],
        "routing_phrases": entities[:8],
    }, {"latency_ms": 0, "usage": {}, "response_id": None}


def normalize_summary_object(payload: dict[str, Any], target_words: int) -> dict[str, Any]:
    summary = normalize_ws(str(payload.get("summary") or ""))
    if not summary:
        summary = ""
    fields = {}
    for field in ("key_entities", "methods", "datasets_tools_metrics", "routing_phrases"):
        values = payload.get(field) or []
        if not isinstance(values, list):
            values = []
        fields[field] = dedupe_strings(values, 16)
    # Keep summaries bounded but do not aggressively truncate model prose mid-sentence.
    words = summary.split()
    if len(words) > target_words * 2:
        summary = " ".join(words[: target_words * 2])
    return {"summary": summary, **fields}


def dedupe_strings(values: list[Any], limit: int) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        text = normalize_ws(str(value)).strip(" .,;:")
        key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(text)
        if len(deduped) >= limit:
            break
    return deduped


def make_summary_text(summary_obj: dict[str, Any]) -> str:
    parts = [
        summary_obj.get("summary") or "",
        " ".join(summary_obj.get("key_entities") or []),
        " ".join(summary_obj.get("methods") or []),
        " ".join(summary_obj.get("datasets_tools_metrics") or []),
        " ".join(summary_obj.get("routing_phrases") or []),
    ]
    return normalize_ws(" ".join(part for part in parts if part))


def generate_section_summaries(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = load_section_inputs(args.artifacts_dir)
    if args.limit:
        rows = rows[: args.limit]
    api_key = args.api_key or os.environ.get(args.api_key_env or "") or ""
    if args.provider != "deterministic" and not api_key:
        raise RuntimeError(f"{args.api_key_env} is required for provider {args.provider}")

    generated_at_unix = int(time.time())
    out_rows = load_existing_rows(args.out_jsonl) if args.resume else []
    completed = {str(row.get("section_id")) for row in out_rows}
    cache = load_summary_cache(args.cache_path)
    cache_dirty = False
    for row in rows:
        if args.resume and row["section_id"] in completed:
            continue
        row["max_input_chars"] = args.max_input_chars
        prompt = prompt_for_section(row, args.target_words)
        input_sha = sha256_text(
            json.dumps(
                {
                    "section_id": row["section_id"],
                    "path": row["path"],
                    "start_page": row["start_page"],
                    "end_page": row["end_page"],
                    "text": row["text"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        cache_key = summary_cache_key(
            provider=args.provider,
            model=args.model,
            input_sha=input_sha,
            prompt_sha=sha256_text(prompt),
            target_words=args.target_words,
        )
        cached_summary = cache.get(cache_key)
        if cached_summary:
            output_row = dict(cached_summary)
            output_row.update(
                {
                    "summary_id": stable_id(row["section_id"], args.provider, args.model, input_sha),
                    "section_id": row["section_id"],
                    "doc_id": row["doc_id"],
                    "source_id": row["source_id"],
                    "source_sha256": row["source_sha256"],
                    "raw_source_path": row["raw_source_path"],
                    "path": row["path"],
                    "title": row["title"],
                    "level": row["level"],
                    "start_page": row["start_page"],
                    "end_page": row["end_page"],
                    "input_sha256": input_sha,
                    "prompt_sha256": sha256_text(prompt),
                    "generated_at_unix": generated_at_unix,
                    "cache_hit": True,
                    "prompt": prompt if args.include_prompts else "",
                }
            )
            out_rows.append(output_row)
            if args.checkpoint:
                write_jsonl(args.out_jsonl, out_rows)
            continue
        raw_summary, call_meta = call_provider_with_retries(
            args=args,
            row=row,
            prompt=prompt,
            api_key=api_key,
        )

        summary_obj = normalize_summary_object(raw_summary, args.target_words)
        summary_text = make_summary_text(summary_obj)
        output_row = {
                "summary_id": stable_id(row["section_id"], args.provider, args.model, input_sha),
                "section_id": row["section_id"],
                "doc_id": row["doc_id"],
                "source_id": row["source_id"],
                "source_sha256": row["source_sha256"],
                "raw_source_path": row["raw_source_path"],
                "path": row["path"],
                "title": row["title"],
                "level": row["level"],
                "start_page": row["start_page"],
                "end_page": row["end_page"],
                "summary": summary_obj["summary"],
                "summary_text": summary_text,
                "key_entities": summary_obj["key_entities"],
                "methods": summary_obj["methods"],
                "datasets_tools_metrics": summary_obj["datasets_tools_metrics"],
                "routing_phrases": summary_obj["routing_phrases"],
                "summary_kind": "llm_section_summary" if args.provider != "deterministic" else "deterministic_extractive_summary",
                "summary_model": args.model,
                "summary_provider": args.provider,
                "summary_target_words": args.target_words,
                "input_sha256": input_sha,
                "prompt_sha256": sha256_text(prompt),
                "generated_at_unix": generated_at_unix,
                "cache_hit": False,
                "provenance": {
                    "script": "src/generate_section_summaries.py",
                    "provider": args.provider,
                    "model": args.model,
                    "temperature": 0,
                    "response_format": "application/json" if args.provider == "gemini" else "json_object",
                    **call_meta,
                },
                "prompt": prompt if args.include_prompts else "",
            }
        out_rows.append(output_row)
        cache[cache_key] = cache_payload_for(output_row)
        cache_dirty = True
        if cache_dirty and args.cache_path:
            write_summary_cache(args.cache_path, cache)
            cache_dirty = False
        if args.checkpoint:
            write_jsonl(args.out_jsonl, out_rows)
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)
    return out_rows


def summary_cache_key(
    provider: str,
    model: str,
    input_sha: str,
    prompt_sha: str,
    target_words: int,
) -> str:
    return sha256_text(
        json.dumps(
            {
                "provider": provider,
                "model": model,
                "input_sha256": input_sha,
                "prompt_sha256": prompt_sha,
                "target_words": target_words,
            },
            sort_keys=True,
        )
    )


def cache_payload_for(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "summary",
        "summary_text",
        "key_entities",
        "methods",
        "datasets_tools_metrics",
        "routing_phrases",
        "summary_kind",
        "summary_model",
        "summary_provider",
        "summary_target_words",
        "provenance",
    ]
    payload = {key: row.get(key) for key in keys}
    payload["cache_hit"] = False
    return payload


def load_summary_cache(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): value
        for key, value in payload.items()
        if isinstance(value, dict)
    }


def write_summary_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def call_provider_with_retries(
    args: argparse.Namespace,
    row: dict[str, Any],
    prompt: str,
    api_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    for attempt in range(args.max_retries + 1):
        try:
            if args.provider == "gemini":
                return call_gemini(prompt, args.model, args.base_url, api_key, args.timeout)
            if args.provider == "openai-compatible":
                return call_openai_compatible(prompt, args.model, args.base_url, api_key, args.timeout)
            if args.provider == "deterministic":
                return deterministic_summary(row, args.target_words)
            raise ValueError(f"Unknown provider: {args.provider}")
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt >= args.max_retries:
                if args.fallback_on_error and args.provider != "deterministic":
                    summary, meta = deterministic_summary(row, args.target_words)
                    meta["fallback_reason"] = f"{type(exc).__name__}: {exc}"
                    meta["fallback_from_provider"] = args.provider
                    return summary, meta
                raise
            wait_seconds = args.retry_base_seconds * (2**attempt)
            print(
                f"Retrying section {row['section_id']} after {type(exc).__name__}: "
                f"attempt {attempt + 1}/{args.max_retries}, sleeping {wait_seconds:.1f}s"
            )
            time.sleep(wait_seconds)
    raise RuntimeError("unreachable retry state")


def write_outputs(rows: list[dict[str, Any]], artifacts_dir: Path, db_path: Path, jsonl_path: Path | None = None) -> None:
    jsonl_path = jsonl_path or artifacts_dir / "section_summaries.jsonl"
    parquet_path = artifacts_dir / "section_summaries.parquet"
    write_jsonl(jsonl_path, rows)
    df = pd.DataFrame(rows)
    for column in ("key_entities", "methods", "datasets_tools_metrics", "routing_phrases", "provenance"):
        if column in df.columns:
            df[column] = df[column].apply(lambda value: json.dumps(value, ensure_ascii=False))
    df.to_parquet(parquet_path, index=False)

    if db_path.exists():
        con = duckdb.connect(str(db_path))
        con.register("section_summaries_df", df)
        con.execute("CREATE OR REPLACE TABLE section_summaries AS SELECT * FROM section_summaries_df")
        con.close()


def apply_local_config(args: argparse.Namespace) -> argparse.Namespace:
    if local_config is None:
        return args
    if args.provider == "deterministic":
        return args
    args.provider = args.provider or getattr(local_config, "PROVIDER", None)
    args.model = args.model or getattr(local_config, "MODEL", None)
    args.base_url = args.base_url or getattr(local_config, "BASE_URL", None)
    args.api_key = args.api_key or getattr(local_config, "API_KEY", None)
    return args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reproducible section summaries for ingestion v2.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/rag_benchmark.duckdb"))
    parser.add_argument("--provider", choices=["deterministic", "gemini", "openai-compatible"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default=None)
    parser.add_argument("--target-words", type=int, default=200)
    parser.add_argument("--max-input-chars", type=int, default=6000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-base-seconds", type=float, default=3.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--fallback-on-error", action="store_true")
    args = apply_local_config(parser.parse_args())
    args.provider = args.provider or "deterministic"
    if args.provider == "gemini":
        args.model = args.model or DEFAULT_GEMINI_MODEL
        args.base_url = args.base_url or os.environ.get(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        )
        args.api_key_env = args.api_key_env or "GEMINI_API_KEY"
    elif args.provider == "openai-compatible":
        args.model = args.model or DEFAULT_OPENAI_MODEL
        args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        args.api_key_env = args.api_key_env or "OPENAI_API_KEY"
    else:
        args.model = args.model or "deterministic-extractive-v1"
        args.base_url = args.base_url or ""
        args.api_key_env = args.api_key_env or ""
    args.out_jsonl = args.artifacts_dir / "section_summaries.jsonl"
    args.cache_path = args.cache_path or args.artifacts_dir / "section_summary_cache.json"
    return args


def main() -> None:
    args = parse_args()
    rows = generate_section_summaries(args)
    write_outputs(rows, args.artifacts_dir, args.db, args.out_jsonl)
    print(json.dumps({"section_summaries": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
