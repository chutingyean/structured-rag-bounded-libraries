from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any
from urllib import request

import duckdb
import pandas as pd

try:
    from .chunking import tokenize
except ImportError:  # pragma: no cover
    from chunking import tokenize


DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "::".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:length]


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


def hashing_embedding(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8", errors="ignore")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def call_openai_embeddings(
    texts: list[str],
    model: str,
    base_url: str,
    api_key: str,
    timeout: int,
) -> tuple[list[list[float]], dict[str, Any]]:
    payload = {"model": model, "input": texts}
    req = request.Request(
        base_url.rstrip("/") + "/embeddings",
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
    data = sorted(response.get("data") or [], key=lambda item: int(item.get("index", 0)))
    return [item["embedding"] for item in data], {
        "latency_ms": elapsed_ms,
        "usage": response.get("usage", {}),
        "response_id": response.get("id"),
    }


def generate_embeddings(args: argparse.Namespace) -> list[dict[str, Any]]:
    summaries = read_jsonl(args.artifacts_dir / "section_summaries.jsonl")
    if args.limit:
        summaries = summaries[: args.limit]
    generated_at_unix = int(time.time())
    rows: list[dict[str, Any]] = []
    cache = load_embedding_cache(args.cache_path)
    cache_dirty = False

    if args.provider == "hashing":
        for row in summaries:
            text = str(row.get("summary_text") or row.get("summary") or "")
            cache_key = embedding_cache_key(args.provider, args.model, text, args.dimensions)
            cached = cache.get(cache_key)
            if cached:
                rows.append(make_embedding_row(row, cached["embedding"], args.provider, args.model, generated_at_unix, cached.get("provenance", {}), cache_hit=True))
                continue
            embedding = hashing_embedding(text, args.dimensions)
            output_row = make_embedding_row(row, embedding, args.provider, args.model, generated_at_unix, {}, cache_hit=False)
            rows.append(output_row)
            cache[cache_key] = cache_payload_for(output_row)
            cache_dirty = True
        if cache_dirty:
            write_embedding_cache(args.cache_path, cache)
        return rows

    if args.provider != "openai-compatible":
        raise ValueError(f"Unknown provider: {args.provider}")
    api_key = args.api_key or os.environ.get(args.api_key_env) or ""
    if not api_key:
        raise RuntimeError(f"{args.api_key_env} is required for provider {args.provider}")
    for start in range(0, len(summaries), args.batch_size):
        batch = summaries[start : start + args.batch_size]
        uncached_rows: list[dict[str, Any]] = []
        uncached_texts: list[str] = []
        uncached_keys: list[str] = []
        for row in batch:
            text = str(row.get("summary_text") or row.get("summary") or "")
            cache_key = embedding_cache_key(args.provider, args.model, text, args.dimensions)
            cached = cache.get(cache_key)
            if cached:
                rows.append(make_embedding_row(row, cached["embedding"], args.provider, args.model, generated_at_unix, cached.get("provenance", {}), cache_hit=True))
            else:
                uncached_rows.append(row)
                uncached_texts.append(text)
                uncached_keys.append(cache_key)
        if not uncached_rows:
            continue
        embeddings, meta = call_openai_embeddings(uncached_texts, args.model, args.base_url, api_key, args.timeout)
        for row, embedding, cache_key in zip(uncached_rows, embeddings, uncached_keys):
            output_row = make_embedding_row(row, embedding, args.provider, args.model, generated_at_unix, meta, cache_hit=False)
            rows.append(output_row)
            cache[cache_key] = cache_payload_for(output_row)
            cache_dirty = True
        if cache_dirty:
            write_embedding_cache(args.cache_path, cache)
            cache_dirty = False
    return rows


def embedding_cache_key(provider: str, model: str, text: str, dimensions: int) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "provider": provider,
                "model": model,
                "text_sha256": hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest(),
                "dimensions": dimensions,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def cache_payload_for(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "embedding": row.get("embedding") or [],
        "embedding_dim": row.get("embedding_dim"),
        "embedding_provider": row.get("embedding_provider"),
        "embedding_model": row.get("embedding_model"),
        "provenance": row.get("provenance") or {},
    }


def load_embedding_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    return {str(key): value for key, value in payload.items() if isinstance(value, dict)}


def write_embedding_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_embedding_row(
    summary_row: dict[str, Any],
    embedding: list[float],
    provider: str,
    model: str,
    generated_at_unix: int,
    call_meta: dict[str, Any],
    cache_hit: bool,
) -> dict[str, Any]:
    summary_id = str(summary_row.get("summary_id"))
    embedding_json = json.dumps(embedding, separators=(",", ":"))
    return {
        "embedding_id": stable_id(summary_id, provider, model, hashlib.sha256(embedding_json.encode()).hexdigest()),
        "summary_id": summary_id,
        "section_id": summary_row.get("section_id"),
        "doc_id": summary_row.get("doc_id"),
        "source_id": summary_row.get("source_id"),
        "source_sha256": summary_row.get("source_sha256"),
        "path": summary_row.get("path"),
        "embedding": embedding,
        "embedding_dim": len(embedding),
        "embedding_provider": provider,
        "embedding_model": model,
        "generated_at_unix": generated_at_unix,
        "cache_hit": cache_hit,
        "provenance": {
            "script": "src/generate_summary_embeddings.py",
            "provider": provider,
            "model": model,
            **call_meta,
        },
    }


def write_outputs(rows: list[dict[str, Any]], artifacts_dir: Path, db_path: Path) -> None:
    write_jsonl(artifacts_dir / "summary_embeddings.jsonl", rows)
    df = pd.DataFrame(rows)
    for column in ("embedding", "provenance"):
        if column in df.columns:
            df[column] = df[column].apply(lambda value: json.dumps(value, ensure_ascii=False))
    df.to_parquet(artifacts_dir / "summary_embeddings.parquet", index=False)
    if db_path.exists():
        con = duckdb.connect(str(db_path))
        con.register("summary_embeddings_df", df)
        con.execute("CREATE OR REPLACE TABLE summary_embeddings AS SELECT * FROM summary_embeddings_df")
        con.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate embeddings for section summaries.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--db", type=Path, default=Path("artifacts/rag_benchmark.duckdb"))
    parser.add_argument("--provider", choices=["hashing", "openai-compatible"], default="hashing")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dimensions", type=int, default=384)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    args = parser.parse_args()
    if args.provider == "hashing":
        args.model = args.model or f"hashing-tfidf-style-{args.dimensions}"
        args.base_url = args.base_url or ""
    else:
        args.model = args.model or DEFAULT_OPENAI_EMBEDDING_MODEL
        args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    args.cache_path = args.cache_path or args.artifacts_dir / "summary_embedding_cache.json"
    return args


def main() -> None:
    args = parse_args()
    rows = generate_embeddings(args)
    write_outputs(rows, args.artifacts_dir, args.db)
    print(json.dumps({"summary_embeddings": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
