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
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from retrievers.common import parse_metadata


DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
CATALOG_FIELDS = [
    "core_problem",
    "methods",
    "systems",
    "datasets",
    "metrics",
    "tools",
    "entities",
    "routing_phrases",
]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_artifact_rows(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    documents = pd.read_parquet(artifacts_dir / "documents.parquet")
    chunks = pd.read_parquet(artifacts_dir / "chunks.parquet")
    chunk_rows = read_jsonl(artifacts_dir / "chunks.jsonl")
    return documents, chunks, chunk_rows


def collect_doc_text(
    doc_id: str,
    chunks: pd.DataFrame,
    page_limit: int | None,
    max_chars: int,
) -> str:
    doc_chunks = chunks[chunks["doc_id"] == doc_id]
    if page_limit is not None:
        doc_chunks = doc_chunks[doc_chunks["page_start"].fillna(9999).astype(int) <= page_limit]
    doc_chunks = doc_chunks.sort_values(["page_start", "chunk_index"])
    return normalize_ws(" ".join(doc_chunks["text"].fillna("").tolist()))[:max_chars]


def collect_full_doc_text_from_jsonl(doc_id: str, chunk_rows: list[dict[str, Any]], max_chars: int) -> str:
    rows = [row for row in chunk_rows if str(row.get("doc_id")) == doc_id]
    rows.sort(key=lambda row: (int(row.get("page_start") or 9999), int(row.get("chunk_index") or 0)))
    return normalize_ws(" ".join(str(row.get("text") or "") for row in rows))[:max_chars]


def read_catalog_inputs(
    artifacts_dir: Path,
    intro_pages: int,
    intro_chars: int,
    full_doc_chars: int,
) -> list[dict[str, Any]]:
    documents, chunks, chunk_rows = load_artifact_rows(artifacts_dir)
    rows: list[dict[str, Any]] = []
    for _, doc in documents.iterrows():
        metadata = parse_metadata(doc.get("metadata"))
        aliases = metadata.get("aliases", []) or [Path(str(doc.get("filename") or "")).stem]
        alias = str(aliases[0])
        doc_id = str(doc["doc_id"])
        title_abstract_intro = collect_doc_text(doc_id, chunks, intro_pages, intro_chars)
        full_doc_text = collect_full_doc_text_from_jsonl(doc_id, chunk_rows, full_doc_chars)
        rows.append(
            {
                "doc_alias": alias,
                "doc_id": doc_id,
                "title": str(doc.get("title") or ""),
                "filename": str(doc.get("filename") or ""),
                "arxiv_ids": [str(x) for x in metadata.get("arxiv_ids", []) or []],
                "title_abstract_intro": title_abstract_intro,
                "full_doc_text": full_doc_text,
            }
        )
    return rows


def prompt_for_doc(row: dict[str, Any], max_items_per_field: int) -> str:
    return f"""You are generating a reproducible routing catalog for a retrieval benchmark.

Read the paper metadata, title/abstract/introduction excerpt, and a longer full-document excerpt.
Return ONLY a strict JSON object. Do not include markdown.

Required JSON schema:
{{
  "doc_alias": "{row["doc_alias"]}",
  "title_abstract_intro": {{
    "core_problem": [],
    "methods": [],
    "systems": [],
    "datasets": [],
    "metrics": [],
    "tools": [],
    "entities": [],
    "routing_phrases": []
  }},
  "method_contribution": {{
    "core_problem": [],
    "methods": [],
    "systems": [],
    "datasets": [],
    "metrics": [],
    "tools": [],
    "entities": [],
    "routing_phrases": []
  }},
  "datasets_tools_metrics_entities": {{
    "core_problem": [],
    "methods": [],
    "systems": [],
    "datasets": [],
    "metrics": [],
    "tools": [],
    "entities": [],
    "routing_phrases": []
  }}
}}

Rules:
- Each list should contain at most {max_items_per_field} short strings.
- Use exact technical phrases from the provided text when possible.
- Prefer phrases a user might use for metadata/document routing.
- Include method/system aliases, arXiv id, named datasets, named tools, named systems, named metrics, and distinctive contribution phrases.
- Do not include generic phrases that apply to every RAG paper unless paired with a distinctive modifier.
- Do not invent unsupported phrases.
- Keep each phrase under 10 words when possible.

Paper metadata:
- alias: {row["doc_alias"]}
- title: {row["title"]}
- filename: {row["filename"]}
- arXiv ids: {", ".join(row.get("arxiv_ids", []))}

Title/abstract/introduction excerpt:
{row["title_abstract_intro"]}

Longer full-document excerpt:
{row["full_doc_text"]}
"""


def call_openai_compatible(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return strict JSON only. No markdown. Follow the user-provided schema exactly.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=data,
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
    return parse_catalog_object(content), {
        "latency_ms": elapsed_ms,
        "usage": response.get("usage", {}),
        "response_id": response.get("id"),
    }


def call_gemini(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        response = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    candidates = response.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini response had no candidates: {response}")
    parts = candidates[0].get("content", {}).get("parts") or []
    content = "".join(str(part.get("text") or "") for part in parts)
    return parse_catalog_object(content), {
        "latency_ms": elapsed_ms,
        "usage": response.get("usageMetadata", {}),
        "response_id": response.get("responseId"),
        "finish_reason": candidates[0].get("finishReason"),
    }


def parse_catalog_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(extract_first_json_object(text))
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start found in LLM response")
    depth = 0
    in_string = False
    escape = False
    for idx, char in enumerate(text[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise ValueError("No complete JSON object found in LLM response")


def normalize_catalog_object(
    catalog: dict[str, Any],
    row: dict[str, Any],
    max_items_per_field: int,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {"doc_alias": row["doc_alias"]}
    for layer in ("title_abstract_intro", "method_contribution", "datasets_tools_metrics_entities"):
        layer_payload = catalog.get(layer) or {}
        if not isinstance(layer_payload, dict):
            layer_payload = {}
        normalized[layer] = {}
        for field in CATALOG_FIELDS:
            values = layer_payload.get(field) or []
            if not isinstance(values, list):
                values = []
            normalized[layer][field] = dedupe_strings(values, max_items_per_field)
    return normalized


def dedupe_strings(values: list[Any], limit: int) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        text = normalize_ws(str(value)).strip(" .,;:")
        normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(text)
        if len(deduped) >= limit:
            break
    return deduped


def flatten_catalog(catalogs: dict[str, dict[str, Any]], max_hints: int) -> dict[str, list[str]]:
    concept_hints: dict[str, list[str]] = {}
    for alias, catalog in catalogs.items():
        values: list[str] = [alias]
        for layer in ("title_abstract_intro", "method_contribution", "datasets_tools_metrics_entities"):
            layer_payload = catalog.get(layer) or {}
            for field in CATALOG_FIELDS:
                values.extend(layer_payload.get(field) or [])
        concept_hints[alias] = dedupe_strings(values, max_hints)
    return concept_hints


def generate_catalog(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_catalog_inputs(
        args.artifacts_dir,
        intro_pages=args.intro_pages,
        intro_chars=args.intro_chars,
        full_doc_chars=args.full_doc_chars,
    )
    api_key = args.api_key or os.environ.get(args.api_key_env) or ""
    if args.provider in {"openai-compatible", "gemini"} and not api_key:
        raise RuntimeError(
            f"{args.api_key_env} is required for --provider {args.provider}. "
            "Set it in the environment or pass --api-key."
        )

    catalogs: dict[str, dict[str, Any]] = {}
    provenance_docs: dict[str, Any] = {}
    prompts: dict[str, str] = {}
    for row in rows:
        prompt = prompt_for_doc(row, args.max_items_per_field)
        prompt_hash = sha256_text(prompt)
        input_hash = sha256_text(
            json.dumps(
                {
                    "metadata": {
                        "doc_alias": row["doc_alias"],
                        "title": row["title"],
                        "filename": row["filename"],
                        "arxiv_ids": row["arxiv_ids"],
                    },
                    "title_abstract_intro": row["title_abstract_intro"],
                    "full_doc_text": row["full_doc_text"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        prompts[row["doc_alias"]] = prompt
        if args.provider == "openai-compatible":
            raw_catalog, call_meta = call_openai_compatible(
                prompt=prompt,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                timeout=args.timeout,
            )
        elif args.provider == "gemini":
            raw_catalog, call_meta = call_gemini(
                prompt=prompt,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                timeout=args.timeout,
            )
        else:
            raise ValueError(f"Unknown provider: {args.provider}")
        catalog = normalize_catalog_object(raw_catalog, row, args.max_items_per_field)
        catalogs[row["doc_alias"]] = catalog
        provenance_docs[row["doc_alias"]] = {
            "doc_id": row["doc_id"],
            "title": row["title"],
            "filename": row["filename"],
            "arxiv_ids": row["arxiv_ids"],
            "title_abstract_intro_chars": len(row["title_abstract_intro"]),
            "full_doc_text_chars": len(row["full_doc_text"]),
            "input_sha256": input_hash,
            "prompt_sha256": prompt_hash,
            **call_meta,
        }

    concept_hints = flatten_catalog(catalogs, args.max_flattened_hints)
    return {
        "generator": {
            "provider": args.provider,
            "base_url": args.base_url,
            "model": args.model,
            "temperature": 0,
            "response_format": "application/json" if args.provider == "gemini" else "json_object",
            "source_layers": [
                "title_abstract_intro",
                "method_contribution",
                "datasets_tools_metrics_entities",
            ],
            "intro_pages": args.intro_pages,
            "intro_chars": args.intro_chars,
            "full_doc_chars": args.full_doc_chars,
            "max_items_per_field": args.max_items_per_field,
            "max_flattened_hints": args.max_flattened_hints,
            "generated_at_unix": int(time.time()),
        },
        "catalog_schema_version": 2,
        "structured_catalog": catalogs,
        "concept_hints": concept_hints,
        "provenance": {
            "documents": provenance_docs,
            "script": "src/generate_concept_hints.py",
        },
        "prompts": prompts if args.include_prompts else {},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a structured concept-routing catalog from paper text using an LLM provider."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/concept_hints.generated.json"))
    parser.add_argument("--provider", choices=["openai-compatible", "gemini"], default="openai-compatible")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--intro-pages", type=int, default=3)
    parser.add_argument("--intro-chars", type=int, default=12000)
    parser.add_argument("--full-doc-chars", type=int, default=36000)
    parser.add_argument("--max-items-per-field", type=int, default=8)
    parser.add_argument("--max-flattened-hints", type=int, default=80)
    parser.add_argument("--include-prompts", action="store_true")
    args = parser.parse_args()
    if args.provider == "gemini":
        args.model = args.model or DEFAULT_GEMINI_MODEL
        args.base_url = args.base_url or os.environ.get(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        )
        args.api_key_env = args.api_key_env or "GEMINI_API_KEY"
    else:
        args.model = args.model or DEFAULT_MODEL
        args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        args.api_key_env = args.api_key_env or "OPENAI_API_KEY"
    return args


def main() -> None:
    args = parse_args()
    payload = generate_catalog(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
