from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import error, request

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None


DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_for_row(row: dict[str, Any], variant: str) -> str:
    evidence_labels = [
        group.get("label")
        for group in row.get("evidence_groups", [])
        if isinstance(group, dict) and group.get("label")
    ]
    return f"""You are paraphrasing a retrieval benchmark question.

Return ONLY strict JSON. No markdown.

Schema:
{{
  "question": "paraphrased question"
}}

Rules:
- Preserve the same retrieval intent and required evidence.
- Preserve explicit paper aliases, arXiv ids, dataset names, tool names, and metric names when they appear.
- Do NOT include the gold evidence phrases verbatim unless they already appear in the original question.
- Do NOT answer the question.
- Make the wording meaningfully different while staying natural.
- Keep it one sentence if possible.

Variant style: {variant}

Original question:
{row["question"]}

Query type:
{row.get("query_type", "")}

Evidence group labels to preserve semantically:
{", ".join(evidence_labels)}
"""


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(extract_first_json_object(text))
    if not isinstance(parsed, dict):
        raise ValueError("Provider response must be a JSON object")
    return parsed


def extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object start found in provider response")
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
    raise ValueError("No complete JSON object found in provider response")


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
    response = None
    last_error: Exception | None = None
    for attempt in range(1, 5):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                response = json.loads(resp.read().decode("utf-8"))
            break
        except error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise
            wait_s = 20 * attempt if exc.code == 429 else 2**attempt
            time.sleep(wait_s)
        except error.URLError as exc:
            last_error = exc
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    if response is None:
        raise RuntimeError(f"Gemini request failed: {last_error}")
    candidates = response.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini response had no candidates: {response}")
    parts = candidates[0].get("content", {}).get("parts") or []
    content = "".join(str(part.get("text") or "") for part in parts)
    return parse_json_object(content), {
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
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return strict JSON only. No markdown."},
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
    response = None
    last_error: Exception | None = None
    for attempt in range(1, 5):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                response = json.loads(resp.read().decode("utf-8"))
            break
        except error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise
            wait_s = 20 * attempt if exc.code == 429 else 2**attempt
            time.sleep(wait_s)
        except error.URLError as exc:
            last_error = exc
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    if response is None:
        raise RuntimeError(f"OpenAI-compatible request failed: {last_error}")
    choice = response["choices"][0]
    content = choice["message"]["content"]
    return parse_json_object(content), {
        "latency_ms": elapsed_ms,
        "usage": response.get("usage", {}),
        "response_id": response.get("id"),
        "finish_reason": choice.get("finish_reason"),
    }


def deterministic_paraphrase(question: str) -> str:
    replacements = [
        ("Compare", "Contrast"),
        ("Find evidence", "Retrieve evidence"),
        ("Which paper", "Identify the paper that"),
        ("Which two papers", "Identify the two papers that"),
        ("Give one evidence point", "Retrieve one supporting statement"),
        ("What does", "What evidence shows what"),
        ("Locate evidence", "Find supporting text"),
    ]
    paraphrased = question
    for old, new in replacements:
        paraphrased = paraphrased.replace(old, new)
    if paraphrased == question:
        paraphrased = f"Using different wording, {question[0].lower()}{question[1:]}"
    return paraphrased


def apply_local_config(args: argparse.Namespace) -> argparse.Namespace:
    if local_config is None:
        return args
    args.provider = args.provider or getattr(local_config, "PROVIDER", None) or "gemini"
    args.model = args.model or getattr(local_config, "MODEL", None)
    args.base_url = args.base_url or getattr(local_config, "BASE_URL", None)
    args.api_key = args.api_key or getattr(local_config, "API_KEY", None)
    return args


def apply_provider_defaults(args: argparse.Namespace) -> argparse.Namespace:
    provider = args.provider or "deterministic"
    if provider == "gemini":
        args.model = args.model or DEFAULT_GEMINI_MODEL
        args.base_url = args.base_url or os.environ.get("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL)
        args.api_key_env = args.api_key_env or "GEMINI_API_KEY"
    elif provider == "openai-compatible":
        args.model = args.model or DEFAULT_OPENAI_MODEL
        args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        args.api_key_env = args.api_key_env or "OPENAI_API_KEY"
    else:
        args.model = args.model or "deterministic"
        args.base_url = args.base_url or ""
        args.api_key_env = args.api_key_env or ""
    if not args.api_key and args.api_key_env:
        args.api_key = os.environ.get(args.api_key_env)
    return args


def generate(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = read_jsonl(args.input)
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.output.exists() and args.resume:
        existing_rows = read_jsonl(args.output)
        existing_by_id = {str(row.get("id")): row for row in existing_rows if row.get("id")}
    provider = args.provider or "deterministic"
    model = args.model or "deterministic"
    base_url = args.base_url or ""
    output_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        row_id = str(row.get("id") or "")
        if row_id in existing_by_id:
            output_rows.append(existing_by_id[row_id])
            print(f"[{idx}/{len(rows)}] {row.get('id')}: resume existing")
            continue
        prompt = prompt_for_row(row, args.variant)
        call_meta: dict[str, Any]
        if provider == "deterministic":
            paraphrased = deterministic_paraphrase(row["question"])
            call_meta = {"latency_ms": 0, "usage": {}, "response_id": None, "finish_reason": "deterministic"}
        elif provider == "gemini":
            if not args.api_key:
                raise ValueError(f"{args.api_key_env} is required for Gemini provider")
            payload, call_meta = call_gemini(prompt, model, base_url, args.api_key, args.timeout)
            paraphrased = str(payload.get("question") or "").strip()
        elif provider == "openai-compatible":
            if not args.api_key:
                raise ValueError(f"{args.api_key_env} is required for OpenAI-compatible provider")
            payload, call_meta = call_openai_compatible(prompt, model, base_url, args.api_key, args.timeout)
            paraphrased = str(payload.get("question") or "").strip()
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        if not paraphrased:
            raise ValueError(f"Empty paraphrase for row {row.get('id')}")
        out = dict(row)
        out["question"] = paraphrased
        out["original_question"] = row["question"]
        out["paraphrase_provenance"] = {
            "script": "src/generate_paraphrase_questions.py",
            "provider": provider,
            "model": model,
            "variant": args.variant,
            "temperature": 0,
            "prompt_sha256": sha256_text(prompt),
            "source_question_sha256": sha256_text(row["question"]),
            **call_meta,
        }
        output_rows.append(out)
        write_jsonl(args.output, output_rows)
        print(f"[{idx}/{len(rows)}] {row.get('id')}: {paraphrased}")
    return output_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paraphrased retrieval questions.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=["deterministic", "gemini", "openai-compatible"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default=None)
    parser.add_argument("--variant", type=str, default="robustness_v1")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return apply_provider_defaults(apply_local_config(parser.parse_args()))


def main() -> None:
    args = parse_args()
    rows = generate(args)
    write_jsonl(args.output, rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
