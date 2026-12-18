from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .generate_section_summaries import (
        call_provider_with_retries,
        load_existing_rows,
        load_section_inputs,
        normalize_summary_object,
        make_summary_text,
        prompt_for_section,
        sha256_text,
        stable_id,
        write_outputs,
    )
except ImportError:  # pragma: no cover
    from generate_section_summaries import (
        call_provider_with_retries,
        load_existing_rows,
        load_section_inputs,
        normalize_summary_object,
        make_summary_text,
        prompt_for_section,
        sha256_text,
        stable_id,
        write_outputs,
    )


DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"


def load_current_summaries(path: Path) -> dict[str, dict[str, Any]]:
    rows = load_existing_rows(path)
    return {str(row.get("section_id")): row for row in rows if row.get("section_id")}


def write_queue(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_queue(args: argparse.Namespace) -> list[dict[str, Any]]:
    sections = load_section_inputs(args.artifacts_dir)
    current = load_current_summaries(args.artifacts_dir / "section_summaries.jsonl")
    queue: list[dict[str, Any]] = []
    for section in sections:
        current_summary = current.get(section["section_id"])
        if current_summary and current_summary.get("summary_provider") == args.provider:
            if not args.force:
                continue
        if current_summary and current_summary.get("summary_kind") == "llm_section_summary":
            if not args.force:
                continue
        queue.append(
            {
                "section_id": section["section_id"],
                "doc_id": section["doc_id"],
                "path": section["path"],
                "status": "pending",
                "attempts": 0,
            }
        )
    write_queue(args.queue_path, queue)
    return queue


def load_queue(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def upgrade_queue(args: argparse.Namespace) -> dict[str, Any]:
    if args.build_queue or not args.queue_path.exists():
        queue = build_queue(args)
    else:
        queue = load_queue(args.queue_path)
    sections = {row["section_id"]: row for row in load_section_inputs(args.artifacts_dir)}
    summaries = load_existing_rows(args.artifacts_dir / "section_summaries.jsonl")
    summary_by_section = {str(row.get("section_id")): row for row in summaries if row.get("section_id")}
    api_key = args.api_key or os.environ.get(args.api_key_env or "") or ""
    if not api_key:
        raise RuntimeError(f"{args.api_key_env} is required for provider {args.provider}")

    processed = 0
    upgraded = 0
    failed = 0
    for item in queue:
        if item.get("status") == "done":
            continue
        if args.max_items is not None and processed >= args.max_items:
            break
        section = sections.get(str(item["section_id"]))
        if not section:
            item["status"] = "missing_section"
            failed += 1
            continue
        section["max_input_chars"] = args.max_input_chars
        prompt = prompt_for_section(section, args.target_words)
        input_sha = sha256_text(
            json.dumps(
                {
                    "section_id": section["section_id"],
                    "path": section["path"],
                    "start_page": section["start_page"],
                    "end_page": section["end_page"],
                    "text": section["text"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        started = time.perf_counter()
        try:
            raw_summary, call_meta = call_provider_with_retries(args, section, prompt, api_key)
            summary_obj = normalize_summary_object(raw_summary, args.target_words)
            summary_text = make_summary_text(summary_obj)
            output_row = {
                "summary_id": stable_id(section["section_id"], args.provider, args.model, input_sha),
                "section_id": section["section_id"],
                "doc_id": section["doc_id"],
                "source_id": section["source_id"],
                "source_sha256": section["source_sha256"],
                "raw_source_path": section["raw_source_path"],
                "path": section["path"],
                "title": section["title"],
                "level": section["level"],
                "start_page": section["start_page"],
                "end_page": section["end_page"],
                "summary": summary_obj["summary"],
                "summary_text": summary_text,
                "key_entities": summary_obj["key_entities"],
                "methods": summary_obj["methods"],
                "datasets_tools_metrics": summary_obj["datasets_tools_metrics"],
                "routing_phrases": summary_obj["routing_phrases"],
                "summary_kind": "llm_section_summary",
                "summary_model": args.model,
                "summary_provider": args.provider,
                "summary_target_words": args.target_words,
                "input_sha256": input_sha,
                "prompt_sha256": sha256_text(prompt),
                "generated_at_unix": int(time.time()),
                "cache_hit": False,
                "provenance": {
                    "script": "src/background_summary_upgrade.py",
                    "provider": args.provider,
                    "model": args.model,
                    "temperature": 0,
                    "response_format": "application/json" if args.provider == "gemini" else "json_object",
                    "upgrade_latency_ms": int((time.perf_counter() - started) * 1000),
                    **call_meta,
                },
                "prompt": prompt if args.include_prompts else "",
            }
            summary_by_section[section["section_id"]] = output_row
            item["status"] = "done"
            item["attempts"] = int(item.get("attempts") or 0) + 1
            item["updated_at_unix"] = int(time.time())
            upgraded += 1
        except Exception as exc:  # keep queue resumable across provider failures
            item["status"] = "pending"
            item["attempts"] = int(item.get("attempts") or 0) + 1
            item["last_error"] = f"{type(exc).__name__}: {exc}"
            item["updated_at_unix"] = int(time.time())
            failed += 1
            if args.stop_on_error:
                break
        processed += 1
        write_queue(args.queue_path, queue)
        write_outputs(list(summary_by_section.values()), args.artifacts_dir, args.db, args.artifacts_dir / "section_summaries.jsonl")
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    return {
        "queue_items": len(queue),
        "processed": processed,
        "upgraded": upgraded,
        "failed": failed,
        "pending": sum(1 for item in queue if item.get("status") != "done"),
    }


def apply_local_config(args: argparse.Namespace) -> argparse.Namespace:
    if local_config is None:
        return args
    args.provider = args.provider or getattr(local_config, "PROVIDER", None)
    args.model = args.model or getattr(local_config, "MODEL", None)
    args.base_url = args.base_url or getattr(local_config, "BASE_URL", None)
    args.api_key = args.api_key or getattr(local_config, "API_KEY", None)
    return args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Background-upgrade deterministic section summaries to LLM summaries.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts_ingest_v2"))
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--queue-path", type=Path, default=None)
    parser.add_argument("--provider", choices=["gemini", "openai-compatible"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default=None)
    parser.add_argument("--target-words", type=int, default=200)
    parser.add_argument("--max-input-chars", type=int, default=6000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-base-seconds", type=float, default=5.0)
    parser.add_argument("--sleep-seconds", type=float, default=5.0)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--build-queue", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--include-prompts", action="store_true")
    args = apply_local_config(parser.parse_args())
    args.provider = args.provider or "gemini"
    if args.provider == "gemini":
        args.model = args.model or DEFAULT_GEMINI_MODEL
        args.base_url = args.base_url or os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        args.api_key_env = args.api_key_env or "GEMINI_API_KEY"
    else:
        args.model = args.model or DEFAULT_OPENAI_MODEL
        args.base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        args.api_key_env = args.api_key_env or "OPENAI_API_KEY"
    args.db = args.db or args.artifacts_dir / "rag_benchmark.duckdb"
    args.queue_path = args.queue_path or args.artifacts_dir / "summary_upgrade_queue.jsonl"
    args.fallback_on_error = False
    return args


def main() -> None:
    args = parse_args()
    result = upgrade_queue(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
