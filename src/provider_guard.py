from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


DEFAULT_GEMINI_FLASH_MODEL = "gemini/gemini-2.5-flash-lite"
ALLOW_PAID_API_ENV = "ALLOW_PAID_API"


def _import_local_config() -> Any | None:
    try:
        import local_provider_config as local_config

        return local_config
    except Exception:
        pass
    try:
        from . import local_provider_config as local_config

        return local_config
    except Exception:
        return None


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def paid_api_allowed(cli_flag: bool = False) -> bool:
    return bool(cli_flag) or _truthy(os.environ.get(ALLOW_PAID_API_ENV))


def require_paid_api_allowed(operation: str, cli_flag: bool = False) -> None:
    if paid_api_allowed(cli_flag):
        return
    raise SystemExit(
        f"Refusing to run paid API operation: {operation}. "
        f"Set {ALLOW_PAID_API_ENV}=1 or pass --allow-paid-api after reviewing the dry-run estimate."
    )


def normalize_gemini_model(model: str | None) -> str:
    model = str(model or "").strip()
    if not model:
        return DEFAULT_GEMINI_FLASH_MODEL
    if model.startswith("models/"):
        model = model.removeprefix("models/")
    if model.startswith("gemini/") or model.startswith("litellm/gemini/"):
        return model
    if model.startswith("gemini-"):
        return f"gemini/{model}"
    return model


def ensure_gemini_flash_model(model: str) -> str:
    lowered = model.lower()
    if "openai" in lowered or "gpt-" in lowered or lowered.startswith(("o1", "o3", "o4")):
        raise SystemExit(f"OpenAI model is blocked for this run: {model}")
    if "pro" in lowered:
        raise SystemExit(f"Gemini Pro is blocked for this run; use a Flash/Flash-Lite model instead: {model}")
    if "gemini" not in lowered or "flash" not in lowered:
        raise SystemExit(f"Only Gemini Flash/Flash-Lite models are allowed for paid LLM calls: {model}")
    return model


def resolve_gemini_flash_model(requested_model: str | None = None) -> str:
    local_config = _import_local_config()
    candidates = [
        requested_model,
        os.environ.get("RAG_GEMINI_FLASH_MODEL"),
        os.environ.get("GEMINI_MODEL"),
        getattr(local_config, "GEMINI_MODEL", None) if local_config else None,
        DEFAULT_GEMINI_FLASH_MODEL,
    ]
    for candidate in candidates:
        if not candidate:
            continue
        model = normalize_gemini_model(str(candidate))
        lowered = model.lower()
        if "gemini" in lowered and "flash" in lowered and "pro" not in lowered:
            return ensure_gemini_flash_model(model)
    return DEFAULT_GEMINI_FLASH_MODEL


def configure_gemini_flash_provider(
    requested_model: str | None = None,
    *,
    require_key: bool = False,
) -> str:
    """Configure Gemini Flash without touching OpenAI credentials.

    Local config may contain multiple providers from earlier experiments. This
    function deliberately reads only GEMINI_* values and never maps API_KEY to
    OPENAI_API_KEY.
    """

    model = resolve_gemini_flash_model(requested_model)
    local_config = _import_local_config()
    key = os.environ.get("GEMINI_API_KEY") or (
        getattr(local_config, "GEMINI_API_KEY", None) if local_config else None
    )
    if key and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = str(key)
    os.environ["RAG_BLOCK_OPENAI"] = "1"
    if require_key and not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is required for paid Gemini Flash calls.")
    return model


def resolve_pageindex_config(*, require_key: bool = False) -> tuple[str, str]:
    local_config = _import_local_config()
    key = os.environ.get("PAGEINDEX_API_KEY") or (
        getattr(local_config, "PAGEINDEX_API_KEY", None) if local_config else None
    )
    base_url = os.environ.get("PAGEINDEX_BASE_URL") or (
        getattr(local_config, "PAGEINDEX_BASE_URL", None) if local_config else None
    )
    base_url = str(base_url or "https://api.pageindex.ai").rstrip("/")
    if require_key and not key:
        raise SystemExit("PAGEINDEX_API_KEY is required in environment or src/local_provider_config.py.")
    return str(key or ""), base_url


def estimate_artifact_scope(artifacts_dir: Path) -> dict[str, Any]:
    documents_path = artifacts_dir / "documents.jsonl"
    chunks_path = artifacts_dir / "chunks.jsonl"
    documents: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    if documents_path.exists():
        documents = [json.loads(line) for line in documents_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if chunks_path.exists():
        chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    page_count = 0
    missing_pages = 0
    for doc in documents:
        value = doc.get("page_count")
        if isinstance(value, int):
            page_count += value
        else:
            missing_pages += 1
    if page_count == 0 and chunks:
        seen: set[tuple[str, int]] = set()
        for chunk in chunks:
            doc_id = str(chunk.get("doc_id") or "")
            start = int(chunk.get("page_start") or 0)
            end = int(chunk.get("page_end") or start or 0)
            for page in range(max(1, start), max(start, end) + 1):
                seen.add((doc_id, page))
        page_count = len(seen)
    approx_tokens = sum(max(1, len(str(chunk.get("text") or "").split())) for chunk in chunks)
    return {
        "artifacts_dir": str(artifacts_dir),
        "documents": len(documents),
        "pages": page_count,
        "documents_missing_page_count": missing_pages,
        "chunks": len(chunks),
        "approx_input_words": approx_tokens,
        "note": "Word count is a rough local estimate for preflight budgeting; provider token billing can differ.",
    }


def print_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
