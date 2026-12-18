from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def best_fuzzy_ratio(quote: str, source: str) -> float:
    """Return a robust approximate quote/source similarity ratio."""
    quote = " ".join((quote or "").split())
    source = " ".join((source or "").split())
    if not quote or not source:
        return 0.0
    if quote in source:
        return 1.0
    if len(source) <= len(quote) * 2:
        return difflib.SequenceMatcher(None, quote.lower(), source.lower()).ratio()

    q_len = len(quote)
    step = max(20, q_len // 4)
    best = 0.0
    lower_quote = quote.lower()
    lower_source = source.lower()
    for start in range(0, max(1, len(source) - q_len + 1), step):
        window = lower_source[start : start + int(q_len * 1.4)]
        best = max(best, difflib.SequenceMatcher(None, lower_quote, window).ratio())
        if best >= 0.98:
            break
    return best


def verify_quote(quote: str, sources: list[str], threshold: float) -> dict[str, Any]:
    exact = any(quote and quote in src for src in sources)
    ratios = [best_fuzzy_ratio(quote, src) for src in sources]
    best = max(ratios) if ratios else 0.0
    return {
        "quote": quote,
        "exact": exact,
        "fuzzy_ratio": best,
        "supported": exact or best >= threshold,
    }


def extract_sources(row: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    if "context" in row and isinstance(row["context"], str):
        sources.append(row["context"])
    for item in row.get("retrieved", []) or []:
        for key in ("text", "text_preview"):
            value = item.get(key)
            if isinstance(value, str):
                sources.append(value)
    return sources


def extract_quotes(row: dict[str, Any]) -> list[str]:
    quotes: list[str] = []
    claims = row.get("claims", []) or []
    if claims:
        for claim in claims:
            for quote in claim.get("source_quotes", []) or []:
                if isinstance(quote, str):
                    quotes.append(quote)
    else:
        for quote in row.get("source_quotes", []) or []:
            if isinstance(quote, str):
                quotes.append(quote)
    return quotes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify answer source quotes with exact/fuzzy matching.")
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/quote_verification.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.answers)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        sources = extract_sources(row)
        quotes = extract_quotes(row)
        checks = [verify_quote(quote, sources, args.threshold) for quote in quotes]
        outputs.append(
            {
                "id": row.get("id") or row.get("question_id"),
                "method": row.get("method"),
                "query_type": row.get("query_type"),
                "quote_count": len(quotes),
                "supported_count": sum(1 for c in checks if c["supported"]),
                "exact_count": sum(1 for c in checks if c["exact"]),
                "checks": checks,
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    total_quotes = sum(row["quote_count"] for row in outputs)
    supported = sum(row["supported_count"] for row in outputs)
    exact = sum(row["exact_count"] for row in outputs)
    print(
        json.dumps(
            {
                "rows": len(outputs),
                "quotes": total_quotes,
                "supported_rate": supported / total_quotes if total_quotes else 0.0,
                "exact_rate": exact / total_quotes if total_quotes else 0.0,
                "threshold": args.threshold,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
