from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-'][A-Za-z0-9_]+)?|[\u4e00-\u9fff]")


@dataclass(frozen=True)
class TextWindow:
    text: str
    token_start: int
    token_end: int


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text or "")]


def token_windows(text: str, size: int = 700, overlap: int = 100) -> list[TextWindow]:
    """Split text into token windows while preserving readable whitespace."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    matches = list(TOKEN_RE.finditer(text or ""))
    if not matches:
        cleaned = normalize_ws(text)
        return [TextWindow(cleaned, 0, 0)] if cleaned else []

    windows: list[TextWindow] = []
    step = size - overlap
    for start in range(0, len(matches), step):
        end = min(start + size, len(matches))
        char_start = matches[start].start()
        char_end = matches[end - 1].end()
        chunk = normalize_ws(text[char_start:char_end])
        if chunk:
            windows.append(TextWindow(chunk, start, end))
        if end == len(matches):
            break
    return windows


def short_summary(title: str, texts: Sequence[str], max_chars: int = 1800) -> str:
    joined = normalize_ws(" ".join(t for t in texts if t))
    if not joined:
        return title
    half = max_chars // 2
    if len(joined) <= max_chars:
        body = joined
    else:
        body = f"{joined[:half]} {joined[-half:]}"
    return normalize_ws(f"{title}. {body}")


def contains_any(text: str, terms: Iterable[str]) -> bool:
    lowered = (text or "").lower()
    return any(term.lower() in lowered for term in terms if term)

