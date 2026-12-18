from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from pypdf import PdfReader

try:
    from .chunking import normalize_ws
    from .retrievers.tree_routed import content_terms, normalize_source
except ImportError:  # pragma: no cover
    from chunking import normalize_ws
    from retrievers.tree_routed import content_terms, normalize_source


ROLE_ALIASES = {
    "abstract": [
        "abstract",
    ],
    "introduction": [
        "introduction",
        "background",
        "motivation",
        "preliminaries",
        "related work",
        "literature review",
    ],
    "method": [
        "method",
        "methods",
        "methodology",
        "approach",
        "framework",
        "model",
        "models",
        "architecture",
        "algorithm",
        "algorithms",
        "system",
        "implementation",
        "training",
        "formulation",
        "proposed method",
        "our method",
    ],
    "results": [
        "experiment",
        "experiments",
        "experimental setup",
        "evaluation",
        "results",
        "ablation",
        "empirical results",
    ],
    "conclusion": [
        "discussion",
        "conclusion",
        "conclusions",
        "limitations",
        "limitation",
        "future work",
    ],
    "references": [
        "references",
        "bibliography",
    ],
}


STRUCTURAL_ROLE_ALIASES = {
    "abstract": [
        "abstract",
    ],
    "introduction": [
        "introduction",
        "background",
        "motivation",
        "preliminaries",
        "related work",
        "relatedwork",
        "literature review",
    ],
    "method": [
        "method",
        "methods",
        "methodology",
        "approach",
        "framework",
        "proposed method",
        "our method",
        "model architecture",
        "architecture",
        "algorithm",
        "system overview",
        "implementation",
        "training",
        "formulation",
    ],
    "results": [
        "experiment",
        "experiments",
        "experimental setup",
        "evaluation",
        "results",
        "analysis",
        "ablation",
        "benchmark",
        "empirical results",
        "case study",
    ],
    "conclusion": [
        "discussion",
        "conclusion",
        "conclusions",
        "limitations",
        "limitation",
        "future work",
    ],
    "references": [
        "references",
        "bibliography",
    ],
}


CONTENT_MARKERS = {
    "introduction": [
        "background",
        "motivation",
        "challenge",
        "prior work",
        "existing work",
        "recent advances",
        "related work",
    ],
    "method": [
        "we propose",
        "we introduce",
        "we present",
        "our framework",
        "our method",
        "architecture",
        "algorithm",
        "module",
        "training objective",
        "implementation",
        "pipeline",
        "procedure",
        "loss function",
    ],
    "results": [
        "experiment",
        "evaluation",
        "results",
        "outperform",
        "achieve",
        "improve",
        "baseline",
        "ablation",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "score",
    ],
    "conclusion": [
        "we conclude",
        "in conclusion",
        "in summary",
        "future work",
        "limitation",
        "limitations",
        "overall",
    ],
}


CONTROL_CHARS_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]")
NUMBERED_HEADING_RE = re.compile(
    r"^\s*((?:\d{1,2}(?:\.\d{1,2}){0,5})|(?:[IVX]{1,8}))[\).]?\s+(.+?)\s*$",
)
CAPTION_RE = re.compile(r"^\s*(figure|fig\.?|table|algorithm|listing)\s*\d+", flags=re.IGNORECASE)


@dataclass
class PageLine:
    page: int
    line_index: int
    global_index: int
    text: str


@dataclass
class BoundarySpan:
    boundary_id: str
    doc_id: str
    index: int
    title: str
    role: str
    start_page: int
    end_page: int
    start_line: int
    end_line: int
    confidence: float
    reasons: list[str]
    text: str
    terms: set[str]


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


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None:
            return default
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(value)
    except Exception:
        return {}


def clean_line(value: Any) -> str:
    text = str(value or "")
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = CONTROL_CHARS_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_block(value: Any) -> str:
    lines = [clean_line(line) for line in str(value or "").splitlines()]
    return normalize_ws("\n".join(line for line in lines if line))


def copy_other_files(src: Path, dst: Path, overwrite: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    table_names = {
        "documents.parquet",
        "sections.parquet",
        "chunks.parquet",
        "section_summaries.parquet",
        "summary_embeddings.parquet",
        "documents.jsonl",
        "sections.jsonl",
        "chunks.jsonl",
        "section_summaries.jsonl",
        "summary_embeddings.jsonl",
        "rag_benchmark.duckdb",
    }
    for item in src.iterdir():
        target = dst / item.name
        if item.name in table_names:
            continue
        if item.is_dir():
            if target.exists() and overwrite:
                shutil.rmtree(target)
            if not target.exists():
                shutil.copytree(item, target)
        else:
            if target.exists() and not overwrite:
                continue
            shutil.copy2(item, target)


def role_from_heading(title: str, allow_descriptive_prefix: bool = False) -> str:
    normalized = normalize_source(title)
    normalized = re.sub(r"^(?:\d{1,2}(?:\.\d{1,2}){0,5}|[ivx]{1,8}|[a-z])[\).]?\s+", "", normalized)
    normalized_compact = normalized.replace(" ", "")
    for role, aliases in STRUCTURAL_ROLE_ALIASES.items():
        for alias in aliases:
            alias_norm = normalize_source(alias)
            alias_compact = alias_norm.replace(" ", "")
            if normalized == alias_norm:
                return role
            if alias_compact and normalized_compact == alias_compact:
                return role
            if re.match(rf"^{re.escape(alias_norm)}\s*[:.\-–—/&()]", normalized):
                return role
            if allow_descriptive_prefix and re.match(rf"^{re.escape(alias_norm)}\b\s+", normalized):
                return role
    return ""


def content_role(text: str, page: int | None) -> tuple[str, float, list[str]]:
    normalized = normalize_source(text[:2400])
    if page is not None and page <= 2 and "abstract" in normalized[:900]:
        return "abstract", 0.66, ["content_abstract_marker"]
    scores: dict[str, int] = {}
    for role, markers in CONTENT_MARKERS.items():
        scores[role] = sum(1 for marker in markers if marker in normalized)
    role, hits = max(scores.items(), key=lambda item: item[1])
    if hits >= 2:
        return role, min(0.68, 0.48 + 0.04 * hits), [f"content_marker:{role}:{hits}"]
    if hits == 1:
        return role, 0.46, [f"content_marker:{role}:1"]
    return "", 0.0, []


def is_bad_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if len(stripped) < 3 or len(stripped) > 150:
        return True
    if CAPTION_RE.match(stripped):
        return True
    if re.search(r"https?://|www\.|@|\bet al\.\b", stripped, flags=re.IGNORECASE):
        return True
    if re.search(r"\[[0-9,\s-]+\]|\([A-Za-z]+ et al\.,?\s*\d{4}", stripped):
        return True
    if stripped.count(",") >= 4 or stripped.count(";") >= 3:
        return True
    if re.search(r"[.!?]\s+[A-Z].{20,}", stripped):
        return True
    if stripped.endswith(".") and len(stripped.split()) > 3:
        return True
    if re.match(r"^\(?\d{4}\)?$", stripped):
        return True
    return False


def heading_candidate(line: str) -> tuple[str, str, float, list[str]] | None:
    if is_bad_heading_line(line):
        return None
    stripped = line.strip(" :-")
    normalized = normalize_source(stripped)
    role = role_from_heading(stripped, allow_descriptive_prefix=False)
    if role:
        confidence = 0.88
        if role in {"abstract", "references"}:
            confidence = 0.94
        return stripped[:120], role, confidence, [f"title_role:{role}", f"text_heading:{stripped[:80]}"]

    numbered = NUMBERED_HEADING_RE.match(stripped)
    if numbered:
        marker = numbered.group(1)
        title = numbered.group(2).strip(" :-")
        if marker.isalpha() and marker.upper() != marker:
            return None
        if is_bad_heading_line(title):
            return None
        word_count = len(title.split())
        alpha_chars = sum(1 for char in title if char.isalpha())
        upper_chars = sum(1 for char in title if char.isupper())
        upper_ratio = upper_chars / max(1, alpha_chars)
        math_symbol_count = sum(1 for char in title if char in "=<>∈∑∞±×÷√{}[]")
        digit_count = sum(1 for char in title if char.isdigit())
        letter_count = sum(1 for char in title if char.isalpha())
        if (
            2 <= word_count <= 12
            and not title.endswith(".")
            and math_symbol_count <= 1
            and digit_count <= max(3, letter_count)
        ):
            inferred_role = role_from_heading(title, allow_descriptive_prefix=True)
            confidence = 0.74 if inferred_role else 0.58
            reasons = [f"text_heading:{stripped[:80]}", "numbered_heading", f"numbered_marker:{marker}"]
            if inferred_role:
                reasons.insert(0, f"title_role:{inferred_role}")
            elif math_symbol_count == 0 and (upper_ratio >= 0.42 or word_count <= 8):
                reasons.append("generic_structural_heading")
            else:
                return None
            return stripped[:120], inferred_role or "body", confidence, reasons

    words = stripped.split()
    alpha_chars = sum(1 for char in stripped if char.isalpha())
    upper_chars = sum(1 for char in stripped if char.isupper())
    upper_ratio = upper_chars / max(1, alpha_chars)
    if 2 <= len(words) <= 8 and upper_ratio >= 0.84 and not stripped.endswith("."):
        inferred_role = role_from_heading(stripped, allow_descriptive_prefix=False)
        if inferred_role:
            reasons = [f"title_role:{inferred_role}", f"text_heading:{stripped[:80]}", "uppercase_heading"]
            return stripped[:120], inferred_role, 0.74, reasons

    if normalized in {"acknowledgements", "acknowledgments", "appendix", "supplementary material"}:
        return stripped[:120], "body", 0.62, [f"text_heading:{stripped[:80]}", "known_back_matter_heading"]
    return None


def heading_major_number(title: str) -> int | None:
    match = re.match(r"^\s*(\d{1,2})(?:\.\d{1,2}){0,5}[\).]?\s+", title or "")
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def read_pdf_lines(path: Path) -> list[PageLine]:
    reader = PdfReader(str(path))
    output: list[PageLine] = []
    global_index = 0
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        for line_index, raw_line in enumerate(text.splitlines()):
            line = clean_line(raw_line)
            if not line:
                continue
            output.append(PageLine(page=page_index, line_index=line_index, global_index=global_index, text=line))
            global_index += 1
    return output


def boundary_terms(text: str, limit: int = 3600) -> set[str]:
    terms = set(content_terms(text[:limit]))
    stop = {
        "paper",
        "method",
        "methods",
        "result",
        "results",
        "model",
        "models",
        "data",
        "table",
        "figure",
        "using",
        "based",
        "show",
        "shows",
        "approach",
        "section",
    }
    return {term for term in terms if len(term) >= 3 and term not in stop}


def build_boundary_spans(doc_id: str, lines: list[PageLine]) -> list[BoundarySpan]:
    if not lines:
        return []

    headings: list[tuple[PageLine, str, str, float, list[str]]] = []
    for line in lines:
        candidate = heading_candidate(line.text)
        if candidate is None:
            continue
        title, role, confidence, reasons = candidate
        if headings and line.global_index - headings[-1][0].global_index <= 2:
            prev_line, prev_title, prev_role, prev_conf, prev_reasons = headings[-1]
            if role != "body" and prev_role == "body":
                headings[-1] = (line, title, role, confidence, reasons)
            elif role == prev_role and normalize_source(title) == normalize_source(prev_title):
                continue
            elif line.text in prev_title or prev_title in line.text:
                continue
        headings.append((line, title, role, confidence, reasons))

    if not headings:
        full_text = "\n".join(line.text for line in lines)
        role, confidence, reasons = content_role(full_text, lines[0].page)
        title = "Document Body"
        return [
            BoundarySpan(
                boundary_id=f"{doc_id}:boundary:0",
                doc_id=doc_id,
                index=0,
                title=title,
                role=role or "body",
                start_page=lines[0].page,
                end_page=lines[-1].page,
                start_line=lines[0].global_index,
                end_line=lines[-1].global_index,
                confidence=confidence or 0.30,
                reasons=reasons or ["no_heading_fallback"],
                text=clean_block(full_text),
                terms=boundary_terms(full_text),
            )
        ]

    spans: list[BoundarySpan] = []
    first_heading_line = headings[0][0]
    if first_heading_line.global_index > lines[0].global_index:
        front_lines = [line for line in lines if line.global_index < first_heading_line.global_index]
        front_text = "\n".join(line.text for line in front_lines)
        role, confidence, reasons = content_role(front_text, front_lines[0].page if front_lines else 1)
        spans.append(
            BoundarySpan(
                boundary_id=f"{doc_id}:boundary:0",
                doc_id=doc_id,
                index=0,
                title="Front Matter",
                role=role or "front_matter",
                start_page=front_lines[0].page,
                end_page=front_lines[-1].page,
                start_line=front_lines[0].global_index,
                end_line=front_lines[-1].global_index,
                confidence=max(0.52, confidence),
                reasons=(reasons or ["front_matter_before_first_heading"]),
                text=clean_block(front_text),
                terms=boundary_terms(front_text),
            )
        )

    line_by_index = {line.global_index: line for line in lines}
    last_line_index = lines[-1].global_index
    current_structural_role = ""
    current_major: int | None = None
    seen_results = False
    for idx, (heading_line, title, role, confidence, reasons) in enumerate(headings):
        next_start = headings[idx + 1][0].global_index if idx + 1 < len(headings) else last_line_index + 1
        span_lines = [
            line_by_index[line_index]
            for line_index in range(heading_line.global_index, next_start)
            if line_index in line_by_index
        ]
        if not span_lines:
            continue
        text = "\n".join(line.text for line in span_lines)
        final_role = role
        final_confidence = confidence
        final_reasons = list(reasons)
        major = heading_major_number(title)
        if (
            final_role == "body"
            and current_structural_role == "introduction"
            and current_major is not None
            and major is not None
            and major > current_major
            and not seen_results
        ):
            final_role = "method"
            final_confidence = max(final_confidence, 0.64)
            final_reasons.append("outline_role:post_intro_pre_results_method")
        if final_role in {"abstract", "introduction", "method", "results", "conclusion", "references"}:
            current_structural_role = final_role
            if major is not None:
                current_major = major
            if final_role == "results":
                seen_results = True
        elif final_role == "body" and current_structural_role and current_structural_role not in {"abstract", "references"}:
            final_role = current_structural_role
            final_confidence = max(final_confidence, 0.60)
            final_reasons.append(f"inherited_parent_role:{current_structural_role}")

        if final_role == "body":
            inferred_role, inferred_confidence, inferred_reasons = content_role(text, span_lines[0].page)
            if inferred_role:
                final_role = inferred_role
                final_confidence = max(final_confidence, inferred_confidence)
                final_reasons.extend(inferred_reasons)
        spans.append(
            BoundarySpan(
                boundary_id=f"{doc_id}:boundary:{len(spans)}",
                doc_id=doc_id,
                index=len(spans),
                title=title,
                role=final_role or "body",
                start_page=span_lines[0].page,
                end_page=span_lines[-1].page,
                start_line=span_lines[0].global_index,
                end_line=span_lines[-1].global_index,
                confidence=round(float(final_confidence), 4),
                reasons=final_reasons[:10],
                text=clean_block(text),
                terms=boundary_terms(text),
            )
        )
    return spans


def page_distance_score(chunk_start: int | None, chunk_end: int | None, span: BoundarySpan) -> float:
    if chunk_start is None:
        return 0.0
    chunk_end = chunk_end or chunk_start
    overlap = max(0, min(chunk_end, span.end_page) - max(chunk_start, span.start_page) + 1)
    if overlap > 0:
        return 0.46 + min(0.18, 0.06 * overlap)
    if chunk_end < span.start_page:
        distance = span.start_page - chunk_end
    else:
        distance = chunk_start - span.end_page
    return max(-0.20, 0.16 - 0.10 * distance)


def chunk_span_overlap_score(chunk_terms: set[str], span: BoundarySpan) -> tuple[float, list[str]]:
    if not chunk_terms or not span.terms:
        return 0.0, []
    hits = sorted(chunk_terms & span.terms)
    denominator = max(5.0, math.sqrt(len(chunk_terms) * len(span.terms)))
    return min(0.42, 0.42 * len(hits) / denominator), hits[:16]


def snippet_match_score(chunk_text: str, span_text: str) -> float:
    chunk_norm = normalize_source(chunk_text[:520])
    span_norm = normalize_source(span_text[:5000])
    if not chunk_norm or not span_norm:
        return 0.0
    words = chunk_norm.split()
    if len(words) >= 10:
        snippet = " ".join(words[:18])
        if snippet and snippet in span_norm:
            return 0.38
        snippet = " ".join(words[8:28])
        if snippet and snippet in span_norm:
            return 0.28
    return 0.0


def choose_span_for_chunk(record: dict[str, Any], spans: list[BoundarySpan]) -> tuple[BoundarySpan | None, dict[str, Any]]:
    if not spans:
        return None, {"score": 0.0, "overlap_terms": [], "reason": "no_spans"}
    page_start = safe_int(record.get("page_start"))
    page_end = safe_int(record.get("page_end"), page_start)
    text = str(record.get("text") or "")
    terms = boundary_terms(text, limit=2200)
    candidates = [
        span
        for span in spans
        if page_start is None
        or page_end is None
        or not (page_end < span.start_page - 1 or page_start > span.end_page + 1)
    ]
    if not candidates:
        candidates = spans

    best_span: BoundarySpan | None = None
    best_detail: dict[str, Any] = {}
    best_score = -999.0
    for span in candidates:
        page_score = page_distance_score(page_start, page_end, span)
        overlap_score, overlap_terms = chunk_span_overlap_score(terms, span)
        snippet_score = snippet_match_score(text, span.text)
        confidence_score = min(0.08, 0.08 * span.confidence)
        score = page_score + overlap_score + snippet_score + confidence_score
        if score > best_score:
            best_score = score
            best_span = span
            best_detail = {
                "score": round(score, 6),
                "page_score": round(page_score, 6),
                "overlap_score": round(overlap_score, 6),
                "snippet_score": round(snippet_score, 6),
                "overlap_terms": overlap_terms,
            }
    return best_span, best_detail


def looks_like_title_or_abstract(text: str, page: int | None) -> bool:
    normalized = normalize_source(text[:1200])
    if "abstract" in normalized[:900] and page is not None and page <= 2:
        return True
    if page is not None and page <= 1 and re.search(
        r"\b(authors?|affiliations?|university|institute|department|corresponding author|abstract)\b",
        normalized,
    ):
        return True
    return False


def looks_like_caption(text: str) -> bool:
    normalized = normalize_source(text[:420])
    return bool(re.search(r"\b(figure|fig|table)\s*\d+\b", normalized))


def display_locator(title: str, page_start: Any, page_end: Any, role: str) -> str:
    start = safe_int(page_start)
    end = safe_int(page_end, start)
    pages = f"p.{start}" if start == end or end is None else f"pp.{start}-{end}"
    cleaned_title = normalize_ws(title)[:80] or role or "body"
    return f"{cleaned_title} ({pages})" if start is not None else cleaned_title


def backfill_chunks(chunks: pd.DataFrame, spans_by_doc: dict[str, list[BoundarySpan]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in chunks.replace({pd.NA: None}).to_dict(orient="records"):
        spans = spans_by_doc.get(str(record.get("doc_id") or ""), [])
        span, detail = choose_span_for_chunk(record, spans)
        text = str(record.get("text") or "")
        page_start = safe_int(record.get("page_start"))
        page_end = safe_int(record.get("page_end"), page_start)
        role = span.role if span else "body"
        confidence = span.confidence if span else 0.30
        reasons = list(span.reasons if span else ["no_boundary_span"])
        if span:
            reasons.append(f"pdf_heading_v2_assignment:{detail.get('score', 0.0)}")

        if role in {"body", "front_matter"}:
            inferred_role, inferred_confidence, inferred_reasons = content_role(text, page_start)
            if inferred_role and inferred_confidence > confidence:
                role = inferred_role
                confidence = inferred_confidence
                reasons.extend(inferred_reasons)

        is_abstract = looks_like_title_or_abstract(text, page_start)
        is_caption = looks_like_caption(text)
        if is_abstract and role in {"body", "front_matter"}:
            role = "abstract"
            confidence = max(confidence, 0.66)
            reasons.append("chunk_title_or_abstract_like")

        record["display_section_role"] = role or "body"
        record["display_section_title"] = span.title if span else str(record.get("path") or "").rsplit("/", 1)[-1]
        record["display_page"] = span.start_page if span else page_start
        record["display_locator"] = display_locator(record["display_section_title"], page_start, page_end, record["display_section_role"])
        record["locator_confidence"] = round(float(confidence), 4)
        record["is_title_or_abstract_like"] = bool(is_abstract)
        record["is_caption_like"] = bool(is_caption)
        record["section_boundary_id"] = span.boundary_id if span else ""
        record["section_boundary_source"] = "pdf_heading_v2" if span else "fallback"
        record["section_boundary_reasons"] = json.dumps(
            {
                "span_title": span.title if span else "",
                "span_role": span.role if span else "",
                "assignment": detail,
            },
            ensure_ascii=False,
        )
        record["section_metadata_reasons"] = json.dumps(reasons[:14], ensure_ascii=False)
        rows.append(record)
    return pd.DataFrame(rows)


def summarize_chunk_roles(chunks: pd.DataFrame) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for section_id, group in chunks.groupby("section_id", dropna=False):
        weighted: dict[str, float] = defaultdict(float)
        first_by_role: dict[str, dict[str, Any]] = {}
        for row in group.replace({pd.NA: None}).to_dict(orient="records"):
            role = str(row.get("display_section_role") or "body")
            try:
                confidence = float(row.get("locator_confidence") or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            weighted[role] += max(0.1, confidence)
            first_by_role.setdefault(role, row)
        best_role = max(weighted.items(), key=lambda item: item[1])[0] if weighted else "body"
        representative = first_by_role.get(best_role) or {}
        output[str(section_id)] = {
            "display_section_role": best_role,
            "display_section_title": representative.get("display_section_title") or "",
            "display_page": representative.get("display_page"),
            "display_locator": display_locator(
                str(representative.get("display_section_title") or best_role),
                representative.get("page_start"),
                representative.get("page_end"),
                best_role,
            ),
            "locator_confidence": round(float(weighted.get(best_role, 0.0)) / max(1, len(group)), 4),
            "is_title_or_abstract_like": bool(group.get("is_title_or_abstract_like", pd.Series(dtype=bool)).astype(bool).any()),
            "is_caption_like": bool(group.get("is_caption_like", pd.Series(dtype=bool)).astype(bool).any()),
            "section_metadata_reasons": json.dumps(["section_majority_from_chunks_v2"], ensure_ascii=False),
        }
    return output


def backfill_sections(sections: pd.DataFrame, chunks: pd.DataFrame) -> pd.DataFrame:
    section_meta = summarize_chunk_roles(chunks)
    rows: list[dict[str, Any]] = []
    for record in sections.replace({pd.NA: None}).to_dict(orient="records"):
        meta = section_meta.get(str(record.get("section_id") or "")) or {}
        for key, value in meta.items():
            record[key] = value
        metadata = parse_metadata(record.get("metadata"))
        metadata["display_section_upgrade"] = {
            "script": "src/upgrade_pdf_section_boundaries_v2.py",
            "version": "v2",
            "source": "pdf_heading_boundary_backfill",
        }
        record["metadata"] = json.dumps(metadata, ensure_ascii=False)
        rows.append(record)
    return pd.DataFrame(rows)


def backfill_summary_like(df: pd.DataFrame, sections: pd.DataFrame) -> pd.DataFrame:
    section_meta = {
        str(row.get("section_id")): row
        for row in sections.replace({pd.NA: None}).to_dict(orient="records")
    }
    rows: list[dict[str, Any]] = []
    keys = [
        "display_section_role",
        "display_section_title",
        "display_page",
        "display_locator",
        "locator_confidence",
        "is_title_or_abstract_like",
        "is_caption_like",
    ]
    for record in df.replace({pd.NA: None}).to_dict(orient="records"):
        section = section_meta.get(str(record.get("section_id") or "")) or {}
        for key in keys:
            record[key] = section.get(key)
        rows.append(record)
    return pd.DataFrame(rows)


def write_tables(
    out_dir: Path,
    docs: pd.DataFrame,
    sections: pd.DataFrame,
    chunks: pd.DataFrame,
    summaries: pd.DataFrame,
    embeddings: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(out_dir / "documents.parquet", index=False)
    sections.to_parquet(out_dir / "sections.parquet", index=False)
    chunks.to_parquet(out_dir / "chunks.parquet", index=False)
    summaries.to_parquet(out_dir / "section_summaries.parquet", index=False)
    embeddings.to_parquet(out_dir / "summary_embeddings.parquet", index=False)

    write_jsonl(out_dir / "documents.jsonl", docs.replace({pd.NA: None}).to_dict(orient="records"))
    write_jsonl(out_dir / "sections.jsonl", sections.replace({pd.NA: None}).to_dict(orient="records"))
    write_jsonl(out_dir / "chunks.jsonl", chunks.replace({pd.NA: None}).to_dict(orient="records"))
    write_jsonl(out_dir / "section_summaries.jsonl", summaries.replace({pd.NA: None}).to_dict(orient="records"))
    write_jsonl(out_dir / "summary_embeddings.jsonl", embeddings.replace({pd.NA: None}).to_dict(orient="records"))

    db_path = out_dir / "rag_benchmark.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    for name, df in [
        ("documents", docs),
        ("sections", sections),
        ("chunks", chunks),
        ("section_summaries", summaries),
        ("summary_embeddings", embeddings),
    ]:
        con.register(f"{name}_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_df")
    con.close()


def build_spans_for_docs(docs: pd.DataFrame) -> tuple[dict[str, list[BoundarySpan]], list[dict[str, Any]]]:
    spans_by_doc: dict[str, list[BoundarySpan]] = {}
    diagnostics: list[dict[str, Any]] = []
    for record in docs.replace({pd.NA: None}).to_dict(orient="records"):
        doc_id = str(record.get("doc_id") or "")
        raw_path = Path(str(record.get("raw_source_path") or ""))
        started = time.perf_counter()
        try:
            lines = read_pdf_lines(raw_path)
            spans = build_boundary_spans(doc_id, lines)
            status = "ok"
            error = ""
        except Exception as exc:
            lines = []
            spans = []
            status = "error"
            error = str(exc)
        spans_by_doc[doc_id] = spans
        role_counts = Counter(span.role for span in spans)
        diagnostics.append(
            {
                "doc_id": doc_id,
                "title": record.get("title"),
                "raw_source_path": str(raw_path),
                "status": status,
                "error": error,
                "line_count": len(lines),
                "span_count": len(spans),
                "role_counts": dict(role_counts.most_common()),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "sample_spans": [
                    {
                        "title": span.title,
                        "role": span.role,
                        "pages": [span.start_page, span.end_page],
                        "confidence": span.confidence,
                        "reasons": span.reasons[:4],
                    }
                    for span in spans[:8]
                ],
            }
        )
    return spans_by_doc, diagnostics


def summarize(spans_by_doc: dict[str, list[BoundarySpan]], chunks: pd.DataFrame, elapsed: float, diagnostics: list[dict[str, Any]]) -> dict[str, Any]:
    spans = [span for doc_spans in spans_by_doc.values() for span in doc_spans]
    strong_heading_chunks = 0
    for value in chunks.get("section_metadata_reasons", []):
        reasons = []
        try:
            reasons = json.loads(value) if isinstance(value, str) else value
        except Exception:
            reasons = []
        if any(str(reason).startswith("title_role:") for reason in reasons or []):
            strong_heading_chunks += 1
    return {
        "documents": len(spans_by_doc),
        "documents_with_spans": sum(1 for doc_spans in spans_by_doc.values() if doc_spans),
        "boundary_spans": len(spans),
        "chunks": int(len(chunks)),
        "elapsed_seconds": round(elapsed, 3),
        "span_role_counts": dict(Counter(span.role for span in spans).most_common()),
        "chunk_role_counts": dict(Counter(str(value) for value in chunks.get("display_section_role", [])).most_common()),
        "avg_chunk_locator_confidence": float(chunks["locator_confidence"].mean()) if "locator_confidence" in chunks else 0.0,
        "strong_heading_chunks": strong_heading_chunks,
        "title_or_abstract_like_chunks": int(chunks["is_title_or_abstract_like"].sum()) if "is_title_or_abstract_like" in chunks else 0,
        "caption_like_chunks": int(chunks["is_caption_like"].sum()) if "is_caption_like" in chunks else 0,
        "doc_parse_errors": [item for item in diagnostics if item.get("status") != "ok"][:20],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill full-PDF artifacts with heading-preserving section boundaries.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    if args.out_dir.exists() and args.overwrite:
        shutil.rmtree(args.out_dir)
    copy_other_files(args.artifacts_dir, args.out_dir, overwrite=args.overwrite)

    docs = pd.read_parquet(args.artifacts_dir / "documents.parquet")
    sections = pd.read_parquet(args.artifacts_dir / "sections.parquet")
    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    summaries = pd.read_parquet(args.artifacts_dir / "section_summaries.parquet")
    embeddings = pd.read_parquet(args.artifacts_dir / "summary_embeddings.parquet")

    spans_by_doc, diagnostics = build_spans_for_docs(docs)
    upgraded_chunks = backfill_chunks(chunks, spans_by_doc)
    upgraded_sections = backfill_sections(sections, upgraded_chunks)
    upgraded_summaries = backfill_summary_like(summaries, upgraded_sections)
    upgraded_embeddings = backfill_summary_like(embeddings, upgraded_sections)
    write_tables(args.out_dir, docs, upgraded_sections, upgraded_chunks, upgraded_summaries, upgraded_embeddings)

    summary = summarize(spans_by_doc, upgraded_chunks, time.perf_counter() - started, diagnostics)
    summary["source_artifacts_dir"] = str(args.artifacts_dir)
    summary["out_dir"] = str(args.out_dir)
    summary["parser"] = {
        "script": "src/upgrade_pdf_section_boundaries_v2.py",
        "version": "v2",
        "strategy": "preserve_linebreak_pdf_heading_spans_plus_chunk_text_overlap",
    }
    (args.out_dir / "section_boundary_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_jsonl(args.out_dir / "section_boundary_v2_doc_diagnostics.jsonl", diagnostics)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
