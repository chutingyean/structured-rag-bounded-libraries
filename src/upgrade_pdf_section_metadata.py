from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

try:
    from .chunking import normalize_ws
    from .retrievers.semble_search import SECTION_ROLE_MARKERS
    from .retrievers.tree_routed import normalize_source
except ImportError:  # pragma: no cover
    from chunking import normalize_ws
    from retrievers.semble_search import SECTION_ROLE_MARKERS
    from retrievers.tree_routed import normalize_source


ROLE_ALIASES = {
    "introduction": [
        "introduction",
        "background",
        "motivation",
        "preliminaries",
        "related work",
    ],
    "method": [
        "method",
        "methods",
        "methodology",
        "approach",
        "framework",
        "model",
        "algorithm",
        "architecture",
        "system",
        "implementation",
        "training",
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
    ],
    "conclusion": [
        "conclusion",
        "conclusions",
        "discussion",
        "limitations",
        "limitation",
        "future work",
    ],
    "references": ["references", "bibliography"],
    "abstract": ["abstract"],
}


HEADING_RE = re.compile(
    r"(?im)(?:^|[\n\r])\s*"
    r"(?:(?:\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,6}|[A-Z])[\).]?\s+)?"
    r"(abstract|introduction|background|related work|method(?:s|ology)?|approach|framework|model|algorithm|architecture|system|implementation|training|experiments?|experimental setup|evaluation|results?|analysis|ablation|benchmark|discussion|limitations?|conclusions?|future work|references|bibliography)"
    r"\b[^\n\r]{0,90}"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(value)
    except Exception:
        return {}


def role_from_heading(title: str) -> str:
    normalized = normalize_source(title)
    for role, aliases in ROLE_ALIASES.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", normalized) for alias in aliases):
            return role
    return ""


def section_title_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    for match in HEADING_RE.finditer(text or ""):
        heading = normalize_ws(match.group(0)).strip(" .:-")
        if 3 <= len(heading) <= 120:
            candidates.append(heading)
    output: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        key = normalize_source(item)
        if key and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def looks_like_title_or_abstract(text: str, page: int | None) -> bool:
    normalized = normalize_source(text[:1600])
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


def text_role_score(role: str, text: str, title: str = "") -> float:
    normalized = normalize_source(f"{title} {text[:2400]}")
    markers = ROLE_ALIASES.get(role, []) + SECTION_ROLE_MARKERS.get(role, [])
    hits = sum(1 for marker in markers if marker and marker in normalized)
    if not hits:
        return 0.0
    return min(0.45, 0.14 + 0.035 * hits)


def infer_display_role(title: str, text: str, start_page: int | None, end_page: int | None) -> tuple[str, float, list[str]]:
    reasons: list[str] = []
    title_role = role_from_heading(title)
    if title_role:
        confidence = 0.78
        reasons.append(f"title_role:{title_role}")
        if title_role in {"abstract", "references"}:
            confidence = 0.90
        return title_role, confidence, reasons

    headings = section_title_candidates(text[:5000])
    for heading in headings:
        role = role_from_heading(heading)
        if role:
            reasons.append(f"text_heading:{heading[:80]}")
            return role, 0.72, reasons

    page = start_page
    if looks_like_title_or_abstract(text, page):
        return "abstract", 0.68, ["title_or_abstract_like"]

    role_scores = {
        role: text_role_score(role, text, title)
        for role in ("introduction", "method", "results", "conclusion")
    }
    best_role, best_score = max(role_scores.items(), key=lambda item: item[1])
    if best_score >= 0.18:
        reasons.append(f"marker_score:{best_score:.3f}")
        confidence = min(0.70, 0.42 + best_score)
        return best_role, confidence, reasons

    if page is not None:
        if page <= 2:
            return "front_matter", 0.58, ["early_page_fallback"]
        if page >= 12:
            return "body", 0.36, ["late_page_body_fallback"]
    return "body", 0.30, ["unknown_body_fallback"]


def display_locator(path: str, title: str, page_start: Any, page_end: Any, role: str) -> str:
    start = safe_int(page_start)
    end = safe_int(page_end)
    pages = f"p.{start}" if start == end or end is None else f"pp.{start}-{end}"
    cleaned_title = normalize_ws(title)[:80] or role or "body"
    return f"{cleaned_title} ({pages})" if start is not None else cleaned_title


def upgrade_sections(sections: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in sections.replace({pd.NA: None}).to_dict(orient="records"):
        text = str(record.get("summary") or "")
        title = str(record.get("title") or "")
        start_page = safe_int(record.get("start_page"))
        end_page = safe_int(record.get("end_page"))
        role, confidence, reasons = infer_display_role(title, text, start_page, end_page)
        metadata = parse_metadata(record.get("metadata"))
        metadata["display_section_upgrade"] = {
            "script": "src/upgrade_pdf_section_metadata.py",
            "version": "v1",
            "reasons": reasons,
        }
        record["display_section_role"] = role
        record["display_section_title"] = title
        record["display_page"] = start_page
        record["display_locator"] = display_locator(str(record.get("path") or ""), title, start_page, end_page, role)
        record["locator_confidence"] = round(confidence, 4)
        record["is_title_or_abstract_like"] = looks_like_title_or_abstract(text, start_page)
        record["is_caption_like"] = looks_like_caption(text)
        record["metadata"] = json.dumps(metadata, ensure_ascii=False)
        rows.append(record)
    return pd.DataFrame(rows)


def upgrade_chunks(chunks: pd.DataFrame, sections: pd.DataFrame) -> pd.DataFrame:
    section_meta = {
        str(row.get("section_id")): row
        for row in sections.replace({pd.NA: None}).to_dict(orient="records")
    }
    rows: list[dict[str, Any]] = []
    for record in chunks.replace({pd.NA: None}).to_dict(orient="records"):
        section = section_meta.get(str(record.get("section_id"))) or {}
        text = str(record.get("text") or "")
        page_start = safe_int(record.get("page_start"))
        page_end = safe_int(record.get("page_end"))
        section_role = str(section.get("display_section_role") or "")
        role, confidence, reasons = infer_display_role(str(section.get("display_section_title") or ""), text, page_start, page_end)
        if section_role and section_role not in {"body", "front_matter"}:
            role = section_role
            try:
                confidence = max(confidence, float(section.get("locator_confidence") or 0.0) * 0.92)
            except (TypeError, ValueError):
                pass
            reasons.insert(0, f"section_role:{section_role}")
        is_abstract = looks_like_title_or_abstract(text, page_start)
        is_caption = looks_like_caption(text)
        if is_abstract:
            role = "abstract" if role in {"body", "front_matter", ""} else role
            confidence = max(confidence, 0.65)
            reasons.append("chunk_title_or_abstract_like")
        record["display_section_role"] = role or "body"
        record["display_section_title"] = section.get("display_section_title") or section.get("title") or ""
        record["display_page"] = page_start
        record["display_locator"] = display_locator(str(record.get("path") or ""), str(record.get("display_section_title") or ""), page_start, page_end, str(record.get("display_section_role") or ""))
        record["locator_confidence"] = round(float(confidence), 4)
        record["is_title_or_abstract_like"] = bool(is_abstract)
        record["is_caption_like"] = bool(is_caption)
        record["section_metadata_reasons"] = reasons[:8]
        rows.append(record)
    return pd.DataFrame(rows)


def upgrade_summaries(df: pd.DataFrame, sections: pd.DataFrame) -> pd.DataFrame:
    section_meta = {
        str(row.get("section_id")): row
        for row in sections.replace({pd.NA: None}).to_dict(orient="records")
    }
    rows: list[dict[str, Any]] = []
    for record in df.replace({pd.NA: None}).to_dict(orient="records"):
        section = section_meta.get(str(record.get("section_id"))) or {}
        for key in (
            "display_section_role",
            "display_section_title",
            "display_page",
            "display_locator",
            "locator_confidence",
            "is_title_or_abstract_like",
            "is_caption_like",
        ):
            record[key] = section.get(key)
        rows.append(record)
    return pd.DataFrame(rows)


def copy_other_files(src: Path, dst: Path, overwrite: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.name in {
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
        }:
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


def write_tables(out_dir: Path, docs: pd.DataFrame, sections: pd.DataFrame, chunks: pd.DataFrame, summaries: pd.DataFrame, embeddings: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(out_dir / "documents.parquet", index=False)
    sections.to_parquet(out_dir / "sections.parquet", index=False)
    chunks_for_parquet = chunks.copy()
    if "section_metadata_reasons" in chunks_for_parquet.columns:
        chunks_for_parquet["section_metadata_reasons"] = chunks_for_parquet["section_metadata_reasons"].apply(
            lambda value: json.dumps(value if isinstance(value, list) else [], ensure_ascii=False)
        )
    chunks_for_parquet.to_parquet(out_dir / "chunks.parquet", index=False)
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
        ("chunks", chunks_for_parquet),
        ("section_summaries", summaries),
        ("summary_embeddings", embeddings),
    ]:
        con.register(f"{name}_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_df")
    con.close()


def summarize(sections: pd.DataFrame, chunks: pd.DataFrame, elapsed: float) -> dict[str, Any]:
    section_roles = Counter(str(value) for value in sections.get("display_section_role", []))
    chunk_roles = Counter(str(value) for value in chunks.get("display_section_role", []))
    return {
        "sections": int(len(sections)),
        "chunks": int(len(chunks)),
        "elapsed_seconds": round(elapsed, 3),
        "section_role_counts": dict(section_roles.most_common()),
        "chunk_role_counts": dict(chunk_roles.most_common()),
        "avg_chunk_locator_confidence": float(chunks["locator_confidence"].mean()) if "locator_confidence" in chunks else 0.0,
        "title_or_abstract_like_chunks": int(chunks["is_title_or_abstract_like"].sum()) if "is_title_or_abstract_like" in chunks else 0,
        "caption_like_chunks": int(chunks["is_caption_like"].sum()) if "is_caption_like" in chunks else 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Derive section-role display metadata for full-PDF artifacts.")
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

    upgraded_sections = upgrade_sections(sections)
    upgraded_chunks = upgrade_chunks(chunks, upgraded_sections)
    upgraded_summaries = upgrade_summaries(summaries, upgraded_sections)
    upgraded_embeddings = upgrade_summaries(embeddings, upgraded_sections)
    write_tables(args.out_dir, docs, upgraded_sections, upgraded_chunks, upgraded_summaries, upgraded_embeddings)
    summary = summarize(upgraded_sections, upgraded_chunks, time.perf_counter() - started)
    summary["source_artifacts_dir"] = str(args.artifacts_dir)
    summary["out_dir"] = str(args.out_dir)
    (args.out_dir / "section_metadata_upgrade_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
