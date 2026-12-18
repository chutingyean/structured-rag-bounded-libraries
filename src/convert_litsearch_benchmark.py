from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

try:
    from .chunking import normalize_ws, token_windows
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, token_windows
    from ingest import stable_id


LITSEARCH_REPO = "princeton-nlp/LitSearch"
CORPUS_FILES = [f"corpus_clean/full-{idx:05d}-of-00006.parquet" for idx in range(6)]
QUERY_FILE = "query/full-00000-of-00001.parquet"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def slugify(value: str, fallback: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return value[:90] or fallback


def read_litsearch_queries() -> pd.DataFrame:
    path = hf_hub_download(LITSEARCH_REPO, QUERY_FILE, repo_type="dataset")
    return pd.read_parquet(path)


def read_litsearch_corpus() -> pd.DataFrame:
    frames = []
    for filename in CORPUS_FILES:
        path = hf_hub_download(LITSEARCH_REPO, filename, repo_type="dataset")
        frames.append(pd.read_parquet(path))
    corpus = pd.concat(frames, ignore_index=True)
    corpus = corpus.drop_duplicates(subset=["corpusid"], keep="first")
    return corpus


def build_artifacts(
    artifacts_dir: Path,
    out_questions: Path,
    limit_docs: int | None,
    limit_questions: int | None,
    include_full_paper: bool,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_sources_dir = artifacts_dir / "raw_sources"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)

    queries = read_litsearch_queries()
    corpus = read_litsearch_corpus()

    gold_corpusids: set[int] = set()
    for ids in queries["corpusids"].tolist():
        for corpusid in list_values(ids):
            try:
                gold_corpusids.add(int(corpusid))
            except (TypeError, ValueError):
                continue

    if limit_questions is not None:
        queries = queries.head(limit_questions).copy()
        gold_corpusids = set()
        for ids in queries["corpusids"].tolist():
            for corpusid in list_values(ids):
                try:
                    gold_corpusids.add(int(corpusid))
                except (TypeError, ValueError):
                    continue

    if limit_docs is not None and limit_docs > 0 and limit_docs < len(corpus):
        gold_rows = corpus[corpus["corpusid"].isin(gold_corpusids)]
        filler = corpus[~corpus["corpusid"].isin(gold_corpusids)].head(max(0, limit_docs - len(gold_rows)))
        corpus = pd.concat([gold_rows, filler], ignore_index=True).drop_duplicates(subset=["corpusid"], keep="first")

    corpusids_available = {int(value) for value in corpus["corpusid"].tolist()}
    queries = queries[
        queries["corpusids"].apply(
            lambda ids: any(int(corpusid) in corpusids_available for corpusid in list_values(ids))
        )
    ].copy()

    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    corpusid_to_doc_id: dict[int, str] = {}

    for idx, row in enumerate(corpus.replace({pd.NA: None}).to_dict(orient="records"), start=1):
        corpusid = int(row["corpusid"])
        title = normalize_ws(str(row.get("title") or f"LitSearch paper {corpusid}"))
        abstract = normalize_ws(str(row.get("abstract") or ""))
        full_paper = normalize_ws(str(row.get("full_paper") or ""))
        citations = list_values(row.get("citations"))
        doc_id = stable_id("litsearch", str(corpusid))
        source_id = stable_id("litsearch", str(corpusid), "source")
        source_sha = stable_id("litsearch", str(corpusid), title, length=64)
        path = f"/litsearch/corpus_clean/{corpusid}/{slugify(title, doc_id)}"
        raw_path = raw_sources_dir / f"{corpusid}.json"
        if not raw_path.exists():
            raw_path.write_text(json.dumps(jsonable(row), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        metadata = {
            "source_collection": "LitSearch",
            "corpusid": corpusid,
            "aliases": [title, str(corpusid)],
            "citations": [int(item) for item in citations if str(item).isdigit()],
            "has_full_paper": bool(full_paper),
            "source_pointer": {
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(raw_path.resolve()),
            },
        }
        documents.append(
            {
                "doc_id": doc_id,
                "source_id": source_id,
                "source_sha256": source_sha,
                "path": path,
                "filename": f"{corpusid}.json",
                "title": title,
                "doc_type": "litsearch_paper",
                "source_uri": f"litsearch://corpus_clean/{corpusid}",
                "raw_source_path": str(raw_path.resolve()),
                "page_count": 1,
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        corpusid_to_doc_id[corpusid] = doc_id

        text_parts = [title, abstract]
        summary = normalize_ws(" ".join(part for part in text_parts if part))
        section_id = stable_id(doc_id, "abstract")
        sections.append(
            {
                "section_id": section_id,
                "doc_id": doc_id,
                "parent_section_id": None,
                "path": f"{path}/Abstract",
                "title": "Abstract",
                "level": 1,
                "start_page": 1,
                "end_page": 1,
                "summary": summary[:2400],
                "source_id": source_id,
                "source_sha256": source_sha,
                "raw_source_path": str(raw_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "title_abstract",
                        "corpusid": corpusid,
                    },
                    ensure_ascii=False,
                ),
            }
        )

        chunk_source_text = full_paper if include_full_paper and full_paper else summary
        if not chunk_source_text:
            chunk_source_text = title
        windows = token_windows(chunk_source_text, size=chunk_size, overlap=chunk_overlap)
        if not windows:
            windows = token_windows(title, size=max(chunk_size, 10), overlap=0)
        for chunk_idx, window in enumerate(windows):
            chunk_id = stable_id(doc_id, str(chunk_idx), window.text[:100])
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "section_id": section_id,
                    "path": f"{path}/Abstract",
                    "page_start": 1,
                    "page_end": 1,
                    "chunk_index": chunk_idx,
                    "text": window.text,
                    "source_id": source_id,
                    "source_sha256": source_sha,
                    "raw_source_path": str(raw_path.resolve()),
                    "metadata": json.dumps(
                        {
                            "token_start": window.token_start,
                            "token_end": window.token_end,
                            "corpusid": corpusid,
                        },
                        ensure_ascii=False,
                    ),
                }
            )

        hint_terms = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", f"{title} {abstract}")[:80]
        concept_hints[title] = [title, str(corpusid), *hint_terms]

    question_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(queries.replace({pd.NA: None}).to_dict(orient="records"), start=1):
        gold_doc_ids = []
        evidence_groups = []
        for corpusid in list_values(row.get("corpusids")):
            corpusid_int = int(corpusid)
            doc_id = corpusid_to_doc_id.get(corpusid_int)
            if not doc_id:
                continue
            gold_doc_ids.append(doc_id)
            evidence_groups.append(
                {
                    "label": f"gold_paper:{corpusid_int}",
                    "doc_id": doc_id,
                    "corpusid": corpusid_int,
                    "terms": [],
                    "mode": "doc_id",
                }
            )
        if not evidence_groups:
            continue
        question_rows.append(
            {
                "id": f"litsearch_{idx:04d}",
                "question": str(row.get("query") or ""),
                "answer": [int(value) for value in list_values(row.get("corpusids"))],
                "query_type": f"litsearch_{row.get('query_set')}",
                "specificity": int(row.get("specificity") or 0),
                "quality": int(row.get("quality") or 0),
                "gold_doc_ids": gold_doc_ids,
                "gold_corpusids": [int(value) for value in list_values(row.get("corpusids"))],
                "evidence_groups": evidence_groups,
                "source_benchmark": "LitSearch",
            }
        )

    pd.DataFrame(documents).to_parquet(artifacts_dir / "documents.parquet", index=False)
    pd.DataFrame(sections).to_parquet(artifacts_dir / "sections.parquet", index=False)
    pd.DataFrame(chunks).to_parquet(artifacts_dir / "chunks.parquet", index=False)
    write_jsonl(artifacts_dir / "documents.jsonl", documents)
    write_jsonl(artifacts_dir / "sections.jsonl", sections)
    write_jsonl(artifacts_dir / "chunks.jsonl", chunks)
    write_jsonl(out_questions, question_rows)
    (artifacts_dir / "concept_hints.generated.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "benchmark": "LitSearch",
                    "repo": LITSEARCH_REPO,
                    "generator": "deterministic_title_abstract_terms",
                    "include_full_paper": include_full_paper,
                },
                "concept_hints": concept_hints,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {
        "benchmark": "LitSearch",
        "repo": LITSEARCH_REPO,
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "questions": len(question_rows),
        "evidence_groups": sum(len(row["evidence_groups"]) for row in question_rows),
        "limit_docs": limit_docs,
        "limit_questions": limit_questions,
        "include_full_paper": include_full_paper,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert LitSearch into local retrieval benchmark artifacts.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts_litsearch"))
    parser.add_argument("--out-questions", type=Path, default=Path("data/litsearch_questions.jsonl"))
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--limit-questions", type=int, default=None)
    parser.add_argument("--include-full-paper", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_artifacts(
        artifacts_dir=args.artifacts_dir,
        out_questions=args.out_questions,
        limit_docs=args.limit_docs,
        limit_questions=args.limit_questions,
        include_full_paper=args.include_full_paper,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
