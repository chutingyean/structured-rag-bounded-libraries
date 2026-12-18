from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .build_fulltext_paperlib import write_tables
    from .build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from .chunking import normalize_ws, short_summary, token_windows
    from .generate_summary_embeddings import hashing_embedding
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from build_fulltext_paperlib import write_tables
    from build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from chunking import normalize_ws, short_summary, token_windows
    from generate_summary_embeddings import hashing_embedding
    from ingest import stable_id


DEFAULT_NOTE_PATHS = [
    Path("plan.md"),
    Path("benchmark_architecture.md"),
    Path("BENCHMARK_QUICKSTART.md"),
    Path("BENCHMARK_REGISTRY.md"),
    Path("BIG_RUN_SUMMARY.md"),
    Path("PRODUCT_PLANNING_REPORT.md"),
    Path("RESEARCH_REPORT.md"),
    Path("STRUCTURED_RAG_CONVERGENCE_PLAN.md"),
    Path("results_fullpdf_convergence_final/STRUCTURED_RAG_FINAL_CONVERGENCE_REPORT.md"),
    Path("results_fullpdf_convergence_final/RAPTOR_PAGEINDEX_LOCAL_BASELINE_REPORT.md"),
    Path("results_fullpdf_convergence_final/MIXED_CORPUS_AND_AUDIT_REPORT.md"),
    Path("results_fullpdf_convergence_final/ANSWER_LAYER_GPT5_CLAIM_GUARD_REPORT.md"),
    Path("results_fullpdf_convergence_final/SECTION_ROLE_REPAIR_REPORT.md"),
    Path("results_fullpdf_convergence_final/JUDGE_PROTOCOL_REPORT.md"),
    Path("results_fullpdf_convergence_final/EXTERNAL_AND_MIXED_BENCHMARK_STATUS.md"),
    Path("results_fullpdf_convergence_final/PAGEINDEX_RAPTOR_REPRODUCIBILITY_PLAN.md"),
    Path("results_fullpdf_convergence_final/lifecycle_cost_v1/PAPERLIB_LIFECYCLE_COST_REPORT.md"),
    Path("REF/arag/README.md"),
    Path("REF/PageIndex/README.md"),
    Path("REF/raptor/README.md"),
    Path("benchmarks/arag_rag_test/README.md"),
]


DOC_TYPE_BY_PATH = [
    ("EXPERIMENT_LOG", "experiment_log"),
    ("RESEARCH_REPORT", "research_report"),
    ("CONVERGENCE", "convergence_plan"),
    ("PRODUCT", "product_plan"),
    ("BASELINE", "baseline_report"),
    ("AUDIT", "audit_protocol"),
    ("JUDGE", "audit_protocol"),
    ("LIFECYCLE", "cost_report"),
    ("README", "reference_readme"),
    ("QUICKSTART", "benchmark_note"),
    ("REGISTRY", "benchmark_note"),
    ("plan", "research_plan"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


def clean_text(value: Any) -> str:
    text = str(value or "")
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", text)
    return normalize_ws(text)


def normalize_embedding_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        value = item.get("embedding")
        if not isinstance(value, str):
            item["embedding"] = json.dumps(value, ensure_ascii=False)
        output.append(item)
    return output


def records_for_doc_ids(df: pd.DataFrame, doc_ids: set[str]) -> list[dict[str, Any]]:
    return df[df["doc_id"].astype(str).isin(doc_ids)].replace({pd.NA: None}).to_dict(orient="records")


def select_papers(source_artifacts_dir: Path, count: int) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    docs_df = pd.read_parquet(source_artifacts_dir / "documents.parquet").head(count)
    doc_ids = {str(doc_id) for doc_id in docs_df["doc_id"].tolist()}
    sections = records_for_doc_ids(pd.read_parquet(source_artifacts_dir / "sections.parquet"), doc_ids)
    chunks = records_for_doc_ids(pd.read_parquet(source_artifacts_dir / "chunks.parquet"), doc_ids)
    summaries = records_for_doc_ids(pd.read_parquet(source_artifacts_dir / "section_summaries.parquet"), doc_ids)
    embeddings = records_for_doc_ids(pd.read_parquet(source_artifacts_dir / "summary_embeddings.parquet"), doc_ids)

    paper_docs = docs_df.replace({pd.NA: None}).to_dict(orient="records")
    source_ids = {str(row.get("source_id") or "") for row in paper_docs}
    source_manifest: list[dict[str, Any]] = []
    source_manifest_path = source_artifacts_dir / "source_manifest.jsonl"
    if source_manifest_path.exists():
        source_manifest = [
            row for row in read_jsonl(source_manifest_path)
            if str(row.get("source_id") or "") in source_ids
        ]

    concept_payload: dict[str, Any] = {}
    concept_path = source_artifacts_dir / "concept_hints.generated.json"
    if concept_path.exists():
        concept_payload = json.loads(concept_path.read_text(encoding="utf-8"))
    return paper_docs, sections, chunks, summaries, embeddings, source_manifest, concept_payload


def doc_type_for_path(path: Path) -> str:
    key = str(path).replace("\\", "/").upper()
    for marker, doc_type in DOC_TYPE_BY_PATH:
        if marker.upper() in key:
            return doc_type
    return "lab_note"


def title_for_note(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title[:140]
    return path.stem.replace("_", " ").replace("-", " ").strip().title() or path.name


def split_markdown_sections(text: str, max_section_tokens: int) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "Document Overview"
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines, current_title
        body = clean_text("\n".join(current_lines))
        if body:
            sections.append((current_title[:100], [body]))
        current_lines = []

    for line in lines:
        heading = re.match(r"^\s{0,3}#{1,3}\s+(.+?)\s*$", line)
        if heading and current_lines:
            flush()
            current_title = clean_text(heading.group(1))[:100] or "Section"
            continue
        current_lines.append(line)
        if len(" ".join(current_lines).split()) >= max_section_tokens:
            flush()
            current_title = f"{current_title} continued"
    flush()

    if not sections:
        cleaned = clean_text(text)
        if not cleaned:
            return []
        words = cleaned.split()
        for start in range(0, len(words), max_section_tokens):
            body = " ".join(words[start : start + max_section_tokens])
            sections.append((f"Text Window {len(sections) + 1}", [body]))
    return [(title, body_parts[0]) for title, body_parts in sections]


def material_record(path: Path, root: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(text)
    rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    doc_type = doc_type_for_path(path)
    title = title_for_note(path, text)
    source_sha = sha256_text(text)
    source_id = stable_id("local-real", rel, source_sha)
    doc_id = stable_id(source_id, title)
    path_slug = "/".join(slugify(part, "part") for part in rel.split("/")[:-1])
    kb_path = f"/mixed_local_real/lab_materials/{doc_type}/{path_slug}/{slugify(title, doc_id)}"
    aliases = dedupe_strings(
        [
            title,
            path.stem,
            rel,
            doc_type.replace("_", " "),
            "structured rag",
            "research graph",
            "paper library",
            "citation verification",
            "pageindex",
            "raptor",
        ],
        limit=60,
    )
    metadata = {
        "aliases": aliases,
        "authors": ["Local Research Workspace"],
        "primary_category": f"local.{doc_type}",
        "categories": ["mixed.local_real", "local.research_material", f"local.{doc_type}"],
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime)),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime)),
        "source_collection": "mixed_local_real_research_archive_v1",
        "local_real": True,
        "synthetic": False,
        "material_type": doc_type,
        "project": "structured_rag_research",
        "project_title": "Structured RAG Research Workspace",
        "source_pointer": {
            "source_id": source_id,
            "source_sha256": source_sha,
            "raw_source_path": str(path.resolve()),
        },
    }
    return {
        "doc_id": doc_id,
        "source_id": source_id,
        "source_sha256": source_sha,
        "source_path": path,
        "relative_path": rel,
        "path": kb_path,
        "filename": path.name,
        "title": title,
        "doc_type": doc_type,
        "text": text,
        "metadata": metadata,
    }


def add_materials(
    material_records: list[dict[str, Any]],
    out_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    max_section_tokens: int,
    generated_at: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[str]],
    dict[str, Any],
]:
    raw_dir = out_dir / "raw_sources" / "local_materials"
    raw_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    structured_catalog: dict[str, Any] = {}

    for record in material_records:
        stored_path = raw_dir / f"{record['source_sha256']}{Path(record['filename']).suffix or '.txt'}"
        if not stored_path.exists():
            shutil.copy2(record["source_path"], stored_path)
        metadata = dict(record["metadata"])
        metadata["source_pointer"] = {
            **(metadata.get("source_pointer") or {}),
            "raw_source_path": str(stored_path.resolve()),
        }
        document = {
            "doc_id": record["doc_id"],
            "source_id": record["source_id"],
            "source_sha256": record["source_sha256"],
            "path": record["path"],
            "filename": record["filename"],
            "title": record["title"],
            "doc_type": record["doc_type"],
            "source_uri": str(record["source_path"].resolve()),
            "raw_source_path": str(stored_path.resolve()),
            "page_count": 1,
            "metadata": json.dumps(metadata, ensure_ascii=False),
        }
        documents.append(document)
        source_manifest.append(
            {
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "original_path": str(record["source_path"].resolve()),
                "stored_path": str(stored_path.resolve()),
                "original_filename": record["filename"],
                "doc_type": record["doc_type"],
                "file_size": stored_path.stat().st_size,
                "ingested_at_unix": generated_at,
                "extractor": "local_markdown_text_v1",
                "synthetic": False,
            }
        )

        record_for_catalog = {
            "title": record["title"],
            "abstract": record["text"][:3000],
            "authors": metadata.get("authors") or [],
            "primary_category": metadata.get("primary_category"),
            "categories": metadata.get("categories") or [],
            "arxiv_id": record["doc_id"],
        }
        catalog = make_catalog(record_for_catalog)
        section_specs = split_markdown_sections(record["text"], max_section_tokens=max_section_tokens)
        for section_index, (section_title, section_text) in enumerate(section_specs, start=1):
            section_id = stable_id(record["doc_id"], section_title, str(section_index), section_text[:100])
            section_path = f"{record['path']}/{slugify(section_title, f'section-{section_index}')}"
            section = {
                "section_id": section_id,
                "doc_id": record["doc_id"],
                "parent_section_id": None,
                "path": section_path,
                "title": section_title,
                "level": 1,
                "start_page": section_index,
                "end_page": section_index,
                "summary": short_summary(section_title, [section_text]),
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "raw_source_path": str(stored_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "local_real_material_section",
                        "summary_model": "deterministic-extractive-v1",
                        "section_parser": "markdown_heading_window_v1",
                        "doc_type": record["doc_type"],
                        "synthetic": False,
                    },
                    ensure_ascii=False,
                ),
            }
            sections.append(section)
            for chunk_index, window in enumerate(token_windows(section_text, size=chunk_size, overlap=chunk_overlap)):
                chunk_text = clean_text(window.text)
                chunk_id = stable_id(section_id, str(chunk_index), chunk_text[:100])
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": record["doc_id"],
                        "section_id": section_id,
                        "path": section_path,
                        "page_start": section_index,
                        "page_end": section_index,
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                        "source_id": record["source_id"],
                        "source_sha256": record["source_sha256"],
                        "raw_source_path": str(stored_path.resolve()),
                        "metadata": json.dumps(
                            {
                                "token_start": window.token_start,
                                "token_end": window.token_end,
                                "source_pointer": {
                                    "source_id": record["source_id"],
                                    "source_sha256": record["source_sha256"],
                                    "section_id": section_id,
                                },
                                "doc_type": record["doc_type"],
                                "synthetic": False,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            summary_text = normalize_ws(
                " ".join(
                    [
                        record["title"],
                        section_title,
                        section["summary"],
                        metadata.get("primary_category", ""),
                        " ".join(metadata.get("categories") or []),
                        make_summary_text(record_for_catalog, catalog),
                    ]
                )
            )[:3000]
            summary_id = stable_id(section_id, "summary", record["source_sha256"][:12])
            summaries.append(
                {
                    "summary_id": summary_id,
                    "section_id": section_id,
                    "doc_id": record["doc_id"],
                    "source_id": record["source_id"],
                    "source_sha256": record["source_sha256"],
                    "raw_source_path": str(stored_path.resolve()),
                    "path": section_path,
                    "title": section_title,
                    "level": 1,
                    "start_page": section_index,
                    "end_page": section_index,
                    "summary": section["summary"],
                    "summary_text": summary_text,
                    "key_entities": catalog["entities"],
                    "methods": catalog["methods"],
                    "datasets_tools_metrics": catalog["datasets_tools_metrics"],
                    "routing_phrases": dedupe_strings([*catalog["routing_phrases"], *metadata.get("aliases", [])], limit=80),
                    "summary_kind": "local_real_material_summary",
                    "summary_model": "deterministic-extractive-v1",
                    "summary_provider": "deterministic",
                    "summary_target_words": 120,
                    "input_sha256": sha256_text(section_text),
                    "prompt_sha256": "",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {
                        "script": "src/build_mixed_local_real_corpus.py",
                        "provider": "deterministic",
                        "model": "deterministic-extractive-v1",
                        "synthetic": False,
                    },
                    "prompt": "",
                }
            )
            embeddings.append(
                {
                    "embedding_id": stable_id(summary_id, "hashing", record["source_sha256"][:12]),
                    "summary_id": summary_id,
                    "section_id": section_id,
                    "doc_id": record["doc_id"],
                    "source_id": record["source_id"],
                    "source_sha256": record["source_sha256"],
                    "path": section_path,
                    "embedding": hashing_embedding(summary_text, 384),
                    "embedding_dim": 384,
                    "embedding_provider": "hashing",
                    "embedding_model": "hashing-tfidf-style-384",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {
                        "script": "src/build_mixed_local_real_corpus.py",
                        "provider": "hashing",
                        "model": "hashing-tfidf-style-384",
                    },
                }
            )

        hints = dedupe_strings(
            [
                record["title"],
                record["relative_path"],
                record["doc_type"],
                *(metadata.get("aliases") or []),
                *(metadata.get("categories") or []),
                *catalog["core_problem"],
                *catalog["methods"],
                *catalog["entities"],
                *catalog["routing_phrases"],
            ],
            limit=100,
        )
        concept_hints[record["title"]] = hints
        concept_hints[record["doc_id"]] = hints
        structured_catalog[record["title"]] = {
            "doc_alias": record["title"],
            "title_abstract_intro": {
                "core_problem": catalog["core_problem"],
                "methods": catalog["methods"],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
            "method_contribution": {
                "core_problem": catalog["core_problem"][:4],
                "methods": catalog["methods"],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
            "datasets_tools_metrics_entities": {
                "core_problem": [],
                "methods": [],
                "systems": catalog["systems"],
                "datasets": catalog["datasets"],
                "metrics": catalog["metrics"],
                "tools": catalog["tools"],
                "entities": catalog["entities"],
                "routing_phrases": catalog["routing_phrases"],
            },
        }

    return documents, sections, chunks, summaries, embeddings, source_manifest, concept_hints, structured_catalog


def parse_note_paths(root: Path, extra_paths: list[str]) -> list[Path]:
    paths = [root / path for path in DEFAULT_NOTE_PATHS]
    for item in extra_paths:
        item_path = Path(item)
        paths.append(item_path if item_path.is_absolute() else root / item_path)
    seen: set[Path] = set()
    output: list[Path] = []
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.exists() or not resolved.is_file():
            continue
        if resolved.suffix.lower() not in {".md", ".txt"}:
            continue
        seen.add(resolved)
        output.append(resolved)
    return output


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    root = Path.cwd()
    generated_at = int(time.time())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paper_docs, paper_sections, paper_chunks, paper_summaries, paper_embeddings, paper_manifest, paper_concepts = select_papers(
        args.source_artifacts_dir,
        args.paper_count,
    )
    note_paths = parse_note_paths(root, args.extra_note_paths or [])
    if args.material_count:
        note_paths = note_paths[: args.material_count]
    material_records = [material_record(path, root) for path in note_paths]
    (
        material_docs,
        material_sections,
        material_chunks,
        material_summaries,
        material_embeddings,
        material_manifest,
        material_concept_hints,
        material_structured_catalog,
    ) = add_materials(
        material_records,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_section_tokens=args.max_section_tokens,
        generated_at=generated_at,
    )

    documents = [*paper_docs, *material_docs]
    sections = [*paper_sections, *material_sections]
    chunks = [*paper_chunks, *material_chunks]
    summaries = [*paper_summaries, *material_summaries]
    embeddings = [*paper_embeddings, *material_embeddings]
    source_manifest = [*paper_manifest, *material_manifest]

    write_tables(args.out_dir, documents, sections, chunks, summaries, normalize_embedding_rows(embeddings), source_manifest)
    paper_catalog = paper_concepts.get("structured_catalog") or {}
    paper_hints = paper_concepts.get("concept_hints") or {}
    concept_payload = {
        "generator": {
            "provider": "deterministic",
            "model": "mixed-local-real-catalog-v1",
            "source_layers": ["paper full text", "local markdown reports", "local benchmark notes"],
            "generated_at_unix": generated_at,
            "script": "src/build_mixed_local_real_corpus.py",
        },
        "catalog_schema_version": 2,
        "structured_catalog": {**paper_catalog, **material_structured_catalog},
        "concept_hints": {**paper_hints, **material_concept_hints},
        "provenance": {
            "paper_source_artifacts_dir": str(args.source_artifacts_dir),
            "paper_count": len(paper_docs),
            "local_material_count": len(material_docs),
            "synthetic": False,
            "script": "src/build_mixed_local_real_corpus.py",
        },
        "prompts": {},
    }
    (args.out_dir / "concept_hints.generated.json").write_text(
        json.dumps(concept_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    doc_type_counts: dict[str, int] = {}
    for row in documents:
        doc_type = str(row.get("doc_type") or "")
        doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1
    manifest = {
        "benchmark": "mixed_local_real_v1",
        "created_at_unix": generated_at,
        "script": "src/build_mixed_local_real_corpus.py",
        "source_artifacts_dir": str(args.source_artifacts_dir),
        "out_dir": str(args.out_dir),
        "documents": len(documents),
        "paper_documents": len(paper_docs),
        "local_material_documents": len(material_docs),
        "sections": len(sections),
        "chunks": len(chunks),
        "section_summaries": len(summaries),
        "doc_type_counts": doc_type_counts,
        "local_material_paths": [str(path) for path in note_paths],
        "build_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "This local-real corpus uses real local papers and workspace research documents.",
            "No real interview transcripts were found in the workspace, so interview/general qualitative transcript claims remain untested.",
            "Question labels are deterministic silver labels and still need human review for publication-grade answer correctness.",
        ],
    }
    (args.out_dir / "mixed_local_real_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local-real mixed research corpus from papers plus workspace research notes.")
    parser.add_argument("--source-artifacts-dir", type=Path, default=Path("artifacts_fulltext_paperlib_100"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--paper-count", type=int, default=30)
    parser.add_argument("--material-count", type=int, default=20)
    parser.add_argument("--extra-note-paths", nargs="*", default=[])
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--max-section-tokens", type=int, default=900)
    return parser.parse_args()


def main() -> None:
    manifest = build(parse_args())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
