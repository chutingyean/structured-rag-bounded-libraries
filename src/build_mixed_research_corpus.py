from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

try:
    from .build_fulltext_paperlib import write_tables
    from .build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from .chunking import normalize_ws, token_windows
    from .generate_summary_embeddings import hashing_embedding
    from .ingest import stable_id
except ImportError:  # pragma: no cover
    from build_fulltext_paperlib import write_tables
    from build_paper_library_benchmark import dedupe_strings, make_catalog, make_summary_text, sha256_text, slugify
    from chunking import normalize_ws, token_windows
    from generate_summary_embeddings import hashing_embedding
    from ingest import stable_id


PROJECTS = [
    {
        "slug": "south-labor-policy",
        "title": "Southern Labor Policy Field Study",
        "region": "south",
        "domain": "labor policy",
        "participants": ["Amina Chen", "Bo Lin", "Carlos Wu", "Dina Huang"],
        "themes": ["wage enforcement", "overtime bargaining", "factory inspections", "union trust"],
        "sites": ["Tainan", "Kaohsiung", "Pingtung"],
    },
    {
        "slug": "urban-elder-care",
        "title": "Urban Elder Care Access Study",
        "region": "north",
        "domain": "elder care",
        "participants": ["Ellen Tsai", "Frank Yeh", "Grace Luo", "Henry Kao"],
        "themes": ["clinic transport", "caregiver burnout", "home visits", "digital forms"],
        "sites": ["Taipei", "New Taipei", "Keelung"],
    },
    {
        "slug": "rural-energy-transition",
        "title": "Rural Energy Transition Notes",
        "region": "east",
        "domain": "energy transition",
        "participants": ["Ivy Pan", "Jonas Lee", "Kai Hsu", "Lena Ma"],
        "themes": ["solar leases", "grid reliability", "community meetings", "land rights"],
        "sites": ["Hualien", "Taitung", "Yilan"],
    },
    {
        "slug": "campus-ai-governance",
        "title": "Campus AI Governance Project",
        "region": "central",
        "domain": "AI governance",
        "participants": ["Mina Su", "Noah Wang", "Olivia Chang", "Peter Liu"],
        "themes": ["assessment policy", "student consent", "tool procurement", "faculty workload"],
        "sites": ["Taichung", "Changhua", "Nantou"],
    },
]

ROLE_MARKERS = {
    "interview": "Interview excerpt",
    "field_note": "Field note observation",
    "memo": "Analytic memo",
    "meeting": "Lab meeting decision",
}


def clean_text(text: Any) -> str:
    return normalize_ws(str(text or ""))


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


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


def select_papers(source_artifacts_dir: Path, count: int) -> dict[str, list[dict[str, Any]]]:
    docs = pd.read_parquet(source_artifacts_dir / "documents.parquet").head(count)
    doc_ids = {str(doc_id) for doc_id in docs["doc_id"].tolist()}
    sections = pd.read_parquet(source_artifacts_dir / "sections.parquet")
    chunks = pd.read_parquet(source_artifacts_dir / "chunks.parquet")
    summaries = pd.read_parquet(source_artifacts_dir / "section_summaries.parquet")
    embeddings = pd.read_parquet(source_artifacts_dir / "summary_embeddings.parquet")

    def records(df: pd.DataFrame) -> list[dict[str, Any]]:
        return df[df["doc_id"].astype(str).isin(doc_ids)].to_dict(orient="records")

    return {
        "documents": docs.to_dict(orient="records"),
        "sections": records(sections),
        "chunks": records(chunks),
        "summaries": records(summaries),
        "embeddings": records(embeddings),
    }


def make_source_record(project: dict[str, Any], doc_type: str, index: int, generated_at: int) -> dict[str, Any]:
    participant = project["participants"][index % len(project["participants"])]
    site = project["sites"][index % len(project["sites"])]
    theme = project["themes"][index % len(project["themes"])]
    secondary = project["themes"][(index + 1) % len(project["themes"])]
    title = f"{project['title']} {ROLE_MARKERS[doc_type]} {index + 1:02d}"
    source_date = f"2026-03-{(index % 24) + 1:02d}"
    path = f"/mixed_research/{project['slug']}/{doc_type}/{source_date}/{slugify(title, f'{doc_type}-{index}')}"
    if doc_type == "interview":
        sections = [
            (
                "Interview Context",
                (
                    f"Interview excerpt with {participant} in {site}. The participant describes how {theme} shapes daily decisions. "
                    f"They repeatedly connect {secondary} with trust in local institutions."
                ),
            ),
            (
                "Policy Perception",
                (
                    f"{participant} says that {theme} is the most visible policy pressure in {site}. "
                    f"They report that official guidance arrives late, and workers rely on peer networks before contacting agencies."
                ),
            ),
            (
                "Navigation Strategy",
                (
                    f"The interview records a practical strategy: participants compare notices, ask senior colleagues, and keep dated screenshots. "
                    f"This strategy is used to decide whether {secondary} requires formal escalation."
                ),
            ),
        ]
    elif doc_type == "field_note":
        sections = [
            (
                "Observation Setting",
                (
                    f"Field note from {site} for the {project['domain']} project. The researcher observes a queue, a notice board, and informal advice sharing around {theme}."
                ),
            ),
            (
                "Observed Pattern",
                (
                    f"The key observation is that {theme} becomes actionable only when staff translate policy terms into concrete steps. "
                    f"Participants ignore generic announcements but respond to examples linked to {secondary}."
                ),
            ),
            (
                "Researcher Reflection",
                (
                    f"The note flags a spatial pattern: people closest to the service desk receive faster clarification, while late arrivals depend on second-hand summaries. "
                    f"This may bias interview responses about {theme}."
                ),
            ),
        ]
    elif doc_type == "memo":
        sections = [
            (
                "Analytic Claim",
                (
                    f"Analytic memo for {project['title']}. The current synthesis argues that {theme} is not an isolated complaint but a routing problem across documents, agencies, and informal advisors."
                ),
            ),
            (
                "Evidence Synthesis",
                (
                    f"Across interviews and field notes, {secondary} appears when participants cannot identify which office owns the next action. "
                    f"The memo therefore codes {theme} as a metadata-navigation issue rather than a pure attitude measure."
                ),
            ),
            (
                "Next Step",
                (
                    f"The memo recommends sampling two additional cases in {site} and separating first-hand reports from repeated community summaries before comparing {theme} across regions."
                ),
            ),
        ]
    else:
        sections = [
            (
                "Meeting Decision",
                (
                    f"Lab meeting decision for {project['title']}: prioritize cases where {theme} and {secondary} appear together, because those cases expose cross-document evidence needs."
                ),
            ),
            (
                "Task Assignment",
                (
                    f"The team assigns one member to verify source spans in interviews and another to compare field notes from {site}. "
                    f"The decision is to keep raw transcripts immutable while updating catalog hints."
                ),
            ),
            (
                "Risk Register",
                (
                    f"The main risk is over-reading {theme} from a single participant. The team records a mitigation plan: require one quote, one observation, and one memo link before making a summary claim."
                ),
            ),
        ]

    full_text = "\n\n".join(f"# {title}\n" if idx == 0 else "" + f"## {heading}\n{text}" for idx, (heading, text) in enumerate(sections))
    raw_payload = {
        "title": title,
        "doc_type": doc_type,
        "project": project["slug"],
        "participant": participant,
        "site": site,
        "theme": theme,
        "secondary_theme": secondary,
        "source_date": source_date,
        "generated_at_unix": generated_at,
        "text": full_text,
        "provenance": {
            "script": "src/build_mixed_research_corpus.py",
            "synthetic": True,
            "purpose": "bounded mixed research library robustness benchmark",
        },
    }
    source_sha = sha256_text(json.dumps(raw_payload, ensure_ascii=False, sort_keys=True))
    source_id = stable_id("mixed", project["slug"], doc_type, str(index), source_sha)
    doc_id = stable_id(source_sha, title, path)
    return {
        "doc_id": doc_id,
        "source_id": source_id,
        "source_sha256": source_sha,
        "path": path,
        "filename": f"{slugify(title, doc_id)}.md",
        "title": title,
        "doc_type": doc_type,
        "source_uri": f"synthetic://mixed-research/{project['slug']}/{doc_type}/{index}",
        "raw_payload": raw_payload,
        "sections": sections,
        "metadata": {
            "aliases": [
                title,
                participant,
                f"{participant} {project['domain']}",
                project["title"],
                project["slug"],
                theme,
                secondary,
                site,
            ],
            "authors": ["Synthetic Research Team"],
            "participant": participant,
            "site": site,
            "region": project["region"],
            "project": project["slug"],
            "project_title": project["title"],
            "primary_category": f"mixed.{doc_type}",
            "categories": ["mixed.research", f"mixed.{doc_type}", f"region.{project['region']}"],
            "published_at": f"{source_date}T09:00:00Z",
            "updated_at": f"{source_date}T09:00:00Z",
            "source_collection": "synthetic_mixed_research_library_v1",
            "synthetic": True,
            "domain": project["domain"],
            "themes": [theme, secondary],
        },
    }


def build_synthetic_docs(count: int, generated_at: int) -> list[dict[str, Any]]:
    doc_types = ["interview", "field_note", "memo", "meeting"]
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        project = PROJECTS[idx % len(PROJECTS)]
        doc_type = doc_types[idx % len(doc_types)]
        rows.append(make_source_record(project, doc_type, idx, generated_at))
    return rows


def add_synthetic_to_artifacts(
    synthetic_records: list[dict[str, Any]],
    out_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    generated_at: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], dict[str, Any]]:
    raw_sources_dir = out_dir / "raw_sources"
    raw_sources_dir.mkdir(parents=True, exist_ok=True)
    documents: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    concept_hints: dict[str, list[str]] = {}
    structured_catalog: dict[str, Any] = {}

    for record in synthetic_records:
        raw_path = raw_sources_dir / f"{record['source_sha256']}.md"
        raw_path.write_text(record["raw_payload"]["text"], encoding="utf-8")
        metadata = dict(record["metadata"])
        metadata["source_pointer"] = {
            "source_id": record["source_id"],
            "source_sha256": record["source_sha256"],
            "raw_source_path": str(raw_path.resolve()),
        }
        documents.append(
            {
                "doc_id": record["doc_id"],
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "path": record["path"],
                "filename": record["filename"],
                "title": record["title"],
                "doc_type": record["doc_type"],
                "source_uri": record["source_uri"],
                "raw_source_path": str(raw_path.resolve()),
                "page_count": len(record["sections"]),
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }
        )
        source_manifest.append(
            {
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "original_path": record["source_uri"],
                "stored_path": str(raw_path.resolve()),
                "original_filename": record["filename"],
                "doc_type": record["doc_type"],
                "file_size": raw_path.stat().st_size,
                "ingested_at_unix": generated_at,
                "extractor": "synthetic_text_v1",
            }
        )
        all_section_text = []
        for idx, (heading, text) in enumerate(record["sections"], start=1):
            section_id = stable_id(record["doc_id"], heading, str(idx), text[:80])
            section_path = f"{record['path']}/{slugify(heading, f'section-{idx}')}"
            section = {
                "section_id": section_id,
                "doc_id": record["doc_id"],
                "parent_section_id": None,
                "path": section_path,
                "title": heading,
                "level": 1,
                "start_page": idx,
                "end_page": idx,
                "summary": clean_text(f"{heading}. {text}"),
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "raw_source_path": str(raw_path.resolve()),
                "metadata": json.dumps(
                    {
                        "summary_kind": "mixed_research_section",
                        "summary_model": "deterministic-synthetic-v1",
                        "section_parser": "synthetic_heading_v1",
                        "doc_type": record["doc_type"],
                    },
                    ensure_ascii=False,
                ),
            }
            sections.append(section)
            all_section_text.append(text)
            for chunk_idx, window in enumerate(token_windows(text, size=chunk_size, overlap=chunk_overlap)):
                chunk_id = stable_id(section_id, str(chunk_idx), window.text[:100])
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": record["doc_id"],
                        "section_id": section_id,
                        "path": section_path,
                        "page_start": idx,
                        "page_end": idx,
                        "chunk_index": chunk_idx,
                        "text": clean_text(window.text),
                        "source_id": record["source_id"],
                        "source_sha256": record["source_sha256"],
                        "raw_source_path": str(raw_path.resolve()),
                        "metadata": json.dumps(
                            {
                                "token_start": window.token_start,
                                "token_end": window.token_end,
                                "source_pointer": {
                                    "source_id": record["source_id"],
                                    "source_sha256": record["source_sha256"],
                                    "page_start": idx,
                                    "page_end": idx,
                                    "section_id": section_id,
                                },
                                "doc_type": record["doc_type"],
                                "synthetic": True,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            catalog_record = {
                "title": record["title"],
                "arxiv_id": record["doc_id"],
                "abstract": " ".join(all_section_text),
                "authors": metadata.get("authors") or [],
                "primary_category": metadata.get("primary_category"),
                "categories": metadata.get("categories") or [],
            }
            catalog = make_catalog(catalog_record)
            summary_text = normalize_ws(
                " ".join(
                    [
                        record["title"],
                        heading,
                        text,
                        metadata.get("participant", ""),
                        metadata.get("site", ""),
                        metadata.get("project_title", ""),
                        " ".join(metadata.get("themes") or []),
                        make_summary_text(catalog_record, catalog),
                    ]
                )
            )[:3000]
            summary_id = stable_id(section_id, "summary", record["source_sha256"][:12])
            summary_row = {
                "summary_id": summary_id,
                "section_id": section_id,
                "doc_id": record["doc_id"],
                "source_id": record["source_id"],
                "source_sha256": record["source_sha256"],
                "raw_source_path": str(raw_path.resolve()),
                "path": section_path,
                "title": heading,
                "level": 1,
                "start_page": idx,
                "end_page": idx,
                "summary": section["summary"],
                "summary_text": summary_text,
                "key_entities": catalog["entities"],
                "methods": catalog["methods"],
                "datasets_tools_metrics": catalog["datasets_tools_metrics"],
                "routing_phrases": dedupe_strings([*catalog["routing_phrases"], metadata.get("participant"), metadata.get("site"), *metadata.get("themes", [])], limit=40),
                "summary_kind": "mixed_research_section_summary",
                "summary_model": "deterministic-synthetic-v1",
                "summary_provider": "deterministic",
                "summary_target_words": 120,
                "input_sha256": sha256_text(text),
                "prompt_sha256": "",
                "generated_at_unix": generated_at,
                "cache_hit": False,
                "provenance": {
                    "script": "src/build_mixed_research_corpus.py",
                    "provider": "deterministic",
                    "model": "deterministic-synthetic-v1",
                    "synthetic": True,
                },
                "prompt": "",
            }
            summaries.append(summary_row)
            embedding = hashing_embedding(summary_text, 384)
            embeddings.append(
                {
                    "embedding_id": stable_id(summary_id, "hashing", sha256_text(json.dumps(embedding))),
                    "summary_id": summary_id,
                    "section_id": section_id,
                    "doc_id": record["doc_id"],
                    "source_id": record["source_id"],
                    "source_sha256": record["source_sha256"],
                    "path": section_path,
                    "embedding": embedding,
                    "embedding_dim": 384,
                    "embedding_provider": "hashing",
                    "embedding_model": "hashing-tfidf-style-384",
                    "generated_at_unix": generated_at,
                    "cache_hit": False,
                    "provenance": {
                        "script": "src/build_mixed_research_corpus.py",
                        "provider": "hashing",
                        "model": "hashing-tfidf-style-384",
                    },
                }
            )

        hints = dedupe_strings(
            [
                record["title"],
                record["doc_id"],
                metadata.get("participant"),
                metadata.get("site"),
                metadata.get("region"),
                metadata.get("project_title"),
                metadata.get("domain"),
                *metadata.get("themes", []),
                *metadata.get("categories", []),
            ],
            limit=80,
        )
        concept_hints[record["title"]] = hints
        concept_hints[record["doc_id"]] = hints
        structured_catalog[record["title"]] = {
            "doc_alias": record["title"],
            "core_problem": metadata.get("themes", []),
            "methods": [record["doc_type"], "qualitative coding", "source-span verification"],
            "systems": [metadata.get("project_title")],
            "datasets": [metadata.get("project"), metadata.get("site")],
            "metrics": [],
            "tools": ["folder tree", "field notes", "interview transcript"],
            "entities": [metadata.get("participant"), metadata.get("site"), metadata.get("region")],
            "routing_phrases": hints,
        }
    return documents, sections, chunks, summaries, embeddings, source_manifest, concept_hints, structured_catalog


def normalize_embedding_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        value = item.get("embedding")
        if isinstance(value, str):
            item["embedding"] = value
        else:
            item["embedding"] = json.dumps(value, ensure_ascii=False)
        out.append(item)
    return out


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    generated_at = int(time.time())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paper = select_papers(args.source_artifacts_dir, args.paper_count)
    synthetic_records = build_synthetic_docs(args.synthetic_count, generated_at)
    (
        syn_docs,
        syn_sections,
        syn_chunks,
        syn_summaries,
        syn_embeddings,
        syn_manifest,
        syn_concept_hints,
        syn_structured_catalog,
    ) = add_synthetic_to_artifacts(
        synthetic_records,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        generated_at=generated_at,
    )

    documents = [*paper["documents"], *syn_docs]
    sections = [*paper["sections"], *syn_sections]
    chunks = [*paper["chunks"], *syn_chunks]
    summaries = [*paper["summaries"], *syn_summaries]
    embeddings = [*paper["embeddings"], *syn_embeddings]
    source_manifest = []
    source_manifest_path = args.source_artifacts_dir / "source_manifest.jsonl"
    if source_manifest_path.exists():
        paper_doc_ids = {str(row["doc_id"]) for row in paper["documents"]}
        paper_sources = {str(row.get("source_id")) for row in paper["documents"]}
        for row in read_jsonl(source_manifest_path):
            if str(row.get("source_id")) in paper_sources or str(row.get("doc_id")) in paper_doc_ids:
                source_manifest.append(row)
    source_manifest.extend(syn_manifest)

    write_tables(args.out_dir, documents, sections, chunks, summaries, normalize_embedding_rows(embeddings), source_manifest)

    paper_catalog_path = args.source_artifacts_dir / "concept_hints.generated.json"
    paper_concept_hints: dict[str, Any] = {}
    paper_structured_catalog: dict[str, Any] = {}
    if paper_catalog_path.exists():
        payload = json.loads(paper_catalog_path.read_text(encoding="utf-8"))
        paper_concept_hints = payload.get("concept_hints") or {}
        paper_structured_catalog = payload.get("structured_catalog") or {}
    concept_payload = {
        "generator": {
            "provider": "deterministic",
            "model": "mixed-research-catalog-v1",
            "source_layers": ["paper full text", "synthetic transcripts", "synthetic field notes", "synthetic memos"],
            "generated_at_unix": generated_at,
            "script": "src/build_mixed_research_corpus.py",
        },
        "catalog_schema_version": 2,
        "structured_catalog": {**paper_structured_catalog, **syn_structured_catalog},
        "concept_hints": {**paper_concept_hints, **syn_concept_hints},
        "provenance": {
            "paper_source_artifacts_dir": str(args.source_artifacts_dir),
            "paper_count": args.paper_count,
            "synthetic_count": args.synthetic_count,
            "synthetic": True,
            "script": "src/build_mixed_research_corpus.py",
        },
        "prompts": {},
    }
    (args.out_dir / "concept_hints.generated.json").write_text(
        json.dumps(concept_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "benchmark": "mixed_research_corpus_v1",
        "created_at_unix": generated_at,
        "script": "src/build_mixed_research_corpus.py",
        "source_artifacts_dir": str(args.source_artifacts_dir),
        "out_dir": str(args.out_dir),
        "paper_count": args.paper_count,
        "synthetic_count": args.synthetic_count,
        "documents": len(documents),
        "sections": len(sections),
        "chunks": len(chunks),
        "section_summaries": len(summaries),
        "build_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "Synthetic non-paper materials are generated templates, not real interview data.",
            "This benchmark tests schema/domain mixing, not real-world qualitative validity.",
        ],
    }
    (args.out_dir / "mixed_corpus_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a bounded mixed research corpus from papers plus synthetic notes/transcripts.")
    parser.add_argument("--source-artifacts-dir", type=Path, default=Path("artifacts_fulltext_paperlib_100"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--paper-count", type=int, default=40)
    parser.add_argument("--synthetic-count", type=int, default=40)
    parser.add_argument("--chunk-size", type=int, default=180)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
