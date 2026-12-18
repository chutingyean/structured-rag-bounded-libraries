from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .retrievers.common import load_artifacts, parse_metadata
except ImportError:  # pragma: no cover
    from retrievers.common import load_artifacts, parse_metadata


def safe_int(value: Any, default: int = 1) -> int:
    try:
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def short_text(text: str, max_chars: int) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "..."


def section_node(section: dict[str, Any]) -> dict[str, Any]:
    start = safe_int(section.get("start_page"), 1)
    end = safe_int(section.get("end_page"), start)
    return {
        "title": str(section.get("title") or Path(str(section.get("path") or "")).name or "Section"),
        "node_id": str(section.get("section_id") or ""),
        "start_index": start,
        "end_index": max(start, end),
        "summary": short_text(str(section.get("summary") or ""), 2200),
        "nodes": [],
    }


def build_structure(sections: pd.DataFrame) -> list[dict[str, Any]]:
    records = sections.sort_values(["start_page", "end_page", "level", "title"], kind="stable").to_dict(orient="records")
    nodes = {str(record.get("section_id") or ""): section_node(record) for record in records}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []
    for record in records:
        section_id = str(record.get("section_id") or "")
        parent_id = str(record.get("parent_section_id") or "")
        node = nodes.get(section_id)
        if not node:
            continue
        if parent_id and parent_id in nodes:
            children[parent_id].append(node)
        else:
            roots.append(node)
    for section_id, node in nodes.items():
        node["nodes"] = children.get(section_id, [])
    return roots


def doc_description(doc: dict[str, Any], sections: pd.DataFrame) -> str:
    metadata = parse_metadata(doc.get("metadata"))
    aliases = ", ".join(str(value) for value in metadata.get("aliases", [])[:5])
    categories = ", ".join(str(value) for value in metadata.get("categories", [])[:6])
    authors = ", ".join(str(value) for value in metadata.get("authors", [])[:8])
    first_sections = " ".join(str(value) for value in sections["summary"].fillna("").head(3).tolist())
    return short_text(
        " ".join(
            part
            for part in [
                str(doc.get("title") or ""),
                str(doc.get("filename") or ""),
                aliases,
                categories,
                authors,
                first_sections,
            ]
            if part
        ),
        5000,
    )


def export_structures(artifacts_dir: Path, out_dir: Path) -> dict[str, Any]:
    documents, sections, _chunks = load_artifacts(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for doc in documents.to_dict(orient="records"):
        doc_id = str(doc.get("doc_id") or "")
        if not doc_id:
            continue
        doc_sections = sections[sections["doc_id"].astype(str) == doc_id]
        structure = build_structure(doc_sections)
        stem = Path(str(doc.get("filename") or doc_id)).stem
        payload = {
            "doc_name": str(doc.get("filename") or doc.get("title") or doc_id),
            "doc_id": doc_id,
            "doc_description": doc_description(doc, doc_sections),
            "structure": structure,
            "provenance": {
                "script": "src/export_pageindex_structures.py",
                "source_artifacts_dir": str(artifacts_dir),
                "structure_source": "deterministic full-PDF section artifacts",
            },
        }
        path = out_dir / f"{stem}_structure.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        exported.append({"doc_id": doc_id, "filename": doc.get("filename"), "path": str(path), "nodes": len(structure)})
    manifest = {
        "artifacts_dir": str(artifacts_dir),
        "out_dir": str(out_dir),
        "documents": len(exported),
        "exported": exported,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export full-PDF section artifacts as PageIndex-compatible structure JSON.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.artifacts_dir / "pageindex_structures"
    manifest = export_structures(args.artifacts_dir, out_dir)
    print(json.dumps({"out_dir": manifest["out_dir"], "documents": manifest["documents"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
