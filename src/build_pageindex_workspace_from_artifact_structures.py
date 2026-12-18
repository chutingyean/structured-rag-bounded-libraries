from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import PyPDF2


META_INDEX = "_meta.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def read_pages(pdf_path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with pdf_path.open("rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages, 1):
            pages.append({"page": i, "content": clean_text(page.extract_text() or "")})
    return pages


def clean_text(text: Any) -> str:
    return str(text or "").encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def structure_path_for(row: dict[str, Any], structure_dir: Path) -> Path | None:
    filename = str(row.get("filename") or "")
    stems = [Path(filename).stem] if filename else []
    metadata = safe_json(row.get("metadata"))
    stems.extend(str(value).replace("arXiv:", "") for value in metadata.get("arxiv_ids", []) or [])
    stems.append(str(metadata.get("arxiv_id") or "").replace("arXiv:", ""))
    stems.append(str(row.get("doc_id") or ""))
    for stem in dict.fromkeys(value for value in stems if value):
        path = structure_dir / f"{stem}_structure.json"
        if path.exists():
            return path
    return None


def raw_pdf_path(row: dict[str, Any], artifacts_dir: Path) -> Path | None:
    metadata = safe_json(row.get("metadata"))
    pointer = metadata.get("source_pointer") if isinstance(metadata.get("source_pointer"), dict) else {}
    candidates = [
        row.get("raw_source_path"),
        pointer.get("raw_source_path"),
        row.get("source_uri"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate))
        if path.exists() and path.suffix.lower() == ".pdf":
            return path
    raw_dir = artifacts_dir / "raw_sources"
    sha = str(row.get("source_sha256") or pointer.get("source_sha256") or "")
    if sha:
        path = raw_dir / f"{sha}.pdf"
        if path.exists():
            return path
    return None


def make_meta_entry(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": doc.get("type", ""),
        "doc_name": doc.get("doc_name", ""),
        "doc_description": doc.get("doc_description", ""),
        "path": doc.get("path", ""),
        "page_count": doc.get("page_count", 0),
    }


def clean_json(value: Any) -> Any:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    if isinstance(value, dict):
        return {clean_text(key): clean_json(item) for key, item in value.items()}
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a PageIndexClient workspace from deterministic artifact PageIndex-compatible structures."
    )
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--structure-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    structure_dir = args.structure_dir or args.artifacts_dir / "pageindex_structures"
    documents_path = args.artifacts_dir / "documents.jsonl"
    if not documents_path.exists() and (args.artifacts_dir / "documents.parquet").exists():
        rows = pd.read_parquet(args.artifacts_dir / "documents.parquet").to_dict(orient="records")
    else:
        rows = read_jsonl(documents_path)
    if args.limit:
        rows = rows[: args.limit]

    if args.workspace.exists() and args.overwrite:
        shutil.rmtree(args.workspace)
    args.workspace.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {}
    built: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        doc_id = str(row.get("doc_id") or "")
        filename = str(row.get("filename") or doc_id)
        structure_path = structure_path_for(row, structure_dir)
        pdf_path = raw_pdf_path(row, args.artifacts_dir)
        if not doc_id:
            skipped.append({"filename": filename, "reason": "missing_doc_id"})
            continue
        if not structure_path:
            skipped.append({"doc_id": doc_id, "filename": filename, "reason": "missing_structure"})
            continue
        if not pdf_path:
            skipped.append({"doc_id": doc_id, "filename": filename, "reason": "missing_pdf"})
            continue
        payload = json.loads(structure_path.read_text(encoding="utf-8"))
        pages = read_pages(pdf_path)
        doc = clean_json({
            "id": doc_id,
            "type": "pdf",
            "path": str(pdf_path.resolve()),
            "doc_name": clean_text(payload.get("doc_name") or filename),
            "doc_description": clean_text(payload.get("doc_description") or ""),
            "page_count": len(pages),
            "structure": payload.get("structure") or [],
            "pages": pages,
            "source": {
                "structure_path": str(structure_path.resolve()),
                "released_structure": False,
                "structure_provenance": payload.get("provenance") or {},
            },
        })
        (args.workspace / f"{doc_id}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        meta[doc_id] = make_meta_entry(doc)
        built.append({"doc_id": doc_id, "filename": filename, "pages": len(pages), "structure": str(structure_path)})

    (args.workspace / META_INDEX).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "workspace": str(args.workspace),
        "artifacts_dir": str(args.artifacts_dir),
        "structure_dir": str(structure_dir),
        "built_count": len(built),
        "skipped_count": len(skipped),
        "built": built,
        "skipped": skipped,
        "note": "Uses deterministic PageIndex-compatible structures exported from local full-PDF section artifacts; not official PageIndex released structures.",
    }
    (args.workspace / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: manifest[k] for k in ["workspace", "built_count", "skipped_count", "note"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
