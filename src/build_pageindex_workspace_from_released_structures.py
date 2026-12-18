from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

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


def read_pages(pdf_path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with pdf_path.open("rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages, 1):
            pages.append({"page": i, "content": page.extract_text() or ""})
    return pages


def structure_path_for(filename: str, structure_dir: Path) -> Path | None:
    stem = Path(filename).stem
    path = structure_dir / f"{stem}_structure.json"
    if path.exists():
        return path
    lower_stem = stem.lower()
    for candidate in structure_dir.glob("*_structure.json"):
        if candidate.stem.removesuffix("_structure").lower() == lower_stem:
            return candidate
    return None


def make_meta_entry(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": doc.get("type", ""),
        "doc_name": doc.get("doc_name", ""),
        "doc_description": doc.get("doc_description", ""),
        "path": doc.get("path", ""),
        "page_count": doc.get("page_count", 0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a PageIndexClient workspace from released PageIndex structure JSON files."
    )
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--structure-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workspace.exists() and args.overwrite:
        shutil.rmtree(args.workspace)
    args.workspace.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {}
    built: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in read_jsonl(args.documents):
        doc_id = str(row.get("doc_id") or "")
        filename = str(row.get("filename") or "")
        if not doc_id or not filename:
            skipped.append({"filename": filename, "reason": "missing doc_id_or_filename"})
            continue
        pdf_path = args.pdf_dir / filename
        structure_path = structure_path_for(filename, args.structure_dir)
        if not pdf_path.exists():
            skipped.append({"filename": filename, "reason": f"missing_pdf:{pdf_path}"})
            continue
        if not structure_path:
            skipped.append({"filename": filename, "reason": "missing_structure"})
            continue
        payload = json.loads(structure_path.read_text(encoding="utf-8"))
        structure = payload.get("structure") if isinstance(payload, dict) else payload
        doc_name = str(payload.get("doc_name") or filename) if isinstance(payload, dict) else filename
        doc_description = str(payload.get("doc_description") or "") if isinstance(payload, dict) else ""
        pages = read_pages(pdf_path)
        doc = {
            "id": doc_id,
            "type": "pdf",
            "path": str(pdf_path.resolve()),
            "doc_name": doc_name,
            "doc_description": doc_description,
            "page_count": len(pages),
            "structure": structure or [],
            "pages": pages,
            "source": {
                "structure_path": str(structure_path.resolve()),
                "released_structure": True,
            },
        }
        (args.workspace / f"{doc_id}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        meta[doc_id] = make_meta_entry(doc)
        built.append(
            {
                "doc_id": doc_id,
                "filename": filename,
                "structure": str(structure_path),
                "pages": len(pages),
            }
        )

    (args.workspace / META_INDEX).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "workspace": str(args.workspace),
        "documents": str(args.documents),
        "pdf_dir": str(args.pdf_dir),
        "structure_dir": str(args.structure_dir),
        "built_count": len(built),
        "skipped_count": len(skipped),
        "built": built,
        "skipped": skipped,
        "note": "Uses released PageIndex example structure JSONs and local PDF page text; no LLM indexing was rerun.",
    }
    (args.workspace / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
