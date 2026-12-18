from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


def read_table(path_base: Path) -> pd.DataFrame:
    parquet = path_base.with_suffix(".parquet")
    jsonl = path_base.with_suffix(".jsonl")
    if parquet.exists():
        return pd.read_parquet(parquet)
    if jsonl.exists():
        rows = []
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise FileNotFoundError(f"Missing {parquet} or {jsonl}")


def write_table(df: pd.DataFrame, path_base: Path) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path_base.with_suffix(".parquet"), index=False)
    with path_base.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for row in df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter an artifacts directory to a document subset.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--filename-regex", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out_dir.exists() and args.overwrite:
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    documents = read_table(args.artifacts_dir / "documents")
    sections = read_table(args.artifacts_dir / "sections")
    chunks = read_table(args.artifacts_dir / "chunks")
    pattern = re.compile(args.filename_regex, flags=re.IGNORECASE)
    doc_mask = documents["filename"].fillna("").astype(str).map(lambda value: bool(pattern.search(value)))
    selected_docs = documents[doc_mask].copy()
    selected_doc_ids = set(selected_docs["doc_id"].astype(str).tolist())
    selected_sections = sections[sections["doc_id"].astype(str).isin(selected_doc_ids)].copy()
    selected_chunks = chunks[chunks["doc_id"].astype(str).isin(selected_doc_ids)].copy()

    write_table(selected_docs, args.out_dir / "documents")
    write_table(selected_sections, args.out_dir / "sections")
    write_table(selected_chunks, args.out_dir / "chunks")

    for optional_name in ["concept_hints.generated.json", "concept_hints.json", "build_timings.json"]:
        src = args.artifacts_dir / optional_name
        if src.exists():
            shutil.copy2(src, args.out_dir / optional_name)

    raw_out = args.out_dir / "raw_sources"
    raw_out.mkdir(exist_ok=True)
    copied_raw = []
    for row in selected_docs.to_dict(orient="records"):
        raw_path = Path(str(row.get("raw_source_path") or ""))
        if raw_path.exists():
            dst = raw_out / raw_path.name
            shutil.copy2(raw_path, dst)
            copied_raw.append(str(dst))

    manifest = {
        "source_artifacts_dir": str(args.artifacts_dir),
        "out_dir": str(args.out_dir),
        "filename_regex": args.filename_regex,
        "documents": len(selected_docs),
        "sections": len(selected_sections),
        "chunks": len(selected_chunks),
        "copied_raw_sources": copied_raw,
    }
    (args.out_dir / "filter_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
