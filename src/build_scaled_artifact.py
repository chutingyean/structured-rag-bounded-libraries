from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd


TABLES = [
    "documents",
    "sections",
    "chunks",
    "section_summaries",
    "summary_embeddings",
    "source_manifest",
]


def suffix_value(value: Any, suffix: str) -> Any:
    if value is None or pd.isna(value):
        return value
    text = str(value)
    return f"{text}{suffix}"


def suffix_path(value: Any, suffix: str) -> Any:
    if value is None or pd.isna(value):
        return value
    return f"{value}/copy-{suffix.lstrip('_')}"


def suffix_metadata(value: Any, suffix: str) -> Any:
    if not value:
        return value
    try:
        payload = json.loads(str(value))
    except Exception:
        return value
    if not isinstance(payload, dict):
        return value
    for key in ["source_doc_id", "source_id", "section_id", "chunk_id"]:
        if key in payload and payload[key]:
            payload[key] = suffix_value(payload[key], suffix)
    payload["scale_copy_suffix"] = suffix
    return json.dumps(payload, ensure_ascii=False)


def scale_table(df: pd.DataFrame, copy_index: int) -> pd.DataFrame:
    suffix = f"_s{copy_index:04d}"
    out = df.copy(deep=True)
    id_columns = [
        "doc_id",
        "section_id",
        "parent_section_id",
        "chunk_id",
        "source_id",
    ]
    for col in id_columns:
        if col in out.columns:
            out[col] = out[col].map(lambda value: suffix_value(value, suffix) if value else value)
    if "path" in out.columns:
        out["path"] = out["path"].map(lambda value: suffix_path(value, suffix))
    if "raw_source_path" in out.columns:
        out["raw_source_path"] = out["raw_source_path"].map(lambda value: value)
    if "metadata" in out.columns:
        out["metadata"] = out["metadata"].map(lambda value: suffix_metadata(value, suffix))
    if "title" in out.columns:
        out["title"] = out["title"].map(lambda value: f"{value} [scale copy {copy_index}]" if value else value)
    return out


def write_jsonl(path: Path, df: pd.DataFrame) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in df.replace({pd.NA: None}).to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def build_scaled_artifact(base_dir: Path, out_dir: Path, target_docs: int) -> dict[str, Any]:
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_docs = pd.read_parquet(base_dir / "documents.parquet")
    base_count = int(len(base_docs))
    if base_count <= 0:
        raise ValueError(f"No documents in base artifact: {base_dir}")
    copies = (target_docs + base_count - 1) // base_count
    table_frames: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    for name in TABLES:
        path = base_dir / f"{name}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        frames = []
        for idx in range(copies):
            scaled = scale_table(df, idx)
            if name == "documents" and len(pd.concat(frames + [scaled], ignore_index=True)) > target_docs:
                remaining = target_docs - sum(len(frame) for frame in frames)
                if remaining > 0:
                    frames.append(scaled.head(remaining))
                break
            frames.append(scaled)
        if name != "documents":
            # Keep child rows only for selected scaled document ids.
            selected_docs = set(
                pd.concat(table_frames["documents"], ignore_index=True)["doc_id"].astype(str).tolist()
                if table_frames["documents"]
                else []
            )
            full = pd.concat(frames, ignore_index=True)
            if "doc_id" in full.columns and selected_docs:
                full = full[full["doc_id"].astype(str).isin(selected_docs)]
            frames = [full]
        table_frames[name] = frames

    stats: dict[str, Any] = {
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "target_docs": target_docs,
        "base_docs": base_count,
        "copies": copies,
        "tables": {},
    }
    for name, frames in table_frames.items():
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        write_jsonl(out_dir / f"{name}.jsonl", df)
        stats["tables"][name] = len(df)

    # Reuse generated catalog file when available. The scaled corpus keeps copy
    # suffixes in doc ids, so concept hints are not a strict match; retrieval
    # stress uses direct metadata and chunk indexes.
    catalog = base_dir / "concept_hints.generated.json"
    if catalog.exists():
        (out_dir / "concept_hints.generated.json").write_text(catalog.read_text(encoding="utf-8"), encoding="utf-8")

    stats["build_seconds"] = round(time.perf_counter() - started, 3)
    (out_dir / "scaled_artifact_manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a scaled synthetic capacity artifact from an existing full-PDF artifact.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-docs", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = build_scaled_artifact(args.base_dir, args.out_dir, args.target_docs)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
