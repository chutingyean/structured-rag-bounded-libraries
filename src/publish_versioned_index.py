from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any


ACTIVE_POINTER = "active_index.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def copy_tree_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f"{dst.name}.tmp-{int(time.time() * 1000)}")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if dst.exists():
        backup = dst.with_name(f"{dst.name}.old-{int(time.time() * 1000)}")
        dst.rename(backup)
        tmp.rename(dst)
        shutil.rmtree(backup, ignore_errors=True)
    else:
        tmp.rename(dst)


def publish_index(
    root_dir: Path,
    version: str,
    artifacts_dir: Path,
    corpus_dir: Path,
    index_dir: Path,
    copy: bool = False,
) -> dict[str, Any]:
    root_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = root_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    version_dir = versions_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)

    if copy:
        published_corpus = version_dir / "corpus"
        published_index = version_dir / "index"
        copy_tree_atomic(corpus_dir, published_corpus)
        copy_tree_atomic(index_dir, published_index)
    else:
        published_corpus = corpus_dir.resolve()
        published_index = index_dir.resolve()

    corpus_manifest = load_json(corpus_dir / "manifest.json")
    index_manifest = load_json(index_dir / "index_meta.json")
    pointer = {
        "schema": "versioned_retrieval_index_v1",
        "version": version,
        "published_at_unix": int(time.time()),
        "artifacts_dir": str(artifacts_dir.resolve()),
        "corpus_dir": str(published_corpus),
        "index_dir": str(published_index),
        "copy_mode": bool(copy),
        "corpus": {
            "doc_count": corpus_manifest.get("doc_count"),
            "chunk_count": corpus_manifest.get("chunk_count"),
            "artifact_fingerprint": corpus_manifest.get("artifact_fingerprint"),
            "manifest_only": corpus_manifest.get("manifest_only", False),
        },
        "index": {
            "schema": index_manifest.get("schema"),
            "chunk_count": len(index_manifest.get("records") or []),
            "last_build": index_manifest.get("last_build") or {},
        },
    }
    version_manifest = version_dir / "published_index.json"
    version_manifest.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    active_tmp = root_dir / f"{ACTIVE_POINTER}.tmp"
    active_tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    active_tmp.replace(root_dir / ACTIVE_POINTER)
    return pointer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish a versioned retrieval index and atomically update the active pointer.")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--version", type=str, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--copy", action="store_true", help="Copy corpus/index into the version directory before publishing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pointer = publish_index(
        root_dir=args.root_dir,
        version=args.version,
        artifacts_dir=args.artifacts_dir,
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        copy=args.copy,
    )
    print(json.dumps(pointer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
