from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .retrievers.persistent_hashing_index import PersistentHashingIndex
except ImportError:  # pragma: no cover
    from retrievers.persistent_hashing_index import PersistentHashingIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or incrementally update a persistent hashing retrieval index.")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional artifact directory. When provided, chunk text is read from chunks.parquet instead of markdown files.",
    )
    parser.add_argument("--n-features", type=int, default=2**20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = PersistentHashingIndex.build_or_update(
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        artifacts_dir=args.artifacts_dir,
        n_features=args.n_features,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
