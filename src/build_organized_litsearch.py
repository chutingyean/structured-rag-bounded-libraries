from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from .build_semble_corpus import write_semble_corpus
    from .chunking import normalize_ws
    from .retrievers.common import parse_metadata
except ImportError:  # pragma: no cover
    from build_semble_corpus import write_semble_corpus
    from chunking import normalize_ws
    from retrievers.common import parse_metadata


def safe_slug(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value or "").strip("-").lower()
    value = re.sub(r"-+", "-", value)
    return value[:max_len].strip("-") or "topic"


def timed(timings: dict[str, float], name: str):
    class Timer:
        def __enter__(self):
            self.started = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            timings[name] = round(time.perf_counter() - self.started, 3)

    return Timer()


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return total
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def top_terms_from_row(row, feature_names: np.ndarray, top_n: int) -> list[str]:
    if row.nnz == 0:
        return []
    pairs = list(zip(row.indices, row.data))
    pairs.sort(key=lambda item: item[1], reverse=True)
    return [str(feature_names[idx]) for idx, _score in pairs[:top_n]]


def classify_terms(terms: list[str]) -> dict[str, list[str]]:
    methods: list[str] = []
    datasets: list[str] = []
    entities: list[str] = []
    routing: list[str] = []
    method_markers = (
        "model",
        "learning",
        "network",
        "transformer",
        "embedding",
        "retrieval",
        "classification",
        "generation",
        "detection",
        "translation",
        "segmentation",
        "distillation",
        "contrastive",
        "reinforcement",
        "graph",
    )
    dataset_markers = ("dataset", "benchmark", "corpus", "data set", "evaluation")
    for term in terms:
        lowered = term.lower()
        if any(marker in lowered for marker in dataset_markers):
            datasets.append(term)
        if any(marker in lowered for marker in method_markers):
            methods.append(term)
        if len(term) >= 4 and (term.isupper() or any(ch.isdigit() for ch in term)):
            entities.append(term)
        if len(term.split()) >= 2:
            routing.append(term)
    return {
        "methods": methods[:12],
        "datasets": datasets[:8],
        "entities": entities[:12],
        "routing_phrases": routing[:16],
    }


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def build_organized_litsearch(
    source_artifacts: Path,
    out_dir: Path,
    topic_count: int,
    max_features: int,
    svd_components: int,
) -> dict[str, Any]:
    started_total = time.perf_counter()
    timings: dict[str, float] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    with timed(timings, "load_source_artifacts"):
        documents = pd.read_parquet(source_artifacts / "documents.parquet")
        sections = pd.read_parquet(source_artifacts / "sections.parquet")
        chunks = pd.read_parquet(source_artifacts / "chunks.parquet")

    with timed(timings, "build_doc_profiles"):
        chunk_texts = (
            chunks.groupby("doc_id", sort=False)["text"]
            .apply(lambda values: " ".join(str(value) for value in values if str(value).strip()))
            .to_dict()
        )
        doc_profiles: list[dict[str, Any]] = []
        doc_texts: list[str] = []
        corpusid_to_doc_id: dict[int, str] = {}
        for row in documents.to_dict(orient="records"):
            doc_id = str(row["doc_id"])
            metadata = parse_metadata(row.get("metadata"))
            corpusid = metadata.get("corpusid")
            if corpusid is not None:
                corpusid_to_doc_id[int(corpusid)] = doc_id
            title = normalize_ws(str(row.get("title") or ""))
            body = normalize_ws(str(chunk_texts.get(doc_id) or ""))
            text = normalize_ws(f"{title}. {body}")
            doc_texts.append(text)
            doc_profiles.append(
                {
                    "doc_id": doc_id,
                    "corpusid": corpusid,
                    "title": title,
                    "text": text,
                    "citations": [int(item) for item in metadata.get("citations", []) or [] if str(item).isdigit()],
                    "metadata": metadata,
                }
            )

    with timed(timings, "tfidf_fit"):
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.75,
            max_features=max_features,
        )
        tfidf = vectorizer.fit_transform(doc_texts)
        feature_names = np.array(vectorizer.get_feature_names_out())

    with timed(timings, "topic_clustering"):
        n_components = min(max(2, svd_components), max(2, min(tfidf.shape) - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=13)
        reduced = normalize(svd.fit_transform(tfidf))
        n_clusters = min(topic_count, max(2, len(doc_profiles) // 20))
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=13,
            batch_size=1024,
            n_init=5,
            max_iter=100,
        )
        labels = kmeans.fit_predict(reduced)

    with timed(timings, "topic_catalog"):
        topic_rows: list[dict[str, Any]] = []
        topic_to_docs: dict[int, list[str]] = {idx: [] for idx in range(int(labels.max()) + 1)}
        for profile, label in zip(doc_profiles, labels):
            topic_to_docs[int(label)].append(str(profile["doc_id"]))

        for topic_id, doc_ids in sorted(topic_to_docs.items()):
            if not doc_ids:
                continue
            doc_indices = [idx for idx, profile in enumerate(doc_profiles) if str(profile["doc_id"]) in set(doc_ids)]
            centroid = tfidf[doc_indices].mean(axis=0)
            centroid_array = np.asarray(centroid).ravel()
            top_idx = centroid_array.argsort()[::-1][:12]
            terms = [str(feature_names[idx]) for idx in top_idx if centroid_array[idx] > 0]
            label = " / ".join(terms[:4]) or f"topic {topic_id}"
            topic_rows.append(
                {
                    "topic_id": int(topic_id),
                    "label": label,
                    "terms": terms,
                    "doc_count": len(doc_ids),
                    "doc_ids": doc_ids,
                    "topic_path": f"/litsearch_organized/topic/{topic_id:03d}-{safe_slug(label, 60)}",
                }
            )

    topic_by_id = {row["topic_id"]: row for row in topic_rows}

    with timed(timings, "paper_catalog"):
        structured_catalog: dict[str, dict[str, Any]] = {}
        paper_rows: list[dict[str, Any]] = []
        for idx, profile in enumerate(doc_profiles):
            doc_id = str(profile["doc_id"])
            topic_id = int(labels[idx])
            topic = topic_by_id.get(topic_id, {})
            terms = top_terms_from_row(tfidf[idx], feature_names, top_n=36)
            classified = classify_terms(terms)
            title_terms = [term for term in terms if term.lower() in profile["title"].lower()][:8]
            core_problem = [*title_terms, *terms[:12]]
            catalog = {
                "doc_id": doc_id,
                "corpusid": profile["corpusid"],
                "title": profile["title"],
                "topic_id": topic_id,
                "topic_label": topic.get("label"),
                "topic_path": topic.get("topic_path"),
                "core_problem": list(dict.fromkeys(core_problem))[:16],
                "methods": classified["methods"],
                "datasets": classified["datasets"],
                "entities": classified["entities"],
                "routing_phrases": classified["routing_phrases"],
                "key_terms": terms,
                "citations": profile["citations"],
            }
            structured_catalog[doc_id] = catalog
            paper_rows.append(catalog)

    with timed(timings, "citation_graph"):
        incoming: dict[str, list[str]] = {str(profile["doc_id"]): [] for profile in doc_profiles}
        outgoing: dict[str, list[str]] = {}
        for profile in doc_profiles:
            doc_id = str(profile["doc_id"])
            out_doc_ids: list[str] = []
            for cited_corpusid in profile["citations"]:
                cited_doc_id = corpusid_to_doc_id.get(int(cited_corpusid))
                if not cited_doc_id:
                    continue
                out_doc_ids.append(cited_doc_id)
                incoming.setdefault(cited_doc_id, []).append(doc_id)
            outgoing[doc_id] = sorted(set(out_doc_ids))
        citation_graph = {
            "outgoing": outgoing,
            "incoming": {doc_id: sorted(set(doc_ids)) for doc_id, doc_ids in incoming.items()},
            "corpusid_to_doc_id": {str(key): value for key, value in corpusid_to_doc_id.items()},
        }

    with timed(timings, "write_structured_artifacts"):
        topic_path_by_doc = {
            str(profile["doc_id"]): str(topic_by_id[int(labels[idx])]["topic_path"])
            for idx, profile in enumerate(doc_profiles)
        }
        catalog_by_doc = structured_catalog
        new_docs = documents.copy()
        new_sections = sections.copy()
        new_chunks = chunks.copy()

        def enriched_doc_row(row: pd.Series) -> pd.Series:
            doc_id = str(row["doc_id"])
            catalog = catalog_by_doc.get(doc_id, {})
            topic_path = topic_path_by_doc.get(doc_id, "/litsearch_organized/topic/unknown")
            title_slug = safe_slug(str(row.get("title") or doc_id), 80)
            row["path"] = f"{topic_path}/{title_slug}"
            metadata = parse_metadata(row.get("metadata"))
            categories = list(dict.fromkeys([*(metadata.get("categories") or []), *(catalog.get("key_terms") or [])[:12]]))
            metadata.update(
                {
                    "organized_topic_id": catalog.get("topic_id"),
                    "organized_topic_label": catalog.get("topic_label"),
                    "organized_topic_path": topic_path,
                    "categories": categories,
                    "structured_catalog": {
                        "core_problem": catalog.get("core_problem") or [],
                        "methods": catalog.get("methods") or [],
                        "datasets": catalog.get("datasets") or [],
                        "entities": catalog.get("entities") or [],
                        "routing_phrases": catalog.get("routing_phrases") or [],
                    },
                }
            )
            row["metadata"] = json_dumps(metadata)
            return row

        new_docs = new_docs.apply(enriched_doc_row, axis=1)
        doc_paths = dict(zip(new_docs["doc_id"].astype(str), new_docs["path"].astype(str)))
        new_sections["path"] = new_sections["doc_id"].astype(str).map(lambda doc_id: f"{doc_paths.get(doc_id, '')}/Abstract")
        new_chunks["path"] = new_chunks["doc_id"].astype(str).map(lambda doc_id: f"{doc_paths.get(doc_id, '')}/Abstract")

        new_docs.to_parquet(out_dir / "documents.parquet", index=False)
        new_sections.to_parquet(out_dir / "sections.parquet", index=False)
        new_chunks.to_parquet(out_dir / "chunks.parquet", index=False)
        (out_dir / "structured_catalog.json").write_text(
            json.dumps(
                {
                    "provenance": {
                        "source_artifacts": str(source_artifacts),
                        "builder": "src/build_organized_litsearch.py",
                        "uses_gold_labels": False,
                    },
                    "structured_catalog": structured_catalog,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        with (out_dir / "paper_catalog.jsonl").open("w", encoding="utf-8") as f:
            for row in paper_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / "topic_catalog.json").write_text(
            json.dumps({"topics": topic_rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "citation_graph.json").write_text(
            json.dumps(citation_graph, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        concept_hints = {
            row["title"]: [
                row["title"],
                str(row.get("topic_label") or ""),
                *(row.get("core_problem") or []),
                *(row.get("methods") or []),
                *(row.get("routing_phrases") or []),
            ]
            for row in paper_rows
        }
        (out_dir / "concept_hints.generated.json").write_text(
            json.dumps(
                {
                    "provenance": {
                        "generator": "organized_litsearch_v1_deterministic",
                        "uses_gold_labels": False,
                    },
                    "concept_hints": concept_hints,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    with timed(timings, "semble_corpus_build"):
        write_semble_corpus(out_dir, out_dir / "semble_corpus")

    with timed(timings, "copy_auxiliary_jsonl"):
        for filename in ("documents.jsonl", "sections.jsonl", "chunks.jsonl"):
            src = source_artifacts / filename
            if src.exists():
                shutil.copy2(src, out_dir / filename)

    total_seconds = round(time.perf_counter() - started_total, 3)
    timings["total_build_seconds"] = total_seconds
    manifest = {
        "benchmark": "LitSearch organized v1",
        "source_artifacts": str(source_artifacts),
        "documents": int(len(documents)),
        "sections": int(len(sections)),
        "chunks": int(len(chunks)),
        "topic_count": int(len(topic_rows)),
        "max_features": max_features,
        "svd_components": svd_components,
        "uses_gold_labels": False,
        "timings": timings,
        "storage_bytes": directory_size(out_dir),
    }
    (out_dir / "organized_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an organized LitSearch knowledge base from local artifacts.")
    parser.add_argument("--source-artifacts", type=Path, default=Path("artifacts_litsearch_10000"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts_litsearch_organized_10000"))
    parser.add_argument("--topic-count", type=int, default=128)
    parser.add_argument("--max-features", type=int, default=24000)
    parser.add_argument("--svd-components", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_organized_litsearch(
        source_artifacts=args.source_artifacts,
        out_dir=args.out_dir,
        topic_count=args.topic_count,
        max_features=args.max_features,
        svd_components=args.svd_components,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
