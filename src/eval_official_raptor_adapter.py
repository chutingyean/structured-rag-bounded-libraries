from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from .retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse
except ImportError:  # pragma: no cover
    from eval_retrieval import (
        attach_locality_metrics,
        evaluate_evidence_groups,
        retrieval_cost_metrics,
        summarize,
        write_jsonl,
    )
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse


def add_raptor_ref() -> None:
    ref = Path("REF/raptor").resolve()
    if str(ref) not in sys.path:
        sys.path.insert(0, str(ref))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


class HashEmbeddingModel:
    """Small deterministic embedding model implementing RAPTOR's BaseEmbeddingModel shape."""

    def __init__(self, dim: int = 256):
        add_raptor_ref()
        from raptor import BaseEmbeddingModel

        if not isinstance(self, BaseEmbeddingModel):
            # Dynamically changing bases is deliberately avoided; the public
            # RAPTOR config type-checks subclasses, so the factory below wraps
            # this implementation in a real subclass.
            pass
        self.dim = dim

    def create_embedding(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in str(text).lower().split():
            digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm:
            vec /= norm
        return vec


def make_raptor_hash_embedding(dim: int = 256):
    add_raptor_ref()
    from raptor import BaseEmbeddingModel

    class RaptorHashEmbeddingModel(BaseEmbeddingModel):
        def __init__(self, vector_dim: int):
            self.impl = HashEmbeddingModel(vector_dim)

        def create_embedding(self, text):
            return self.impl.create_embedding(text)

    return RaptorHashEmbeddingModel(dim)


class OfficialRaptorTreeRetrieverAdapter:
    """Adapter around the public RAPTOR Tree/TreeRetriever classes.

    This builds a deterministic doc/section/chunk tree from the same artifact
    corpus, then calls RAPTOR's official TreeRetriever for query-time traversal.
    It is an official-code retriever adapter, not the full original RAPTOR
    recursive abstractive tree-building pipeline, because the official full
    pipeline requires LLM summarization and model-dependent embeddings.
    """

    def __init__(
        self,
        artifacts_dir: Path,
        embedding_dim: int = 256,
        parent_child_budget: int = 24,
        traversal_top_k: int = 8,
    ):
        add_raptor_ref()
        from raptor import TreeRetriever, TreeRetrieverConfig

        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.parent_child_budget = max(1, int(parent_child_budget))
        self.traversal_top_k = max(1, int(traversal_top_k))
        self.embedding_model = make_raptor_hash_embedding(embedding_dim)
        self.tree, self.node_map, self.node_to_chunk_ids = self._build_tree()
        config = TreeRetrieverConfig(
            top_k=self.traversal_top_k,
            selection_mode="top_k",
            context_embedding_model="HASH",
            embedding_model=self.embedding_model,
            start_layer=self.tree.num_layers,
            num_layers=self.tree.num_layers + 1,
        )
        self.retriever = TreeRetriever(config, self.tree)

    def retrieve(self, question: str, top_k: int = 10) -> list[dict[str, Any]]:
        context, layer_info = self.retriever.retrieve(
            question,
            start_layer=self.tree.num_layers,
            num_layers=self.tree.num_layers + 1,
            top_k=max(top_k, self.traversal_top_k),
            max_tokens=12000,
            collapse_tree=False,
            return_layer_information=True,
        )
        selected_indices = [int(item["node_index"]) for item in layer_info]
        candidate_ids = self._candidate_chunk_ids(selected_indices, question)
        candidates = self.chunks[self.chunks["chunk_id"].astype(str).isin(candidate_ids)].copy()
        if candidates.empty:
            candidates = self.chunks.copy()

        ids = candidates["chunk_id"].astype(str).tolist()
        texts = candidates["text"].fillna("").astype(str).tolist()
        pool = min(len(ids), max(top_k * 8, 60))
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, pool),
                BM25Index(ids, texts).search(question, pool),
            ]
        )[:top_k]
        rows = attach_chunks(ranking, make_chunk_map(candidates))
        plan = {
            "planner_mode": "official_raptor_tree_retriever_adapter",
            "baseline_note": (
                "Uses official RAPTOR Tree/TreeRetriever classes over a deterministic "
                "doc/section/chunk tree; not the full recursive abstractive RAPTOR builder."
            ),
            "selected_node_indices": selected_indices,
            "selected_node_count": len(selected_indices),
            "candidate_count": len(candidates),
            "traversal_top_k": self.traversal_top_k,
            "parent_child_budget": self.parent_child_budget,
            "estimated_tool_calls": 2 + len(selected_indices),
            "context_preview": str(context)[:1200],
        }
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(self.node_map) + len(candidates))
            row["fallback_k"] = 0
            row["query_plan"] = plan
        return rows

    def _build_tree(self):
        add_raptor_ref()
        from raptor import Node, Tree

        all_nodes: dict[int, Any] = {}
        node_to_chunk_ids: dict[int, list[str]] = {}
        layer_to_nodes: dict[int, list[Any]] = {0: [], 1: [], 2: []}

        chunk_index: dict[str, int] = {}
        for index, row in enumerate(self.chunks.to_dict(orient="records")):
            chunk_id = str(row.get("chunk_id") or "")
            text = str(row.get("text") or "")
            node = Node(
                text=text,
                index=index,
                children=set(),
                embeddings={"HASH": self.embedding_model.create_embedding(text)},
            )
            all_nodes[index] = node
            layer_to_nodes[0].append(node)
            chunk_index[chunk_id] = index
            node_to_chunk_ids[index] = [chunk_id]

        next_index = len(all_nodes)
        section_to_node_index: dict[str, int] = {}
        for section in self.sections.to_dict(orient="records"):
            section_id = str(section.get("section_id") or "")
            doc_id = str(section.get("doc_id") or "")
            if not section_id:
                continue
            section_chunks = self.chunks[self.chunks["section_id"].astype(str) == section_id]
            child_ids = [str(value) for value in section_chunks["chunk_id"].tolist()]
            child_indices = {chunk_index[cid] for cid in child_ids if cid in chunk_index}
            if not child_indices:
                continue
            text = self._section_parent_text(section, section_chunks)
            node = Node(
                text=text,
                index=next_index,
                children=child_indices,
                embeddings={"HASH": self.embedding_model.create_embedding(text)},
            )
            all_nodes[next_index] = node
            layer_to_nodes[1].append(node)
            node_to_chunk_ids[next_index] = child_ids
            section_to_node_index[section_id] = next_index
            next_index += 1

        for doc in self.documents.to_dict(orient="records"):
            doc_id = str(doc.get("doc_id") or "")
            doc_sections = self.sections[self.sections["doc_id"].astype(str) == doc_id]
            child_indices = {
                section_to_node_index[str(section_id)]
                for section_id in doc_sections["section_id"].astype(str).tolist()
                if str(section_id) in section_to_node_index
            }
            if not child_indices:
                doc_chunks = self.chunks[self.chunks["doc_id"].astype(str) == doc_id]
                child_indices = {
                    chunk_index[str(chunk_id)]
                    for chunk_id in doc_chunks["chunk_id"].astype(str).tolist()
                    if str(chunk_id) in chunk_index
                }
            doc_chunk_ids = [
                str(chunk_id)
                for chunk_id in self.chunks[self.chunks["doc_id"].astype(str) == doc_id]["chunk_id"].tolist()
            ]
            if not child_indices:
                continue
            text = self._doc_parent_text(doc, doc_sections)
            node = Node(
                text=text,
                index=next_index,
                children=child_indices,
                embeddings={"HASH": self.embedding_model.create_embedding(text)},
            )
            all_nodes[next_index] = node
            layer_to_nodes[2].append(node)
            node_to_chunk_ids[next_index] = doc_chunk_ids
            next_index += 1

        tree = Tree(
            all_nodes=all_nodes,
            root_nodes=layer_to_nodes[2],
            leaf_nodes=layer_to_nodes[0],
            num_layers=2,
            layer_to_nodes=layer_to_nodes,
        )
        return tree, all_nodes, node_to_chunk_ids

    def _section_parent_text(self, section: dict[str, Any], section_chunks: pd.DataFrame) -> str:
        snippets = " ".join(
            str(text)[:500]
            for text in section_chunks["text"].fillna("").astype(str).head(3).tolist()
        )
        return " ".join(
            part
            for part in [
                str(section.get("path") or ""),
                str(section.get("title") or ""),
                str(section.get("summary") or ""),
                snippets,
            ]
            if part
        )

    def _doc_parent_text(self, doc: dict[str, Any], doc_sections: pd.DataFrame) -> str:
        section_text = " ".join(
            " ".join(str(part) for part in [row.get("path"), row.get("title"), row.get("summary")] if part)
            for row in doc_sections.head(12).to_dict(orient="records")
        )
        return " ".join(
            part
            for part in [
                str(doc.get("filename") or ""),
                str(doc.get("title") or ""),
                str(doc.get("path") or ""),
                str(doc.get("metadata") or ""),
                section_text,
            ]
            if part
        )

    def _candidate_chunk_ids(self, selected_indices: list[int], question: str) -> list[str]:
        direct: list[str] = []
        expanded: list[str] = []
        for index in selected_indices:
            ids = self.node_to_chunk_ids.get(index) or []
            if len(ids) == 1:
                direct.extend(ids)
            else:
                expanded.extend(ids)
        expanded = self._rank_ids(question, expanded, self.parent_child_budget)
        result: list[str] = []
        seen: set[str] = set()
        for chunk_id in [*direct, *expanded]:
            if chunk_id not in seen:
                result.append(chunk_id)
                seen.add(chunk_id)
        return result

    def _rank_ids(self, question: str, chunk_ids: list[str], limit: int) -> list[str]:
        unique_ids = list(dict.fromkeys(str(cid) for cid in chunk_ids))
        if len(unique_ids) <= limit:
            return unique_ids
        candidates = self.chunks[self.chunks["chunk_id"].astype(str).isin(unique_ids)]
        ids = candidates["chunk_id"].astype(str).tolist()
        texts = candidates["text"].fillna("").astype(str).tolist()
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, min(len(ids), limit * 4)),
                BM25Index(ids, texts).search(question, min(len(ids), limit * 4)),
            ]
        )
        return [chunk_id for chunk_id, _score in ranking[:limit]]


def evaluate_rows(
    questions: list[dict[str, Any]],
    retriever: Any,
    method: str,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question_row in questions:
        started = time.perf_counter()
        retrieved = retriever.retrieve(str(question_row["question"]), top_k=top_k)
        latency_ms = int((time.perf_counter() - started) * 1000)
        group_results = evaluate_evidence_groups(retrieved, question_row.get("evidence_groups") or [])
        query_plan = retrieved[0].get("query_plan") if retrieved else None
        metric = {
            "question_id": question_row.get("id"),
            "method": method,
            "question": question_row.get("question"),
            "query_type": question_row.get("query_type"),
            "hit": bool(group_results["all_groups_hit"]),
            "hit_rank": None,
            "recall_at_k": 1 if group_results["all_groups_hit"] else 0,
            "mrr": group_results.get("group_mrr", 0.0),
            "context_precision": group_results.get("group_context_precision", 0.0),
            "hit_count": group_results["groups_hit"],
            "packed_context_hit": False,
            "evidence_group_count": group_results["group_count"],
            "evidence_groups_hit": group_results["groups_hit"],
            "group_recall_at_k": group_results["group_recall"],
            "all_groups_hit": group_results["all_groups_hit"],
            "latency_ms": latency_ms,
            "retrieved_count": len(retrieved),
            "candidate_count": retrieved[0].get("candidate_count") if retrieved else 0,
            "scoped_candidate_count": retrieved[0].get("scoped_candidate_count") if retrieved else 0,
            "fallback_candidate_count": retrieved[0].get("fallback_candidate_count") if retrieved else 0,
            "search_candidate_count": retrieved[0].get("search_candidate_count") if retrieved else 0,
            "fallback_k": retrieved[0].get("fallback_k") if retrieved else 0,
            "query_plan": query_plan,
            **retrieval_cost_metrics(
                method,
                retrieved,
                question_row.get("evidence_terms") or [],
                question_row.get("evidence_mode", "any"),
                question_row.get("evidence_groups") or [],
                query_plan,
                group_results.get("evidence_chunk_ids", set()),
            ),
        }
        detail = {
            **metric,
            "evidence_groups": question_row.get("evidence_groups") or [],
            "group_details": group_results["details"],
            "retrieved": [
                {
                    "rank": row.get("rank"),
                    "score": row.get("score"),
                    "chunk_id": row.get("chunk_id"),
                    "doc_id": row.get("doc_id"),
                    "path": row.get("path"),
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "text_preview": (row.get("text") or "")[:600],
                }
                for row in retrieved
            ],
        }
        metrics.append(metric)
        details.append(detail)
    return metrics, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an official RAPTOR TreeRetriever adapter.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--parent-child-budget", type=int, default=24)
    parser.add_argument("--traversal-top-k", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = read_jsonl(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    retriever = OfficialRaptorTreeRetrieverAdapter(
        args.artifacts_dir,
        embedding_dim=args.embedding_dim,
        parent_child_budget=args.parent_child_budget,
        traversal_top_k=args.traversal_top_k,
    )
    method = "official_raptor_tree_retriever_adapter"
    metrics, details = evaluate_rows(questions, retriever, method, args.top_k)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    attach_locality_metrics(metrics, details, temporal_window=5, spatial_page_window=2)
    write_csv(args.out_dir / "retrieval_metrics.csv", metrics)
    summarize(metrics).to_csv(args.out_dir / "retrieval_summary.csv", index=False)
    write_jsonl(args.out_dir / "retrieved_contexts.jsonl", details)
    manifest = {
        "method": method,
        "artifacts_dir": str(args.artifacts_dir),
        "questions": str(args.questions),
        "limit": args.limit,
        "top_k": args.top_k,
        "embedding_dim": args.embedding_dim,
        "parent_child_budget": args.parent_child_budget,
        "traversal_top_k": args.traversal_top_k,
        "note": "Official RAPTOR TreeRetriever adapter, not full recursive abstractive RAPTOR builder.",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print((args.out_dir / "retrieval_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
