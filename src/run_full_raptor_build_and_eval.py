from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .provider_guard import (
        configure_gemini_flash_provider,
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
    )
    from .eval_official_raptor_adapter import evaluate_rows
    from .eval_retrieval import attach_locality_metrics, summarize, write_jsonl
    from .retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse
except ImportError:  # pragma: no cover
    from provider_guard import (
        configure_gemini_flash_provider,
        estimate_artifact_scope,
        print_json,
        require_paid_api_allowed,
    )
    from eval_official_raptor_adapter import evaluate_rows
    from eval_retrieval import attach_locality_metrics, summarize, write_jsonl
    from retrievers.common import BM25Index, TfidfIndex, attach_chunks, load_artifacts, make_chunk_map, rrf_fuse


def add_raptor_ref() -> None:
    ref = Path("REF/raptor").resolve()
    if str(ref) not in sys.path:
        sys.path.insert(0, str(ref))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extractive_summary(text: str, max_words: int = 120) -> str:
    text = " ".join(str(text or "").split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    selected: list[str] = []
    word_count = 0
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        if word_count + len(words) > max_words and selected:
            break
        selected.append(sentence)
        word_count += len(words)
        if word_count >= max_words:
            break
    return " ".join(selected) if selected else " ".join(text.split()[:max_words])


def build_corpus_text(artifacts_dir: Path, max_chunks: int | None = None) -> str:
    _documents, _sections, chunks = load_artifacts(artifacts_dir)
    if max_chunks:
        chunks = chunks.head(max_chunks)
    parts = []
    for row in chunks.to_dict(orient="records"):
        parts.append(
            "\n".join(
                part
                for part in [
                    f"[chunk_id={row.get('chunk_id')}]",
                    f"[doc_id={row.get('doc_id')}]",
                    f"[path={row.get('path')}]",
                    str(row.get("text") or ""),
                ]
                if part
            )
        )
    return "\n\n".join(parts)


def make_hash_embedding_model(dim: int = 256):
    add_raptor_ref()
    from raptor import BaseEmbeddingModel
    import hashlib
    import numpy as np

    class HashEmbeddingModel(BaseEmbeddingModel):
        def __init__(self, vector_dim: int):
            self.dim = vector_dim

        def create_embedding(self, text):
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in str(text or "").lower().split():
                digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[bucket] += sign
            norm = float(np.linalg.norm(vec))
            if norm:
                vec /= norm
            return vec

    return HashEmbeddingModel(dim)


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_name).strip("_") or "model"


def text_hash(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="ignore")).hexdigest()


def sentence_query_prefix(model_name: str) -> str:
    lowered = model_name.lower()
    if "bge-" in lowered:
        return "Represent this sentence for searching relevant passages: "
    if "e5-" in lowered:
        return "query: "
    return ""


def sentence_document_prefix(model_name: str) -> str:
    lowered = model_name.lower()
    if "e5-" in lowered:
        return "passage: "
    return ""


def make_sentence_transformer_embedding_model(
    model_name: str,
    *,
    cache_dir: Path,
    device: str | None = None,
    batch_size: int = 32,
):
    add_raptor_ref()
    from raptor import BaseEmbeddingModel
    from sentence_transformers import SentenceTransformer

    class CachedSentenceTransformerEmbeddingModel(BaseEmbeddingModel):
        def __init__(self):
            self.model_name = model_name
            self.model = SentenceTransformer(model_name, device=device)
            self.batch_size = max(1, int(batch_size))
            self.cache_dir = cache_dir
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = self.cache_dir / f"{safe_model_name(model_name)}__embedding_cache.json"
            self.cache = self._load_cache()
            self.cache_lock = threading.Lock()
            self.query_prefix = sentence_query_prefix(model_name)
            self.document_prefix = sentence_document_prefix(model_name)

        def create_embedding(self, text):
            raw_text = str(text or "")
            key = text_hash(json.dumps({"model": self.model_name, "text": raw_text}, sort_keys=True))
            # RAPTOR creates leaf nodes with a ThreadPoolExecutor. Serialize
            # SentenceTransformer + cache writes so Windows does not race on the
            # same cache file and CUDA is not called concurrently from many threads.
            with self.cache_lock:
                cached = self.cache.get(key)
                if cached:
                    return np.array(cached, dtype=np.float32)
                encoded = self.model.encode(
                    [self.document_prefix + raw_text],
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )[0].astype(np.float32, copy=False)
                self.cache[key] = encoded.tolist()
                self._save_cache()
                return encoded

        def _load_cache(self) -> dict[str, list[float]]:
            if not self.cache_path.exists():
                return {}
            try:
                payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
                return payload if isinstance(payload, dict) else {}
            except Exception:
                return {}

        def _save_cache(self) -> None:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(self.cache_path)

    return CachedSentenceTransformerEmbeddingModel()


def make_noop_qa_model():
    add_raptor_ref()
    from raptor import BaseQAModel

    class NoopQAModel(BaseQAModel):
        def answer_question(self, context, question):
            return ""

    return NoopQAModel()


def make_raptor_tree_builder_config(
    *,
    embedding_model: Any,
    summary_model: Any,
    qa_model: Any,
    layers: int,
    reduction_dimension: int,
    max_tokens: int = 240,
    top_k: int = 5,
    summarization_length: int = 140,
    threshold: float = 0.5,
    retriever_top_k: int = 12,
):
    add_raptor_ref()
    from raptor import RetrievalAugmentationConfig
    from raptor.cluster_tree_builder import ClusterTreeConfig
    from raptor.tree_retriever import TreeRetrieverConfig

    tree_builder_config = ClusterTreeConfig(
        max_tokens=max_tokens,
        num_layers=max(1, int(layers)),
        threshold=threshold,
        top_k=top_k,
        selection_mode="top_k",
        summarization_length=summarization_length,
        summarization_model=summary_model,
        embedding_models={"EMB": embedding_model},
        cluster_embedding_model="EMB",
        reduction_dimension=max(2, int(reduction_dimension)),
    )
    tree_retriever_config = TreeRetrieverConfig(
        top_k=retriever_top_k,
        selection_mode="top_k",
        context_embedding_model="EMB",
        embedding_model=embedding_model,
    )
    return RetrievalAugmentationConfig(
        tree_builder_config=tree_builder_config,
        tree_retriever_config=tree_retriever_config,
        qa_model=qa_model,
    )


def make_gemini_summary_model(model_name: str):
    add_raptor_ref()
    from raptor import BaseSummarizationModel
    from litellm import completion

    class GeminiSummaryModel(BaseSummarizationModel):
        def __init__(self, model: str):
            self.model = model

        def summarize(self, context, max_tokens=150):
            response = completion(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Summarize the following retrieval chunk cluster. "
                            "Keep named entities, numbers, and section cues. "
                            f"\n\n{context}"
                        ),
                    }
                ],
                temperature=0,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""

    return GeminiSummaryModel(model_name)


def make_cached_gemini_summary_model(model_name: str, cache_path: Path):
    add_raptor_ref()
    from raptor import BaseSummarizationModel
    from litellm import completion

    class CachedGeminiSummaryModel(BaseSummarizationModel):
        def __init__(self):
            self.model = model_name
            self.cache_path = cache_path
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache = self._load_cache()

        def summarize(self, context, max_tokens=150):
            context_text = str(context or "")
            key = text_hash(
                json.dumps(
                    {
                        "model": self.model,
                        "max_tokens": max_tokens,
                        "context": context_text,
                    },
                    sort_keys=True,
                )
            )
            cached = self.cache.get(key)
            if cached:
                return str(cached.get("summary") or "")
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Summarize this retrieval chunk cluster for evidence retrieval. "
                        "Preserve exact named entities, numbers, dates, table labels, "
                        "section cues, and short phrases that may be queried later. "
                        "Do not paraphrase numeric values.\n\n"
                        f"{context_text}"
                    ),
                }
            ]
            last_error: Exception | None = None
            for attempt in range(6):
                try:
                    response = completion(
                        model=self.model,
                        messages=messages,
                        temperature=0,
                        max_tokens=max_tokens,
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == 5:
                        raise
                    wait_seconds = min(60.0, 2.0 * (2**attempt))
                    print(
                        f"Gemini summary call failed on attempt {attempt + 1}/6; "
                        f"retrying in {wait_seconds:.1f}s: {type(exc).__name__}",
                        file=sys.stderr,
                    )
                    time.sleep(wait_seconds)
            else:  # pragma: no cover
                raise RuntimeError(f"Gemini summary call failed: {last_error}")
            summary = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            self.cache[key] = {
                "summary": summary,
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else {},
            }
            self._save_cache()
            return summary

        def _load_cache(self) -> dict[str, dict[str, Any]]:
            if not self.cache_path.exists():
                return {}
            try:
                payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
                return payload if isinstance(payload, dict) else {}
            except Exception:
                return {}

        def _save_cache(self) -> None:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.cache_path)

    return CachedGeminiSummaryModel()


def make_extractive_summary_model():
    add_raptor_ref()
    from raptor import BaseSummarizationModel

    class ExtractiveSummaryModel(BaseSummarizationModel):
        def summarize(self, context, max_tokens=150):
            return extractive_summary(str(context or ""), max_words=max(40, int(max_tokens)))

    return ExtractiveSummaryModel()


class FullRaptorRetriever:
    def __init__(
        self,
        artifacts_dir: Path,
        tree_path: Path,
        max_context_tokens: int = 8000,
        embedding_mode: str = "hash",
        embedding_model_name: str = "hash-256",
        embedding_cache_dir: Path | None = None,
        raptor_layers: int = 1,
        raptor_reduction_dim: int = 2,
        raptor_max_tokens: int = 240,
        raptor_summary_tokens: int = 140,
        raptor_tree_top_k: int = 5,
        raptor_retriever_top_k: int = 12,
    ):
        add_raptor_ref()
        from raptor import RetrievalAugmentation

        if embedding_mode not in {"hash", "sbert"}:
            raise SystemExit("OpenAI embeddings are blocked for retrieval; use --embedding-mode hash or sbert.")
        self.artifacts_dir = artifacts_dir
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        if embedding_mode == "sbert":
            embedding_model = make_sentence_transformer_embedding_model(
                embedding_model_name,
                cache_dir=embedding_cache_dir or artifacts_dir / "raptor_dense_cache",
            )
        else:
            embedding_model = make_hash_embedding_model()
        config = make_raptor_tree_builder_config(
            embedding_model=embedding_model,
            summary_model=make_extractive_summary_model(),
            qa_model=make_noop_qa_model(),
            layers=raptor_layers,
            reduction_dimension=raptor_reduction_dim,
            max_tokens=raptor_max_tokens,
            top_k=raptor_tree_top_k,
            summarization_length=raptor_summary_tokens,
            retriever_top_k=raptor_retriever_top_k,
        )
        self.ra = RetrievalAugmentation(config=config, tree=str(tree_path))
        self.max_context_tokens = max_context_tokens
        self.raptor_retriever_top_k = max(1, int(raptor_retriever_top_k))

    def retrieve(self, question: str, top_k: int = 10) -> list[dict[str, Any]]:
        context, layer_info = self.ra.retrieve(
            question,
            top_k=max(top_k, self.raptor_retriever_top_k),
            max_tokens=self.max_context_tokens,
            collapse_tree=True,
            return_layer_information=True,
        )
        candidates = self._context_candidates(context, layer_info)
        if candidates.empty:
            candidates = self.chunks.copy()
        ids = candidates["chunk_id"].astype(str).tolist()
        texts = candidates["text"].fillna("").astype(str).tolist()
        pool = min(len(ids), max(top_k * 8, 40))
        ranking = rrf_fuse(
            [
                TfidfIndex(ids, texts).search(question, pool),
                BM25Index(ids, texts).search(question, pool),
            ]
        )[:top_k]
        rows = attach_chunks(ranking, make_chunk_map(candidates))
        plan = {
            "planner_mode": "full_raptor_open_source",
            "baseline_note": "Full RAPTOR open-source build/load with recursive tree; selected summary nodes are expanded to descendant leaf chunks before local artifact scoring.",
            "candidate_count": len(candidates),
            "selected_raptor_nodes": layer_info,
            "estimated_tool_calls": 2 + len(layer_info),
        }
        for row in rows:
            row["candidate_count"] = int(len(candidates))
            row["scoped_candidate_count"] = int(len(candidates))
            row["fallback_candidate_count"] = 0
            row["search_candidate_count"] = int(len(candidates))
            row["fallback_k"] = 0
            row["query_plan"] = plan
        return rows

    def _context_candidates(self, context: str, layer_info: list[dict[str, Any]] | None = None) -> pd.DataFrame:
        chunk_ids = set(re.findall(r"\[chunk_id=([^\]]+)\]", str(context or "")))
        expanded_texts: list[str] = []
        expanded_node_ids: set[int] = set()
        if layer_info and getattr(self.ra, "tree", None) is not None:
            for item in layer_info:
                try:
                    node_index = int(item.get("node_index"))
                except Exception:
                    continue
                for leaf_index in self._leaf_descendant_indices(node_index):
                    if leaf_index in expanded_node_ids:
                        continue
                    expanded_node_ids.add(leaf_index)
                    node = self.ra.tree.all_nodes.get(leaf_index)
                    if node is None:
                        continue
                    expanded_texts.append(str(node.text or ""))
                    chunk_ids.update(re.findall(r"\[chunk_id=([^\]]+)\]", str(node.text or "")))
        if chunk_ids:
            return self.chunks[self.chunks["chunk_id"].astype(str).isin(chunk_ids)].copy()
        snippets = expanded_texts + [part.strip() for part in str(context or "").split("\n\n") if len(part.strip()) > 80]
        selected = []
        for row in self.chunks.to_dict(orient="records"):
            text = str(row.get("text") or "")
            if any(self._text_overlap_match(snippet, text) for snippet in snippets):
                selected.append(row)
        return pd.DataFrame(selected)

    def _leaf_descendant_indices(self, node_index: int) -> list[int]:
        tree = self.ra.tree
        node = tree.all_nodes.get(node_index)
        if node is None:
            return []
        if not node.children:
            return [node.index]
        leaves: list[int] = []
        stack = list(node.children)
        seen: set[int] = set()
        while stack:
            child_index = stack.pop()
            if child_index in seen:
                continue
            seen.add(child_index)
            child = tree.all_nodes.get(child_index)
            if child is None:
                continue
            if child.children:
                stack.extend(child.children)
            else:
                leaves.append(child.index)
        return leaves

    @staticmethod
    def _text_overlap_match(snippet: str, text: str) -> bool:
        snippet = " ".join(str(snippet or "").split())
        text = " ".join(str(text or "").split())
        if len(snippet) < 40 or len(text) < 40:
            return False
        return snippet[:160] in text or text[:160] in snippet or snippet[-160:] in text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and evaluate full open-source RAPTOR.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--summary-mode", choices=["gemini", "extractive"], default="extractive")
    parser.add_argument("--summary-model", type=str, default=None, help="Gemini Flash/Flash-Lite model only for paid summaries.")
    parser.add_argument("--embedding-mode", choices=["hash", "sbert"], default="hash")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--embedding-cache-dir", type=Path, default=None)
    parser.add_argument("--embedding-device", type=str, default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--raptor-layers", type=int, default=1)
    parser.add_argument("--raptor-reduction-dim", type=int, default=2)
    parser.add_argument("--raptor-max-tokens", type=int, default=240)
    parser.add_argument("--raptor-summary-tokens", type=int, default=140)
    parser.add_argument("--raptor-tree-top-k", type=int, default=5)
    parser.add_argument("--raptor-retriever-top-k", type=int, default=12)
    parser.add_argument("--summary-cache-path", type=Path, default=None)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--dry-run-estimate", action="store_true")
    parser.add_argument("--allow-paid-api", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run_estimate:
        scope = estimate_artifact_scope(args.artifacts_dir)
        scope.update(
            {
                "method": "full_raptor_open_source",
                "summary_mode": args.summary_mode,
                "embedding_mode": args.embedding_mode,
                "raptor_layers": args.raptor_layers,
                "raptor_reduction_dim": args.raptor_reduction_dim,
                "resolved_summary_model": configure_gemini_flash_provider(args.summary_model, require_key=False)
                if args.summary_mode != "extractive"
                else None,
                "requires_paid_api": args.summary_mode == "gemini",
                "embedding_model": args.embedding_model if args.embedding_mode == "sbert" else "hash-256",
                "requires_paid_api": args.summary_mode == "gemini",
                "provider_policy": "Gemini Flash only for paid summaries; OpenAI calls are blocked. Retrieval/build embeddings use local dense or hash embeddings.",
                "will_run": False,
            }
        )
        print_json(scope)
        return

    if args.summary_mode == "gemini":
        require_paid_api_allowed("RAPTOR Gemini Flash summarization build", args.allow_paid_api)
        args.summary_model = configure_gemini_flash_provider(args.summary_model, require_key=True)
    add_raptor_ref()
    from raptor import RetrievalAugmentation

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tree_path = args.out_dir / "raptor_tree.pkl"
    build_manifest_path = args.out_dir / "build_manifest.json"
    if args.force_rebuild or not tree_path.exists():
        summary_model = (
            make_cached_gemini_summary_model(
                args.summary_model,
                args.summary_cache_path or args.out_dir / "raptor_summary_cache.json",
            )
            if args.summary_mode == "gemini"
            else make_extractive_summary_model()
        )
        if args.embedding_mode == "sbert":
            embedding_model = make_sentence_transformer_embedding_model(
                args.embedding_model,
                cache_dir=args.embedding_cache_dir or args.out_dir / "raptor_dense_cache",
                device=args.embedding_device,
                batch_size=args.embedding_batch_size,
            )
        else:
            embedding_model = make_hash_embedding_model()
        config = make_raptor_tree_builder_config(
            embedding_model=embedding_model,
            summary_model=summary_model,
            qa_model=make_noop_qa_model(),
            layers=args.raptor_layers,
            reduction_dimension=args.raptor_reduction_dim,
            max_tokens=args.raptor_max_tokens,
            top_k=args.raptor_tree_top_k,
            summarization_length=args.raptor_summary_tokens,
            retriever_top_k=args.raptor_retriever_top_k,
        )
        corpus_text = build_corpus_text(args.artifacts_dir, args.max_chunks)
        started = time.perf_counter()
        ra = RetrievalAugmentation(config=config)
        ra.add_documents(corpus_text)
        ra.save(str(tree_path))
        build_manifest = {
            "method": "full_raptor_open_source",
            "artifacts_dir": str(args.artifacts_dir),
            "tree_path": str(tree_path),
            "summary_mode": args.summary_mode,
            "summary_model": args.summary_model if args.summary_mode == "gemini" else None,
            "embedding_mode": args.embedding_mode,
            "embedding_model": args.embedding_model if args.embedding_mode == "sbert" else "hash-256",
            "raptor_layers": args.raptor_layers,
            "raptor_reduction_dim": args.raptor_reduction_dim,
            "raptor_max_tokens": args.raptor_max_tokens,
            "raptor_summary_tokens": args.raptor_summary_tokens,
            "raptor_tree_top_k": args.raptor_tree_top_k,
            "raptor_retriever_top_k": args.raptor_retriever_top_k,
            "max_chunks": args.max_chunks,
            "elapsed_sec": round(time.perf_counter() - started, 3),
            "note": "Uses RAPTOR RetrievalAugmentation.add_documents(), recursive tree construction, and save().",
        }
        build_manifest_path.write_text(json.dumps(build_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    retriever = FullRaptorRetriever(
        args.artifacts_dir,
        tree_path,
        embedding_mode=args.embedding_mode,
        embedding_model_name=args.embedding_model,
        embedding_cache_dir=args.embedding_cache_dir or args.out_dir / "raptor_dense_cache",
        raptor_layers=args.raptor_layers,
        raptor_reduction_dim=args.raptor_reduction_dim,
        raptor_max_tokens=args.raptor_max_tokens,
        raptor_summary_tokens=args.raptor_summary_tokens,
        raptor_tree_top_k=args.raptor_tree_top_k,
        raptor_retriever_top_k=args.raptor_retriever_top_k,
    )
    questions = read_jsonl(args.questions)
    metrics, details = evaluate_rows(questions, retriever, "full_raptor_open_source", args.top_k)
    attach_locality_metrics(metrics, details, temporal_window=3, spatial_page_window=2)
    pd.DataFrame(metrics).to_csv(args.out_dir / "retrieval_metrics.csv", index=False)
    summarize(metrics).to_csv(args.out_dir / "retrieval_summary.csv", index=False)
    write_jsonl(args.out_dir / "retrieved_contexts.jsonl", details)
    print((args.out_dir / "retrieval_summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
