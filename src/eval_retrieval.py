from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .chunking import tokenize
    from .query_planner import PLANNER_MODES
    from .retrievers.agentic_scripted import AgenticDocmapRetriever, AgenticScriptedRetriever
    from .retrievers.bm25 import BM25Retriever
    from .retrievers.cached import CachedResearchGraphDeeperRoleReadRetriever
    from .retrievers.common import compact_context, evidence_hit
    from .retrievers.dense import DENSE_METHODS, DenseRetriever
    from .retrievers.graph_rag_lite import GraphRAGLiteClauseRetriever, GraphRAGLiteRetriever
    from .retrievers.hybrid import HybridRetriever
    from .retrievers.llm_agent_docmap import LLMAgentDocmapRetriever
    from .retrievers.organized_litsearch import (
        OrganizedLitSearchAdaptiveRetriever,
        OrganizedLitSearchAdaptiveDepthRetriever,
        OrganizedLitSearchCitationRetriever,
        OrganizedLitSearchClauseGuardRetriever,
        OrganizedLitSearchDenseGuardRetriever,
        OrganizedLitSearchDirectGuardRetriever,
        OrganizedLitSearchEarlyExitRetriever,
        OrganizedLitSearchLearnedRerankRetriever,
        OrganizedLitSearchLinearCascadeRetriever,
        OrganizedLitSearchRetriever,
        OrganizedLitSearchTailChallengeRetriever,
    )
    from .retrievers.pageindex_tree import PageIndexTreeRetriever
    from .retrievers.raptor_lite import RaptorLiteRetriever
    from .retrievers.semble_search import (
        ResearchGraphConfidenceGatedPackingRetriever,
        ResearchGraphDeeperRoleReadRetriever,
        ResearchGraphEvidencePackingV1Retriever,
        ResearchGraphStructuredRAGRetriever,
        SembleClauseBodyRetriever,
        SembleClauseGuardRetriever,
        SembleClauseGuardWideRetriever,
        SembleClauseRetriever,
        SembleDirectRetriever,
    )
    from .retrievers.summary_hybrid import SUMMARY_FALLBACK_MODES, SummaryHybridRetriever
    from .retrievers.tree_dense import TREE_DENSE_METHODS, TreeDenseRetriever
    from .retrievers.tree_routed import ALLOCATION_MODES, TreeRoutedRetriever, docmap_top_limit
    from .retrievers.vector import VectorRetriever
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from query_planner import PLANNER_MODES
    from retrievers.agentic_scripted import AgenticDocmapRetriever, AgenticScriptedRetriever
    from retrievers.bm25 import BM25Retriever
    from retrievers.cached import CachedResearchGraphDeeperRoleReadRetriever
    from retrievers.common import compact_context, evidence_hit
    from retrievers.dense import DENSE_METHODS, DenseRetriever
    from retrievers.graph_rag_lite import GraphRAGLiteClauseRetriever, GraphRAGLiteRetriever
    from retrievers.hybrid import HybridRetriever
    from retrievers.llm_agent_docmap import LLMAgentDocmapRetriever
    from retrievers.organized_litsearch import (
        OrganizedLitSearchAdaptiveRetriever,
        OrganizedLitSearchAdaptiveDepthRetriever,
        OrganizedLitSearchCitationRetriever,
        OrganizedLitSearchClauseGuardRetriever,
        OrganizedLitSearchDenseGuardRetriever,
        OrganizedLitSearchDirectGuardRetriever,
        OrganizedLitSearchEarlyExitRetriever,
        OrganizedLitSearchLearnedRerankRetriever,
        OrganizedLitSearchLinearCascadeRetriever,
        OrganizedLitSearchRetriever,
        OrganizedLitSearchTailChallengeRetriever,
    )
    from retrievers.pageindex_tree import PageIndexTreeRetriever
    from retrievers.raptor_lite import RaptorLiteRetriever
    from retrievers.semble_search import (
        ResearchGraphConfidenceGatedPackingRetriever,
        ResearchGraphDeeperRoleReadRetriever,
        ResearchGraphEvidencePackingV1Retriever,
        ResearchGraphStructuredRAGRetriever,
        SembleClauseBodyRetriever,
        SembleClauseGuardRetriever,
        SembleClauseGuardWideRetriever,
        SembleClauseRetriever,
        SembleDirectRetriever,
    )
    from retrievers.summary_hybrid import SUMMARY_FALLBACK_MODES, SummaryHybridRetriever
    from retrievers.tree_dense import TREE_DENSE_METHODS, TreeDenseRetriever
    from retrievers.tree_routed import ALLOCATION_MODES, TreeRoutedRetriever, docmap_top_limit
    from retrievers.vector import VectorRetriever


RETRIEVERS = {
    "vector": VectorRetriever,
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
    "dense": DenseRetriever,
    "dense_hybrid": DenseRetriever,
    "dense_rerank": DenseRetriever,
    "dense_hybrid_rerank": DenseRetriever,
    "tree_dense": TreeDenseRetriever,
    "tree_dense_hybrid": TreeDenseRetriever,
    "tree_dense_rerank": TreeDenseRetriever,
    "tree_dense_hybrid_rerank": TreeDenseRetriever,
    "summary_hybrid": SummaryHybridRetriever,
    "graph_rag_lite": GraphRAGLiteRetriever,
    "graph_rag_lite_clause": GraphRAGLiteClauseRetriever,
    "semble_direct": SembleDirectRetriever,
    "semble_clause_alloc": SembleClauseRetriever,
    "semble_clause_guard": SembleClauseGuardRetriever,
    "semble_clause_guard_wide": SembleClauseGuardWideRetriever,
    "semble_clause_body_alloc": SembleClauseBodyRetriever,
    "research_graph_structured_rag": ResearchGraphStructuredRAGRetriever,
    "research_graph_evidence_packing_v1": ResearchGraphEvidencePackingV1Retriever,
    "research_graph_confidence_gated_packing": ResearchGraphConfidenceGatedPackingRetriever,
    "research_graph_deeper_role_read": ResearchGraphDeeperRoleReadRetriever,
    "research_graph_deeper_role_read_cached": CachedResearchGraphDeeperRoleReadRetriever,
    "organized_litsearch_soft": OrganizedLitSearchRetriever,
    "organized_litsearch_citation": OrganizedLitSearchCitationRetriever,
    "organized_litsearch_adaptive": OrganizedLitSearchAdaptiveRetriever,
    "organized_litsearch_adaptive_depth": OrganizedLitSearchAdaptiveDepthRetriever,
    "organized_litsearch_clause_guard": OrganizedLitSearchClauseGuardRetriever,
    "organized_litsearch_direct_guard": OrganizedLitSearchDirectGuardRetriever,
    "organized_litsearch_dense_guard": OrganizedLitSearchDenseGuardRetriever,
    "organized_litsearch_early_exit": OrganizedLitSearchEarlyExitRetriever,
    "organized_litsearch_learned_rerank": OrganizedLitSearchLearnedRerankRetriever,
    "organized_litsearch_linear_cascade": OrganizedLitSearchLinearCascadeRetriever,
    "organized_litsearch_tail_challenge": OrganizedLitSearchTailChallengeRetriever,
    "tree_routed": TreeRoutedRetriever,
    "agentic_scripted": AgenticScriptedRetriever,
    "agentic_docmap": AgenticDocmapRetriever,
    "llm_agent_docmap": LLMAgentDocmapRetriever,
    "pageindex_tree": PageIndexTreeRetriever,
    "pageindex_tree_b8": PageIndexTreeRetriever,
    "raptor_lite": RaptorLiteRetriever,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate_question(
    question_row: dict[str, Any],
    method: str,
    retriever: Any,
    top_k: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    question = question_row["question"]
    evidence_terms = question_row.get("evidence_terms") or []
    evidence_mode = question_row.get("evidence_mode", "any")
    evidence_groups = question_row.get("evidence_groups") or []

    started = time.perf_counter()
    retrieved = retriever.retrieve(question, top_k=top_k)
    latency_ms = int((time.perf_counter() - started) * 1000)

    hit_rank = None
    hit_count = 0
    for row in retrieved:
        if evidence_hit(row.get("text") or "", evidence_terms, evidence_mode):
            hit_count += 1
            hit_rank = row["rank"]
            if hit_rank is not None:
                break

    hit_count = sum(
        1 for row in retrieved if evidence_hit(row.get("text") or "", evidence_terms, evidence_mode)
    )

    context = compact_context(retrieved)
    context_hit = evidence_hit(context, evidence_terms, evidence_mode)
    group_results = evaluate_evidence_groups(retrieved, evidence_groups)
    candidate_count = retrieved[0].get("candidate_count") if retrieved else None
    query_plan = retrieved[0].get("query_plan") if retrieved else None
    primary_recall = group_results["all_groups_hit"] if evidence_groups else bool(hit_rank)
    effective_mrr = group_results["group_mrr"] if evidence_groups else (1.0 / hit_rank if hit_rank else 0.0)
    effective_context_precision = (
        group_results["group_context_precision"]
        if evidence_groups
        else (hit_count / len(retrieved) if retrieved else 0.0)
    )
    cost = retrieval_cost_metrics(
        method=method,
        retrieved=retrieved,
        evidence_terms=evidence_terms,
        evidence_mode=evidence_mode,
        evidence_groups=evidence_groups,
        query_plan=query_plan,
        evidence_chunk_ids=group_results.get("evidence_chunk_ids", set()),
    )

    metric = {
        "question_id": question_row.get("id"),
        "method": method,
        "question": question,
        "query_type": question_row.get("query_type"),
        "hit": bool(primary_recall),
        "hit_rank": hit_rank,
        "recall_at_k": 1 if primary_recall else 0,
        "mrr": effective_mrr,
        "context_precision": effective_context_precision,
        "hit_count": hit_count,
        "packed_context_hit": bool(context_hit),
        "evidence_group_count": group_results["group_count"],
        "evidence_groups_hit": group_results["groups_hit"],
        "group_recall_at_k": group_results["group_recall"],
        "all_groups_hit": group_results["all_groups_hit"],
        "latency_ms": latency_ms,
        "retrieved_count": len(retrieved),
        "candidate_count": candidate_count,
        "scoped_candidate_count": retrieved[0].get("scoped_candidate_count") if retrieved else candidate_count,
        "fallback_candidate_count": retrieved[0].get("fallback_candidate_count") if retrieved else 0,
        "search_candidate_count": retrieved[0].get("search_candidate_count") if retrieved else candidate_count,
        "fallback_k": retrieved[0].get("fallback_k") if retrieved else 0,
        "query_plan": query_plan,
        **cost,
    }
    detail = {
        **metric,
        "evidence_terms": evidence_terms,
        "evidence_groups": evidence_groups,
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
                "display_section_role": row.get("display_section_role"),
                "display_section_title": row.get("display_section_title"),
                "display_page": row.get("display_page"),
                "display_locator": row.get("display_locator"),
                "locator_confidence": row.get("locator_confidence"),
                "is_title_or_abstract_like": row.get("is_title_or_abstract_like"),
                "is_caption_like": row.get("is_caption_like"),
                "text_preview": (row.get("text") or "")[:600],
            }
            for row in retrieved
        ],
    }
    return metric, detail


def evaluate_evidence_groups(
    retrieved: list[dict[str, Any]],
    evidence_groups: list[dict[str, Any] | list[str]],
) -> dict[str, Any]:
    details = []
    if not evidence_groups:
        return {
            "group_count": 0,
            "groups_hit": 0,
            "group_recall": 0.0,
            "all_groups_hit": False,
            "evidence_chunk_ids": set(),
            "details": details,
        }

    for idx, group in enumerate(evidence_groups):
        if isinstance(group, dict):
            terms = group.get("terms") or group.get("evidence_terms") or []
            mode = group.get("mode", "any")
            label = group.get("label", f"group_{idx + 1}")
            group_info = group
        else:
            terms = group
            mode = "any"
            label = f"group_{idx + 1}"
            group_info = None
        hit_rank = None
        hit_chunk_id = None
        hit_doc_id = None
        for row in retrieved:
            if group_hit(row, terms, mode, group_info):
                hit_rank = row.get("rank")
                hit_chunk_id = row.get("chunk_id")
                hit_doc_id = row.get("doc_id")
                break
        details.append(
            {
                "label": label,
                "terms": terms,
                "mode": mode,
                "doc_id": group_info.get("doc_id") if group_info else None,
                "hit": hit_rank is not None,
                "hit_rank": hit_rank,
                "hit_chunk_id": hit_chunk_id,
                "hit_doc_id": hit_doc_id,
            }
        )

    groups_hit = sum(1 for item in details if item["hit"])
    group_count = len(details)
    reciprocal_ranks = [1.0 / item["hit_rank"] for item in details if item["hit_rank"]]
    any_group_hit_chunks = {
        row.get("chunk_id")
        for row in retrieved
        if any(
            group_hit(row, item["terms"], item["mode"], item)
            for item in details
        )
    }
    return {
        "group_count": group_count,
        "groups_hit": groups_hit,
        "group_recall": groups_hit / group_count if group_count else 0.0,
        "group_mrr": sum(reciprocal_ranks) / group_count if group_count else 0.0,
        "group_context_precision": len(any_group_hit_chunks) / len(retrieved) if retrieved else 0.0,
        "all_groups_hit": groups_hit == group_count,
        "evidence_chunk_ids": any_group_hit_chunks,
        "details": details,
    }


def group_hit(
    row: dict[str, Any],
    terms: list[str],
    mode: str,
    group: dict[str, Any] | None = None,
) -> bool:
    if mode == "doc_id":
        target_doc_id = str((group or {}).get("doc_id") or "")
        return bool(target_doc_id and str(row.get("doc_id") or "") == target_doc_id)
    return evidence_hit(row.get("text") or "", terms, mode)


def retrieval_cost_metrics(
    method: str,
    retrieved: list[dict[str, Any]],
    evidence_terms: list[str],
    evidence_mode: str,
    evidence_groups: list[dict[str, Any] | list[str]],
    query_plan: dict[str, Any] | None,
    evidence_chunk_ids: set[str],
) -> dict[str, Any]:
    tokens_read = sum(len(tokenize(row.get("text") or "")) for row in retrieved)
    answer_context_tokens = sum(estimated_answer_context_tokens(row) for row in retrieved)
    if evidence_groups:
        evidence_chunk_count = len(evidence_chunk_ids)
    else:
        evidence_chunk_count = sum(
            1 for row in retrieved if evidence_hit(row.get("text") or "", evidence_terms, evidence_mode)
        )
    retrieved_count = len(retrieved)
    non_evidence_chunk_count = max(retrieved_count - evidence_chunk_count, 0)
    wasted_context_ratio = non_evidence_chunk_count / retrieved_count if retrieved_count else 0.0
    estimated_tool_calls = estimate_tool_calls(method, query_plan)
    if query_plan and query_plan.get("tool_tokens_read") is not None:
        tokens_read = int(query_plan.get("tool_tokens_read") or tokens_read)
    return {
        "tokens_read": tokens_read,
        "answer_context_tokens": answer_context_tokens,
        "evidence_chunk_count": evidence_chunk_count,
        "non_evidence_chunk_count": non_evidence_chunk_count,
        "wasted_context_ratio": wasted_context_ratio,
        "estimated_tool_calls": estimated_tool_calls,
        "tokens_per_evidence_chunk": (
            tokens_read / evidence_chunk_count if evidence_chunk_count else float(tokens_read)
        ),
    }


def estimate_tool_calls(method: str, query_plan: dict[str, Any] | None) -> int:
    if (
        method.startswith("agentic_scripted")
        or method.startswith("agentic_docmap")
        or method.startswith("llm_agent_docmap")
    ):
        return int((query_plan or {}).get("estimated_tool_calls") or 0)
    if method == "vector" or method.endswith("_vector"):
        return 1
    if method == "bm25" or method.endswith("_bm25"):
        return 1
    if method == "hybrid":
        return 2
    if (
        method.startswith("dense")
        or method.startswith("tree_dense")
    ):
        plan = query_plan or {}
        tool_calls = 1
        if "hybrid" in method:
            tool_calls += 1
        if "rerank" in method and int(plan.get("rerank_candidate_count") or 0) > 0:
            tool_calls += 1
        if method.startswith("tree_dense"):
            tool_calls += 1
            if int(plan.get("fallback_k") or 0) > 0:
                tool_calls += 1
        return tool_calls
    if method.startswith("summary_hybrid"):
        tool_calls = 4
        if int((query_plan or {}).get("fallback_k") or 0) > 0:
            tool_calls += 2
        return tool_calls
    if method.startswith("semble") or method.startswith("research_graph"):
        plan = query_plan or {}
        if plan.get("estimated_tool_calls") is not None:
            return int(plan.get("estimated_tool_calls") or 0)
        tool_calls = 2  # local hybrid chunk search
        if method.startswith("semble_clause") or method.startswith("research_graph"):
            tool_calls += 1  # document/catalog graph routing
            if bool(plan.get("clause_aware")):
                clauses = (plan.get("clause_allocation") or {}).get("clauses") or []
                tool_calls += 2 * max(1, len(clauses))  # clause-local hybrid searches
                tool_calls += 2  # global selected-document hybrid search
            if plan.get("evidence_guard"):
                tool_calls += 1  # routed local read / guard packing
        return tool_calls
    if method.startswith("pageindex_tree"):
        return int((query_plan or {}).get("estimated_tool_calls") or 0)
    if method.startswith("official_pageindex"):
        return int((query_plan or {}).get("estimated_tool_calls") or 0)
    if method.startswith("full_raptor"):
        return int((query_plan or {}).get("estimated_tool_calls") or 0)
    if method.startswith("raptor_lite"):
        return int((query_plan or {}).get("estimated_tool_calls") or 0)
    if not method.startswith("tree_routed"):
        return 0
    plan = query_plan or {}
    tool_calls = 2
    subqueries = plan.get("subqueries") or []
    allocation_mode = str(plan.get("allocation_mode") or "")
    if allocation_mode != "no_subquery" and len(subqueries) >= 2:
        tool_calls += 2 * len(subqueries)
    if int(plan.get("fallback_k") or 0) > 0:
        tool_calls += 2
    return tool_calls


def estimated_answer_context_tokens(row: dict[str, Any]) -> int:
    """Estimate post-retrieval answer context size without changing recall text."""
    text_tokens = len(tokenize(row.get("text") or ""))
    if not str((row.get("query_plan") or {}).get("planner_mode") or "").startswith("generated_catalog"):
        return text_tokens
    return min(text_tokens, 400)


def attach_locality_metrics(
    metrics: list[dict[str, Any]],
    details: list[dict[str, Any]],
    temporal_window: int = 3,
    spatial_page_window: int = 2,
) -> None:
    """Estimate cache-like temporal and spatial reuse in benchmark order.

    This does not change retrieval. It asks whether a session cache could have
    reused recently read documents/chunks or nearby pages for the next query.
    """
    if temporal_window <= 0:
        for metric, detail in zip(metrics, details):
            locality = empty_locality_metrics(temporal_window, spatial_page_window)
            metric.update(locality)
            detail.update(locality)
        return

    history_by_method: dict[str, deque[dict[str, Any]]] = {}
    for metric, detail in zip(metrics, details):
        method = str(metric.get("method") or "")
        history = history_by_method.setdefault(method, deque(maxlen=temporal_window))
        retrieved = detail.get("retrieved") or []
        current = locality_state(metric, retrieved)
        locality = compute_locality_metrics(current, list(history), temporal_window, spatial_page_window)
        metric.update(locality)
        detail.update(locality)
        history.append(current)


def empty_locality_metrics(temporal_window: int, spatial_page_window: int) -> dict[str, Any]:
    return {
        "temporal_window": temporal_window,
        "spatial_page_window": spatial_page_window,
        "temporal_doc_reuse_ratio": 0.0,
        "temporal_chunk_reuse_ratio": 0.0,
        "planned_scope_reuse_ratio": 0.0,
        "spatial_page_reuse_ratio": 0.0,
    }


def locality_state(metric: dict[str, Any], retrieved: list[dict[str, Any]]) -> dict[str, Any]:
    query_plan = metric.get("query_plan")
    if isinstance(query_plan, str):
        try:
            query_plan = json.loads(query_plan)
        except json.JSONDecodeError:
            query_plan = {}
    query_plan = query_plan if isinstance(query_plan, dict) else {}
    planned_docs = {str(doc_id) for doc_id in query_plan.get("doc_ids") or []}
    docs = {str(row.get("doc_id")) for row in retrieved if row.get("doc_id")}
    chunks = {str(row.get("chunk_id")) for row in retrieved if row.get("chunk_id")}
    pages: list[tuple[str, int, int]] = []
    for row in retrieved:
        doc_id = row.get("doc_id")
        if not doc_id:
            continue
        start = safe_int(row.get("page_start"))
        end = safe_int(row.get("page_end"), start)
        if start is None:
            continue
        pages.append((str(doc_id), start, end if end is not None else start))
    return {
        "docs": docs,
        "chunks": chunks,
        "planned_docs": planned_docs,
        "pages": pages,
        "retrieved_count": len(retrieved),
    }


def compute_locality_metrics(
    current: dict[str, Any],
    history: list[dict[str, Any]],
    temporal_window: int,
    spatial_page_window: int,
) -> dict[str, Any]:
    if not history:
        return empty_locality_metrics(temporal_window, spatial_page_window)

    cached_docs: set[str] = set()
    cached_chunks: set[str] = set()
    cached_planned_docs: set[str] = set()
    cached_pages: list[tuple[str, int, int]] = []
    for state in history:
        cached_docs.update(state.get("docs") or set())
        cached_chunks.update(state.get("chunks") or set())
        cached_planned_docs.update(state.get("planned_docs") or set())
        cached_pages.extend(state.get("pages") or [])

    docs = current.get("docs") or set()
    chunks = current.get("chunks") or set()
    planned_docs = current.get("planned_docs") or set()
    pages = current.get("pages") or []
    retrieved_count = int(current.get("retrieved_count") or 0)

    spatial_hits = 0
    for doc_id, start, end in pages:
        if any(
            doc_id == cached_doc_id
            and start <= cached_end + spatial_page_window
            and end >= cached_start - spatial_page_window
            for cached_doc_id, cached_start, cached_end in cached_pages
        ):
            spatial_hits += 1

    return {
        "temporal_window": temporal_window,
        "spatial_page_window": spatial_page_window,
        "temporal_doc_reuse_ratio": len(docs & cached_docs) / len(docs) if docs else 0.0,
        "temporal_chunk_reuse_ratio": len(chunks & cached_chunks) / len(chunks) if chunks else 0.0,
        "planned_scope_reuse_ratio": (
            len(planned_docs & cached_planned_docs) / len(planned_docs)
            if planned_docs
            else 0.0
        ),
        "spatial_page_reuse_ratio": spatial_hits / retrieved_count if retrieved_count else 0.0,
    }


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def summarize(metrics: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(metrics)
    if df.empty:
        return df
    grouped = (
        df.groupby("method")
        .agg(
            questions=("question_id", "count"),
            recall_at_k=("recall_at_k", "mean"),
            mrr=("mrr", "mean"),
            latency_ms=("latency_ms", "mean"),
            context_precision=("context_precision", "mean"),
            group_recall_at_k=("group_recall_at_k", "mean"),
            all_groups_hit=("all_groups_hit", "mean"),
            packed_context_hit=("packed_context_hit", "mean"),
            candidate_count=("candidate_count", "mean"),
            scoped_candidate_count=("scoped_candidate_count", "mean"),
            fallback_candidate_count=("fallback_candidate_count", "mean"),
            search_candidate_count=("search_candidate_count", "mean"),
            tokens_read=("tokens_read", "mean"),
            answer_context_tokens=("answer_context_tokens", "mean"),
            evidence_chunk_count=("evidence_chunk_count", "mean"),
            non_evidence_chunk_count=("non_evidence_chunk_count", "mean"),
            wasted_context_ratio=("wasted_context_ratio", "mean"),
            estimated_tool_calls=("estimated_tool_calls", "mean"),
            tokens_per_evidence_chunk=("tokens_per_evidence_chunk", "mean"),
            temporal_doc_reuse_ratio=("temporal_doc_reuse_ratio", "mean"),
            temporal_chunk_reuse_ratio=("temporal_chunk_reuse_ratio", "mean"),
            planned_scope_reuse_ratio=("planned_scope_reuse_ratio", "mean"),
            spatial_page_reuse_ratio=("spatial_page_reuse_ratio", "mean"),
        )
        .reset_index()
        .sort_values("method")
    )
    return grouped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retriever-only benchmark.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--methods", type=str, default="vector,bm25,hybrid,tree_routed")
    parser.add_argument(
        "--planner-modes",
        type=str,
        default="oracle_concept_hints",
        help=(
            "Comma-separated planner modes for tree_routed. "
            f"Choices: {','.join(sorted(PLANNER_MODES))}"
        ),
    )
    parser.add_argument(
        "--concept-hints",
        type=Path,
        default=None,
        help="JSON concept-hints artifact for tree_routed planner modes that use concept hints.",
    )
    parser.add_argument(
        "--allocation-modes",
        type=str,
        default="default",
        help=(
            "Comma-separated allocation modes for tree_routed. "
            f"Choices: {','.join(sorted(ALLOCATION_MODES))}, docmap_top_N"
        ),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--fallback-budgets",
        type=str,
        default="0",
        help="Comma-separated global fallback slots for tree_routed, e.g. 0,1,2,3.",
    )
    parser.add_argument(
        "--summary-section-multipliers",
        type=str,
        default="2",
        help="Comma-separated section-pool multipliers for summary_hybrid.",
    )
    parser.add_argument(
        "--summary-fallback-budgets",
        type=str,
        default="0",
        help="Comma-separated global chunk fallback slots for summary_hybrid.",
    )
    parser.add_argument(
        "--summary-fallback-modes",
        type=str,
        default="none",
        help=(
            "Comma-separated fallback modes for summary_hybrid. "
            f"Choices: {','.join(sorted(SUMMARY_FALLBACK_MODES))}"
        ),
    )
    parser.add_argument(
        "--agentic-budgets",
        type=str,
        default="8",
        help="Comma-separated section/doc/tool-scope budgets for agentic baselines, e.g. 3,4,8,12.",
    )
    parser.add_argument(
        "--llm-agent-steps",
        type=str,
        default="6",
        help="Comma-separated max-step budgets for llm_agent_docmap.",
    )
    parser.add_argument(
        "--llm-agent-model",
        type=str,
        default=None,
        help="Override model for llm_agent_docmap; defaults to local_provider_config or gpt-4.1-mini.",
    )
    parser.add_argument(
        "--tree-snippet-tokens",
        type=str,
        default="0",
        help="Comma-separated snippet token budgets for tree_routed output chunks; 0 returns full chunks.",
    )
    parser.add_argument(
        "--dense-model",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        help="SentenceTransformer embedding model for dense and tree_dense methods.",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="BAAI/bge-reranker-base",
        help="CrossEncoder reranker model for *_rerank methods.",
    )
    parser.add_argument(
        "--dense-pool-size",
        type=int,
        default=100,
        help="Candidate pool returned by dense search before top-k or reranking.",
    )
    parser.add_argument(
        "--rerank-pool-size",
        type=int,
        default=50,
        help="Candidate pool passed to the cross-encoder reranker.",
    )
    parser.add_argument(
        "--dense-batch-size",
        type=int,
        default=64,
        help="Batch size for building dense embeddings.",
    )
    parser.add_argument(
        "--reranker-batch-size",
        type=int,
        default=16,
        help="Batch size for cross-encoder reranking.",
    )
    parser.add_argument(
        "--dense-cache-dir",
        type=Path,
        default=None,
        help="Optional cache directory for dense corpus embeddings.",
    )
    parser.add_argument(
        "--dense-device",
        type=str,
        default=None,
        help="Device override for dense embedding model, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--reranker-device",
        type=str,
        default=None,
        help="Device override for reranker model, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--semble-corpus-dir",
        type=Path,
        default=None,
        help="Optional external Semble corpus directory for Semble/research_graph retrievers.",
    )
    parser.add_argument(
        "--use-persistent-index",
        action="store_true",
        help="Use a prebuilt persistent hashing index for Semble/research_graph retrievers instead of Semble.from_path.",
    )
    parser.add_argument(
        "--persistent-index-dir",
        type=Path,
        default=None,
        help="Optional persistent hashing index directory; defaults to <semble-corpus-dir>/persistent_hashing_index.",
    )
    parser.add_argument(
        "--locality-window",
        type=int,
        default=3,
        help="Number of previous questions treated as a temporal cache window for locality metrics.",
    )
    parser.add_argument(
        "--spatial-page-window",
        type=int,
        default=2,
        help="Page distance used to estimate spatial cache reuse inside the temporal window.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = read_jsonl(args.questions)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    planner_modes = [m.strip() for m in args.planner_modes.split(",") if m.strip()]
    allocation_modes = [m.strip() for m in args.allocation_modes.split(",") if m.strip()]
    fallback_budgets = [int(value.strip()) for value in args.fallback_budgets.split(",") if value.strip()]
    summary_section_multipliers = [
        int(value.strip()) for value in args.summary_section_multipliers.split(",") if value.strip()
    ]
    summary_fallback_budgets = [
        int(value.strip()) for value in args.summary_fallback_budgets.split(",") if value.strip()
    ]
    summary_fallback_modes = [
        value.strip() for value in args.summary_fallback_modes.split(",") if value.strip()
    ]
    agentic_budgets = [int(value.strip()) for value in args.agentic_budgets.split(",") if value.strip()]
    llm_agent_steps = [int(value.strip()) for value in args.llm_agent_steps.split(",") if value.strip()]
    tree_snippet_tokens = [
        int(value.strip()) for value in args.tree_snippet_tokens.split(",") if value.strip()
    ]
    metrics: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for method in methods:
        if method not in RETRIEVERS:
            raise ValueError(f"Unknown method {method}; choices: {sorted(RETRIEVERS)}")
        if method == "tree_routed":
            unknown_modes = sorted(set(planner_modes) - set(PLANNER_MODES))
            if unknown_modes:
                raise ValueError(f"Unknown planner modes {unknown_modes}; choices: {sorted(PLANNER_MODES)}")
            unknown_allocations = sorted(
                mode for mode in set(allocation_modes)
                if mode not in ALLOCATION_MODES and not docmap_top_limit(mode)
            )
            if unknown_allocations:
                raise ValueError(
                    f"Unknown allocation modes {unknown_allocations}; choices: {sorted(ALLOCATION_MODES)} or docmap_top_N"
                )
            for planner_mode in planner_modes:
                for allocation_mode in allocation_modes:
                    for fallback_k in fallback_budgets:
                        for snippet_tokens in tree_snippet_tokens:
                            method_label = tree_routed_label(
                                planner_mode,
                                planner_modes,
                                allocation_mode,
                                allocation_modes,
                                fallback_k,
                                fallback_budgets,
                                snippet_tokens=snippet_tokens,
                                snippet_token_budgets=tree_snippet_tokens,
                            )
                            retriever = TreeRoutedRetriever(
                                args.artifacts_dir,
                                planner_mode=planner_mode,
                                concept_hints_path=args.concept_hints,
                                allocation_mode=allocation_mode,
                                fallback_k=fallback_k,
                                snippet_tokens=snippet_tokens,
                            )
                            for question_row in questions:
                                metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                                metrics.append(metric)
                                details.append(detail)
        elif method in TREE_DENSE_METHODS:
            unknown_modes = sorted(set(planner_modes) - set(PLANNER_MODES))
            if unknown_modes:
                raise ValueError(f"Unknown planner modes {unknown_modes}; choices: {sorted(PLANNER_MODES)}")
            unknown_allocations = sorted(
                mode for mode in set(allocation_modes)
                if mode not in ALLOCATION_MODES and not docmap_top_limit(mode)
            )
            if unknown_allocations:
                raise ValueError(
                    f"Unknown allocation modes {unknown_allocations}; choices: {sorted(ALLOCATION_MODES)} or docmap_top_N"
                )
            for planner_mode in planner_modes:
                for allocation_mode in allocation_modes:
                    for fallback_k in fallback_budgets:
                        for snippet_tokens in tree_snippet_tokens:
                            method_label = tree_dense_label(
                                method,
                                planner_mode,
                                planner_modes,
                                allocation_mode,
                                allocation_modes,
                                fallback_k,
                                fallback_budgets,
                                snippet_tokens=snippet_tokens,
                                snippet_token_budgets=tree_snippet_tokens,
                            )
                            retriever = TreeDenseRetriever(
                                args.artifacts_dir,
                                mode=method,
                                planner_mode=planner_mode,
                                concept_hints_path=args.concept_hints,
                                allocation_mode=allocation_mode,
                                fallback_k=fallback_k,
                                snippet_tokens=snippet_tokens,
                                dense_model=args.dense_model,
                                reranker_model=args.reranker_model,
                                dense_cache_dir=args.dense_cache_dir,
                                dense_device=args.dense_device,
                                reranker_device=args.reranker_device,
                                dense_batch_size=args.dense_batch_size,
                                reranker_batch_size=args.reranker_batch_size,
                                dense_pool_size=args.dense_pool_size,
                                rerank_pool_size=args.rerank_pool_size,
                            )
                            for question_row in questions:
                                metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                                metrics.append(metric)
                                details.append(detail)
        elif method == "summary_hybrid":
            unknown_summary_fallback_modes = sorted(set(summary_fallback_modes) - set(SUMMARY_FALLBACK_MODES))
            if unknown_summary_fallback_modes:
                raise ValueError(
                    f"Unknown summary fallback modes {unknown_summary_fallback_modes}; "
                    f"choices: {sorted(SUMMARY_FALLBACK_MODES)}"
                )
            for multiplier in summary_section_multipliers:
                for fallback_mode in summary_fallback_modes:
                    for fallback_k in summary_fallback_budgets:
                        method_label = summary_hybrid_label(
                            multiplier,
                            summary_section_multipliers,
                            fallback_k,
                            summary_fallback_budgets,
                            fallback_mode=fallback_mode,
                            fallback_modes=summary_fallback_modes,
                        )
                        retriever = SummaryHybridRetriever(
                            args.artifacts_dir,
                            section_multiplier=multiplier,
                            fallback_k=fallback_k,
                            fallback_mode=fallback_mode,
                        )
                        for question_row in questions:
                            metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                            metrics.append(metric)
                            details.append(detail)
        elif method == "agentic_scripted":
            for budget in agentic_budgets:
                method_label = agentic_scripted_label(budget, agentic_budgets)
                retriever = AgenticScriptedRetriever(args.artifacts_dir, section_budget=budget)
                for question_row in questions:
                    metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                    metrics.append(metric)
                    details.append(detail)
        elif method == "agentic_docmap":
            for budget in agentic_budgets:
                method_label = agentic_docmap_label(budget, agentic_budgets)
                retriever = AgenticDocmapRetriever(
                    args.artifacts_dir,
                    doc_budget=budget,
                    concept_hints_path=args.concept_hints,
                )
                for question_row in questions:
                    metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                    metrics.append(metric)
                    details.append(detail)
        elif method == "llm_agent_docmap":
            for max_steps in llm_agent_steps:
                method_label = llm_agent_docmap_label(max_steps, llm_agent_steps)
                retriever = LLMAgentDocmapRetriever(
                    args.artifacts_dir,
                    concept_hints_path=args.concept_hints,
                    model=args.llm_agent_model,
                    max_steps=max_steps,
                )
                for question_row in questions:
                    metric, detail = evaluate_question(question_row, method_label, retriever, args.top_k)
                    metrics.append(metric)
                    details.append(detail)
        elif method in DENSE_METHODS:
            retriever = DenseRetriever(
                args.artifacts_dir,
                mode=method,
                dense_model=args.dense_model,
                reranker_model=args.reranker_model,
                dense_cache_dir=args.dense_cache_dir,
                dense_device=args.dense_device,
                reranker_device=args.reranker_device,
                dense_batch_size=args.dense_batch_size,
                reranker_batch_size=args.reranker_batch_size,
                dense_pool_size=args.dense_pool_size,
                rerank_pool_size=args.rerank_pool_size,
            )
            for question_row in questions:
                metric, detail = evaluate_question(question_row, method, retriever, args.top_k)
                metrics.append(metric)
                details.append(detail)
        elif method == "pageindex_tree_b8":
            retriever = PageIndexTreeRetriever(args.artifacts_dir, node_budget=8)
            for question_row in questions:
                metric, detail = evaluate_question(question_row, method, retriever, args.top_k)
                metrics.append(metric)
                details.append(detail)
        else:
            if method.startswith("semble") or method.startswith("research_graph"):
                retriever = RETRIEVERS[method](
                    args.artifacts_dir,
                    corpus_dir=args.semble_corpus_dir,
                    use_persistent_index=args.use_persistent_index,
                    persistent_index_dir=args.persistent_index_dir,
                )
            else:
                retriever = RETRIEVERS[method](args.artifacts_dir)
            for question_row in questions:
                metric, detail = evaluate_question(question_row, method, retriever, args.top_k)
                metrics.append(metric)
                details.append(detail)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    attach_locality_metrics(metrics, details, args.locality_window, args.spatial_page_window)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(args.out_dir / "retrieval_metrics.csv", index=False)
    summary_df = summarize(metrics)
    summary_df.to_csv(args.out_dir / "retrieval_summary.csv", index=False)
    write_jsonl(args.out_dir / "retrieved_contexts.jsonl", details)
    print(summary_df.to_string(index=False))


def tree_routed_label(
    planner_mode: str,
    planner_modes: list[str],
    allocation_mode: str,
    allocation_modes: list[str],
    fallback_k: int = 0,
    fallback_budgets: list[int] | None = None,
    fallback_mode: str = "none",
    fallback_modes: list[str] | None = None,
    snippet_tokens: int = 0,
    snippet_token_budgets: list[int] | None = None,
) -> str:
    label = (
        "tree_routed"
        if planner_mode == "oracle_concept_hints" and len(planner_modes) == 1
        else f"tree_routed_{planner_mode}"
    )
    if allocation_mode != "default" or len(allocation_modes) > 1:
        label = f"{label}_{allocation_mode}"
    fallback_budgets = fallback_budgets or [0]
    if fallback_k or len(fallback_budgets) > 1:
        label = f"{label}_fallback_{fallback_k}"
    fallback_modes = fallback_modes or ["none"]
    if fallback_mode != "none" or len(fallback_modes) > 1:
        label = f"{label}_{fallback_mode}"
    snippet_token_budgets = snippet_token_budgets or [0]
    if snippet_tokens or len(snippet_token_budgets) > 1:
        label = f"{label}_snippet_{snippet_tokens}"
    return label


def tree_dense_label(
    method: str,
    planner_mode: str,
    planner_modes: list[str],
    allocation_mode: str,
    allocation_modes: list[str],
    fallback_k: int = 0,
    fallback_budgets: list[int] | None = None,
    snippet_tokens: int = 0,
    snippet_token_budgets: list[int] | None = None,
) -> str:
    label = method
    if planner_mode != "oracle_concept_hints" or len(planner_modes) > 1:
        label = f"{label}_{planner_mode}"
    if allocation_mode != "default" or len(allocation_modes) > 1:
        label = f"{label}_{allocation_mode}"
    fallback_budgets = fallback_budgets or [0]
    if fallback_k or len(fallback_budgets) > 1:
        label = f"{label}_fallback_{fallback_k}"
    snippet_token_budgets = snippet_token_budgets or [0]
    if snippet_tokens or len(snippet_token_budgets) > 1:
        label = f"{label}_snippet_{snippet_tokens}"
    return label


def summary_hybrid_label(
    multiplier: int,
    multipliers: list[int],
    fallback_k: int = 0,
    fallback_budgets: list[int] | None = None,
    fallback_mode: str = "none",
    fallback_modes: list[str] | None = None,
) -> str:
    if multiplier == 2 and len(multipliers) == 1:
        label = "summary_hybrid"
    else:
        label = f"summary_hybrid_m{multiplier}"
    fallback_budgets = fallback_budgets or [0]
    if fallback_k or len(fallback_budgets) > 1:
        label = f"{label}_fallback_{fallback_k}"
    fallback_modes = fallback_modes or ["none"]
    if fallback_mode != "none" or len(fallback_modes) > 1:
        label = f"{label}_{fallback_mode}"
    return label


def agentic_scripted_label(budget: int, budgets: list[int]) -> str:
    if budget == 8 and len(budgets) == 1:
        return "agentic_scripted"
    return f"agentic_scripted_b{budget}"


def agentic_docmap_label(budget: int, budgets: list[int]) -> str:
    if budget == 3 and len(budgets) == 1:
        return "agentic_docmap"
    return f"agentic_docmap_b{budget}"


def llm_agent_docmap_label(max_steps: int, step_budgets: list[int]) -> str:
    if max_steps == 6 and len(step_budgets) == 1:
        return "llm_agent_docmap"
    return f"llm_agent_docmap_s{max_steps}"


if __name__ == "__main__":
    main()
