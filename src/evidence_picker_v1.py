from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .chunking import tokenize
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .retrievers.semble_search import SECTION_ROLE_MARKERS, infer_section_role
    from .retrievers.tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses
except ImportError:  # pragma: no cover
    from chunking import tokenize
    from eval_answer_generation import read_jsonl, write_jsonl
    from retrievers.semble_search import SECTION_ROLE_MARKERS, infer_section_role
    from retrievers.tree_routed import clause_query_text, content_terms, normalize_source, parse_paperlib_clauses


GENERIC_SENTENCE_TERMS = {
    "paper",
    "study",
    "section",
    "figure",
    "table",
    "appendix",
    "result",
    "results",
    "method",
    "methods",
    "approach",
    "model",
    "models",
    "data",
    "dataset",
    "benchmark",
    "experiments",
    "evaluation",
    "using",
    "based",
    "show",
    "shows",
    "provide",
    "provides",
}


def split_sentences(text: str) -> list[str]:
    text = text or ""
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = re.sub(r"(?<=[a-z0-9\)])\.(?=[A-Z])", ". ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=(?:[A-Z0-9]|We\b|Our\b|The\b|This\b|In\b|For\b))", text)
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(tokenize(part)) > 95:
            sentences.extend(split_long_sentence(part))
        else:
            sentences.append(part)
    return sentences


def split_long_sentence(sentence: str) -> list[str]:
    pieces = [piece.strip(" ;") for piece in re.split(r";\s+|(?<=\))\s+(?=[A-Z])", sentence) if piece.strip()]
    if len(pieces) > 1:
        return pieces
    words = sentence.split()
    chunks: list[str] = []
    for start in range(0, len(words), 70):
        chunk = " ".join(words[start : start + 70]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks or [sentence]


def unique_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        key = normalize_source(item)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def role_from_question_row(question_row: dict[str, Any], index: int, fallback_text: str) -> str:
    roles = question_row.get("section_roles") or []
    if index < len(roles) and roles[index]:
        return str(roles[index])
    return infer_section_role(fallback_text)


def normalized_doc_ranking(raw_ranking: Any) -> list[tuple[str, float]]:
    ranking: list[tuple[str, float]] = []
    if not isinstance(raw_ranking, list):
        return ranking
    for item in raw_ranking:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                ranking.append((str(item[0]), float(item[1])))
            except (TypeError, ValueError):
                continue
    return ranking


def build_clause_specs(detail: dict[str, Any], question_row: dict[str, Any]) -> list[dict[str, Any]]:
    question = str(detail.get("question") or question_row.get("question") or "")
    plan = detail.get("query_plan") or {}
    specs: list[dict[str, Any]] = []

    plan_clauses = ((plan.get("clause_allocation") or {}).get("clauses") or []) if isinstance(plan, dict) else []
    if plan_clauses:
        for idx, clause in enumerate(plan_clauses):
            clause_text = str(clause.get("clause") or clause.get("query") or "")
            role = str(clause.get("section_role") or "") or role_from_question_row(question_row, idx, clause_text)
            specs.append(
                {
                    "clause_id": f"clause_{idx + 1}",
                    "clause_index": idx,
                    "clause": clause_text or question,
                    "question": question,
                    "query": str(clause.get("query") or clause_query_text(clause_text or question)),
                    "section_role": role,
                    "selected_doc_ids": [str(doc_id) for doc_id in clause.get("selected_doc_ids") or []],
                    "guard_doc_ids": [str(doc_id) for doc_id in clause.get("guard_doc_ids") or []],
                    "doc_ranking": normalized_doc_ranking(clause.get("doc_ranking") or []),
                    "routing_confidence": clause.get("routing_confidence") or {},
                    "source": "query_plan",
                }
            )
    else:
        parsed = parse_paperlib_clauses(question)
        if not parsed:
            parsed = [question]
        for idx, clause_text in enumerate(parsed):
            role = role_from_question_row(question_row, idx, clause_text)
            specs.append(
                {
                    "clause_id": f"clause_{idx + 1}",
                    "clause_index": idx,
                    "clause": clause_text,
                    "question": question,
                    "query": clause_query_text(clause_text),
                    "section_role": role,
                    "selected_doc_ids": [],
                    "guard_doc_ids": [],
                    "doc_ranking": normalized_doc_ranking(plan.get("doc_ranking") or []) if isinstance(plan, dict) else [],
                    "routing_confidence": {},
                    "source": "question_parser",
                }
            )
    return specs


def phrase_terms(text: str) -> list[str]:
    phrases = re.findall(r"`([^`]+)`", text or "")
    phrases.extend(re.findall(r"title cues\s+`([^`]+)`", text or "", flags=re.IGNORECASE))
    phrases.extend(re.findall(r"first author\s+([^,;.\n]+)", text or "", flags=re.IGNORECASE))
    return unique_preserve([phrase.strip() for phrase in phrases if phrase.strip()])


def spec_full_text(spec: dict[str, Any]) -> str:
    return " ".join([str(spec.get("clause") or ""), str(spec.get("question") or ""), str(spec.get("query") or "")])


def explicit_path_prefixes(spec: dict[str, Any]) -> list[str]:
    prefixes: list[str] = []
    for raw in re.findall(r"(/paper_library/[^\s`'\")\],;]+)", spec_full_text(spec)):
        cleaned = raw.strip().rstrip(".,;:")
        if cleaned:
            prefixes.append(cleaned.rstrip("/"))
    return unique_preserve(prefixes)


def title_cue_phrases(spec: dict[str, Any]) -> list[str]:
    text = spec_full_text(spec)
    phrases = re.findall(r"title cues\s+`([^`]+)`", text or "", flags=re.IGNORECASE)
    if not phrases:
        phrases = [
            phrase
            for phrase in re.findall(r"`([^`]+)`", text or "")
            if not phrase.strip().startswith("/") and not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", phrase.strip())
        ]
    return unique_preserve([phrase.strip() for phrase in phrases if phrase.strip()])


def arxiv_identifiers(spec: dict[str, Any]) -> list[str]:
    return unique_preserve(re.findall(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", spec_full_text(spec), flags=re.IGNORECASE))


def doc_identity_terms(spec: dict[str, Any]) -> set[str]:
    terms: set[str] = set()
    for phrase in title_cue_phrases(spec):
        terms.update(content_terms(phrase))
    stopwords = GENERIC_SENTENCE_TERMS | {
        "arxiv",
        "title",
        "cues",
        "area",
        "retrieve",
        "sentence",
        "body",
        "abstract",
        "paper",
        "library",
        "full",
        "pdf",
    }
    return {term for term in terms if term not in stopwords and len(term) >= 3}


def path_identity_overlap(path: str, terms: set[str]) -> tuple[float, list[str]]:
    if not terms:
        return 0.0, []
    path_terms = set(content_terms(path.replace("/", " ").replace("-", " ").replace("_", " ")))
    hits = sorted(terms & path_terms)
    return len(hits) / max(1, len(terms)), hits


def clause_terms(spec: dict[str, Any]) -> set[str]:
    raw = " ".join([str(spec.get("clause") or ""), str(spec.get("query") or "")])
    terms = set(content_terms(raw))
    phrase_tokens: set[str] = set()
    for phrase in phrase_terms(raw):
        phrase_tokens.update(content_terms(phrase))
    terms.update(phrase_tokens)
    return {term for term in terms if term not in GENERIC_SENTENCE_TERMS}


def role_score(role: str, sentence: str, chunk_text: str, path: str, page_start: Any) -> float:
    role = infer_section_role(role) or role
    if not role:
        return 0.0
    lowered_sentence = normalize_source(sentence)
    lowered_chunk = normalize_source(chunk_text[:1200])
    lowered_path = normalize_source(path.replace("/", " "))
    markers = SECTION_ROLE_MARKERS.get(role) or []
    marker_hits = sum(1 for marker in markers if marker in lowered_sentence)
    chunk_marker_hits = sum(1 for marker in markers if marker in lowered_chunk)
    score = 0.0
    if marker_hits:
        score += min(0.22, 0.10 + 0.04 * marker_hits)
    elif chunk_marker_hits:
        score += min(0.14, 0.06 + 0.02 * chunk_marker_hits)
    if role in lowered_path:
        score += 0.08
    if role == "introduction":
        try:
            if page_start is not None and int(page_start) <= 2:
                score += 0.08
        except (TypeError, ValueError):
            pass
    if role == "results" and re.search(r"\b(outperform|achiev|improv|accuracy|recall|precision|f1|auc|%|baseline|ablation)\b", lowered_sentence):
        score += 0.08
    if role == "method" and re.search(r"\b(we propose|we introduce|we present|framework|architecture|algorithm|module|training objective)\b", lowered_sentence):
        score += 0.08
    if role == "conclusion" and re.search(r"\b(future work|limitation|we conclude|in conclusion|in summary|overall)\b", lowered_sentence):
        score += 0.08
    return min(score, 0.30)


def display_role_score(role: str, row: dict[str, Any]) -> float:
    role = infer_section_role(role) or role
    if not role:
        return 0.0
    display_role = str(row.get("display_section_role") or "")
    if not display_role:
        return 0.0
    try:
        confidence = float(row.get("locator_confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if display_role == role:
        return min(0.16, 0.08 + 0.10 * confidence)
    if display_role == "abstract" and role in {"method", "results", "conclusion"}:
        return -0.18
    if display_role in {"references", "front_matter"} and role in {"method", "results", "conclusion"}:
        return -0.08
    return 0.0


def doc_route_score(spec: dict[str, Any], doc_id: str) -> float:
    guard_doc_ids = [str(value) for value in spec.get("guard_doc_ids") or []]
    selected_doc_ids = [str(value) for value in spec.get("selected_doc_ids") or []]
    ranking = normalized_doc_ranking(spec.get("doc_ranking") or [])
    score = 0.0
    if doc_id in guard_doc_ids:
        idx = guard_doc_ids.index(doc_id)
        score += max(0.08, 0.18 - 0.04 * idx)
    elif doc_id in selected_doc_ids:
        idx = selected_doc_ids.index(doc_id)
        score += max(0.03, 0.10 - 0.01 * idx)
    if ranking:
        scores = [item[1] for item in ranking]
        max_score = max(scores)
        min_score = min(scores)
        span = max(max_score - min_score, 1e-9)
        for rank, (rank_doc_id, raw_score) in enumerate(ranking[:12], start=1):
            if rank_doc_id != doc_id:
                continue
            normalized = (raw_score - min_score) / span if span else 1.0
            score += 0.10 * normalized + max(0.0, 0.04 - 0.003 * rank)
            break
    return min(score, 0.28)


def term_overlap_score(terms: set[str], sentence: str) -> tuple[float, dict[str, Any]]:
    sent_terms = {term for term in content_terms(sentence) if term not in GENERIC_SENTENCE_TERMS}
    overlap = terms & sent_terms
    if not terms or not sent_terms:
        return 0.0, {"overlap_terms": [], "overlap_count": 0, "term_count": len(terms)}
    denominator = max(3.0, min(14.0, math.sqrt(len(terms) * len(sent_terms))))
    score = min(0.34, 0.34 * len(overlap) / denominator)
    return score, {
        "overlap_terms": sorted(overlap)[:20],
        "overlap_count": len(overlap),
        "term_count": len(terms),
        "sentence_term_count": len(sent_terms),
    }


def phrase_score(spec: dict[str, Any], sentence: str, path: str) -> float:
    phrases = phrase_terms(str(spec.get("clause") or ""))
    if not phrases:
        return 0.0
    normalized_sentence = normalize_source(sentence)
    normalized_path = normalize_source(path.replace("/", " "))
    score = 0.0
    for phrase in phrases:
        phrase_norm = normalize_source(phrase)
        if not phrase_norm:
            continue
        phrase_tokens = [token for token in phrase_norm.split() if len(token) >= 3]
        if phrase_norm in normalized_sentence:
            score += 0.12
        elif phrase_norm in normalized_path:
            score += 0.05
        else:
            hits = sum(1 for token in phrase_tokens if token in normalized_sentence)
            if hits:
                score += min(0.08, 0.02 * hits)
    return min(score, 0.16)


def rank_score(rank: Any) -> float:
    try:
        rank_int = max(1, int(rank))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, 0.12 * (1.0 - (rank_int - 1) / 24.0))


def retrieval_rank_int(candidate: dict[str, Any]) -> int:
    try:
        return max(1, int(candidate.get("retrieval_rank") or 10**6))
    except (TypeError, ValueError):
        return 10**6


def candidate_sort_key(candidate: dict[str, Any]) -> tuple[float, int]:
    return (float(candidate.get("score") or 0.0), -retrieval_rank_int(candidate))


def source_span_score(row: dict[str, Any]) -> float:
    score = 0.0
    if row.get("chunk_id"):
        score += 0.02
    if row.get("doc_id"):
        score += 0.01
    if row.get("path"):
        score += 0.01
    if row.get("page_start") is not None:
        score += 0.02
    return score


def sentence_quality_score(sentence: str) -> tuple[float, dict[str, Any]]:
    tokens = tokenize(sentence)
    token_count = len(tokens)
    if token_count < 5:
        return -0.20, {"token_count": token_count, "reason": "too_short"}
    if token_count > 110:
        base = -0.10
    elif 10 <= token_count <= 55:
        base = 0.09
    elif 6 <= token_count < 10 or 56 <= token_count <= 80:
        base = 0.04
    else:
        base = 0.0
    alnum = sum(1 for char in sentence if char.isalnum())
    ratio = alnum / max(1, len(sentence))
    if ratio < 0.45:
        base -= 0.08
    if re.fullmatch(r"[\d\s.,;:%()\-+*/=<>]+", sentence.strip()):
        base -= 0.18
    if sentence.count("?") + sentence.count("�") > 4:
        base -= 0.05
    return base, {"token_count": token_count, "alnum_ratio": ratio}


def body_role_score(spec: dict[str, Any], sentence: str, path: str, page_start: Any) -> tuple[float, dict[str, Any]]:
    role = infer_section_role(str(spec.get("section_role") or ""))
    clause = normalize_source(str(spec.get("clause") or ""))
    lowered_sentence = normalize_source(sentence)
    lowered_path = normalize_source(path.replace("/", " "))
    wants_body = any(marker in clause for marker in ("paper body", "from the body", "not from the abstract", "full pdf"))
    is_front_matter = "front matter" in lowered_path
    is_abstract_like = bool(re.search(r"\babstract\b", lowered_sentence[:450]))
    is_title_header_like = is_abstract_like or bool(
        page_start is not None
        and str(page_start).isdigit()
        and int(page_start) <= 1
        and re.search(r"\b(authors?|university|institute|abstract)\b", lowered_sentence[:500])
    )
    figure_or_table_caption = bool(re.search(r"\b(figure|fig\.|table)\s*\d+\b", lowered_sentence[:160]))
    contribution_summary_like = looks_like_contribution_summary(sentence, page_start)
    score = 0.0
    reason: list[str] = []
    if wants_body and is_title_header_like:
        score -= 0.22
        reason.append("body_query_title_or_abstract_penalty")
    if wants_body and figure_or_table_caption:
        score -= 0.08
        reason.append("body_query_caption_penalty")
    if wants_body and contribution_summary_like and role in {"method", "results", "conclusion"}:
        score -= 0.18
        reason.append("body_query_contribution_summary_penalty")
    if role in {"method", "results", "conclusion"} and is_abstract_like:
        score -= 0.12
        reason.append("role_abstract_penalty")
    if wants_body and not is_title_header_like and not figure_or_table_caption:
        try:
            page = int(page_start) if page_start is not None else None
        except (TypeError, ValueError):
            page = None
        if page is not None and page >= 2:
            score += 0.05
            reason.append("body_page_bonus")
        if role == "method" and re.search(
            r"\b(ablation|architecture|algorithm|module|component|training|objective|implementation|parameter|remove|replace|we propose|we introduce)\b",
            lowered_sentence,
        ):
            score += 0.08
            reason.append("method_body_marker_bonus")
        if role == "results" and re.search(
            r"\b(outperform|achiev|improv|baseline|ablation|accuracy|recall|precision|f1|auc|score|results?)\b",
            lowered_sentence,
        ):
            score += 0.08
            reason.append("results_body_marker_bonus")
    return score, {
        "body_role": score,
        "body_role_reasons": reason,
        "is_abstract_like": is_abstract_like,
        "is_front_matter": is_front_matter,
        "is_caption_like": figure_or_table_caption,
        "is_contribution_summary_like": contribution_summary_like,
    }


def first_present(row: dict[str, Any], fallback: dict[str, Any], key: str) -> Any:
    value = row.get(key)
    if value is None or value == "":
        return fallback.get(key)
    try:
        if pd.isna(value):
            return fallback.get(key)
    except (TypeError, ValueError):
        pass
    return value


def chunk_metadata_maps(chunks: pd.DataFrame) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    chunk_texts = dict(zip(chunks["chunk_id"].astype(str), chunks["text"].fillna("").astype(str)))
    metadata_keys = [
        "section_id",
        "display_section_role",
        "display_section_title",
        "display_page",
        "display_locator",
        "locator_confidence",
        "is_title_or_abstract_like",
        "is_caption_like",
        "section_metadata_reasons",
    ]
    available = [key for key in metadata_keys if key in chunks.columns]
    chunk_meta: dict[str, dict[str, Any]] = {}
    for record in chunks[["chunk_id", *available]].replace({pd.NA: None}).to_dict(orient="records"):
        chunk_id = str(record.pop("chunk_id") or "")
        if chunk_id:
            chunk_meta[chunk_id] = record
    return chunk_texts, chunk_meta


def wants_body_evidence(spec: dict[str, Any]) -> bool:
    text = normalize_source(" ".join([str(spec.get("clause") or ""), str(spec.get("question") or "")]))
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    if any(marker in text for marker in ("paper body", "from the body", "not from the abstract", "abstract only", "full pdf")):
        return True
    return role in {"method", "results", "conclusion"} and "evidence sentence" in text


def page_number(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def looks_like_title_or_abstract(sentence: str, page_start: Any) -> bool:
    lowered = normalize_source(sentence)
    page = page_number(page_start)
    if re.search(r"\babstract\b", lowered[:500]):
        return True
    if page is not None and page <= 1 and re.search(
        r"\b(authors?|university|institute|department|corresponding author|abstract)\b",
        lowered[:600],
    ):
        return True
    return False


def looks_like_caption(sentence: str) -> bool:
    lowered = normalize_source(sentence)
    return bool(re.search(r"\b(figure|fig\.|table)\s*\d+\b", lowered[:180]))


def looks_like_contribution_summary(sentence: str, page_start: Any) -> bool:
    lowered = normalize_source(sentence)
    page = page_number(page_start)
    if page is not None and page > 3:
        return False
    if re.search(r"\b(our contributions are summarized|contributions are summarized|we summarize our contributions)\b", lowered):
        return True
    if re.search(r"\b(we introduce|we propose|we present)\b", lowered[:900]) and re.search(
        r"\b(first benchmark|benchmark|dataset|evaluation protocol|comprehensive evaluation|we curate|our contributions)\b",
        lowered[:900],
    ):
        return True
    bullet_count = sentence.count("•") + sentence.count("‧")
    if bullet_count >= 2 and re.search(r"\b(we introduce|we propose|we present|we curate)\b", lowered):
        return True
    return False


def conflicting_role_heading(role: str, sentence: str) -> str:
    lowered = normalize_source(sentence[:260])
    if role != "conclusion" and re.search(r"\b(conclusion|conclusions|limitations?|future work|discussion)\b", lowered):
        return "conclusion_like"
    if role != "results" and re.search(r"\b(results?|experiments?|evaluation|ablation analysis)\b", lowered):
        return "results_like"
    if role != "method" and re.search(r"\b(methods?|methodology|approach|architecture|framework|algorithm)\b", lowered):
        return "method_like"
    return ""


def metadata_reason_list(candidate: dict[str, Any]) -> list[str]:
    raw = candidate.get("section_metadata_reasons")
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
        return [raw]
    return [str(raw)]


def trusted_section_metadata(candidate: dict[str, Any], requested_role: str = "") -> str:
    """Return strong/weak/none for section-role metadata.

    The upgraded PDF artifacts include many marker-score roles. Those are useful
    as weak ranking signals, but they are not reliable section boundaries. Treat
    only explicit heading/title evidence as strong enough to hard reject.
    """

    display_role = str(candidate.get("display_section_role") or "")
    if not display_role:
        return "none"
    try:
        confidence = float(candidate.get("locator_confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    reasons = metadata_reason_list(candidate)
    normalized_reasons = [normalize_source(reason) for reason in reasons]
    if any(reason.startswith("title_role:") for reason in normalized_reasons):
        return "strong" if confidence >= 0.58 else "weak"
    for reason in normalized_reasons:
        if not reason.startswith("text_heading:"):
            continue
        heading = reason.split(":", 1)[1].strip()
        if role_from_heading_like(heading) == display_role and len(heading.split()) <= 10:
            return "strong" if confidence >= 0.60 else "weak"
    if display_role == "abstract" and bool(candidate.get("is_title_or_abstract_like")):
        return "strong" if confidence >= 0.62 else "weak"
    if requested_role and display_role == requested_role and confidence >= 0.76:
        return "weak"
    return "weak"


def role_from_heading_like(text: str) -> str:
    normalized = normalize_source(text)
    role_aliases = {
        "introduction": ["introduction", "background"],
        "method": ["method", "methods", "methodology", "approach", "framework", "algorithm", "architecture"],
        "results": ["experiment", "experiments", "evaluation", "results", "ablation"],
        "conclusion": ["conclusion", "conclusions", "limitations", "future work", "discussion"],
        "abstract": ["abstract"],
        "references": ["references", "bibliography"],
    }
    for role, aliases in role_aliases.items():
        if any(re.match(rf"^(?:\d+(?:\.\d+)*\s+)?{re.escape(alias)}\b", normalized) for alias in aliases):
            return role
    return ""


def metadata_role_hard_reject(spec: dict[str, Any], candidate: dict[str, Any]) -> bool:
    if spec.get("metadata_annotation_only"):
        return False
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    if not role:
        return False
    display_role = str(candidate.get("display_section_role") or "")
    try:
        confidence = float(candidate.get("locator_confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if trusted_section_metadata(candidate, role) != "strong" or confidence < 0.62:
        return False
    if role in {"method", "results", "conclusion"} and display_role in {"abstract", "references"}:
        return True
    if role in {"method", "results", "conclusion"} and display_role in {"method", "results", "conclusion"} and display_role != role:
        return True
    if role == "introduction" and wants_body_evidence(spec) and display_role == "abstract":
        return True
    return False


def body_role_hard_reject(spec: dict[str, Any], candidate: dict[str, Any]) -> bool:
    if not wants_body_evidence(spec):
        return False
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    sentence = str(candidate.get("quote") or "")
    page = page_number(candidate.get("page_start"))
    metadata_for_scoring = not bool(spec.get("metadata_annotation_only"))
    display_role = str(candidate.get("display_section_role") or "") if metadata_for_scoring else ""
    if metadata_for_scoring and metadata_role_hard_reject(spec, candidate):
        return True
    if metadata_for_scoring and bool(candidate.get("is_caption_like")):
        return True
    if metadata_for_scoring and display_role == "abstract" and role in {"method", "results", "conclusion"}:
        return True
    if metadata_for_scoring and bool(candidate.get("is_title_or_abstract_like")) and role in {"method", "results", "conclusion"}:
        return True
    if looks_like_title_or_abstract(sentence, page):
        return True
    if looks_like_caption(sentence):
        return True
    if looks_like_contribution_summary(sentence, page) and role in {"method", "results", "conclusion"}:
        return True
    conflict = conflicting_role_heading(role, sentence)
    if conflict and role in {"method", "results", "conclusion"}:
        return True
    if role in {"method", "results", "conclusion"} and page is not None and page <= 2:
        # These roles are almost always abstract/contribution-summary material on
        # the first two pages in this synthetic full-PDF corpus. Prefer a weaker
        # body candidate over a strong abstract sentence.
        return True
    if role == "introduction" and page is not None and page <= 1:
        lowered = normalize_source(sentence)
        if "introduction" not in lowered[:250]:
            return True
    return False


def section_role_verdict(spec: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    sentence = str(candidate.get("quote") or "")
    lowered = normalize_source(sentence)
    page = page_number(candidate.get("page_start"))
    metadata_for_scoring = not bool(spec.get("metadata_annotation_only"))
    display_role = str(candidate.get("display_section_role") or "") if metadata_for_scoring else ""
    try:
        locator_confidence = float(candidate.get("locator_confidence") or 0.0) if metadata_for_scoring else 0.0
    except (TypeError, ValueError):
        locator_confidence = 0.0

    reasons: list[str] = []
    score = 0.0
    reject = False

    if not role:
        return {"label": "not_requested", "score": 0.0, "reject": False, "reasons": reasons}

    metadata_trust = trusted_section_metadata(candidate, role) if metadata_for_scoring else "none"
    if display_role == role:
        if metadata_trust == "strong":
            score += 0.28 + min(0.18, 0.18 * locator_confidence)
            reasons.append(f"display_role_strong:{display_role}")
        else:
            score += 0.06 + min(0.06, 0.08 * locator_confidence)
            reasons.append(f"display_role_weak:{display_role}")
    elif display_role == "abstract" and role in {"method", "results", "conclusion"}:
        if metadata_trust == "strong":
            score -= 0.36 + min(0.20, 0.20 * locator_confidence)
            reject = locator_confidence >= 0.55 or wants_body_evidence(spec)
            reasons.append("display_role_abstract_reject")
        else:
            score -= 0.08
            reasons.append("display_role_abstract_weak_penalty")
    elif display_role in {"references", "front_matter"} and role in {"method", "results", "conclusion"}:
        score -= 0.16 + min(0.14, 0.14 * locator_confidence)
        reject = metadata_trust == "strong" and locator_confidence >= 0.70
        reasons.append(f"display_role_penalty:{display_role}")
    elif display_role and display_role not in {"body", "front_matter"} and role in {"method", "results", "conclusion"}:
        if metadata_trust == "strong":
            score -= 0.22 + min(0.18, 0.18 * locator_confidence)
            reject = locator_confidence >= 0.68
            reasons.append(f"display_role_conflict:{display_role}")
        else:
            score -= 0.05
            reasons.append(f"display_role_weak_conflict:{display_role}")

    if body_role_hard_reject(spec, candidate):
        score -= 0.42
        reject = True
        reasons.append("body_role_hard_reject")
    conflict = conflicting_role_heading(role, sentence)
    if conflict and role in {"method", "results", "conclusion"}:
        score -= 0.38
        reject = True
        reasons.append(f"conflicting_role_heading:{conflict}")

    marker_hits = sum(1 for marker in SECTION_ROLE_MARKERS.get(role, []) if marker in lowered)
    if marker_hits:
        score += min(0.22, 0.10 + 0.04 * marker_hits)
        reasons.append(f"role_marker_hits:{marker_hits}")

    if role == "method":
        if re.search(
            r"\b(we propose|we introduce|we present|framework|architecture|algorithm|module|training|objective|implementation|pipeline|procedure)\b",
            lowered,
        ):
            score += 0.20
            reasons.append("method_sentence_signal")
        if page is not None and page <= 2 and not marker_hits and "method" not in lowered[:180]:
            score -= 0.18
            reasons.append("early_page_method_weak")
    elif role == "results":
        if re.search(
            r"\b(results?|experiments?|evaluation|outperform|achiev|improv|baseline|ablation|accuracy|recall|precision|f1|auc|score|%)\b",
            lowered,
        ):
            score += 0.20
            reasons.append("results_sentence_signal")
        if page is not None and page <= 2:
            score -= 0.22
            reasons.append("early_page_results_penalty")
    elif role == "conclusion":
        if re.search(r"\b(conclusion|future work|limitation|limitations|we conclude|in conclusion|in summary|overall)\b", lowered):
            score += 0.22
            reasons.append("conclusion_sentence_signal")
        if page is not None and page <= 2:
            score -= 0.22
            reasons.append("early_page_conclusion_penalty")
    elif role == "introduction":
        if page is not None and 2 <= page <= 4:
            score += 0.10
            reasons.append("intro_body_page_bonus")
        if (
            display_role == "abstract"
            and metadata_trust == "strong"
            and locator_confidence >= 0.62
            and wants_body_evidence(spec)
        ):
            score -= 0.30
            reject = True
            reasons.append("intro_body_abstract_metadata_reject")
        if page is not None and page <= 1 and looks_like_title_or_abstract(sentence, page):
            score -= 0.18
            reject = wants_body_evidence(spec)
            reasons.append("page1_title_abstract_intro_penalty")
        if re.search(r"\b(background|motivation|challenge|prior work|existing|recent advances)\b", lowered):
            score += 0.16
            reasons.append("intro_sentence_signal")

    if looks_like_caption(sentence):
        score -= 0.30
        reject = True
        reasons.append("caption_reject")
    if looks_like_contribution_summary(sentence, page) and role in {"method", "results", "conclusion"}:
        score -= 0.36
        reject = True
        reasons.append("contribution_summary_reject")
    if metadata_for_scoring and bool(candidate.get("is_caption_like")):
        score -= 0.24
        reject = True
        reasons.append("metadata_caption_reject")
    if metadata_for_scoring and bool(candidate.get("is_title_or_abstract_like")) and role in {"method", "results", "conclusion"}:
        score -= 0.32
        reject = True
        reasons.append("metadata_title_or_abstract_reject")

    if reject:
        label = "reject"
    elif score >= 0.20:
        label = "match"
    elif score <= -0.16:
        label = "mismatch"
    else:
        label = "uncertain"
    return {
        "label": label,
        "score": round(score, 6),
        "reject": reject,
        "reasons": reasons,
        "requested_role": role,
    }


def doc_target_verdict(spec: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    doc_id = str(candidate.get("doc_id") or "")
    path = str(candidate.get("path") or "")
    normalized_path = normalize_source(path.replace("/", " ").replace("-", " ").replace("_", " "))
    guard_doc_ids = [str(value) for value in spec.get("guard_doc_ids") or [] if str(value)]
    selected_doc_ids = [str(value) for value in spec.get("selected_doc_ids") or [] if str(value)]
    ranking = normalized_doc_ranking(spec.get("doc_ranking") or [])
    ranking_ids = [rank_doc_id for rank_doc_id, _ in ranking]
    prefixes = explicit_path_prefixes(spec)
    title_terms = doc_identity_terms(spec)
    arxiv_ids = arxiv_identifiers(spec)
    has_explicit_title = bool(title_cue_phrases(spec))

    reasons: list[str] = []
    score = 0.0
    reject = False
    has_target_signal = bool(guard_doc_ids or selected_doc_ids or ranking or prefixes or title_terms or arxiv_ids)

    if not has_target_signal:
        return {
            "label": "not_requested",
            "score": 0.0,
            "reject": False,
            "reasons": reasons,
            "expected_doc_ids": [],
            "expected_path_prefixes": [],
            "title_overlap": 0.0,
            "title_overlap_terms": [],
        }

    if guard_doc_ids:
        if doc_id in guard_doc_ids:
            score += 0.42
            reasons.append(f"guard_doc_match:{guard_doc_ids.index(doc_id) + 1}")
        else:
            score -= 0.44
            reject = True
            reasons.append("guard_doc_mismatch")
    elif selected_doc_ids:
        if doc_id in selected_doc_ids:
            idx = selected_doc_ids.index(doc_id)
            score += max(0.16, 0.32 - 0.02 * idx)
            reasons.append(f"selected_doc_match:{idx + 1}")
        else:
            score -= 0.30
            reasons.append("selected_doc_mismatch")

    if ranking:
        if doc_id in ranking_ids:
            rank = ranking_ids.index(doc_id) + 1
            if rank == 1:
                score += 0.30
                reasons.append("doc_ranking_top1")
            elif rank <= 3:
                score += 0.20
                reasons.append(f"doc_ranking_top{rank}")
            elif rank <= 12:
                score += 0.10
                reasons.append(f"doc_ranking_top{rank}")
            elif rank > 24 and (prefixes or title_terms):
                score -= 0.10
                reasons.append(f"doc_ranking_low:{rank}")
        elif prefixes or title_terms:
            score -= 0.18
            reasons.append("doc_not_in_ranking")

    if prefixes:
        normalized_raw_path = path.rstrip("/")
        if any(normalized_raw_path.startswith(prefix) for prefix in prefixes):
            score += 0.34
            reasons.append("path_prefix_match")
        else:
            score -= 0.40
            reject = True
            reasons.append("path_prefix_mismatch")

    if arxiv_ids:
        arxiv_match = any(identifier.lower() in path.lower() for identifier in arxiv_ids)
        if arxiv_match:
            score += 0.24
            reasons.append("arxiv_id_match")
        elif prefixes or title_terms:
            score -= 0.10
            reasons.append("arxiv_id_not_in_path")

    title_overlap, title_hits = path_identity_overlap(path, title_terms)
    if title_terms:
        if title_overlap >= 0.60:
            score += 0.34
            reasons.append(f"title_path_overlap:{title_overlap:.2f}")
        elif title_overlap >= 0.35:
            score += 0.18
            reasons.append(f"title_path_partial:{title_overlap:.2f}")
        elif has_explicit_title:
            score -= 0.62
            reject = True
            reasons.append(f"explicit_title_mismatch:{title_overlap:.2f}")
        elif prefixes or ranking:
            score -= 0.24
            if ranking and doc_id not in ranking_ids[:3]:
                reject = True
            reasons.append(f"title_path_weak:{title_overlap:.2f}")

    if reject:
        label = "reject"
    elif score >= 0.28:
        label = "match"
    elif score <= -0.24:
        label = "mismatch"
    else:
        label = "uncertain"
    return {
        "label": label,
        "score": round(score, 6),
        "reject": reject,
        "reasons": reasons,
        "expected_doc_ids": guard_doc_ids or selected_doc_ids or ranking_ids[:5],
        "expected_path_prefixes": prefixes,
        "title_overlap": round(title_overlap, 6),
        "title_overlap_terms": title_hits[:20],
    }


def joint_doc_section_verdict(
    section_verdict: dict[str, Any],
    doc_verdict: dict[str, Any],
) -> dict[str, Any]:
    section_label = str(section_verdict.get("label") or "")
    doc_label = str(doc_verdict.get("label") or "")
    section_reject = bool(section_verdict.get("reject"))
    doc_reject = bool(doc_verdict.get("reject"))
    reasons: list[str] = []
    score = float(section_verdict.get("score") or 0.0) + float(doc_verdict.get("score") or 0.0)

    if section_reject:
        reasons.append("section_reject")
    if doc_reject:
        reasons.append("doc_reject")
    if doc_label == "match" and section_label == "match":
        label = "match"
        score += 0.12
    elif doc_label == "reject" or section_label == "reject":
        label = "reject"
        score -= 0.42
    elif doc_label == "mismatch" or section_label == "mismatch":
        label = "mismatch"
        score -= 0.20
    elif doc_label == "match" or section_label == "match":
        label = "partial_match"
    else:
        label = "uncertain"

    return {
        "label": label,
        "score": round(score, 6),
        "reject": label == "reject" or section_reject or doc_reject,
        "reasons": reasons,
        "section_label": section_label,
        "doc_label": doc_label,
    }


def rerank_candidates_by_section_role(spec: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        return candidates
    annotated: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        verdict = section_role_verdict(spec, item)
        item["section_role_verdict"] = verdict
        base_score = float(item.get("score") or 0.0)
        adjusted = base_score + float(verdict.get("score") or 0.0)
        if verdict.get("label") == "reject":
            adjusted -= 0.55
        elif verdict.get("label") == "mismatch":
            adjusted -= 0.22
        elif verdict.get("label") == "match":
            adjusted += 0.08
        item["pre_section_role_score"] = round(base_score, 6)
        item["score"] = round(adjusted, 6)
        annotated.append(item)

    non_rejected = [item for item in annotated if not (item.get("section_role_verdict") or {}).get("reject")]
    role_matches = [item for item in non_rejected if (item.get("section_role_verdict") or {}).get("label") == "match"]
    uncertain = [item for item in non_rejected if (item.get("section_role_verdict") or {}).get("label") != "match"]
    rejected = [item for item in annotated if (item.get("section_role_verdict") or {}).get("reject")]

    if role_matches:
        pool = role_matches + uncertain
    elif non_rejected:
        pool = non_rejected
    else:
        pool = annotated
    return sorted(pool, key=candidate_sort_key, reverse=True)


def rerank_candidates_by_doc_section_joint(spec: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        return candidates
    annotated: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        section_verdict = section_role_verdict(spec, item)
        doc_verdict = doc_target_verdict(spec, item)
        joint_verdict = joint_doc_section_verdict(section_verdict, doc_verdict)
        item["section_role_verdict"] = section_verdict
        item["doc_target_verdict"] = doc_verdict
        item["joint_verifier_verdict"] = joint_verdict
        base_score = float(item.get("score") or 0.0)
        adjusted = base_score + float(joint_verdict.get("score") or 0.0)
        if joint_verdict.get("label") == "reject":
            adjusted -= 0.72
        elif joint_verdict.get("label") == "mismatch":
            adjusted -= 0.34
        elif joint_verdict.get("label") == "partial_match":
            adjusted += 0.04
        elif joint_verdict.get("label") == "match":
            adjusted += 0.14
        item["pre_joint_verifier_score"] = round(base_score, 6)
        item["score"] = round(adjusted, 6)
        annotated.append(item)

    non_rejected = [item for item in annotated if not (item.get("joint_verifier_verdict") or {}).get("reject")]
    joint_matches = [item for item in non_rejected if (item.get("joint_verifier_verdict") or {}).get("label") == "match"]
    partial_matches = [
        item
        for item in non_rejected
        if (item.get("joint_verifier_verdict") or {}).get("label") == "partial_match"
    ]
    uncertain = [
        item
        for item in non_rejected
        if (item.get("joint_verifier_verdict") or {}).get("label") not in {"match", "partial_match"}
    ]

    if joint_matches:
        pool = joint_matches + partial_matches + uncertain
    elif partial_matches:
        pool = partial_matches + uncertain
    elif non_rejected:
        pool = non_rejected
    else:
        pool = annotated
    return sorted(pool, key=candidate_sort_key, reverse=True)


def soft_metadata_boost_score(spec: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, list[str]]:
    role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    if not role:
        return 0.0, []
    display_role = str(candidate.get("display_section_role") or "")
    if display_role != role:
        return 0.0, []
    try:
        confidence = float(candidate.get("locator_confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence < 0.58:
        return 0.0, []
    trust = trusted_section_metadata(candidate, role)
    if trust == "none":
        return 0.0, []
    boost = 0.03 + min(0.05, 0.05 * confidence)
    if trust == "strong":
        boost += 0.025
    return min(0.10, boost), [f"soft_display_role_match:{display_role}", f"metadata_trust:{trust}"]


def rerank_candidates_by_soft_metadata_boost(spec: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply v2 section metadata only as a small positive tie-breaker.

    This deliberately starts from metadata-annotation behavior: doc/section text
    verification is preserved, but display section metadata cannot reject or
    penalize evidence. It can only add a small bonus when it agrees with the
    requested section role.
    """

    if not candidates:
        return candidates
    base_spec = {**spec, "metadata_annotation_only": True}
    base_ranked = rerank_candidates_by_doc_section_joint(base_spec, candidates)
    output: list[dict[str, Any]] = []
    for candidate in base_ranked:
        item = dict(candidate)
        boost, reasons = soft_metadata_boost_score(spec, item)
        item["soft_metadata_boost"] = round(boost, 6)
        item["soft_metadata_boost_reasons"] = reasons
        if boost:
            item["pre_soft_metadata_boost_score"] = round(float(item.get("score") or 0.0), 6)
            item["score"] = round(float(item.get("score") or 0.0) + boost, 6)
        output.append(item)
    return sorted(output, key=candidate_sort_key, reverse=True)


def chunk_rescue_score(spec: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, list[str]]:
    """Score whether a candidate is a plausible non-oracle chunk-local rescue."""

    breakdown = candidate.get("score_breakdown") or {}
    route = float(breakdown.get("doc_route") or 0.0)
    overlap = float(breakdown.get("term_overlap") or 0.0)
    phrase = float(breakdown.get("phrase_match") or 0.0)
    role_match = float(breakdown.get("role_match") or 0.0)
    display_role_match = float(breakdown.get("display_role_match") or 0.0)
    rank_bonus = max(0.0, 0.18 * (1.0 - (retrieval_rank_int(candidate) - 1) / 20.0))
    score = route + overlap + phrase + role_match + display_role_match + rank_bonus
    reasons: list[str] = []
    if route >= 0.08:
        reasons.append("doc_route")
    if overlap >= 0.08:
        reasons.append("term_overlap")
    if phrase >= 0.04:
        reasons.append("phrase_match")
    if role_match + display_role_match >= 0.08:
        reasons.append("role_signal")
    if retrieval_rank_int(candidate) <= 12:
        reasons.append("top12")
    return score, reasons


def clause_coverage_weak(selected: list[dict[str, Any]], min_score: float) -> bool:
    if len(selected) < 4:
        return True
    top_scores = sorted((float(item.get("score") or 0.0) for item in selected), reverse=True)
    if not top_scores:
        return True
    if top_scores[0] < max(0.72, min_score + 0.34):
        return True
    distinct_chunks = {str(item.get("chunk_id") or "") for item in selected if item.get("chunk_id")}
    return len(distinct_chunks) <= 2


def apply_chunk_local_rescue(
    selected: list[dict[str, Any]],
    ranked_candidates: list[dict[str, Any]],
    spec: dict[str, Any],
    budget: int,
    min_score: float,
    seen_quotes: set[str],
    chunk_counts: dict[str, int],
) -> None:
    if not clause_coverage_weak(selected, min_score):
        return
    selected_chunks = {str(item.get("chunk_id") or "") for item in selected if item.get("chunk_id")}
    requested_role = infer_section_role(str(spec.get("section_role") or "")) or str(spec.get("section_role") or "")
    chunk_best: dict[str, tuple[float, dict[str, Any], list[str]]] = {}
    for candidate in ranked_candidates:
        if len(selected) >= budget:
            break
        chunk_id = str(candidate.get("chunk_id") or "")
        if not chunk_id or chunk_id in selected_chunks:
            continue
        rank = retrieval_rank_int(candidate)
        if rank > 16:
            continue
        display_role = str(candidate.get("display_section_role") or "")
        if display_role == "references" or bool(candidate.get("is_caption_like")):
            continue
        if requested_role in {"method", "results", "conclusion"} and display_role in {"abstract", "front_matter", "introduction"}:
            continue
        if requested_role in {"method", "results", "conclusion"} and display_role in {"method", "results", "conclusion"} and display_role != requested_role:
            continue
        rescue_score, reasons = chunk_rescue_score(spec, candidate)
        if rescue_score < 0.42:
            continue
        if not reasons or ("doc_route" not in reasons and "phrase_match" not in reasons):
            continue
        existing = chunk_best.get(chunk_id)
        if existing is None or (rescue_score, candidate_sort_key(candidate)) > (existing[0], candidate_sort_key(existing[1])):
            chunk_best[chunk_id] = (rescue_score, candidate, reasons)

    rescue_pool = sorted(
        chunk_best.values(),
        key=lambda item: (item[0], float(item[1].get("score") or 0.0), -retrieval_rank_int(item[1])),
        reverse=True,
    )
    for rescue_score, candidate, reasons in rescue_pool[:2]:
        if len(selected) >= budget:
            break
        quote_key = normalize_source(str(candidate.get("quote") or ""))
        chunk_id = str(candidate.get("chunk_id") or "")
        if not quote_key or quote_key in seen_quotes:
            continue
        if chunk_counts[chunk_id] >= 1:
            continue
        item = dict(candidate)
        item["score"] = round(float(item.get("score") or 0.0) + 0.12 + min(0.18, rescue_score / 5.0), 6)
        item["evidence_id"] = f"{spec['clause_id']}_ev{len(selected) + 1}"
        item["selection_mode"] = "confidence_gated_chunk_local_rescue"
        item["selection_budget"] = budget
        item["chunk_local_rescue"] = True
        item["chunk_local_rescue_score"] = round(rescue_score, 6)
        item["chunk_local_rescue_reasons"] = reasons
        selected.append(item)
        seen_quotes.add(quote_key)
        chunk_counts[chunk_id] += 1


def candidate_score(
    spec: dict[str, Any],
    row: dict[str, Any],
    sentence: str,
    chunk_text: str,
    body_role_mode: str = "off",
) -> tuple[float, dict[str, Any]]:
    terms = clause_terms(spec)
    overlap, overlap_detail = term_overlap_score(terms, sentence)
    path = str(row.get("path") or "")
    role = role_score(str(spec.get("section_role") or ""), sentence, chunk_text, path, row.get("page_start"))
    display_role = display_role_score(str(spec.get("section_role") or ""), row)
    route = doc_route_score(spec, str(row.get("doc_id") or ""))
    phrase = phrase_score(spec, sentence, path)
    rank = rank_score(row.get("rank"))
    span = source_span_score(row)
    quality, quality_detail = sentence_quality_score(sentence)
    if body_role_mode == "conservative":
        body_role, body_detail = body_role_score(spec, sentence, path, row.get("page_start"))
    else:
        body_role, body_detail = 0.0, {
            "body_role": 0.0,
            "body_role_reasons": [],
            "is_abstract_like": False,
            "is_front_matter": False,
            "is_caption_like": False,
        }
    total = overlap + role + display_role + route + phrase + rank + span + quality + body_role
    return total, {
        "term_overlap": overlap,
        "role_match": role,
        "display_role_match": display_role,
        "doc_route": route,
        "phrase_match": phrase,
        "chunk_rank": rank,
        "source_span": span,
        "sentence_quality": quality,
        "body_role": body_role,
        **overlap_detail,
        **quality_detail,
        **body_detail,
    }


def dynamic_candidate_budget(
    spec: dict[str, Any],
    candidates: list[dict[str, Any]],
    max_candidates_per_clause: int,
    min_score: float,
) -> int:
    if max_candidates_per_clause <= 3:
        return max(1, max_candidates_per_clause)
    if not candidates:
        return 1
    top_scores = [float(item.get("score") or 0.0) for item in candidates[:8]]
    top_score = top_scores[0] if top_scores else 0.0
    fourth_score = top_scores[3] if len(top_scores) >= 4 else 0.0
    top_chunks = {str(item.get("chunk_id") or "") for item in candidates[:10] if item.get("chunk_id")}
    clause = normalize_source(str(spec.get("clause") or ""))
    budget = 3
    if len(candidates) >= 80:
        budget += 1
    if top_score < max(0.55, min_score + 0.24):
        budget += 2
    if top_score - fourth_score < 0.08:
        budget += 2
    if len(top_chunks) >= 6:
        budget += 1
    if not spec.get("guard_doc_ids") and not spec.get("doc_ranking"):
        budget += 1
    if re.search(r"\b(compare|contrast|versus|vs|both|between|across)\b", clause):
        budget += 1
    return max(1, min(max_candidates_per_clause, budget))


def select_candidates(
    candidates: list[dict[str, Any]],
    spec: dict[str, Any],
    candidates_per_clause: int,
    min_score: float,
    selection_mode: str,
) -> list[dict[str, Any]]:
    section_role_rerank = selection_mode == "section_role_verifier_rerank"
    joint_verifier_rerank = selection_mode == "doc_section_joint_verifier_rerank"
    metadata_annotation_only = selection_mode == "doc_section_joint_verifier_rerank_metadata_annotation"
    soft_metadata_boost = selection_mode == "doc_section_joint_verifier_soft_metadata_boost"
    chunk_local_rescue = selection_mode == "confidence_gated_chunk_local_rescue"
    hard_body_filter = selection_mode == "body_role_repair"
    ranked_candidates = candidates
    if metadata_annotation_only:
        spec = {**spec, "metadata_annotation_only": True}
        ranked_candidates = rerank_candidates_by_doc_section_joint(spec, candidates)
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    elif chunk_local_rescue:
        spec = {**spec, "metadata_annotation_only": True}
        ranked_candidates = rerank_candidates_by_doc_section_joint(spec, candidates)
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    elif soft_metadata_boost:
        ranked_candidates = rerank_candidates_by_soft_metadata_boost(spec, candidates)
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    elif joint_verifier_rerank:
        ranked_candidates = rerank_candidates_by_doc_section_joint(spec, candidates)
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    elif section_role_rerank:
        ranked_candidates = rerank_candidates_by_section_role(spec, candidates)
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    if hard_body_filter:
        filtered = [candidate for candidate in candidates if not body_role_hard_reject(spec, candidate)]
        if filtered:
            ranked_candidates = filtered
        selection_mode_for_output = selection_mode
        selection_mode = "dynamic_guard"
    else:
        selection_mode_for_output = selection_mode

    if selection_mode == "dynamic_guard":
        budget = dynamic_candidate_budget(
            spec=spec,
            candidates=ranked_candidates,
            max_candidates_per_clause=candidates_per_clause,
            min_score=min_score,
        )
    else:
        budget = candidates_per_clause
    if chunk_local_rescue:
        budget = min(candidates_per_clause + 1, budget + 1)

    selected: list[dict[str, Any]] = []
    seen_quotes: set[str] = set()
    chunk_counts: dict[str, int] = defaultdict(int)

    def add(candidate: dict[str, Any], chunk_cap: int = 2, allow_below_min: bool = False) -> bool:
        quote_key = normalize_source(str(candidate.get("quote") or ""))
        chunk_id = str(candidate.get("chunk_id") or "")
        if not quote_key or quote_key in seen_quotes:
            return False
        if chunk_counts[chunk_id] >= chunk_cap:
            return False
        if len(selected) >= budget:
            return False
        if not allow_below_min and len(selected) >= candidates_per_clause and float(candidate.get("score") or 0.0) < min_score:
            return False
        item = dict(candidate)
        item["evidence_id"] = f"{spec['clause_id']}_ev{len(selected) + 1}"
        item["selection_mode"] = selection_mode_for_output
        item["selection_budget"] = budget
        item["body_role_repair"] = hard_body_filter
        item["section_role_verifier_rerank"] = section_role_rerank
        item["doc_section_joint_verifier_rerank"] = joint_verifier_rerank
        item["metadata_annotation_only"] = metadata_annotation_only
        item["soft_metadata_boost_mode"] = soft_metadata_boost
        item["chunk_local_rescue_mode"] = chunk_local_rescue
        selected.append(item)
        seen_quotes.add(quote_key)
        chunk_counts[chunk_id] += 1
        return True

    if selection_mode == "score_only":
        for candidate in ranked_candidates:
            if len(selected) >= budget and float(candidate.get("score") or 0.0) < min_score:
                continue
            add(candidate, chunk_cap=2, allow_below_min=len(selected) < budget)
            if len(selected) >= budget:
                break
        return selected

    core_slots = min(3, budget)
    for candidate in ranked_candidates:
        add(candidate, chunk_cap=2)
        if len(selected) >= core_slots:
            break

    chunk_best: dict[str, dict[str, Any]] = {}
    for candidate in ranked_candidates:
        chunk_id = str(candidate.get("chunk_id") or "")
        if not chunk_id:
            continue
        if retrieval_rank_int(candidate) > 20:
            continue
        existing = chunk_best.get(chunk_id)
        if existing is None or candidate_sort_key(candidate) > candidate_sort_key(existing):
            chunk_best[chunk_id] = candidate
    diverse = sorted(
        chunk_best.values(),
        key=lambda item: (
            retrieval_rank_int(item) <= 8,
            float(item.get("score") or 0.0),
            -retrieval_rank_int(item),
        ),
        reverse=True,
    )
    for candidate in diverse:
        if len(selected) >= budget - (1 if chunk_local_rescue else 0):
            break
        allow_below_min = retrieval_rank_int(candidate) <= 12 and float(candidate.get("score") or 0.0) >= max(0.08, min_score - 0.12)
        add(candidate, chunk_cap=1, allow_below_min=allow_below_min)

    if chunk_local_rescue:
        apply_chunk_local_rescue(
            selected=selected,
            ranked_candidates=ranked_candidates,
            spec=spec,
            budget=budget,
            min_score=min_score,
            seen_quotes=seen_quotes,
            chunk_counts=chunk_counts,
        )

    for candidate in ranked_candidates:
        if len(selected) >= budget:
            break
        add(candidate, chunk_cap=2, allow_below_min=False)
    return selected


def build_candidates_for_detail(
    detail: dict[str, Any],
    question_row: dict[str, Any],
    chunk_texts: dict[str, str],
    chunk_meta: dict[str, dict[str, Any]],
    candidates_per_clause: int,
    min_score: float,
    body_role_mode: str = "off",
    selection_mode: str = "score_only",
) -> dict[str, Any]:
    specs = build_clause_specs(detail, question_row)
    retrieved = detail.get("retrieved") or []
    clause_outputs: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []

    for spec in specs:
        candidates: list[dict[str, Any]] = []
        for row in retrieved:
            chunk_id = str(row.get("chunk_id") or "")
            meta = chunk_meta.get(chunk_id) or {}
            chunk_text = chunk_texts.get(chunk_id) or str(row.get("text") or row.get("text_preview") or "")
            for sentence_index, sentence in enumerate(split_sentences(chunk_text)):
                score, breakdown = candidate_score(spec, row, sentence, chunk_text, body_role_mode=body_role_mode)
                if score < min_score and len(candidates) >= candidates_per_clause * 8:
                    continue
                candidates.append(
                    {
                        "clause_id": spec["clause_id"],
                        "clause_index": spec["clause_index"],
                        "clause": spec["clause"],
                        "section_role": spec.get("section_role") or "",
                        "quote": sentence,
                        "score": round(float(score), 6),
                        "score_breakdown": breakdown,
                        "doc_id": row.get("doc_id"),
                        "chunk_id": chunk_id,
                        "section_id": first_present(row, meta, "section_id"),
                        "path": row.get("path"),
                        "page_start": row.get("page_start"),
                        "page_end": row.get("page_end"),
                        "display_section_role": first_present(row, meta, "display_section_role"),
                        "display_section_title": first_present(row, meta, "display_section_title"),
                        "display_page": first_present(row, meta, "display_page"),
                        "display_locator": first_present(row, meta, "display_locator"),
                        "locator_confidence": first_present(row, meta, "locator_confidence"),
                        "is_title_or_abstract_like": first_present(row, meta, "is_title_or_abstract_like"),
                        "is_caption_like": first_present(row, meta, "is_caption_like"),
                        "section_metadata_reasons": first_present(row, meta, "section_metadata_reasons"),
                        "retrieval_rank": row.get("rank"),
                        "retrieval_score": row.get("score"),
                        "sentence_index": sentence_index,
                    }
                )

        candidates.sort(key=candidate_sort_key, reverse=True)
        selected = select_candidates(
            candidates=candidates,
            spec=spec,
            candidates_per_clause=max(1, candidates_per_clause),
            min_score=min_score,
            selection_mode=selection_mode,
        )
        if not selected and candidates:
            fallback = dict(candidates[0])
            fallback["evidence_id"] = f"{spec['clause_id']}_ev1"
            fallback["selection_mode"] = selection_mode
            fallback["selection_budget"] = 1
            selected.append(fallback)

        clause_output = {
            **spec,
            "term_count": len(clause_terms(spec)),
            "candidate_count": len(candidates),
            "selection_mode": selection_mode,
            "selection_budget": int(selected[0].get("selection_budget") or len(selected)) if selected else 0,
            "selected_count": len(selected),
            "selected_evidence": selected,
        }
        clause_outputs.append(clause_output)
        all_selected.extend(selected)

    return {
        "question_id": detail.get("question_id"),
        "method": detail.get("method"),
        "query_type": detail.get("query_type") or question_row.get("query_type"),
        "question": detail.get("question") or question_row.get("question"),
        "picker": "evidence_picker_v1",
        "body_role_mode": body_role_mode,
        "selection_mode": selection_mode,
        "candidates_per_clause": candidates_per_clause,
        "min_score": min_score,
        "clauses": clause_outputs,
        "selected_evidence": all_selected,
        "selected_evidence_count": len(all_selected),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select clause-level citation candidates from method-packed retrieval context.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--retrieved-contexts", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--candidates-per-clause", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.18)
    parser.add_argument(
        "--body-role-mode",
        choices=["off", "conservative"],
        default="off",
        help="Optional body/abstract/caption scoring ablation. Default preserves original picker behavior.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=[
            "score_only",
            "dynamic_guard",
            "body_role_repair",
            "section_role_verifier_rerank",
            "doc_section_joint_verifier_rerank",
            "doc_section_joint_verifier_rerank_metadata_annotation",
            "doc_section_joint_verifier_soft_metadata_boost",
            "confidence_gated_chunk_local_rescue",
        ],
        default="score_only",
        help="Evidence selection strategy. score_only preserves v1; dynamic_guard adds adaptive chunk-diverse slots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = {row.get("id"): row for row in read_jsonl(args.questions)}
    details = read_jsonl(args.retrieved_contexts)
    methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    if methods:
        details = [row for row in details if str(row.get("method")) in methods]

    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    chunk_texts, chunk_meta = chunk_metadata_maps(chunks)

    outputs = [
        build_candidates_for_detail(
            detail=detail,
            question_row=questions.get(detail.get("question_id"), {}),
            chunk_texts=chunk_texts,
            chunk_meta=chunk_meta,
            candidates_per_clause=max(1, args.candidates_per_clause),
            min_score=float(args.min_score),
            body_role_mode=args.body_role_mode,
            selection_mode=args.selection_mode,
        )
        for detail in details
    ]
    write_jsonl(args.out, outputs)

    by_method: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in outputs:
        method = str(row.get("method"))
        stats = by_method[method]
        stats["rows"] += 1
        stats["clauses"] += len(row.get("clauses") or [])
        stats["selected_evidence"] += int(row.get("selected_evidence_count") or 0)
    summary = {
        method: {
            "rows": int(stats["rows"]),
            "clauses": int(stats["clauses"]),
            "selected_evidence": int(stats["selected_evidence"]),
            "avg_clauses": stats["clauses"] / stats["rows"] if stats["rows"] else 0.0,
            "avg_selected_evidence": stats["selected_evidence"] / stats["rows"] if stats["rows"] else 0.0,
        }
        for method, stats in sorted(by_method.items())
    }
    summary_path = args.summary_out or args.out.with_name(args.out.stem + "_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
