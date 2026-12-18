from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .build_paper_library_benchmark import (
        author_navigation_hint,
        dedupe_strings,
        evidence_terms,
        salient_terms,
        shelf_label,
        title_cues,
        topic_bucket,
    )
    from .chunking import normalize_ws
    from .retrievers.common import evidence_hit
except ImportError:  # pragma: no cover
    from build_paper_library_benchmark import (
        author_navigation_hint,
        dedupe_strings,
        evidence_terms,
        salient_terms,
        shelf_label,
        title_cues,
        topic_bucket,
    )
    from chunking import normalize_ws
    from retrievers.common import evidence_hit


ROLE_ORDER = ["introduction", "method", "results", "conclusion"]
ROLE_LABELS = {
    "introduction": "introduction/background",
    "method": "method/approach",
    "results": "experiments/results",
    "conclusion": "conclusion/limitations",
}
ROLE_MIN_SCORE = {
    "introduction": 4,
    "method": 4,
    "results": 4,
    "conclusion": 6,
}
ROLE_MARKERS = {
    "introduction": [
        "introduction",
        "background",
        "motivation",
        "challenge",
        "problem",
        "gap",
        "we address",
        "we study",
        "we investigate",
    ],
    "method": [
        "method",
        "methods",
        "approach",
        "framework",
        "architecture",
        "algorithm",
        "we propose",
        "we introduce",
        "we present",
        "we design",
        "we develop",
        "consists of",
        "module",
        "training objective",
    ],
    "results": [
        "experiment",
        "experiments",
        "evaluation",
        "results",
        "ablation",
        "benchmark",
        "outperform",
        "outperforms",
        "achieve",
        "achieves",
        "improve",
        "improves",
        "accuracy",
        "recall",
        "precision",
    ],
    "conclusion": [
        "conclusion",
        "limitations",
        "limitation",
        "future work",
        "future directions",
        "we conclude",
        "in conclusion",
        "in summary",
        "overall",
        "suggests",
    ],
}
ROLE_HEADINGS = {
    "introduction": re.compile(r"\b(?:\d+(?:\.\d+)*)?\s*(introduction|background)\b", re.IGNORECASE),
    "method": re.compile(
        r"\b(?:\d+(?:\.\d+)*)?\s*(method|methods|methodology|approach|framework|architecture|algorithm|model|system design)\b",
        re.IGNORECASE,
    ),
    "results": re.compile(
        r"\b(?:\d+(?:\.\d+)*)?\s*(experiments?|evaluation|results?|ablation|analysis)\b",
        re.IGNORECASE,
    ),
    "conclusion": re.compile(
        r"\b(?:\d+(?:\.\d+)*)?\s*(conclusion|limitations?|discussion|future work)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class EvidenceCandidate:
    doc_id: str
    chunk_id: str
    section_id: str
    role: str
    sentence: str
    score: float
    page_start: int | None
    page_end: int | None
    chunk_index: int
    path: str


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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


def parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


def document_record(row: dict[str, Any]) -> dict[str, Any]:
    metadata = parse_metadata(row.get("metadata"))
    published = str(metadata.get("published_at") or metadata.get("updated_at") or "")
    return {
        "doc_id": str(row.get("doc_id") or ""),
        "arxiv_id": str(metadata.get("arxiv_id") or metadata.get("source_id") or row.get("filename") or ""),
        "title": str(row.get("title") or ""),
        "abstract": "",
        "authors": [str(author) for author in metadata.get("authors") or []],
        "published": published,
        "updated": str(metadata.get("updated_at") or published),
        "primary_category": str(metadata.get("primary_category") or metadata.get("category") or ""),
        "categories": [str(category) for category in metadata.get("categories") or []],
        "path": str(row.get("path") or ""),
        "source_uri": str(row.get("source_uri") or ""),
        "metadata": metadata,
    }


def iter_sentence_spans(text: str) -> list[tuple[int, int, str]]:
    text = normalize_ws(text)
    if not text:
        return []
    boundaries = [0]
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        boundaries.append(match.end())
    boundaries.append(len(text))
    spans: list[tuple[int, int, str]] = []
    for start, end in zip(boundaries, boundaries[1:]):
        sentence = normalize_ws(text[start:end])
        if sentence:
            spans.append((start, end, sentence))
    return spans


def clean_sentence(sentence: str) -> str:
    sentence = normalize_ws(sentence)
    sentence = re.sub(
        r"^Keywords\b.*?\b(?:\d+(?:\.\d+)*\s+)?Introduction\s+",
        "",
        sentence,
        flags=re.IGNORECASE,
    )
    sentence = re.sub(r"^(?:\d+(?:\.\d+)*\s+)?(?:ABSTRACT|INTRODUCTION|BACKGROUND|METHODS?|METHODOLOGY|APPROACH|FRAMEWORK|ARCHITECTURE|EXPERIMENTS?|EVALUATION|RESULTS?|DISCUSSION|LIMITATIONS?|CONCLUSION|FUTURE WORK)\s+", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"^(?:Preprint\.|Under review\.|Abstract\s+)+", "", sentence, flags=re.IGNORECASE)
    sentence = normalize_ws(sentence)
    return sentence


def bad_sentence(sentence: str, context: str) -> bool:
    sentence = normalize_ws(sentence)
    lowered = sentence.lower()
    context_lower = context.lower()
    if len(sentence) < 80 or len(sentence) > 430:
        return True
    if any(
        marker in lowered
        for marker in [
            "licensed under",
            "all rights reserved",
            "supplementary material",
            "anonymous authors",
            "will be perceived well by the reviewers",
            "checklist",
            "acknowledgement",
            "acknowledgment",
            "inproceedings of make sure",
            "rights confirmation email",
            "conference acronym",
            "doi.org/ xxxxxxx",
            "acm, new york",
            "anonymous submission",
        ]
    ):
        return True
    if lowered.startswith(("references", "bibliography")):
        return True
    if "references" in context_lower[:160] and not ROLE_HEADINGS["conclusion"].search(context):
        return True
    if len(re.findall(r"\b[A-Z][A-Za-z-]+ et al\.?,? \d{4}", sentence)) >= 3:
        return True
    if len(re.findall(r"\[[0-9,\s-]+\]", sentence)) >= 4 and not re.search(r"\b(we|our|results?|experiments?|evaluation|outperform|achiev|improv)\b", lowered):
        return True
    if len(re.findall(r"\b\d+\.\d+\b", sentence)) >= 10 and len(re.findall(r"[A-Za-z]{5,}", sentence)) < 8:
        return True
    return False


def last_heading_role(text: str, char_start: int) -> str:
    prefix = text[: max(0, char_start)]
    heading_re = re.compile(
        r"(?:^|\s)(?:(\d+(?:\.\d+)*)\s+)?"
        r"(abstract|introduction|background|related work|methodology|methods?|approach|"
        r"experiments?|evaluation|results?|discussion|limitations?|conclusion|future work|references)\b",
        re.IGNORECASE,
    )
    role = ""
    for match in heading_re.finditer(prefix):
        number = match.group(1)
        heading = match.group(2).lower()
        raw = match.group(0).strip()
        # Avoid treating ordinary prose as a heading. Numeric prefixes and
        # all-caps headings survive PDF extraction much more reliably.
        if not number and raw != raw.upper():
            continue
        if heading == "abstract":
            role = "abstract"
        elif heading in {"introduction", "background"}:
            role = "introduction"
        elif heading in {"method", "methods", "methodology", "approach"}:
            role = "method"
        elif heading in {"experiment", "experiments", "evaluation", "result", "results"}:
            role = "results"
        elif heading in {"discussion", "limitation", "limitations", "conclusion", "future work"}:
            role = "conclusion"
        elif heading == "references":
            role = "references"
    return role


def heading_bonus(role: str, context: str, heading_role: str = "") -> int:
    score = 0
    if heading_role == role:
        score += 5
    elif ROLE_HEADINGS[role].search(context):
        score += 4
    # Keep conclusion labels more conservative: generic "discussion" inside
    # prose should not be enough without future/limitation/concluding language.
    if role == "conclusion" and re.search(r"\b(future work|limitations?|in conclusion|we conclude)\b", context, re.IGNORECASE):
        score += 3
    return score


def has_sentence_role_signal(role: str, lowered: str) -> bool:
    if role == "introduction":
        return bool(
            re.search(
                r"\b(problem|challenge|gap|motivat|important|crucial|central|fundamental|"
                r"has become|increasingly|remains|we address|we study|we investigate|we aim)\b",
                lowered,
            )
        )
    if role == "method":
        return bool(
            re.search(
                r"\b(we propose|we introduce|we present|we design|we develop|our method|"
                r"our framework|our model|our system|our approach|consists of|pipeline|"
                r"module|algorithm|training objective)\b",
                lowered,
            )
        )
    if role == "results":
        return bool(
            re.search(
                r"\b(outperform|achiev|improv|experiment|evaluation|benchmark|ablation|"
                r"accuracy|recall|precision|results? show|we show|we find)\b",
                lowered,
            )
        )
    if role == "conclusion":
        return bool(
            re.search(
                r"\b(future work|limitations?|limitation|in conclusion|we conclude|"
                r"in summary|overall|suggests|demonstrates that)\b",
                lowered,
            )
        )
    return False


def role_score(role: str, sentence: str, context: str, heading_role: str = "") -> float:
    lowered = sentence.lower()
    score = heading_bonus(role, context, heading_role)
    for marker in ROLE_MARKERS[role]:
        if marker in lowered:
            score += 1.5
    if role == "introduction":
        if re.search(r"\b(however|challenge|gap|problem|motivat|we address|we study|we investigate)\b", lowered):
            score += 2
    elif role == "method":
        if re.search(r"\b(we propose|we introduce|we present|we design|we develop|our framework|our method|algorithm|architecture|module)\b", lowered):
            score += 2.5
    elif role == "results":
        if re.search(r"\b(outperform|achiev|improv|experiment|evaluation|benchmark|ablation|accuracy|recall|precision)\b", lowered):
            score += 2.5
        if re.search(r"\b\d+(?:\.\d+)?\s*%", sentence):
            score += 1.5
    elif role == "conclusion":
        if re.search(r"\b(future work|limitations?|in conclusion|we conclude|in summary)\b", lowered):
            score += 3
        if heading_role != "conclusion" and not re.search(r"\b(future work|limitations?|limitation|conclusion|we conclude|in summary|overall)\b", lowered):
            score -= 4
    return score


def extract_candidates(chunks: pd.DataFrame) -> dict[str, dict[str, list[EvidenceCandidate]]]:
    by_doc: dict[str, dict[str, list[EvidenceCandidate]]] = {}
    ordered = chunks.sort_values(["doc_id", "chunk_index"], kind="stable")
    for row in ordered.to_dict(orient="records"):
        doc_id = str(row.get("doc_id") or "")
        chunk_id = str(row.get("chunk_id") or "")
        text = normalize_ws(str(row.get("text") or ""))
        if not doc_id or not chunk_id or not text:
            continue
        if text.lower().startswith(("references ", "bibliography ")):
            continue
        for start, _end, raw_sentence in iter_sentence_spans(text):
            context = text[max(0, start - 700) : min(len(text), start + 300)]
            sentence = clean_sentence(raw_sentence)
            if bad_sentence(sentence, context):
                continue
            heading_role = last_heading_role(text, start)
            if heading_role in {"abstract", "references"}:
                continue
            for role in ROLE_ORDER:
                if heading_role and heading_role != role and not has_sentence_role_signal(role, sentence.lower()):
                    continue
                if not heading_role and not has_sentence_role_signal(role, sentence.lower()):
                    continue
                score = role_score(role, sentence, context, heading_role)
                if score < ROLE_MIN_SCORE[role]:
                    continue
                terms = evidence_terms(sentence)
                if not terms or not evidence_hit(text, terms, "any"):
                    continue
                candidate = EvidenceCandidate(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    section_id=str(row.get("section_id") or ""),
                    role=role,
                    sentence=sentence,
                    score=score,
                    page_start=safe_int(row.get("page_start")),
                    page_end=safe_int(row.get("page_end")),
                    chunk_index=int(row.get("chunk_index") or 0),
                    path=str(row.get("path") or ""),
                )
                by_doc.setdefault(doc_id, {}).setdefault(role, []).append(candidate)
    for role_map in by_doc.values():
        for role, candidates in list(role_map.items()):
            deduped: list[EvidenceCandidate] = []
            seen: set[str] = set()
            for candidate in sorted(candidates, key=lambda item: (-item.score, item.chunk_index, len(item.sentence))):
                key = re.sub(r"[^a-z0-9]+", " ", candidate.sentence.lower()).strip()
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(candidate)
                if len(deduped) >= 5:
                    break
            role_map[role] = deduped
    return by_doc


def safe_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def spread_items(items: list[Any], count: int, offset_fraction: float = 0.0) -> list[Any]:
    if count <= 0 or not items:
        return []
    n = len(items)
    offset = int(offset_fraction * n) % n
    if count >= n:
        return [items[(idx + offset) % n] for idx in range(count)]
    selected: list[Any] = []
    used: set[int] = set()
    for idx in range(count):
        candidate = (int((idx + 0.5) * n / count) + offset) % n
        while candidate in used:
            candidate = (candidate + 1) % n
        used.add(candidate)
        selected.append(items[candidate])
    return selected


def record_terms(record: dict[str, Any]) -> str:
    terms = salient_terms(f"{record.get('title') or ''} {record.get('primary_category') or ''}", limit=5)
    return " ".join(terms[:5]) or title_cues(record)


def candidate_payload(candidate: EvidenceCandidate, record: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    label_prefix = f"{prefix}:" if prefix else ""
    return {
        "label": f"{label_prefix}{candidate.role}:{record.get('arxiv_id')}:{record.get('title', '')[:70]}",
        "terms": evidence_terms(candidate.sentence),
        "mode": "any",
        "doc_id": candidate.doc_id,
        "source_chunk_id": candidate.chunk_id,
        "source_section_id": candidate.section_id,
        "section_role": candidate.role,
        "page_start": candidate.page_start,
        "page_end": candidate.page_end,
        "evidence_sentence": candidate.sentence,
    }


def first_author_last(record: dict[str, Any]) -> str:
    authors = record.get("authors") or []
    if not authors:
        return ""
    parts = re.split(r"\s+", str(authors[0]).strip())
    return parts[-1] if parts else ""


def build_questions(
    documents: pd.DataFrame,
    candidates_by_doc: dict[str, dict[str, list[EvidenceCandidate]]],
    question_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = [document_record(row) for row in documents.to_dict(orient="records")]
    records = [record for record in records if record["doc_id"] in candidates_by_doc]
    records.sort(key=lambda item: (item.get("path") or "", item.get("title") or ""))

    role_doc_counts = {
        role: sum(1 for record in records if candidates_by_doc.get(record["doc_id"], {}).get(role))
        for role in ROLE_ORDER
    }
    multi_count = max(1, int(question_count * 0.45))
    metadata_count = max(1, int(question_count * 0.30))
    single_count = max(0, question_count - multi_count - metadata_count)

    questions: list[dict[str, Any]] = []
    single_roles = ["introduction", "method", "results", "conclusion"]
    metadata_roles = ["method", "results", "introduction", "conclusion"]
    pair_roles = [
        ("method", "results"),
        ("introduction", "method"),
        ("results", "conclusion"),
        ("method", "conclusion"),
        ("introduction", "results"),
    ]

    single_pool = spread_items(records, single_count, offset_fraction=0.11)
    for idx, record in enumerate(single_pool, start=1):
        role = pick_available_role(record, single_roles[(idx - 1) % len(single_roles)], candidates_by_doc)
        if role is None:
            continue
        candidate = candidates_by_doc[record["doc_id"]][role][0]
        questions.append(
            {
                "id": f"fpdf_single_{idx:03d}",
                "question": (
                    "Using the full-PDF research library, locate a paper "
                    f"from `{shelf_label(record)}` with title cues `{title_cues(record)}` "
                    f"in the area of {topic_bucket(record)}. Retrieve one {ROLE_LABELS[role]} "
                    "evidence sentence from the paper body, not from the abstract."
                ),
                "query_type": "fullpdf_single_section",
                "section_roles": [role],
                "evidence_groups": [candidate_payload(candidate, record)],
                "source_benchmark": "fullpdf_paperlib_qa_v1",
            }
        )

    metadata_pool = spread_items(records, metadata_count, offset_fraction=0.43)
    for idx, record in enumerate(metadata_pool, start=1):
        role = pick_available_role(record, metadata_roles[(idx - 1) % len(metadata_roles)], candidates_by_doc)
        if role is None:
            continue
        candidate = candidates_by_doc[record["doc_id"]][role][0]
        questions.append(
            {
                "id": f"fpdf_meta_{idx:03d}",
                "question": (
                    "Use metadata navigation in the full-PDF library. Find the paper "
                    f"from `{shelf_label(record)}`, associated with {author_navigation_hint(record)}, "
                    f"title cues `{title_cues(record)}`, and broad topic {topic_bucket(record)}. "
                    f"Return one {ROLE_LABELS[role]} evidence sentence from the paper body."
                ),
                "query_type": "fullpdf_metadata_section_navigation",
                "section_roles": [role],
                "evidence_groups": [candidate_payload(candidate, record)],
                "source_benchmark": "fullpdf_paperlib_qa_v1",
            }
        )

    pair_pool = spread_items(records, multi_count * 2, offset_fraction=0.67)
    for idx in range(multi_count):
        left = pair_pool[(idx * 2) % len(pair_pool)]
        right = pair_pool[(idx * 2 + 1) % len(pair_pool)]
        if left["doc_id"] == right["doc_id"]:
            right = pair_pool[(idx * 2 + 2) % len(pair_pool)]
        left_role_target, right_role_target = pair_roles[idx % len(pair_roles)]
        left_role = pick_available_role(left, left_role_target, candidates_by_doc)
        right_role = pick_available_role(right, right_role_target, candidates_by_doc)
        if left_role is None or right_role is None:
            continue
        left_candidate = candidates_by_doc[left["doc_id"]][left_role][0]
        right_candidate = candidates_by_doc[right["doc_id"]][right_role][0]
        questions.append(
            {
                "id": f"fpdf_multi_{idx + 1:03d}",
                "question": (
                    "Using the full-PDF paper library, compare two papers with section-specific evidence. "
                    f"For the first paper, use `{shelf_label(left)}`, {author_navigation_hint(left)}, "
                    f"title cues `{title_cues(left)}`, and retrieve one {ROLE_LABELS[left_role]} evidence sentence. "
                    f"For the second paper, use `{shelf_label(right)}`, {author_navigation_hint(right)}, "
                    f"title cues `{title_cues(right)}`, and retrieve one {ROLE_LABELS[right_role]} evidence sentence. "
                    "Do not answer from abstract-only evidence."
                ),
                "query_type": "fullpdf_multi_section_comparison",
                "section_roles": [left_role, right_role],
                "evidence_groups": [
                    candidate_payload(left_candidate, left, "left"),
                    candidate_payload(right_candidate, right, "right"),
                ],
                "source_benchmark": "fullpdf_paperlib_qa_v1",
            }
        )

    questions = questions[:question_count]
    stats = {
        "questions": len(questions),
        "single_doc": sum(1 for row in questions if row["query_type"] == "fullpdf_single_section"),
        "multi_doc": sum(1 for row in questions if row["query_type"] == "fullpdf_multi_section_comparison"),
        "metadata": sum(1 for row in questions if row["query_type"] == "fullpdf_metadata_section_navigation"),
        "evidence_groups": sum(len(row.get("evidence_groups") or []) for row in questions),
        "role_doc_counts": role_doc_counts,
        "question_role_counts": {
            role: sum(1 for row in questions for item in row.get("section_roles") or [] if item == role)
            for role in ROLE_ORDER
        },
    }
    return questions, stats


def pick_available_role(
    record: dict[str, Any],
    preferred_role: str,
    candidates_by_doc: dict[str, dict[str, list[EvidenceCandidate]]],
) -> str | None:
    role_map = candidates_by_doc.get(record["doc_id"], {})
    if role_map.get(preferred_role):
        return preferred_role
    for role in ROLE_ORDER:
        if role_map.get(role):
            return role
    return None


def build(args: argparse.Namespace) -> dict[str, Any]:
    documents = pd.read_parquet(args.artifacts_dir / "documents.parquet")
    chunks = pd.read_parquet(args.artifacts_dir / "chunks.parquet")
    candidates_by_doc = extract_candidates(chunks)
    questions, stats = build_questions(documents, candidates_by_doc, args.question_count)
    if len(questions) < args.question_count:
        raise RuntimeError(f"Only built {len(questions)} questions, requested {args.question_count}")
    write_jsonl(args.out, questions)
    manifest = {
        "benchmark": "fullpdf_paperlib_qa_v1",
        "created_at_unix": int(time.time()),
        "script": "src/build_fullpdf_qa_benchmark.py",
        "artifacts_dir": str(args.artifacts_dir),
        "out": str(args.out),
        "question_count_requested": args.question_count,
        **stats,
        "candidate_doc_counts": {
            role: sum(1 for role_map in candidates_by_doc.values() if role_map.get(role))
            for role in ROLE_ORDER
        },
        "candidate_counts": {
            role: sum(len(role_map.get(role) or []) for role_map in candidates_by_doc.values())
            for role in ROLE_ORDER
        },
        "provenance": {
            "label_source": "PDF-derived chunks.parquet",
            "selection": "deterministic role-marker sentence extraction",
            "abstract_only": False,
        },
    }
    manifest_path = args.manifest_out or args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build full-PDF QA labels from PDF-derived body chunks.")
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--question-count", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build(args)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
