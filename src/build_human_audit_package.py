from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def infer_requested_section_role(question: str) -> str:
    q = question.lower()
    roles: list[str] = []
    checks = [
        ("method", ["method", "approach", "architecture", "model", "algorithm", "implementation"]),
        ("results", ["result", "evaluation", "experiment", "performance", "metric", "ablation"]),
        ("conclusion", ["conclusion", "limitation", "future work", "discussion"]),
        ("introduction", ["introduction", "background", "motivation", "problem"]),
        ("body_not_abstract", ["paper body", "not from the abstract", "body evidence"]),
    ]
    for role, needles in checks:
        if any(needle in q for needle in needles):
            roles.append(role)
    return ";".join(dict.fromkeys(roles)) or "not_specified"


def first_present(*values: Any) -> Any:
    for value in values:
        if value not in {None, ""}:
            return value
    return ""


def load_source_maps(artifact_dir: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if artifact_dir is None:
        return {}, {}
    docs_path = artifact_dir / "documents.parquet"
    chunks_path = artifact_dir / "chunks.parquet"
    if not docs_path.exists() or not chunks_path.exists():
        return {}, {}
    try:
        import pandas as pd
    except ImportError:
        return {}, {}

    docs_df = pd.read_parquet(docs_path)
    chunks_df = pd.read_parquet(chunks_path)
    docs: dict[str, dict[str, Any]] = {}
    chunks: dict[str, dict[str, Any]] = {}
    for row in docs_df.to_dict("records"):
        docs[str(row.get("doc_id"))] = row
    for row in chunks_df.to_dict("records"):
        chunks[str(row.get("chunk_id"))] = row
    return docs, chunks


def citation_to_flat(
    citation: dict[str, Any],
    docs: dict[str, dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    doc_id = str(citation.get("doc_id") or "")
    chunk_id = str(citation.get("chunk_id") or "")
    doc = docs.get(doc_id, {})
    chunk = chunks.get(chunk_id, {})
    return {
        "citation_id": citation.get("citation_id"),
        "evidence_id": citation.get("evidence_id"),
        "clause_id": citation.get("clause_id"),
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "doc_title": first_present(doc.get("title"), ""),
        "filename": first_present(doc.get("filename"), ""),
        "source_uri": first_present(doc.get("source_uri"), ""),
        "raw_source_path": first_present(citation.get("raw_source_path"), chunk.get("raw_source_path"), doc.get("raw_source_path")),
        "path": first_present(citation.get("path"), chunk.get("path"), doc.get("path")),
        "page_start": first_present(citation.get("page_start"), chunk.get("page_start")),
        "page_end": first_present(citation.get("page_end"), chunk.get("page_end")),
        "display_section_role": citation.get("display_section_role"),
        "display_section_title": citation.get("display_section_title"),
        "display_page": citation.get("display_page"),
        "display_locator": citation.get("display_locator"),
        "locator_confidence": citation.get("locator_confidence"),
        "is_title_or_abstract_like": citation.get("is_title_or_abstract_like"),
        "is_caption_like": citation.get("is_caption_like"),
        "retrieval_rank": citation.get("retrieval_rank"),
        "score": citation.get("score"),
        "quote": normalize_text(citation.get("quote")),
    }


def build_rows(answer_rows: list[dict[str, Any]], docs: dict[str, dict[str, Any]], chunks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    flat_rows: list[dict[str, Any]] = []
    for answer_row in answer_rows:
        question_id = str(answer_row.get("question_id") or "")
        question = normalize_text(answer_row.get("question"))
        answer = normalize_text(answer_row.get("answer"))
        method = str(answer_row.get("method") or "")
        query_type = str(answer_row.get("query_type") or "")
        role_warnings = answer_row.get("section_role_warnings") or []
        claims = answer_row.get("supported_claims") or []
        for claim_index, claim in enumerate(claims, start=1):
            if not isinstance(claim, dict):
                continue
            citations = [
                citation_to_flat(citation, docs=docs, chunks=chunks)
                for citation in claim.get("citations") or []
                if isinstance(citation, dict)
            ]
            primary = citations[0] if citations else {}
            guard = claim.get("claim_guard") or {}
            audit_id = f"{question_id}__claim_{claim_index:02d}"
            row = {
                "audit_id": audit_id,
                "question_id": question_id,
                "method": method,
                "query_type": query_type,
                "question": question,
                "answer": answer,
                "claim_index": claim_index,
                "claim_id": claim.get("claim_id") or f"claim_{claim_index}",
                "claim": normalize_text(claim.get("claim")),
                "claim_status": claim.get("status"),
                "source_quote": primary.get("quote", ""),
                "source_quotes_all_json": json.dumps([c.get("quote", "") for c in citations], ensure_ascii=False),
                "citation_ids": ";".join(str(c.get("citation_id") or "") for c in citations),
                "citation_count": len(citations),
                "selected_evidence_id": primary.get("evidence_id", ""),
                "selected_clause_id": primary.get("clause_id", ""),
                "selected_doc_id": primary.get("doc_id", ""),
                "selected_chunk_id": primary.get("chunk_id", ""),
                "selected_doc_title": primary.get("doc_title", ""),
                "selected_filename": primary.get("filename", ""),
                "selected_source_uri": primary.get("source_uri", ""),
                "selected_raw_source_path": primary.get("raw_source_path", ""),
                "selected_path": primary.get("path", ""),
                "selected_page": primary.get("page_start", ""),
                "selected_page_end": primary.get("page_end", ""),
                "selected_display_role": primary.get("display_section_role", ""),
                "selected_display_title": primary.get("display_section_title", ""),
                "selected_display_page": primary.get("display_page", ""),
                "selected_display_locator": primary.get("display_locator", ""),
                "selected_locator_confidence": primary.get("locator_confidence", ""),
                "selected_is_title_or_abstract_like": primary.get("is_title_or_abstract_like", ""),
                "selected_is_caption_like": primary.get("is_caption_like", ""),
                "selected_retrieval_rank": primary.get("retrieval_rank", ""),
                "selected_score": primary.get("score", ""),
                "requested_section_role_inferred": infer_requested_section_role(question),
                "section_role_warning_present": bool(role_warnings),
                "automated_claim_guard_action": guard.get("action"),
                "automated_claim_guard_supported": guard.get("supported"),
                "automated_claim_guard_confidence": guard.get("confidence"),
                "automated_claim_guard_model": guard.get("verifier_model"),
                "human_claim_supported": "",
                "human_quote_relevant": "",
                "human_section_role_match": "",
                "human_quote_exact_or_faithful": "",
                "human_notes": "",
                "citations_json": json.dumps(citations, ensure_ascii=False),
            }
            flat_rows.append(row)
    return flat_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "audit_id",
        "question_id",
        "method",
        "query_type",
        "question",
        "answer",
        "claim_index",
        "claim_id",
        "claim",
        "claim_status",
        "source_quote",
        "source_quotes_all_json",
        "citation_ids",
        "citation_count",
        "selected_evidence_id",
        "selected_clause_id",
        "selected_doc_id",
        "selected_chunk_id",
        "selected_doc_title",
        "selected_filename",
        "selected_source_uri",
        "selected_raw_source_path",
        "selected_path",
        "selected_page",
        "selected_page_end",
        "selected_display_role",
        "selected_display_title",
        "selected_display_page",
        "selected_display_locator",
        "selected_locator_confidence",
        "selected_is_title_or_abstract_like",
        "selected_is_caption_like",
        "selected_retrieval_rank",
        "selected_score",
        "requested_section_role_inferred",
        "section_role_warning_present",
        "automated_claim_guard_action",
        "automated_claim_guard_supported",
        "automated_claim_guard_confidence",
        "automated_claim_guard_model",
        "human_claim_supported",
        "human_quote_relevant",
        "human_section_role_match",
        "human_quote_exact_or_faithful",
        "human_notes",
        "citations_json",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_blind_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "audit_id",
        "question_id",
        "query_type",
        "question",
        "answer",
        "claim",
        "source_quote",
        "source_quotes_all_json",
        "selected_doc_title",
        "selected_filename",
        "selected_source_uri",
        "selected_raw_source_path",
        "selected_path",
        "selected_page",
        "selected_page_end",
        "selected_display_role",
        "selected_display_title",
        "selected_display_locator",
        "requested_section_role_inferred",
        "human_claim_supported",
        "human_quote_relevant",
        "human_section_role_match",
        "human_quote_exact_or_faithful",
        "human_notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_source_file_list(path: Path, rows: list[dict[str, Any]]) -> None:
    seen: dict[str, dict[str, Any]] = {}
    for row in rows:
        raw_path = str(row.get("selected_raw_source_path") or "")
        if not raw_path or raw_path in seen:
            continue
        seen[raw_path] = {
            "selected_raw_source_path": raw_path,
            "selected_doc_title": row.get("selected_doc_title") or "",
            "selected_filename": row.get("selected_filename") or "",
            "selected_source_uri": row.get("selected_source_uri") or "",
        }
    lines = [
        "# Source Files Needed For Human Audit",
        "",
        "If annotators cannot access this workspace, send these PDF/source files along with the blind CSV.",
        "",
        "| raw_source_path | title | filename | source_uri |",
        "| --- | --- | --- | --- |",
    ]
    for item in seen.values():
        raw_path = str(item["selected_raw_source_path"]).replace("|", "\\|")
        title = str(item["selected_doc_title"]).replace("|", "\\|")
        filename = str(item["selected_filename"]).replace("|", "\\|")
        uri = str(item["selected_source_uri"]).replace("|", "\\|")
        lines.append(f"| {raw_path} | {title} | {filename} | {uri} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def render_guide(rows: list[dict[str, Any]], csv_name: str, jsonl_name: str) -> str:
    query_counts = Counter(str(row.get("query_type") or "") for row in rows)
    query_lines = "\n".join(f"| {key} | {value} |" for key, value in sorted(query_counts.items()))
    return f"""# Human Audit Guide V1

這份 package 用來做 Structured RAG answer / citation 的人工審核。它不是讓標註者評分模型整體聰不聰明，而是逐條判斷：答案中的 claim 是否真的被引用 quote 支持。

## 你要交給標註者的檔案

給標註者的主要檔案：

```text
{csv_name}
```

備份與 provenance：

```text
{jsonl_name}
```

如果標註者只會用 Excel / Google Sheets，給 blind CSV 就夠。JSONL 是給研究紀錄、重算統計、或之後做 appendix 用，不建議直接給標註者，避免 provenance/自動判斷欄位造成偏誤。

## 標註單位

每一列是一個 answer claim，不是一整題。

標註者需要看：

- `question`
- `answer`
- `claim`
- `source_quote`
- `selected_doc_title`
- `selected_path`
- `selected_page`
- `selected_raw_source_path`

如果 `source_quote` 不夠判斷，可以打開 `selected_raw_source_path`，用 `selected_page` 或 quote 文字定位原文。

## 需要填的欄位

`human_claim_supported`

可填：`yes` / `no` / `unclear`

判斷標準：`source_quote` 是否直接支持 `claim`。只是主題相關不算支持。claim 如果比 quote 多推論了一步，通常填 `no` 或 `unclear`。

`human_quote_relevant`

可填：`yes` / `no` / `unclear`

判斷標準：quote 是否和 question 要找的證據有關。quote 可以 relevant 但不足以 support claim。

`human_section_role_match`

可填：`yes` / `no` / `not_applicable` / `unclear`

判斷標準：如果問題要求 method / results / conclusion / paper body，quote 是否真的來自合適段落。若問題沒有要求段落角色，填 `not_applicable`。不要只因為 `selected_path` 顯示 `front-matter` 就判 no，因為 PDF chunk path 有時是合成路徑；請同時看 page、quote 內容、title/abstract-like 標記。

`human_quote_exact_or_faithful`

可填：`yes` / `no` / `unclear`

判斷標準：quote 是否像原文片段，或雖有 PDF 抽取雜訊但仍忠實。若 quote 看起來是模型改寫，不是原文，填 `no`。

`human_notes`

自由填：簡短說明為什麼 no / unclear，例如「quote 只說模型名稱，沒有說效果」、「看起來是 abstract，不是 method」。

## 建議審核流程

1. 先只看 `question`、`claim`、`source_quote`，填前三個欄位。
2. 遇到不確定，再打開 `selected_raw_source_path` 查 `selected_page`。
3. 不要看 automated guard 的結論來決定，只把它當背景資訊。
4. 如果兩位標註者意見不同，請第三位仲裁或把該列標成 adjudication-needed。

## 最小可發表設定

建議至少：

- 2 位人工標註者。
- 30-60 個 claim。
- 回報 inter-annotator agreement，例如 Cohen's kappa 或 raw agreement。
- 報告 claim support、quote relevance、section-role match 三個比例。

## 本次 package 統計

| item | value |
| --- | ---: |
| audit rows / claims | {len(rows)} |

| query_type | rows |
| --- | ---: |
{query_lines}

## 注意

完成填表之前，只能說這是 human-audit package，不能說 human-verified correctness。等人把欄位填完並做一致性統計後，才可以在論文中寫 human-verified citation support。
"""


def render_manifest(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    csv_path: Path,
    jsonl_path: Path,
    guide_path: Path,
) -> dict[str, Any]:
    query_counts = Counter(str(row.get("query_type") or "") for row in rows)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": "human_audit_package_v1",
        "input_answers": str(args.answers),
        "artifact_dir": str(args.artifact_dir) if args.artifact_dir else None,
        "rows": len(rows),
        "query_type_counts": dict(sorted(query_counts.items())),
        "outputs": {
            "blind_csv": str(args.out_dir / f"human_audit_claims_{len(rows)}_blind.csv"),
            "csv": str(csv_path),
            "jsonl": str(jsonl_path),
            "guide": str(guide_path),
            "source_files": str(args.out_dir / "SOURCE_FILES_NEEDED.md"),
        },
        "human_fields": [
            "human_claim_supported",
            "human_quote_relevant",
            "human_section_role_match",
            "human_quote_exact_or_faithful",
            "human_notes",
        ],
        "valid_values": {
            "human_claim_supported": ["yes", "no", "unclear"],
            "human_quote_relevant": ["yes", "no", "unclear"],
            "human_section_role_match": ["yes", "no", "not_applicable", "unclear"],
            "human_quote_exact_or_faithful": ["yes", "no", "unclear"],
        },
        "status": "package_generated_not_human_labeled",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a human audit package from final structured answer schema.")
    parser.add_argument("--answers", type=Path, default=Path("results_fullpdf_convergence_final/final_answer_schema_v1.jsonl"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts_fulltext_paperlib_200"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_fullpdf_convergence_final/human_audit_package_v1"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    answer_rows = read_jsonl(args.answers)
    docs, chunks = load_source_maps(args.artifact_dir)
    rows = build_rows(answer_rows, docs=docs, chunks=chunks)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.out_dir / f"human_audit_claims_{len(rows)}.csv"
    blind_csv_path = args.out_dir / f"human_audit_claims_{len(rows)}_blind.csv"
    jsonl_path = args.out_dir / f"human_audit_claims_{len(rows)}.jsonl"
    guide_path = args.out_dir / "HUMAN_AUDIT_GUIDE.md"
    source_files_path = args.out_dir / "SOURCE_FILES_NEEDED.md"
    manifest_path = args.out_dir / "human_audit_package_manifest.json"

    write_csv(csv_path, rows)
    write_blind_csv(blind_csv_path, rows)
    write_jsonl(jsonl_path, rows)
    write_source_file_list(source_files_path, rows)
    guide_path.write_text(render_guide(rows, blind_csv_path.name, jsonl_path.name), encoding="utf-8-sig")
    manifest = render_manifest(rows, args, csv_path, jsonl_path, guide_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
