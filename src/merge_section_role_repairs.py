from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .eval_answer_generation import read_jsonl, write_jsonl
    from .verify_rewrite_citation_claims import audit_rows_from_answers, write_csv
except ImportError:  # pragma: no cover
    from eval_answer_generation import read_jsonl, write_jsonl
    from verify_rewrite_citation_claims import audit_rows_from_answers, write_csv


def parse_bool(value: Any) -> bool | None:
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return None


def read_audit(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    output: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                claim_index = int(row.get("claim_index") or 0)
            except ValueError:
                continue
            output[(str(row.get("question_id") or ""), str(row.get("method") or ""), claim_index)] = row
    return output


def read_decisions(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    output: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in read_jsonl(path):
        try:
            claim_index = int(row.get("claim_index") or 0)
        except (TypeError, ValueError):
            continue
        output[(str(row.get("question_id") or ""), str(row.get("method") or ""), claim_index)] = row
    return output


def read_repaired_claims(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    return {
        (str(row.get("question_id") or ""), str(row.get("method") or "")): list(row.get("claims") or [])
        for row in rows
    }


def repair_claim_for_original_index(
    repaired_claims: list[dict[str, Any]],
    original_claim: str,
) -> dict[str, Any] | None:
    for claim in repaired_claims:
        repair = claim.get("section_role_repair") or {}
        if str(repair.get("original_claim") or "") == str(original_claim or ""):
            return claim
    return None


def confidence(decision: dict[str, Any]) -> float:
    guard = decision.get("guard_decision") or {}
    repair = decision.get("repair_payload") or {}
    try:
        guard_conf = float(guard.get("confidence", 0.0))
    except (TypeError, ValueError):
        guard_conf = 0.0
    try:
        repair_conf = float(repair.get("confidence", 0.0))
    except (TypeError, ValueError):
        repair_conf = 0.0
    return min(guard_conf, repair_conf)


def should_replace(audit_row: dict[str, Any], decision: dict[str, Any], min_confidence: float) -> bool:
    claim_supported = parse_bool(audit_row.get("audit_claim_supported_majority"))
    quote_relevant = parse_bool(audit_row.get("audit_quote_relevant_majority"))
    role_match = parse_bool(audit_row.get("audit_section_role_match_majority"))
    if decision.get("final_action") != "replaced":
        return False
    if confidence(decision) < min_confidence:
        return False
    # Gated repair targets high-risk cases: unsupported or irrelevant claims.
    # Pure role disputes with supported/relevant quotes remain as warnings so
    # answer correctness is not sacrificed for a section-label win.
    return (claim_supported is False or quote_relevant is False) and role_match is False


def add_warning(claim: dict[str, Any], audit_row: dict[str, Any]) -> dict[str, Any]:
    output = dict(claim)
    warnings = list(output.get("section_role_warnings") or [])
    warnings.append(
        {
            "audit_section_role_match": audit_row.get("audit_section_role_match_majority"),
            "audit_claim_supported": audit_row.get("audit_claim_supported_majority"),
            "audit_quote_relevant": audit_row.get("audit_quote_relevant_majority"),
            "audit_rationales": audit_row.get("audit_rationales"),
        }
    )
    output["section_role_warnings"] = warnings
    return output


def answer_text(claims: list[dict[str, Any]]) -> str:
    if not claims:
        return "Insufficient evidence"
    return " ".join(str(claim.get("claim") or "") for claim in claims if claim.get("claim")).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge section-role repairs only for high-confidence high-risk claims.")
    parser.add_argument("--original-answers", type=Path, required=True)
    parser.add_argument("--repaired-answers", type=Path, required=True)
    parser.add_argument("--original-audit-csv", type=Path, required=True)
    parser.add_argument("--repair-decisions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, default=0.86)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_rows = read_jsonl(args.original_answers)
    repaired_by_key = read_repaired_claims(read_jsonl(args.repaired_answers))
    audit = read_audit(args.original_audit_csv)
    decisions = read_decisions(args.repair_decisions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[dict[str, Any]] = []
    stats = {
        "rows": 0,
        "input_claims": 0,
        "flagged_claims": 0,
        "replaced_claims": 0,
        "warned_claims": 0,
        "unchanged_claims": 0,
        "output_claims": 0,
    }
    merge_decisions: list[dict[str, Any]] = []

    for row in original_rows:
        stats["rows"] += 1
        key_base = (str(row.get("question_id") or ""), str(row.get("method") or ""))
        repaired_claim_list = repaired_by_key.get(key_base, [])
        merged_claims: list[dict[str, Any]] = []
        row_replaced_claims = 0
        for claim_index, claim in enumerate(row.get("claims") or [], start=1):
            stats["input_claims"] += 1
            key = (key_base[0], key_base[1], claim_index)
            audit_row = audit.get(key, {})
            decision = decisions.get(key, {})
            role_match = parse_bool(audit_row.get("audit_section_role_match_majority"))
            if role_match is False:
                stats["flagged_claims"] += 1
            if audit_row and should_replace(audit_row, decision, args.min_confidence):
                repaired_claim = repair_claim_for_original_index(repaired_claim_list, str(claim.get("claim") or ""))
                if repaired_claim is not None:
                    merged_claims.append(repaired_claim)
                    stats["replaced_claims"] += 1
                    row_replaced_claims += 1
                    merge_action = "replaced"
                else:
                    warned = add_warning(claim, audit_row)
                    merged_claims.append(warned)
                    stats["warned_claims"] += 1
                    merge_action = "warning_no_repaired_claim"
            elif role_match is False:
                merged_claims.append(add_warning(claim, audit_row))
                stats["warned_claims"] += 1
                merge_action = "warning_only"
            else:
                merged_claims.append(claim)
                stats["unchanged_claims"] += 1
                merge_action = "unchanged"
            merge_decisions.append(
                {
                    "question_id": row.get("question_id"),
                    "method": row.get("method"),
                    "claim_index": claim_index,
                    "merge_action": merge_action,
                    "repair_confidence": confidence(decision),
                    "original_audit": {
                        "claim_supported": audit_row.get("audit_claim_supported_majority"),
                        "quote_relevant": audit_row.get("audit_quote_relevant_majority"),
                        "section_role_match": audit_row.get("audit_section_role_match_majority"),
                    },
                    "repair_action": decision.get("final_action"),
                }
            )

        stats["output_claims"] += len(merged_claims)
        outputs.append(
            {
                **row,
                "composer": str(row.get("composer") or "") + "+section_role_repair_gated_v1",
                "claims": merged_claims,
                "answer": answer_text(merged_claims),
                "source_quotes": [
                    quote
                    for claim in merged_claims
                    for quote in (claim.get("source_quotes") or [])
                    if isinstance(quote, str)
                ],
                "section_role_repair_gated": {
                    "min_confidence": args.min_confidence,
                    "replaced_claims": row_replaced_claims,
                },
            }
        )

    write_jsonl(args.out_dir / "structured_answers.section_role_gated.jsonl", outputs)
    write_jsonl(args.out_dir / "section_role_gated_merge_decisions.jsonl", merge_decisions)
    write_csv(args.out_dir / "section_role_gated_audit_scaffold.csv", audit_rows_from_answers(outputs))
    summary = {
        **stats,
        "min_confidence": args.min_confidence,
        "avg_output_claims": stats["output_claims"] / stats["rows"] if stats["rows"] else 0.0,
        "audit_csv": str(args.out_dir / "section_role_gated_audit_scaffold.csv"),
    }
    (args.out_dir / "section_role_gated_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
