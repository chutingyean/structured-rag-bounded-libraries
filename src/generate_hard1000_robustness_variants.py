from __future__ import annotations

import argparse
import hashlib
import json
import re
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def category_label(path: str) -> str:
    match = re.search(r"/paper_library/arxiv/([a-z]+)-([a-z]+)/(\d{4})/", path, flags=re.IGNORECASE)
    if not match:
        return "the relevant arXiv shelf"
    namespace, category, year = match.groups()
    return f"the {namespace}.{category.upper()} {year} arXiv shelf"


def last_author_name(match: re.Match[str]) -> str:
    raw = match.group(1).strip()
    raw = re.sub(r"\s+", " ", raw)
    parts = raw.split()
    if not parts:
        return match.group(0)
    return "first author " + parts[-1].strip(".,;")


def controlled_paraphrase(question: str) -> str:
    out = question
    replacements = [
        (
            "Using the folder-style research library, compare three distinct papers without relying on exact title lookup.",
            "In the structured research library, gather evidence for three different papers while avoiding exact-title lookup.",
        ),
        (
            "Use metadata navigation rather than exact title lookup.",
            "Navigate by metadata and topic cues instead of exact title lookup.",
        ),
        (
            "Locate a single research paper using folder metadata and conceptual cues, not exact title lookup.",
            "Find one research paper through folder metadata and conceptual cues, avoiding exact title lookup.",
        ),
        ("be associated with first author", "have first author"),
        ("match the first routed target on conceptual cues such as", "align with the first routed target using topic cues including"),
        ("match the second routed target on conceptual cues such as", "align with the second routed target using topic cues including"),
        ("match the third routed target on conceptual cues such as", "align with the third routed target using topic cues including"),
        ("match the first routed target on conceptual cues such as", "align with the routed target using topic cues including"),
        ("in the broader area of", "within the broader area of"),
        (
            "Retrieve one abstract-level result, claim, or contribution evidence sentence from each paper.",
            "For each paper, return one abstract-level evidence sentence stating a result, claim, or contribution.",
        ),
        (
            "Return its abstract-level result, claim, or contribution evidence sentence.",
            "Return the abstract-level evidence sentence that states its result, claim, or contribution.",
        ),
        (
            "Retrieve the abstract-level evidence sentence that states a result, claim, or contribution.",
            "Return the abstract-level evidence sentence expressing a result, claim, or contribution.",
        ),
    ]
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def metadata_degraded(question: str) -> str:
    out = question
    out = re.sub(
        r"`(/paper_library/arxiv/[a-z]+-[a-z]+/\d{4}/)`",
        lambda match: category_label(match.group(1)),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bfirst author\s+([^,;]+)",
        last_author_name,
        out,
        flags=re.IGNORECASE,
    )
    out = out.replace("Using the folder-style research library", "Using the organized research library")
    out = out.replace("folder metadata", "library metadata")
    out = out.replace("without relying on exact title lookup", "without exact title lookup")
    out = out.replace("rather than exact title lookup", "instead of exact title lookup")
    return out


def natural_parser_stress(question: str) -> str:
    out = controlled_paraphrase(question)
    out = out.replace("One should come from", "For the first paper, use")
    out = out.replace("another should come from", "for the second paper, use")
    out = out.replace("a third should come from", "and for the third paper, use")
    out = out.replace("the other should come from", "for the other paper, use")
    out = out.replace("Find the paper from", "Find the paper located in")
    out = out.replace("The target is from", "The target is located in")
    return out


VARIANT_GENERATORS = {
    "controlled_paraphrase": controlled_paraphrase,
    "metadata_degraded": metadata_degraded,
    "natural_parser_stress": natural_parser_stress,
}


def generate(rows: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    generator = VARIANT_GENERATORS[variant]
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        new_question = generator(str(row["question"]))
        out = dict(row)
        out["question"] = new_question
        out["original_question"] = row["question"]
        out["robustness_variant_provenance"] = {
            "script": "src/generate_hard1000_robustness_variants.py",
            "variant": variant,
            "source_question_sha256": sha256_text(str(row["question"])),
            "output_question_sha256": sha256_text(new_question),
            "evidence_labels_preserved": True,
            "runtime_llm": False,
        }
        out_rows.append(out)
    return out_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic robustness variants for hard1000-v2.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANT_GENERATORS), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    out_rows = generate(rows, args.variant)
    write_jsonl(args.output, out_rows)
    print(f"Wrote {len(out_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
