from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

try:
    from .ingest import infer_doc_metadata
except ImportError:  # pragma: no cover
    from ingest import infer_doc_metadata


FINANCE_DOCS = [
    "q1-fy25-earnings.pdf",
    "2023-annual-report.pdf",
    "Regulation Best Interest_Interpretive release.pdf",
    "Regulation Best Interest_proposed rule.pdf",
]


QUESTIONS = [
    {
        "id": "fin001",
        "question": "In Disney's Q1 FY2025 earnings release, what were Q1 revenue and adjusted EPS, and where are those headline financial results reported?",
        "query_type": "single_doc_financial_statement",
        "evidence_groups": [
            {"label": "revenue", "terms": ["Revenues increased 5%", "$24.7 billion"], "mode": "all"},
            {"label": "adjusted_eps", "terms": ["adjusted EPS", "$1.76"], "mode": "all"},
        ],
    },
    {
        "id": "fin002",
        "question": "For Disney fiscal 2025 guidance, what cash from operations does the company expect and what growth does it expect for adjusted EPS?",
        "query_type": "single_doc_guidance",
        "evidence_groups": [
            {"label": "cash_ops", "terms": ["Cash provided by operations", "$15 billion"], "mode": "all"},
            {"label": "eps_growth", "terms": ["High-single digit", "adjusted EPS", "growth"], "mode": "all"},
        ],
    },
    {
        "id": "fin003",
        "question": "Which Disney segment had operating income of $1.7 billion in Q1 FY2025, and which segment had $247 million?",
        "query_type": "single_doc_segment_navigation",
        "evidence_groups": [
            {"label": "entertainment", "terms": ["Entertainment", "$1.7 billion"], "mode": "all"},
            {"label": "sports", "terms": ["Sports", "$247 million"], "mode": "all"},
        ],
    },
    {
        "id": "fin004",
        "question": "Compare Disney's Entertainment and Sports impact from the Star India deconsolidation in fiscal 2025 guidance.",
        "query_type": "single_doc_multi_evidence",
        "evidence_groups": [
            {"label": "entertainment_star_india", "terms": ["$73 million", "Entertainment segment operating income", "fiscal 2025"], "mode": "all"},
            {"label": "sports_star_india", "terms": ["$9 million", "Sports segment operating income"], "mode": "all"},
        ],
    },
    {
        "id": "fin005",
        "question": "In the Federal Reserve 2023 annual report, what PCE inflation rate is cited for the 12 months ending in January and what earlier peak is it compared with?",
        "query_type": "single_doc_macro",
        "evidence_groups": [
            {"label": "pce_january", "terms": ["PCE", "2.4 percent", "12 months ending", "January"], "mode": "all"},
            {"label": "pce_peak", "terms": ["peak", "7.1 percent", "2022"], "mode": "all"},
        ],
    },
    {
        "id": "fin006",
        "question": "Where does the Federal Reserve annual report describe monitoring financial vulnerabilities and what is the purpose of that monitoring?",
        "query_type": "single_doc_section_navigation",
        "evidence_groups": [
            {"label": "financial_stability_section", "terms": ["Financial Stability"], "mode": "any"},
            {"label": "monitoring_purpose", "terms": ["monitors", "financial system risks"], "mode": "all"},
        ],
    },
    {
        "id": "fin007",
        "question": "What OIG enforcement outcomes did the Federal Reserve 2023 annual report list, including arrests and criminal fines or restitution?",
        "query_type": "single_doc_far_page",
        "evidence_groups": [
            {"label": "arrests", "terms": ["resulted in 50 arrests"], "mode": "any"},
            {"label": "criminal_fines", "terms": ["$568,974,114 in criminal fines"], "mode": "any"},
        ],
    },
    {
        "id": "fin008",
        "question": "In the annual report table of System Open Market Account holdings, what table number should be used to find 2023 and 2022 holdings?",
        "query_type": "single_doc_table_navigation",
        "evidence_groups": [
            {"label": "table_5_4", "terms": ["Table 5.4. System Open Market Account holdings"], "mode": "any"},
            {"label": "years", "terms": ["2023 and 2022"], "mode": "any"},
        ],
    },
    {
        "id": "fin009",
        "question": "Across Disney's Q1 FY2025 earnings and the Federal Reserve annual report, retrieve one evidence point about Disney revenue growth and one about PCE inflation slowing.",
        "query_type": "multi_doc_financial_macro",
        "evidence_groups": [
            {"label": "disney_revenue_growth", "terms": ["Revenues increased 5%", "$24.7 billion"], "mode": "all"},
            {"label": "fed_pce_slowed", "terms": ["Consumer price inflation has slowed notably"], "mode": "any"},
        ],
    },
    {
        "id": "fin010",
        "question": "Across Disney's Q1 FY2025 earnings and the Federal Reserve annual report, find the expected Disney cash from operations and the Fed's description of financial stability work.",
        "query_type": "multi_doc_guidance_stability",
        "evidence_groups": [
            {"label": "disney_cash_ops", "terms": ["Cash provided by operations", "$15 billion"], "mode": "all"},
            {"label": "fed_stability", "terms": ["monitors", "financial system risks"], "mode": "all"},
        ],
    },
    {
        "id": "fin011",
        "question": "In the SEC interpretive release, what statutory phrase limits when broker-dealers can avoid being treated as investment advisers?",
        "query_type": "single_doc_regulatory_definition",
        "evidence_groups": [
            {"label": "solely_incidental", "terms": ["solely incidental", "broker or dealer"], "mode": "all"},
            {"label": "special_compensation", "terms": ["receives no special compensation"], "mode": "any"},
        ],
    },
    {
        "id": "fin012",
        "question": "In the SEC interpretive release, what monitoring example is given for a registered representative and a customer's account?",
        "query_type": "single_doc_regulatory_example",
        "evidence_groups": [
            {"label": "monitoring", "terms": ["monitor", "customer", "specific time frames"], "mode": "all"},
            {"label": "quarterly", "terms": ["quarterly"], "mode": "any"},
        ],
    },
    {
        "id": "fin013",
        "question": "In the proposed Regulation Best Interest rule, what general best interest requirement applies when making a recommendation to a retail customer?",
        "query_type": "single_doc_regulatory_requirement",
        "evidence_groups": [
            {"label": "best_interest", "terms": ["without placing", "financial or other interest"], "mode": "all"},
            {"label": "retail_customer", "terms": ["ahead of the interest", "retail customer"], "mode": "all"},
        ],
    },
    {
        "id": "fin014",
        "question": "In the proposed Regulation Best Interest rule, what short relationship summary document is proposed for retail investors?",
        "query_type": "single_doc_regulatory_form",
        "evidence_groups": [
            {"label": "form_crs", "terms": ["Form CRS Relationship Summary"], "mode": "any"},
            {"label": "four_page", "terms": ["four page", "equivalent limit"], "mode": "all"},
        ],
    },
    {
        "id": "fin015",
        "question": "Across both SEC Regulation Best Interest documents, retrieve the broker-dealer exclusion phrase and the proposed retail-customer best-interest obligation.",
        "query_type": "multi_doc_regulatory",
        "evidence_groups": [
            {"label": "interpretive_exclusion", "terms": ["solely incidental", "broker or dealer"], "mode": "all"},
            {"label": "proposed_obligation", "terms": ["ahead of the interest", "retail customer"], "mode": "all"},
        ],
    },
    {
        "id": "fin016",
        "question": "Across the Federal Reserve annual report and the proposed Regulation Best Interest rule, find one evidence point about financial system risks and one about retail customer protection.",
        "query_type": "multi_doc_regulatory_macro",
        "evidence_groups": [
            {"label": "fed_risks", "terms": ["monitors", "financial system risks"], "mode": "all"},
            {"label": "retail_protection", "terms": ["enhancing investor protection"], "mode": "any"},
        ],
    },
    {
        "id": "fin017",
        "question": "Find the Disney Q1 FY2025 free cash flow change and the Federal Reserve annual report OIG criminal-fines figure.",
        "query_type": "multi_doc_numeric_far_page",
        "evidence_groups": [
            {"label": "free_cash_flow", "terms": ["Free cash flow", "(17) %"], "mode": "all"},
            {"label": "oig_fines", "terms": ["$568,974,114 in criminal fines"], "mode": "any"},
        ],
    },
    {
        "id": "fin018",
        "question": "In Disney's Q1 FY2025 earnings, what hurricane and ship-opening issues affected Experiences operating income?",
        "query_type": "single_doc_specific_causes",
        "evidence_groups": [
            {"label": "hurricanes", "terms": ["Hurricanes Milton and Helene"], "mode": "any"},
            {"label": "treasure", "terms": ["Disney Treasure", "pre-opening"], "mode": "all"},
        ],
    },
    {
        "id": "fin019",
        "question": "In the proposed Regulation Best Interest rule, what example describes a broker-dealer inducing a customer to switch mutual funds or annuities?",
        "query_type": "single_doc_far_regulatory_example",
        "evidence_groups": [
            {"label": "liquidate", "terms": ["induces a customer", "liquidate", "shares"], "mode": "all"},
            {"label": "compensation", "terms": ["increasing", "broker-dealer", "compensation"], "mode": "all"},
        ],
    },
    {
        "id": "fin020",
        "question": "Across Disney and the SEC interpretive release, retrieve Disney's high-single-digit adjusted EPS growth guidance and the release's solely incidental broker-dealer exclusion phrase.",
        "query_type": "multi_doc_finance_regulatory",
        "evidence_groups": [
            {"label": "disney_eps_guidance", "terms": ["High-single digit", "adjusted EPS", "growth"], "mode": "all"},
            {"label": "solely_incidental", "terms": ["solely incidental", "broker or dealer"], "mode": "all"},
        ],
    },
]


ALIASES = {
    "q1-fy25-earnings.pdf": ["Disney Q1 FY2025", "Disney earnings", "DIS earnings"],
    "2023-annual-report.pdf": ["Federal Reserve 2023 annual report", "Fed annual report", "Federal Reserve"],
    "Regulation Best Interest_Interpretive release.pdf": [
        "Reg BI interpretive release",
        "SEC interpretive release",
        "solely incidental release",
    ],
    "Regulation Best Interest_proposed rule.pdf": [
        "Reg BI proposed rule",
        "Regulation Best Interest proposed rule",
        "SEC proposed rule",
    ],
}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_pdf_dir(source_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FINANCE_DOCS:
        src = source_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst = out_dir / name
        if not dst.exists() or src.stat().st_size != dst.stat().st_size:
            shutil.copy2(src, dst)


def build_concept_hints(out_path: Path) -> None:
    concept_hints = {
        "Disney Q1 FY2025": [
            "Disney Q1 FY2025",
            "The Walt Disney Company reports first quarter earnings",
            "revenues increased 5% for Q1 to $24.7 billion",
            "adjusted EPS increased 44% to $1.76",
            "cash provided by operations approximately $15 billion",
            "Star India deconsolidated",
            "Entertainment segment operating income",
            "Sports segment operating income",
            "Experiences segment Hurricanes Milton and Helene",
            "Disney Treasure pre-opening expenses",
            "free cash flow decreased by 17%",
        ],
        "Federal Reserve 2023 annual report": [
            "Federal Reserve 2023 annual report",
            "Report to Congress Annual Report",
            "Consumer price inflation slowed notably",
            "PCE rose 2.4 percent over 12 months ending January",
            "peak of 7.1 percent in 2022",
            "Financial Stability monitors financial system risks",
            "System Open Market Account holdings Table 5.4",
            "OIG resulted in 50 arrests",
            "$568,974,114 in criminal fines restitution special assessments",
        ],
        "Reg BI interpretive release": [
            "Reg BI interpretive release",
            "Commission Interpretation Regarding Solely Incidental Prong",
            "broker-dealer exclusion from definition of investment adviser",
            "solely incidental to conduct of business as broker or dealer",
            "receives no special compensation",
            "monitor a customer's account at specific time frames quarterly",
        ],
        "Reg BI proposed rule": [
            "Reg BI proposed rule",
            "Regulation Best Interest proposed rule",
            "enhancing investor protection",
            "without placing financial or other interest ahead of retail customer",
            "Form CRS Relationship Summary",
            "four page or equivalent limit",
            "induces a customer to liquidate shares",
            "broker-dealer compensation",
        ],
    }
    payload = {
        "generator": {
            "provider": "human_seeded_cross_domain_fixture",
            "model": "none",
            "purpose": "finance cross-domain smoke benchmark routing catalog",
        },
        "catalog_schema_version": 2,
        "concept_hints": concept_hints,
        "structured_catalog": {
            alias: {
                "title_abstract_intro": {"routing_phrases": hints[:4]},
                "method_contribution": {"routing_phrases": hints[4:8]},
                "datasets_tools_metrics_entities": {"routing_phrases": hints[8:]},
            }
            for alias, hints in concept_hints.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def patch_document_aliases(artifacts_dir: Path) -> None:
    import pandas as pd

    docs_path = artifacts_dir / "documents.parquet"
    jsonl_path = artifacts_dir / "documents.jsonl"
    docs = pd.read_parquet(docs_path)
    rows: list[dict[str, Any]] = []
    for record in docs.to_dict(orient="records"):
        filename = str(record.get("filename") or "")
        metadata = json.loads(record["metadata"]) if isinstance(record.get("metadata"), str) else (record.get("metadata") or {})
        if filename in ALIASES:
            metadata["aliases"] = ALIASES[filename]
            metadata["domain"] = "finance_regulatory"
            metadata["source_collection"] = "PageIndex examples documents"
        record["metadata"] = json.dumps(metadata, ensure_ascii=False)
        rows.append({**record, "metadata": metadata})
    docs.to_parquet(docs_path, index=False)
    # Update parquet with JSON strings and JSONL with objects for readability.
    patched = pd.DataFrame([{**row, "metadata": json.dumps(row["metadata"], ensure_ascii=False)} for row in rows])
    patched.to_parquet(docs_path, index=False)
    write_jsonl(jsonl_path, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a small cross-domain finance/regulatory retrieval benchmark.")
    parser.add_argument("--source-dir", type=Path, default=Path("REF/PageIndex/examples/documents"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/finance_pageindex_pdfs"))
    parser.add_argument("--questions", type=Path, default=Path("data/finance_pageindex_questions.jsonl"))
    parser.add_argument("--concept-hints", type=Path, default=Path("data/finance_concept_hints.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_pdf_dir(args.source_dir, args.pdf_dir)
    write_jsonl(args.questions, QUESTIONS)
    build_concept_hints(args.concept_hints)
    if args.artifacts_dir:
        patch_document_aliases(args.artifacts_dir)
    print(
        json.dumps(
            {
                "pdf_dir": str(args.pdf_dir),
                "questions": str(args.questions),
                "concept_hints": str(args.concept_hints),
                "question_count": len(QUESTIONS),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
