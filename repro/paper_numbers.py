"""Collect every number used in the HW3 paper from the original RAG_Test result files.

No experiment is re-run here: the script only reads the retrieval / evidence /
audit outputs written by RAG_Test and writes them to one flat JSON file plus the
LaTeX tables, so every number in the paper has a single traceable source.

Usage:
    python repro/paper_numbers.py --root /Volumes/Untitled/RAG_Test --out repro/out
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

LIBS = (100, 200)
# Main-table runs (directory suffix, method name as written by eval_retrieval.py).
MAIN_RUNS = {
    "hybrid": ("qa_v1_topk20", "hybrid"),
    "no_clause_role": ("qa_v1_topk20", "research_graph_structured_rag"),  # before clause/role parsing
    "fixed_guard": ("qa_v1_sectionrole_topk20", "semble_clause_guard"),  # one routed doc per clause
    "structured": ("qa_v1_sectionrole_topk20", "research_graph_structured_rag"),
    "deeper": ("qa_v1_deeper_role_xdocfix_topk20", "research_graph_deeper_role_read"),
}
# Local same-setting structured baselines (same artifacts and questions; RAG_Test EXPERIMENT_LOG section 80).
BASELINE_RUNS = {
    "pageindex": ("results_baselines_pageindex_b8_paperlib_{lib}_topk20", "pageindex_tree_b8"),
    "raptor": ("results_baselines_raptor_lite_paperlib_{lib}_topk20", "raptor_lite"),
}


def run_dir(root: Path, lib: int, key: str) -> tuple[Path, str]:
    if key in BASELINE_RUNS:
        name, method = BASELINE_RUNS[key]
        return root / name.format(lib=lib), method
    suffix, method = MAIN_RUNS[key]
    return root / f"results_fullpdf_paperlib_{lib}_{suffix}", method


SUMMARY_FIELDS = {
    "recall": "recall_at_k",
    "group_recall": "group_recall_at_k",
    "mrr": "mrr",
    "candidates": "candidate_count",
    "latency_ms": "latency_ms",
    "tokens_read": "tokens_read",
}
QTYPES = {
    "fullpdf_single_section": "single",
    "fullpdf_multi_section_comparison": "multi",
    "fullpdf_metadata_section_navigation": "metadata",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summary_row(path: Path, method: str) -> dict[str, str]:
    rows = [r for r in read_csv(path) if r["method"] == method]
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one row for {method}, found {len(rows)}")
    return rows[0]


def per_question(path: Path, method: str) -> dict[str, dict[str, str]]:
    return {r["question_id"]: r for r in read_csv(path) if r["method"] == method}


def truthy(v: str) -> bool:
    return str(v).strip().lower() in {"true", "1", "1.0"}


def collect(root: Path) -> dict[str, float]:
    n: dict[str, float] = {}
    for lib in LIBS:
        manifest = json.loads((root / f"data/fullpdf_paperlib_{lib}_qa_v1_manifest.json").read_text())
        for k in ("questions", "single_doc", "multi_doc", "metadata", "evidence_groups"):
            n[f"pl{lib}.bench.{k}"] = manifest[k]
        for role, c in manifest["question_role_counts"].items():
            n[f"pl{lib}.bench.role_{role}"] = c
        build = json.loads((root / f"artifacts_fulltext_paperlib_{lib}/fulltext_build_manifest.json").read_text())
        for k in ("documents", "sections", "chunks"):
            n[f"pl{lib}.corpus.{k}"] = build[k]

        per_q = {}
        for key in (*MAIN_RUNS, *BASELINE_RUNS):
            rdir, method = run_dir(root, lib, key)
            row = summary_row(rdir / "retrieval_summary.csv", method)
            for short, col in SUMMARY_FIELDS.items():
                n[f"pl{lib}.{key}.{short}"] = round(float(row[col]), 4)
            per_q[key] = per_question(rdir / "retrieval_metrics.csv", method)
            for qtype, qshort in QTYPES.items():
                qs = [r for r in per_q[key].values() if r["query_type"] == qtype]
                n[f"pl{lib}.{key}.{qshort}.recall"] = round(sum(float(r["recall_at_k"]) for r in qs) / len(qs), 4)
                n[f"pl{lib}.{key}.{qshort}.group_recall"] = round(
                    sum(float(r["group_recall_at_k"]) for r in qs) / len(qs), 4
                )

        # Questions where all evidence groups are hit, deeper vs structured.
        s, d = per_q["structured"], per_q["deeper"]
        n[f"pl{lib}.deeper_vs_structured.rescued"] = sum(
            truthy(d[q]["all_groups_hit"]) and not truthy(s[q]["all_groups_hit"]) for q in s
        )
        n[f"pl{lib}.deeper_vs_structured.regressed"] = sum(
            truthy(s[q]["all_groups_hit"]) and not truthy(d[q]["all_groups_hit"]) for q in s
        )

        span = json.loads(
            (
                root
                / f"results_fullpdf_paperlib_{lib}_qa_v1_selected_evidence_pipeline"
                / "source_span_quote_verification.det_q5_full_summary_by_method.json"
            ).read_text()
        )
        for key, method in (
            ("hybrid", "hybrid"),
            ("structured", "research_graph_structured_rag"),
            ("deeper", "research_graph_deeper_role_read"),
        ):
            n[f"pl{lib}.{key}.span_group_recall"] = round(span[method]["source_span_group_recall"], 4)
            n[f"pl{lib}.{key}.span_all_groups"] = round(span[method]["source_span_all_groups_hit_rate"], 4)
            n[f"pl{lib}.{key}.span_avg_quotes"] = round(span[method]["avg_quotes"], 4)

    mixed = root / "results_mixed_local_real_v1_topk20/retrieval_summary.csv"
    for key, method in (("hybrid", "hybrid"), ("deeper", "research_graph_deeper_role_read")):
        row = summary_row(mixed, method)
        n["mixed.questions"] = int(row["questions"])
        for short, col in SUMMARY_FIELDS.items():
            n[f"mixed.{key}.{short}"] = round(float(row[col]), 4)
    mspan = json.loads(
        (root / "results_mixed_local_real_v1_pipeline/source_span_quote_verification.det_q5_summary_by_method.json").read_text()
    )
    for key, method in (("hybrid", "hybrid"), ("deeper", "research_graph_deeper_role_read")):
        n[f"mixed.{key}.span_group_recall"] = round(mspan[method]["source_span_group_recall"], 4)
        n[f"mixed.{key}.span_all_groups"] = round(mspan[method]["source_span_all_groups_hit_rate"], 4)

    # Library-size test: the PaperLib-200 questions over larger full-PDF libraries (EXPERIMENT_LOG 109, 113, 114).
    x = root / "results_final_xdocfix"
    sizes = {r["corpus"]: r for r in read_csv(x / "real_fullpdf_accuracy_boundary.csv")}
    scale_runs = {
        100: ("Full-PDF PaperLib-100", root / "results_fullpdf_paperlib_100_qa_v1_deeper_role_xdocfix_topk20"),
        200: ("Full-PDF PaperLib-200", root / "results_fullpdf_paperlib_200_qa_v1_deeper_role_xdocfix_topk20"),
        400: ("Full-PDF PaperLib-400", x / "fullpdf_paperlib_400_scaling_topk20"),
        1000: ("Full-PDF PaperLib-1000", x / "fullpdf_paperlib_1000_scaling_topk20"),
        1020: ("Full-PDF PaperLib-1020 incremental", x / "paperlib1020_real_full100_accuracy_topk20"),
        1500: ("Full-PDF PaperLib-1500 incremental", x / "paperlib1500_real_full100_accuracy_topk20"),
        2000: ("Full-PDF PaperLib-2000 incremental", x / "paperlib2000_real_full100_accuracy_topk20"),
    }
    for tier, (corpus, d) in scale_runs.items():
        n[f"scale{tier}.lib.docs"] = int(sizes[corpus]["docs"])
        n[f"scale{tier}.lib.chunks"] = int(sizes[corpus]["chunks"])
        summ = d / "retrieval_summary.csv"
        for key, method in (("deeper", "research_graph_deeper_role_read"), ("hybrid", "hybrid")):
            if not any(r["method"] == method for r in read_csv(summ)):
                continue  # hybrid was not run on the incremental 1020-2000 libraries
            row = summary_row(summ, method)
            for short in ("recall", "group_recall", "latency_ms"):
                n[f"scale{tier}.{key}.{short}"] = round(float(row[SUMMARY_FIELDS[short]]), 4)
    q2000 = per_question(x / "paperlib2000_real_full100_accuracy_topk20/retrieval_metrics.csv", "research_graph_deeper_role_read")
    for qtype, short in QTYPES.items():
        rows = [r for r in q2000.values() if r["query_type"] == qtype]
        n[f"scale2000.deeper.{short}_recall"] = round(sum(float(r["recall_at_k"]) for r in rows) / len(rows), 4)
        n[f"scale2000.deeper.{short}_latency_ms"] = round(sum(float(r["latency_ms"]) for r in rows) / len(rows), 1)

    # Third corpus: papers + meeting/interview transcripts + lab documents (EXPERIMENT_LOG 108).
    m2 = json.loads((root / "artifacts_mixed_real_v2/mixed_real_v2_manifest.json").read_text())
    for k in ("documents", "sections", "chunks"):
        n[f"mixed2.corpus.{k}"] = m2[k]
    for k, v in m2["doc_type_counts"].items():
        n[f"mixed2.corpus.{k}"] = v
    q2 = json.loads((root / "data/mixed_real_v2_manifest.json").read_text())
    n["mixed2.bench.cross_type"] = q2["query_type_counts"]["mixed_real_v2_cross_type"]
    n["mixed2.bench.evidence_groups"] = q2["evidence_groups"]
    for key, method in (("bm25", "bm25"), ("hybrid", "hybrid"), ("deeper", "research_graph_deeper_role_read")):
        row = summary_row(x / "mixed_real_v2_main_topk20/retrieval_summary.csv", method)
        n["mixed2.bench.questions"] = int(row["questions"])
        for short, col in SUMMARY_FIELDS.items():
            n[f"mixed2.{key}.{short}"] = round(float(row[col]), 4)

    ans = root / "results_fullpdf_convergence_final/confidence_gated_dynamic_answer_packing_v3"
    guard = json.loads((ans / "citation_id_selector_v2_claim_guard_gpt55/claim_guard_summary.json").read_text())
    for k in ("rows", "original_claims", "final_claims", "kept", "rewritten", "rejected"):
        n[f"answer.guard.{k}"] = guard[k]
    for key, sub in (("raw", "citation_selector_v2_raw"), ("guarded", "citation_selector_v2_claim_guarded")):
        audit = json.loads(
            (ans / f"multi_model_llm_adjudication_{sub}/manual_audit_model_adjudicated_summary.json").read_text()
        )
        n[f"answer.audit_{key}.rows"] = audit["rows"]
        n[f"answer.audit_{key}.judge_failures"] = audit["failures"]
        for k in ("claim_supported_rate", "quote_relevant_rate", "section_role_match_rate"):
            n[f"answer.audit_{key}.{k}"] = round(audit[k], 4)
    return n


CONTEXT_RUNS = ("hybrid", "no_clause_role", "structured", "deeper", "pageindex", "raptor")
PAIRS = (("deeper", "hybrid"), ("structured", "no_clause_role"), ("deeper", "structured"),
         ("deeper", "pageindex"), ("deeper", "raptor"))
ROLES = ("introduction", "method", "results", "conclusion")
BOOT_SEED, BOOT_N = 20261211, 10000


def contexts(path: Path, method: str) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["method"] == method:
                out[row["question_id"]] = row
    return out


def group_role(label: str) -> str:
    parts = label.split(":")
    return parts[1] if parts[0] in ("left", "right") else parts[0]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial sign test on the discordant pairs)."""
    k, m = min(b, c), b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[int], b: list[int]) -> tuple[float, float]:
    rng = random.Random(BOOT_SEED)
    n, diffs = len(a), []
    for _ in range(BOOT_N):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * BOOT_N)], diffs[int(0.975 * BOOT_N) - 1]


def analyse(root: Path) -> tuple[dict[str, float], dict]:
    """Paired tests, per-role recall, miss types and routing accuracy from per-question outputs."""
    n: dict[str, float] = {}
    example = {}
    for lib in LIBS:
        ctx = {}
        for key in CONTEXT_RUNS:
            rdir, method = run_dir(root, lib, key)
            ctx[key] = contexts(rdir / "retrieved_contexts.jsonl", method)
        qids = sorted(ctx["hybrid"])
        for key, rows in ctx.items():
            assert sorted(rows) == qids, (lib, key)
            for role in ROLES:
                groups = [g for q in qids for g in rows[q]["group_details"] if group_role(g["label"]) == role]
                n[f"pl{lib}.{key}.role_{role}_gr"] = round(sum(g["hit"] for g in groups) / len(groups), 4)
            absent = present = 0
            for q in qids:
                docs = {r["doc_id"] for r in rows[q]["retrieved"]}
                for g in rows[q]["group_details"]:
                    if not g["hit"]:
                        absent += g["doc_id"] not in docs
                        present += g["doc_id"] in docs
            n[f"pl{lib}.{key}.miss_doc_absent"] = absent
            n[f"pl{lib}.{key}.miss_doc_present"] = present
        for ours, base in PAIRS:
            a = [int(ctx[ours][q]["all_groups_hit"]) for q in qids]
            b = [int(ctx[base][q]["all_groups_hit"]) for q in qids]
            lo, hi = paired_bootstrap(a, b)
            pre = f"pl{lib}.stats_{ours}_vs_{base}"
            n[f"{pre}.only_ours"] = sum(x and not y for x, y in zip(a, b))
            n[f"{pre}.only_base"] = sum(y and not x for x, y in zip(a, b))
            n[f"{pre}.p_mcnemar"] = mcnemar_exact(n[f"{pre}.only_ours"], n[f"{pre}.only_base"])
            n[f"{pre}.ci_low"], n[f"{pre}.ci_high"] = round(lo, 4), round(hi, 4)
            n[f"{pre}.boot_seed"], n[f"{pre}.boot_resamples"] = BOOT_SEED, BOOT_N
        # Routing: does the first guarded document of each clause equal the gold document of its group?
        top1 = anyg = total = 0
        for q in qids:
            row = ctx["deeper"][q]
            debug = row["query_plan"]["evidence_guard"]["debug"]
            if len(debug) != len(row["group_details"]):
                continue  # single-query fallback over a multi-group question: no clause-to-group alignment
            for clause, g in zip(debug, row["group_details"]):
                total += 1
                top1 += clause["guard_doc_ids"][:1] == [g["doc_id"]]
                anyg += g["doc_id"] in clause["guard_doc_ids"]
        n[f"pl{lib}.deeper.route_clauses"] = total
        n[f"pl{lib}.deeper.route_top1"] = round(top1 / total, 4)
        n[f"pl{lib}.deeper.route_any_guard"] = round(anyg / total, 4)
        if lib == 100:  # worked example: first multi-paper question hybrid misses and deeper answers
            for q in qids:
                h, d = ctx["hybrid"][q], ctx["deeper"][q]
                if h["query_type"].endswith("comparison") and d["all_groups_hit"] and not h["all_groups_hit"]:
                    example = {
                        "question": d["question"],
                        "groups": [(g["label"], g["doc_id"]) for g in d["group_details"]],
                        "hybrid_hits": [g["hit"] for g in h["group_details"]],
                        "hybrid_top_docs": [r["doc_id"] for r in h["retrieved"]],
                        "deeper_ranks": [g.get("hit_rank") for g in d["group_details"]],
                        "deeper_clauses": [
                            {k: c[k] for k in ("section_role", "guard_doc_ids", "routing_confidence", "deeper_role_read")}
                            for c in d["query_plan"]["evidence_guard"]["debug"]
                        ],
                    }
                    gold = {g["doc_id"] for g in d["group_details"]}
                    others = [x for x in example["hybrid_top_docs"] if x not in gold]
                    ex = "pl100.example"
                    n[f"{ex}.hybrid_slots_gold"] = len(example["hybrid_top_docs"]) - len(others)
                    n[f"{ex}.hybrid_slots_top_other"] = max(others.count(x) for x in set(others))
                    n[f"{ex}.deeper_rank_first"], n[f"{ex}.deeper_rank_second"] = example["deeper_ranks"]
                    for name, c in zip(("first", "second"), example["deeper_clauses"]):
                        n[f"{ex}.margin_{name}"] = round(c["routing_confidence"]["margin"], 1)
                    break
    return n, example


METHOD_STYLE = {  # fixed categorical order (validated palette); colour follows the method in every figure
    "hybrid": ("Hybrid", "#257de0"),
    "no_clause_role": ("No clause/role parsing", "#f47230"),
    "fixed_guard": ("Fixed guard", "#00b894"),
    "structured": ("Structured RAG", "#f2a600"),
    "deeper": ("+ deeper role read", "#ee7fac"),
}


def make_figures(n: dict[str, float], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    (out / "figures").mkdir(exist_ok=True)

    # Figure 2: recall against candidate scope.
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    for key, (label, colour) in METHOD_STYLE.items():
        xs = [n[f"pl{lib}.{key}.candidates"] for lib in LIBS]
        ys = [n[f"pl{lib}.{key}.recall"] for lib in LIBS]
        for lib, x, y, marker in zip(LIBS, xs, ys, ("o", "s")):
            ax.scatter(x, y, s=42, marker=marker, color=colour, edgecolor="white", linewidth=1.5, zorder=3)
        offset = (-10, 9) if key == "hybrid" else (9, -3)
        ax.annotate(label, (xs[1], ys[1]), xytext=offset, textcoords="offset points", fontsize=8, color="#191919")
    ax.set_xscale("log")
    ax.set_xlabel("Mean candidate chunks per question (log scale)")
    ax.set_ylabel("Recall@20")
    ax.set_ylim(0.3, 0.95)
    ax.set_xlim(900, 30000)
    ax.grid(True, color="#efefef", lw=0.6)
    ax.scatter([], [], s=30, marker="o", color="#666666", label="PaperLib-100")
    ax.scatter([], [], s=30, marker="s", color="#666666", label="PaperLib-200")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig_scope.pdf")
    plt.close(fig)

    # Figure 3: recall by question type and group recall by section role.
    keys = ("hybrid", "structured", "deeper")
    panels = (("Recall@20 by question type", [("single", "Single"), ("metadata", "Meta."), ("multi", "Multi")],
               lambda lib, k, c: n[f"pl{lib}.{k}.{c}.recall"]),
              ("Group recall by section role", list(zip(ROLES, ("Intro.", "Method", "Results", "Concl."))),
               lambda lib, k, c: n[f"pl{lib}.{k}.role_{c}_gr"]))
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4), sharey=True)
    width = 0.26
    for row, lib in enumerate(LIBS):
        for col, (title, cats, get) in enumerate(panels):
            ax = axes[row][col]
            for i, k in enumerate(keys):
                label, colour = METHOD_STYLE[k]
                xs = [j + (i - 1) * (width + 0.02) for j in range(len(cats))]
                ax.bar(xs, [get(lib, k, c) for c, _ in cats], width=width, color=colour, edgecolor="white",
                       linewidth=1, label=label)
            ax.set_xticks(range(len(cats)), [name for _, name in cats])
            ax.set_ylim(0, 1.05)
            ax.grid(True, axis="y", color="#efefef", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"PaperLib-{lib}: {title}", fontsize=9, color="#191919")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "figures" / "fig_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)


def f2(x: float) -> str:
    return f"{x:.2f}"


def latex_tables(n: dict[str, float]) -> str:
    rows = [
        ("Hybrid (TF-IDF + BM25, RRF)", "hybrid"),
        ("PageIndex-style tree search (local)", "pageindex"),
        ("RAPTOR-style tree retrieval (local)", "raptor"),
        None,
        ("Structured, no clause/role parsing", "no_clause_role"),
        ("Structured, fixed guard (1 doc/clause)", "fixed_guard"),
        ("Structured RAG", "structured"),
        ("Structured RAG + deeper role read", "deeper"),
    ]
    out = [
        "% Table: main retrieval results (generated by repro/paper_numbers.py)",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{PaperLib-100} & \\multicolumn{3}{c}{PaperLib-200} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Method & R@20 & GR@20 & Cand. & R@20 & GR@20 & Cand. \\\\",
        "\\midrule",
    ]
    for item in rows:
        if item is None:
            out.append("\\midrule")
            continue
        label, key = item
        cells = []
        for lib in LIBS:
            cells += [
                f2(n[f"pl{lib}.{key}.recall"]),
                f"{n[f'pl{lib}.{key}.group_recall']:.3f}",
                f"{n[f'pl{lib}.{key}.candidates']:.0f}",
            ]
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]

    out += [
        "% Table: recall by query type",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Library & Method & Single & Metadata & Multi-doc \\\\",
        "\\midrule",
    ]
    for lib in LIBS:
        for label, key in (("Hybrid", "hybrid"), ("Structured RAG", "structured"), ("+ deeper role read", "deeper")):
            cells = [f2(n[f"pl{lib}.{key}.{q}.recall"]) for q in ("single", "metadata", "multi")]
            out.append(f"PaperLib-{lib} & {label} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]

    out += [
        "% Table: evidence selection (source-span group recall)",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{PaperLib-100} & \\multicolumn{2}{c}{PaperLib-200} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Method & Span GR & All groups & Span GR & All groups \\\\",
        "\\midrule",
    ]
    for label, key in (("Hybrid", "hybrid"), ("Structured RAG", "structured"), ("+ deeper role read", "deeper")):
        cells = []
        for lib in LIBS:
            cells += [f"{n[f'pl{lib}.{key}.span_group_recall']:.3f}", f2(n[f"pl{lib}.{key}.span_all_groups"])]
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]

    out += [
        "% Table: library size (PaperLib-200 questions over larger libraries from 400 papers on)",
        "\\begin{tabular}{rrrrrr}",
        "\\toprule",
        "Papers & Chunks & Hybrid R@20 & R@20 & GR@20 & Latency (ms) \\\\",
        "\\midrule",
    ]
    for tier in (100, 200, 400, 1000, 1020, 1500, 2000):
        hyb = n.get(f"scale{tier}.hybrid.recall", n.get(f"pl{tier}.hybrid.recall"))
        out.append(" & ".join([
            f"{n[f'scale{tier}.lib.docs']:,}", f"{n[f'scale{tier}.lib.chunks']:,}",
            f2(hyb) if hyb is not None else "--",
            f2(n[f"scale{tier}.deeper.recall"]), f"{n[f'scale{tier}.deeper.group_recall']:.3f}",
            f"{n[f'scale{tier}.deeper.latency_ms']:.0f}",
        ]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def self_check(n: dict[str, float]) -> None:
    # Values quoted in RAG_Test/RESEARCH_REPORT.md; fails loudly if a source file changed.
    assert n["pl100.hybrid.recall"] == 0.39 and n["pl200.hybrid.recall"] == 0.38
    assert n["pl100.structured.recall"] == 0.82 and n["pl200.structured.recall"] == 0.82
    assert n["pl100.deeper.recall"] == 0.85 and n["pl200.deeper.recall"] == 0.88
    assert n["pl100.bench.questions"] == 100 and n["pl200.bench.evidence_groups"] == 145
    assert n["scale2000.deeper.recall"] == 0.89 and n["scale2000.lib.docs"] == 1999  # EXPERIMENT_LOG 114
    assert n["mixed2.deeper.recall"] == 1.0 and n["mixed2.corpus.documents"] == 62  # EXPERIMENT_LOG 108


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="RAG_Test directory")
    ap.add_argument("--out", type=Path, default=Path("repro/out"))
    args = ap.parse_args()
    n = collect(args.root)
    extra, example = analyse(args.root)
    n.update(extra)
    self_check(n)
    args.out.mkdir(parents=True, exist_ok=True)
    make_figures(n, args.out)
    (args.out / "paper_numbers.json").write_text(json.dumps(n, indent=1, sort_keys=True))
    # One file per arm (e.g. pl100_deeper.json -> {"recall": ...}) so a record tool can compare arms.
    arms: dict[str, dict[str, float]] = {}
    for key, value in n.items():
        parts = key.split(".")
        if len(parts) == 3:
            arms.setdefault(f"{parts[0]}_{parts[1]}", {})[parts[2]] = value
            if parts[2].startswith("span_"):  # evidence-selection numbers also get their own file
                arms.setdefault(f"{parts[0]}_{parts[1]}_span", {})[parts[2]] = value
    (args.out / "arms").mkdir(exist_ok=True)
    for arm, fields in arms.items():
        (args.out / "arms" / f"{arm}.json").write_text(json.dumps(fields, indent=1, sort_keys=True))
    parts = latex_tables(n).split("% Table: ")[1:]
    for name, body in zip(("table_main", "table_qtype", "table_span", "table_scale"), parts):
        (args.out / f"{name}.tex").write_text("% Table: " + body)
    (args.out / "example_trace.json").write_text(json.dumps(example, indent=1))
    print(f"{len(n)} numbers -> {args.out / 'paper_numbers.json'}")


if __name__ == "__main__":
    main()
