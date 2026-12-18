# Structured RAG for Bounded Research Libraries

Code, data and run outputs for the HW3 mini-thesis *Structured RAG for Bounded Research Libraries:
Clause- and Section-Role-Aware Retrieval over Full-Text PDFs* (TING-YEN, CHU, National Central University).
The compiled paper is [`paper/main.pdf`](paper/main.pdf); its LaTeX source is in [`paper/`](paper/).
The video presentation is at <https://youtu.be/KYR8RZaYjME>.

## Layout

| Path | Contents |
| --- | --- |
| `paper/` | LaTeX source (arXiv preprint template), bibliography, tables, figures and the compiled PDF |
| `repro/paper_numbers.py` | Reads the run outputs and writes **every number, table and data figure** in the paper |
| `repro/out/` | Its output: `paper_numbers.json`, `table_*.tex`, `figures/fig_scope.pdf`, `figures/fig_breakdown.pdf` |
| `runs/` | The original per-question run outputs the paper reports (chunk text removed, everything else kept) |
| `data/` | The question sets with their silver evidence labels (PaperLib-100, PaperLib-200, two mixed corpora, answer subset) |
| `library/` | The library definitions: arXiv metadata of the 100 / 200 papers, PDF URLs and SHA-256 hashes |
| `AI_USAGE_REFLECTION.md` | How AI tools were used, where they helped and where they fell short |
| `src/` | Retrieval code, library compiler, benchmark builder, evaluation and evidence-selection scripts |

## 1. Regenerate the paper's numbers, tables and figures (about 10 seconds)

Needs Python 3.9 or newer and `matplotlib` only.

```bash
pip install matplotlib
python repro/paper_numbers.py --root runs --out repro/out
```

This rewrites `repro/out/paper_numbers.json` (401 values), the three LaTeX tables and the two data figures.
The script checks a few headline values against the original report and stops if they differ.

**Seeds.** Retrieval is deterministic and uses no random seed. The only random step is the paired bootstrap in
`repro/paper_numbers.py`, which uses 10000 resamples with seed `20261211`.

## 2. Rerun retrieval from the PDFs

Needs Python 3.10 or newer and the packages in `requirements.txt`. No language model and no API key is needed.

```bash
pip install -r requirements.txt
```

**Build a library** (downloads the PDFs listed in `library/paperlib_100/documents.parquet` from arXiv, parses them
with pypdf into documents, sections and chunks; about 90 seconds for 100 papers):

```bash
python src/build_fulltext_paperlib.py --source-artifacts-dir library/paperlib_100 --out-dir artifacts_fulltext_paperlib_100 --count 100 --pdf-cache-dir artifacts_fulltext_pdf_cache --sleep-seconds 0
python src/build_semble_corpus.py --artifacts-dir artifacts_fulltext_paperlib_100 --out-dir artifacts_fulltext_paperlib_100/semble_corpus
python src/export_pageindex_structures.py --artifacts-dir artifacts_fulltext_paperlib_100
```

Repeat with `200` for PaperLib-200. `library/paperlib_*/source_manifest.jsonl` lists the SHA-256 of every PDF that
was used, so a changed download can be detected.

**Run the methods** (writes `retrieval_summary.csv`, `retrieval_metrics.csv` and `retrieved_contexts.jsonl`):

```bash
# hybrid baseline and the structured method before clause/role parsing
python src/eval_retrieval.py --questions data/fullpdf_paperlib_100_qa_v1_questions.jsonl --artifacts-dir artifacts_fulltext_paperlib_100 --methods hybrid,semble_clause_guard,research_graph_structured_rag --top-k 20 --out-dir results_fullpdf_paperlib_100_qa_v1_topk20
# fixed guard and Structured RAG with section roles
python src/eval_retrieval.py --questions data/fullpdf_paperlib_100_qa_v1_questions.jsonl --artifacts-dir artifacts_fulltext_paperlib_100 --methods semble_clause_guard,research_graph_structured_rag --top-k 20 --out-dir results_fullpdf_paperlib_100_qa_v1_sectionrole_topk20
# full method: Structured RAG + deeper role read
python -m src.eval_retrieval --questions data/fullpdf_paperlib_100_qa_v1_questions.jsonl --artifacts-dir artifacts_fulltext_paperlib_100 --methods research_graph_deeper_role_read --top-k 20 --out-dir results_fullpdf_paperlib_100_qa_v1_deeper_role_xdocfix_topk20
# local PageIndex-style and RAPTOR-style baselines
python src/eval_retrieval.py --questions data/fullpdf_paperlib_100_qa_v1_questions.jsonl --artifacts-dir artifacts_fulltext_paperlib_100 --methods pageindex_tree_b8 --top-k 20 --out-dir results_baselines_pageindex_b8_paperlib_100_topk20
python src/eval_retrieval.py --questions data/fullpdf_paperlib_100_qa_v1_questions.jsonl --artifacts-dir artifacts_fulltext_paperlib_100 --methods raptor_lite --top-k 20 --out-dir results_baselines_raptor_lite_paperlib_100_topk20
```

Replace `100` with `200` for PaperLib-200. Point `repro/paper_numbers.py --root` at the folder that holds the new
result folders to rebuild the tables from your own runs.

**Note on code versions.** The outputs in `runs/` are the original outputs. The ablation runs
(`*_qa_v1_topk20`, `*_qa_v1_sectionrole_topk20`) were produced at earlier stages of development than the full method;
rerunning them with this final code can give slightly different numbers for those rows.

## 3. Evidence selection and the answer-level study

The source-span evidence selection uses `src/evidence_picker_v1.py`, `src/apply_deterministic_citations.py` and
`src/verify_source_span_quotes.py`; the answer-level study (answer writer, claim guard and three judges) uses
`src/eval_structured_answer_generation.py` and `src/run_multi_model_audit.py` and needs API keys in
`src/local_provider_config.py` or the environment. Their summary outputs used in the paper are in `runs/`.

## Labels and limits

The evidence labels are silver labels produced by rules from PDF body sections, not human annotations, and the
method was developed on these same questions. See the Limitations section of the paper.
