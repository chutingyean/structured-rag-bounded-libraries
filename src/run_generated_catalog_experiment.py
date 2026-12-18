from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None


def redacted(cmd: list[str]) -> str:
    redacted_cmd = []
    skip_next = False
    for part in cmd:
        if skip_next:
            redacted_cmd.append("<redacted>")
            skip_next = False
            continue
        redacted_cmd.append(part)
        if part == "--api-key":
            skip_next = True
    return " ".join(redacted_cmd)


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(redacted(cmd))
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a real-provider concept catalog and run hard50 planner/allocation ablation."
    )
    parser.add_argument("--questions", type=Path, default=Path("data/metadata_navigation_questions.jsonl"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--concept-hints", type=Path, default=Path("artifacts/concept_hints.generated.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_hard50_real_llm_catalog"))
    parser.add_argument("--provider", choices=["openai-compatible", "gemini"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--include-prompts", action="store_true")
    return parser.parse_args()


def apply_local_config(args: argparse.Namespace) -> argparse.Namespace:
    args.provider = args.provider or (
        getattr(local_config, "PROVIDER", None) if local_config is not None else None
    ) or "gemini"
    if local_config is not None:
        args.model = args.model or getattr(local_config, "MODEL", None)
        args.base_url = args.base_url or getattr(local_config, "BASE_URL", None)
        args.api_key = args.api_key or getattr(local_config, "API_KEY", None)
    return args


def main() -> None:
    args = apply_local_config(parse_args())
    repo = Path.cwd()
    py = sys.executable
    if not args.skip_generation:
        child_env = os.environ.copy()
        if args.api_key:
            key_env = args.api_key_env or ("GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY")
            child_env[key_env] = args.api_key
            args.api_key_env = key_env
        generate_cmd = [
            py,
            "src/generate_concept_hints.py",
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--out",
            str(args.concept_hints),
            "--provider",
            args.provider,
        ]
        if args.model:
            generate_cmd.extend(["--model", args.model])
        if args.base_url:
            generate_cmd.extend(["--base-url", args.base_url])
        if args.api_key_env:
            generate_cmd.extend(["--api-key-env", args.api_key_env])
        if args.include_prompts:
            generate_cmd.append("--include-prompts")
        run(generate_cmd, repo, env=child_env)

    run(
        [
            py,
            "src/eval_retrieval.py",
            "--questions",
            str(args.questions),
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--methods",
            "hybrid,tree_routed",
            "--planner-modes",
            "no_query_anchors,oracle_concept_hints",
            "--concept-hints",
            str(args.concept_hints),
            "--allocation-modes",
            "subquery_weight_5",
            "--top-k",
            str(args.top_k),
            "--out-dir",
            str(args.out_dir),
        ],
        repo,
    )
    run(
        [
            py,
            "src/report_results.py",
            "--summary",
            str(args.out_dir / "retrieval_summary.csv"),
            "--metrics",
            str(args.out_dir / "retrieval_metrics.csv"),
            "--out",
            str(args.out_dir / "report.md"),
        ],
        repo,
    )
    run(
        [
            py,
            "src/analyze_failures.py",
            "--metrics",
            str(args.out_dir / "retrieval_metrics.csv"),
            "--details",
            str(args.out_dir / "retrieved_contexts.jsonl"),
            "--baseline",
            "hybrid",
            "--proposed",
            "tree_routed_no_query_anchors_subquery_weight_5",
            "--out",
            str(args.out_dir / "failure_analysis_no_query_anchors_weight5.md"),
        ],
        repo,
    )
    run(
        [
            py,
            "src/analyze_failures.py",
            "--metrics",
            str(args.out_dir / "retrieval_metrics.csv"),
            "--details",
            str(args.out_dir / "retrieved_contexts.jsonl"),
            "--baseline",
            "hybrid",
            "--proposed",
            "tree_routed_oracle_concept_hints_subquery_weight_5",
            "--out",
            str(args.out_dir / "failure_analysis_oracle_weight5.md"),
        ],
        repo,
    )


if __name__ == "__main__":
    main()
