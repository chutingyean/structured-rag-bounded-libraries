from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_step(name: str, cmd: list[str], cwd: Path) -> dict[str, float | str]:
    print(f"== {name} ==")
    print(" ".join(cmd))
    started = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, check=True)
    elapsed = time.perf_counter() - started
    print(f"{name} completed in {elapsed:.2f}s")
    return {"step": name, "seconds": elapsed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ingestion v2 as an ordered, cache-aware pipeline.")
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts_ingest_v2"))
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--summary-provider", choices=["deterministic", "gemini", "openai-compatible"], default="deterministic")
    parser.add_argument("--summary-target-words", type=int, default=200)
    parser.add_argument("--summary-max-input-chars", type=int, default=6000)
    parser.add_argument("--summary-sleep-seconds", type=float, default=0.0)
    parser.add_argument("--summary-max-retries", type=int, default=4)
    parser.add_argument("--summary-retry-base-seconds", type=float, default=3.0)
    parser.add_argument("--fallback-on-summary-error", action="store_true")
    parser.add_argument("--embedding-provider", choices=["hashing", "openai-compatible"], default="hashing")
    parser.add_argument("--embedding-dimensions", type=int, default=384)
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-summaries", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--include-prompts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path.cwd()
    py = sys.executable
    db = args.db or args.artifacts_dir / "rag_benchmark.duckdb"
    timings: list[dict[str, float | str]] = []
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_ingest:
        timings.append(
            run_step(
                "ingest",
                [
                    py,
                    "src/ingest.py",
                    "--pdf-dir",
                    str(args.pdf_dir),
                    "--db",
                    str(db),
                    "--artifacts-dir",
                    str(args.artifacts_dir),
                ],
                repo,
            )
        )

    if not args.skip_summaries:
        summary_cmd = [
            py,
            "src/generate_section_summaries.py",
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--db",
            str(db),
            "--provider",
            args.summary_provider,
            "--target-words",
            str(args.summary_target_words),
            "--max-input-chars",
            str(args.summary_max_input_chars),
            "--checkpoint",
            "--resume",
            "--sleep-seconds",
            str(args.summary_sleep_seconds),
            "--max-retries",
            str(args.summary_max_retries),
            "--retry-base-seconds",
            str(args.summary_retry_base_seconds),
        ]
        if args.fallback_on_summary_error:
            summary_cmd.append("--fallback-on-error")
        if args.include_prompts:
            summary_cmd.append("--include-prompts")
        timings.append(run_step("section_summaries", summary_cmd, repo))

    if not args.skip_embeddings:
        embedding_cmd = [
            py,
            "src/generate_summary_embeddings.py",
            "--artifacts-dir",
            str(args.artifacts_dir),
            "--db",
            str(db),
            "--provider",
            args.embedding_provider,
            "--dimensions",
            str(args.embedding_dimensions),
        ]
        timings.append(run_step("summary_embeddings", embedding_cmd, repo))

    payload = {
        "artifacts_dir": str(args.artifacts_dir),
        "db": str(db),
        "timings": timings,
        "total_seconds": sum(float(item["seconds"]) for item in timings),
    }
    timing_path = args.artifacts_dir / "build_timings.json"
    timing_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
