from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from .eval_retrieval import read_jsonl
    from .retrievers.organized_litsearch import OrganizedLitSearchLinearCascadeRetriever
except ImportError:  # pragma: no cover
    from eval_retrieval import read_jsonl
    from retrievers.organized_litsearch import OrganizedLitSearchLinearCascadeRetriever


def labels_for_question(question_row: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for group in question_row.get("evidence_groups") or []:
        if isinstance(group, dict) and group.get("doc_id"):
            labels.add(str(group["doc_id"]))
    for doc_id in question_row.get("gold_doc_ids") or []:
        labels.add(str(doc_id))
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight LitSearch topN-to-topK linear reranker.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-pool", type=int, default=100)
    parser.add_argument("--dense-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dense_model:
        import os

        os.environ["RAG_ORGANIZED_DENSE_MODEL"] = args.dense_model

    questions = read_jsonl(args.questions)
    retriever = OrganizedLitSearchLinearCascadeRetriever(args.artifacts_dir)
    feature_names = list(retriever.feature_names)
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    positives_by_query = 0
    candidate_hits = 0
    started = time.perf_counter()

    for index, question_row in enumerate(questions, start=1):
        gold_doc_ids = labels_for_question(question_row)
        if not gold_doc_ids:
            continue
        feature_rows = retriever.candidate_features(str(question_row.get("question") or ""), args.candidate_pool)
        query_has_positive = False
        for row in feature_rows:
            features = row.get("features") or {}
            x_rows.append([float(features.get(name) or 0.0) for name in feature_names])
            label = 1 if str(row.get("doc_id") or "") in gold_doc_ids else 0
            y_rows.append(label)
            query_has_positive = query_has_positive or bool(label)
        if query_has_positive:
            candidate_hits += 1
        positives_by_query += 1
        if index % 100 == 0:
            print(f"featurized {index}/{len(questions)} questions", file=sys.stderr)

    x = np.asarray(x_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.int32)
    if x.size == 0 or y.sum() == 0:
        raise RuntimeError("No positive training examples found in candidate pool.")

    model = LogisticRegression(
        C=1.0 / max(args.alpha, 1e-6),
        class_weight="balanced",
        max_iter=args.max_iter,
        solver="liblinear",
        random_state=17,
    )
    model.fit(x, y)
    scores = model.decision_function(x)
    auc = float(roc_auc_score(y, scores)) if len(set(y.tolist())) > 1 else 0.0
    ap = float(average_precision_score(y, scores))
    weights = {
        name: float(value)
        for name, value in zip(feature_names, model.coef_[0].tolist())
    }
    payload = {
        "model_type": "logistic_regression_linear_reranker",
        "script": "src/train_litsearch_linear_reranker.py",
        "questions": str(args.questions),
        "artifacts_dir": str(args.artifacts_dir),
        "candidate_pool": int(args.candidate_pool),
        "dense_model": args.dense_model,
        "alpha": float(args.alpha),
        "feature_names": feature_names,
        "weights": weights,
        "intercept": float(model.intercept_[0]),
        "training_examples": int(len(y_rows)),
        "positive_examples": int(y.sum()),
        "questions_with_gold_in_candidate_pool": int(candidate_hits),
        "questions_with_gold_labels": int(positives_by_query),
        "candidate_pool_recall": candidate_hits / max(1, positives_by_query),
        "train_auc": auc,
        "train_average_precision": ap,
        "train_seconds": round(time.perf_counter() - started, 3),
        "uses_gold_labels_on_dev": True,
        "uses_gold_labels_at_query_time": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
