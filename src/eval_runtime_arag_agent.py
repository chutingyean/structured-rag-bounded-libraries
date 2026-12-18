from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import string
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib import request

import pandas as pd

try:
    import local_provider_config as local_config
except ImportError:  # pragma: no cover
    local_config = None

try:
    from .chunking import normalize_ws, tokenize
    from .retrievers.common import BM25Index, TfidfIndex, load_artifacts, make_chunk_map
except ImportError:  # pragma: no cover
    from chunking import normalize_ws, tokenize
    from retrievers.common import BM25Index, TfidfIndex, load_artifacts, make_chunk_map


SYSTEM_PROMPT = """You are an A-RAG-style question-answering agent.

You have access to a document corpus through tools:
- keyword_search: exact keyword matching. Use it for names, dates, numbers, titles, and entities.
- semantic_search: meaning-based search. Use it when exact wording is unclear.
- read_chunk: read the full content of promising chunks before answering.

Work iteratively: search -> read -> evaluate -> search/read more if needed -> answer.

Rules:
- Do not answer from search snippets alone if you can read the chunk.
- For multi-hop questions, decompose the question and gather evidence for every hop.
- Give a concise final answer.
- Use only retrieved document evidence. If the evidence is insufficient, say "Insufficient evidence".
"""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "keyword_search",
            "description": (
                "Search chunks using exact keyword matching. Use short specific keywords "
                "such as entity names, dates, places, film titles, or relation labels. "
                "Returns chunk IDs and short snippets. Read promising chunks before answering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Short keywords or entity phrases.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to return. Default 5, max 10.",
                        "default": 5,
                    },
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Search chunks by semantic similarity using a local sentence-level TF-IDF index. "
                "Use this for conceptual or paraphrased clues. Returns chunk IDs and matched snippets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to return. Default 5, max 10.",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_chunk",
            "description": "Read full chunk text by chunk IDs. Use this before final answering.",
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Chunk IDs to read. Keep this list short.",
                    }
                },
                "required": ["chunk_ids"],
            },
        },
    },
]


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


def config_value(name: str) -> str | None:
    if local_config is None:
        return None
    value = getattr(local_config, name, None)
    return str(value) if value else None


class RuntimeARAGAgent:
    def __init__(
        self,
        artifacts_dir: Path,
        model: str,
        base_url: str,
        api_key: str,
        max_loops: int = 8,
        max_read_ids_per_call: int = 5,
    ):
        self.artifacts_dir = artifacts_dir
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_loops = max(1, int(max_loops))
        self.max_read_ids_per_call = max(1, int(max_read_ids_per_call))
        self.documents, self.sections, self.chunks = load_artifacts(artifacts_dir)
        self.chunk_map = make_chunk_map(self.chunks)
        self.ids = [str(item) for item in self.chunks["chunk_id"].tolist()]
        self.texts = self.chunks["text"].fillna("").astype(str).tolist()
        self.bm25 = BM25Index(self.ids, self.texts)
        self.tfidf = TfidfIndex(self.ids, self.texts)
        self.sentences, self.sentence_to_chunk = self._build_sentence_index()
        self.sentence_tfidf = TfidfIndex([str(i) for i in range(len(self.sentences))], self.sentences)
        self.corpus_hash = sha256_text(
            json.dumps(
                {
                    "artifacts_dir": str(artifacts_dir),
                    "chunk_count": len(self.ids),
                    "ids_head": self.ids[:10],
                },
                sort_keys=True,
            )
        )

    def run(self, question: str, gold_answer: Any = None) -> dict[str, Any]:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        read_ids: list[str] = []
        searched_ids: set[str] = set()
        retrieval_logs: list[dict[str, Any]] = []
        trajectory: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        provider_latency_ms = 0
        final_answer = ""
        error: str | None = None

        for loop in range(1, self.max_loops + 1):
            try:
                response, latency_ms = self._chat(messages, tools=TOOL_SCHEMAS)
            except Exception as exc:  # pragma: no cover - provider variability
                error = f"provider_error:{type(exc).__name__}:{exc}"
                break
            provider_latency_ms += latency_ms
            usage = response.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            message = response["choices"][0]["message"]
            messages.append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                final_answer = str(message.get("content") or "")
                break

            for tool_call in tool_calls:
                tool_name = tool_call.get("function", {}).get("name")
                raw_args = tool_call.get("function", {}).get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
                tool_result, tool_log = self._execute_tool(tool_name, args, read_ids, searched_ids)
                retrieval_logs.append(tool_log)
                trajectory.append(
                    {
                        "loop": loop,
                        "tool_name": tool_name,
                        "arguments": args,
                        "tool_result_preview": tool_result[:1000],
                        **tool_log,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.get("id"),
                        "content": tool_result,
                    }
                )

        if not final_answer:
            force_prompt = (
                "Provide the final concise answer now using only the retrieved evidence. "
                "Do not call tools."
            )
            messages.append({"role": "user", "content": force_prompt})
            try:
                response, latency_ms = self._chat(messages, tools=None)
                provider_latency_ms += latency_ms
                usage = response.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                final_answer = str(response["choices"][0]["message"].get("content") or "")
            except Exception as exc:  # pragma: no cover
                error = error or f"force_answer_error:{type(exc).__name__}:{exc}"
                final_answer = ""

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        retrieved_tokens = sum(int(log.get("retrieved_tokens") or 0) for log in retrieval_logs)
        return {
            "pred_answer": final_answer,
            "gold_answer": gold_answer,
            "contain_accuracy": contain_match(final_answer, gold_answer),
            "loops": max((item.get("loop") or 0 for item in trajectory), default=1),
            "tool_calls": len(trajectory),
            "retrieved_tokens": retrieved_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": elapsed_ms,
            "provider_latency_ms": provider_latency_ms,
            "chunks_read_count": len(read_ids),
            "chunks_read_ids": read_ids,
            "searched_chunk_count": len(searched_ids),
            "retrieval_logs": retrieval_logs,
            "trajectory": trajectory,
            "error": error,
            "model": self.model,
        }

    def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> tuple[dict[str, Any], int]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 512,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        req = request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        started = time.perf_counter()
        with request.urlopen(req, timeout=300) as resp:
            response = json.loads(resp.read().decode("utf-8"))
        return response, int((time.perf_counter() - started) * 1000)

    def _execute_tool(
        self,
        tool_name: str | None,
        args: dict[str, Any],
        read_ids: list[str],
        searched_ids: set[str],
    ) -> tuple[str, dict[str, Any]]:
        if tool_name == "keyword_search":
            keywords = args.get("keywords") or []
            if isinstance(keywords, str):
                keywords = [keywords]
            top_k = clamp_int(args.get("top_k"), default=5, minimum=1, maximum=10)
            return self.keyword_search([str(item) for item in keywords if str(item).strip()], top_k, searched_ids)
        if tool_name == "semantic_search":
            query = str(args.get("query") or "")
            top_k = clamp_int(args.get("top_k"), default=5, minimum=1, maximum=10)
            return self.semantic_search(query, top_k, searched_ids)
        if tool_name == "read_chunk":
            chunk_ids = args.get("chunk_ids")
            if isinstance(chunk_ids, str):
                chunk_ids = [chunk_ids]
            if not isinstance(chunk_ids, list):
                chunk_ids = []
            return self.read_chunk([str(item) for item in chunk_ids], read_ids)
        return json.dumps({"error": "unknown_tool", "tool": tool_name}), {
            "tool_name": str(tool_name),
            "retrieved_tokens": 0,
            "error": "unknown_tool",
        }

    def keyword_search(self, keywords: list[str], top_k: int, searched_ids: set[str]) -> tuple[str, dict[str, Any]]:
        keywords = [kw.strip() for kw in keywords if kw.strip()][:8]
        scored: list[tuple[str, int, list[str]]] = []
        if not keywords:
            return "No keywords provided.", {"tool_name": "keyword_search", "retrieved_tokens": 0, "chunks_found": 0}
        for chunk_id, text in zip(self.ids, self.texts):
            lowered = text.lower()
            matched = [kw for kw in keywords if kw.lower() in lowered]
            if not matched:
                continue
            score = sum(lowered.count(kw.lower()) * len(kw) for kw in matched)
            snippets = matching_sentences(text, matched, limit=4)
            scored.append((chunk_id, score, snippets))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[:top_k]
        searched_ids.update(chunk_id for chunk_id, _score, _snippets in top)
        parts = [
            f"Chunk ID: {chunk_id}\nMatched: ... {' ... '.join(snippets[:4])} ..."
            for chunk_id, _score, snippets in top
        ]
        result = "\n\n".join(parts) if parts else f"No results found for keywords: {keywords}"
        return result, {
            "tool_name": "keyword_search",
            "retrieved_tokens": len(tokenize(result)),
            "chunks_found": len(top),
            "chunk_ids": [chunk_id for chunk_id, _score, _snippets in top],
            "keywords": keywords,
        }

    def semantic_search(self, query: str, top_k: int, searched_ids: set[str]) -> tuple[str, dict[str, Any]]:
        if not query.strip():
            return "No query provided.", {"tool_name": "semantic_search", "retrieved_tokens": 0, "chunks_found": 0}
        sent_hits = self.sentence_tfidf.search(query, max(top_k * 4, 20))
        by_chunk: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for sent_id, score in sent_hits:
            idx = int(sent_id)
            chunk_id = self.sentence_to_chunk[idx]
            by_chunk[chunk_id].append((score, self.sentences[idx]))
        ranked: list[tuple[str, float, list[str]]] = []
        for chunk_id, sents in by_chunk.items():
            sents.sort(key=lambda item: item[0], reverse=True)
            ranked.append((chunk_id, sents[0][0], [sent for _score, sent in sents[:4]]))
        if len(ranked) < top_k:
            for chunk_id, score in self.tfidf.search(query, top_k * 2):
                if chunk_id not in by_chunk:
                    ranked.append((chunk_id, score, best_sentences(self.chunk_map[chunk_id].get("text") or "", query)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        top = ranked[:top_k]
        searched_ids.update(chunk_id for chunk_id, _score, _snippets in top)
        parts = [
            f"Chunk ID: {chunk_id} (score={score:.3f})\nMatched: ... {' ... '.join(snippets[:4])} ..."
            for chunk_id, score, snippets in top
        ]
        result = "\n\n".join(parts) if parts else f"No results for: {query}"
        return result, {
            "tool_name": "semantic_search",
            "retrieved_tokens": len(tokenize(result)),
            "chunks_found": len(top),
            "chunk_ids": [chunk_id for chunk_id, _score, _snippets in top],
            "query": query,
        }

    def read_chunk(self, chunk_ids: list[str], read_ids: list[str]) -> tuple[str, dict[str, Any]]:
        chunk_ids = [chunk_id for chunk_id in chunk_ids if chunk_id in self.chunk_map]
        chunk_ids = chunk_ids[: self.max_read_ids_per_call]
        parts: list[str] = []
        new_ids: list[str] = []
        tokens = 0
        for chunk_id in chunk_ids:
            if chunk_id in read_ids:
                parts.append(f"[Chunk {chunk_id}] already read.")
                continue
            text = str(self.chunk_map[chunk_id].get("text") or "")
            read_ids.append(chunk_id)
            new_ids.append(chunk_id)
            tokens += len(tokenize(text))
            parts.append(f"[Chunk {chunk_id}]\n{text}")
        result = "\n\n".join(parts) if parts else "No valid chunk IDs provided."
        return result, {
            "tool_name": "read_chunk",
            "retrieved_tokens": tokens,
            "new_chunks_count": len(new_ids),
            "chunk_ids": chunk_ids,
            "new_chunk_ids": new_ids,
        }

    def _build_sentence_index(self) -> tuple[list[str], list[str]]:
        sentences: list[str] = []
        sentence_to_chunk: list[str] = []
        for chunk_id, text in zip(self.ids, self.texts):
            for sentence in split_sentences(text):
                sentences.append(sentence)
                sentence_to_chunk.append(chunk_id)
        if not sentences:
            return self.texts, self.ids
        return sentences, sentence_to_chunk


def split_sentences(text: str) -> list[str]:
    return [
        normalize_ws(sentence)
        for sentence in re.split(r"[.!?\n]+", text or "")
        if len(normalize_ws(sentence)) > 12
    ]


def matching_sentences(text: str, keywords: list[str], limit: int = 4) -> list[str]:
    lowered_keywords = [kw.lower() for kw in keywords]
    matches = [
        sentence
        for sentence in split_sentences(text)
        if any(kw in sentence.lower() for kw in lowered_keywords)
    ]
    if matches:
        return matches[:limit]
    return split_sentences(text)[:limit]


def best_sentences(text: str, query: str, limit: int = 4) -> list[str]:
    q_terms = {term for term in tokenize(query) if len(term) >= 4}
    scored: list[tuple[int, str]] = []
    for sentence in split_sentences(text):
        score = len(q_terms & set(tokenize(sentence)))
        scored.append((score, sentence))
    scored.sort(key=lambda item: (-item[0], len(item[1])))
    return [sentence for _score, sentence in scored[:limit]]


def normalize_answer(text: Any) -> str:
    text = "" if text is None else str(text)

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def contain_match(pred_answer: str, gold_answer: Any) -> int:
    pred = normalize_answer(pred_answer)
    golds = gold_answer if isinstance(gold_answer, list) else [gold_answer]
    for gold in golds:
        normalized_gold = normalize_answer(gold)
        if normalized_gold and normalized_gold in pred:
            return 1
    return 0


def clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(parsed, minimum), maximum)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def cache_key(agent: RuntimeARAGAgent, question: str, gold_answer: Any) -> str:
    return sha256_text(
        json.dumps(
            {
                "question": question,
                "gold_answer": gold_answer,
                "model": agent.model,
                "corpus_hash": agent.corpus_hash,
                "max_loops": agent.max_loops,
                "max_read_ids_per_call": agent.max_read_ids_per_call,
                "system_prompt_hash": sha256_text(SYSTEM_PROMPT),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if not count:
        return {
            "questions": 0,
            "contain_accuracy": 0.0,
        }
    return {
        "questions": count,
        "contain_accuracy": sum(int(row.get("contain_accuracy") or 0) for row in rows) / count,
        "avg_loops": sum(float(row.get("loops") or 0) for row in rows) / count,
        "avg_tool_calls": sum(float(row.get("tool_calls") or 0) for row in rows) / count,
        "avg_retrieved_tokens": sum(float(row.get("retrieved_tokens") or 0) for row in rows) / count,
        "avg_prompt_tokens": sum(float(row.get("prompt_tokens") or 0) for row in rows) / count,
        "avg_completion_tokens": sum(float(row.get("completion_tokens") or 0) for row in rows) / count,
        "avg_chunks_read": sum(float(row.get("chunks_read_count") or 0) for row in rows) / count,
        "avg_latency_ms": sum(float(row.get("latency_ms") or 0) for row in rows) / count,
        "avg_provider_latency_ms": sum(float(row.get("provider_latency_ms") or 0) for row in rows) / count,
        "errors": sum(1 for row in rows if row.get("error")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local A-RAG-style runtime tool-use answer agent.")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-loops", type=int, default=8)
    parser.add_argument("--max-read-ids-per-call", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.questions)
    if args.limit is not None:
        rows = rows[: args.limit]
    model = args.model or os.environ.get("RUNTIME_ARAG_MODEL") or config_value("MODEL") or "gpt-4.1-mini"
    base_url = args.base_url or os.environ.get("RUNTIME_ARAG_BASE_URL") or config_value("BASE_URL") or "https://api.openai.com/v1"
    api_key = os.environ.get(args.api_key_env) or config_value("API_KEY") or ""
    if not api_key:
        raise ValueError(f"Missing API key. Set {args.api_key_env} or local_provider_config.API_KEY.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "runtime_arag_cache.json"
    cache = load_cache(cache_path)
    agent = RuntimeARAGAgent(
        artifacts_dir=args.artifacts_dir,
        model=model,
        base_url=base_url,
        api_key=api_key,
        max_loops=args.max_loops,
        max_read_ids_per_call=args.max_read_ids_per_call,
    )

    outputs: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        question = str(row.get("question") or "")
        gold_answer = row.get("answer")
        key = cache_key(agent, question, gold_answer)
        cached = cache.get(key)
        if cached:
            result = dict(cached)
            result["cache_hit"] = True
        else:
            result = agent.run(question, gold_answer=gold_answer)
            cache[key] = result
            save_cache(cache_path, cache)
            result["cache_hit"] = False
        outputs.append(
            {
                "question_id": row.get("id"),
                "question": question,
                "gold_answer": gold_answer,
                **result,
            }
        )
        print(
            json.dumps(
                {
                    "idx": idx,
                    "question_id": row.get("id"),
                    "contain_accuracy": result.get("contain_accuracy"),
                    "loops": result.get("loops"),
                    "tool_calls": result.get("tool_calls"),
                    "retrieved_tokens": result.get("retrieved_tokens"),
                },
                ensure_ascii=False,
            )
        )

    write_jsonl(args.out_dir / "runtime_arag_answers.jsonl", outputs)
    summary = summarize(outputs)
    summary["method"] = "runtime_arag_agent"
    summary["model"] = model
    (args.out_dir / "runtime_arag_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
