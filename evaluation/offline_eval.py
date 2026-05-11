from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
RESULTS_DIR = Path(__file__).parent / "eval_results"
GOLDEN_DATASET = Path(__file__).parent / "golden_dataset.json"


async def run_evaluation(output_tag: str | None = None) -> dict:
    """Run offline evaluation against the golden dataset using RAGAS-style metrics."""
    from app.models import QueryRequest
    from app.services.rag_pipeline import RAGPipeline
    from openai import AsyncOpenAI
    from app.config import get_settings

    settings = get_settings()
    pipeline = RAGPipeline()
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    with open(GOLDEN_DATASET) as f:
        dataset: list[dict] = json.load(f)

    results = []
    for item in dataset:
        req = QueryRequest(query=item["query"])
        try:
            response = await pipeline.run(req)
            faithfulness = await _score_faithfulness(
                client, item["query"], response.answer,
                [d.content for d in response.sources]
            )
            relevancy = await _score_relevancy(client, item["query"], response.answer)
            results.append({
                "id": item["id"],
                "query": item["query"],
                "expected": item["expected_answer"],
                "generated": response.answer,
                "faithfulness": faithfulness,
                "answer_relevancy": relevancy,
                "latency_ms": response.latency_ms,
                "cached": response.cached,
                "retrieval_source": response.retrieval_source.value,
            })
            logger.info("Evaluated %s: faithfulness=%.2f relevancy=%.2f", item["id"], faithfulness, relevancy)
        except Exception as exc:
            logger.error("Failed to evaluate %s: %s", item["id"], exc)
            results.append({"id": item["id"], "error": str(exc)})

    summary = {
        "tag": output_tag or "manual",
        "timestamp": datetime.utcnow().isoformat(),
        "git_sha": os.getenv("GIT_SHA", "unknown"),
        "total": len(results),
        "avg_faithfulness": _avg(results, "faithfulness"),
        "avg_relevancy": _avg(results, "answer_relevancy"),
        "avg_latency_ms": _avg(results, "latency_ms"),
        "results": results,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Evaluation complete → %s", out_path)
    return summary


async def _score_faithfulness(client, query: str, answer: str, contexts: list[str]) -> float:
    context_text = "\n".join(contexts[:3])
    prompt = (
        f"Given the context:\n{context_text}\n\n"
        f"Is the following answer faithful to the context? "
        f"Answer with a score from 0.0 to 1.0 only.\n\nAnswer: {answer}"
    )
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8,
        temperature=0.0,
    )
    try:
        return float(resp.choices[0].message.content.strip())
    except ValueError:
        return 0.5


async def _score_relevancy(client, query: str, answer: str) -> float:
    prompt = (
        f"How relevant is the following answer to the query?\n"
        f"Query: {query}\nAnswer: {answer}\n\n"
        "Return a score from 0.0 to 1.0 only."
    )
    resp = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8,
        temperature=0.0,
    )
    try:
        return float(resp.choices[0].message.content.strip())
    except ValueError:
        return 0.5


def _avg(results: list[dict], key: str) -> float:
    vals = [r[key] for r in results if key in r and isinstance(r[key], (int, float))]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


if __name__ == "__main__":
    asyncio.run(run_evaluation())
