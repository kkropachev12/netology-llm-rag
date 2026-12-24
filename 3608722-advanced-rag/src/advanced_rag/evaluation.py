"""Section-level exact retrieval metrics and a fixed LLM judge rubric."""
import json
from math import log2
from statistics import mean
from time import perf_counter

from .corpus import format_context

METRICS = ("Hit@5", "Recall@5", "MRR@5", "NDCG@5")


def retrieval_metrics(ranking: list[str], relevant: list[str], k=5) -> dict:
    relevant = set(relevant)
    seen = set()
    gains = []
    for sid in ranking[:k]:
        gains.append(int(sid in relevant and sid not in seen))
        seen.add(sid)
    dcg = sum(gain / log2(i + 2) for i, gain in enumerate(gains))
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        f"Hit@{k}": float(any(gains)),
        f"Recall@{k}": sum(gains) / len(relevant) if relevant else 0.0,
        f"MRR@{k}": 1 / (gains.index(1) + 1) if any(gains) else 0.0,
        f"NDCG@{k}": dcg / ideal if ideal else 0.0,
    }


def stratified_subset(qa: list[dict], per_type=5) -> list[dict]:
    return [row for kind in ("lexical", "semantic", "complex")
            for row in [q for q in qa if q["query_type"] == kind][::2][:per_type]]


def retrieval_row(qa, result):
    return {
        "id": qa["id"], "query_type": qa["query_type"],
        **retrieval_metrics([c.section_id for c in result.ranked], qa["relevant_section_ids"]),
        "retrieval_ms": result.retrieval_ms, "rerank_ms": result.rerank_ms,
        "context_ms": result.context_ms,
        "retrieval_input_tokens": result.input_tokens, "retrieval_output_tokens": result.output_tokens,
        "retrieval_usd": result.usd,
    }


def judge(llm, qa, result):
    start = perf_counter()
    completion = llm.complete(
        "Score candidate_answer independently 1–5. "
        "Faithfulness: retrieved_context ONLY; ignore reference_answer and completeness. "
        "First check whether the context contains the requested information. If it does not and the candidate "
        "explicitly says the information is missing without adding unsupported facts, assign faithfulness 5. "
        "A justified refusal requires no supporting quotation. Otherwise 5=all claims entailed by context, "
        "3=partial support, 1=main claim unsupported. Silence in context is lack of support, not evidence of truth. "
        "Unsupported claims lower faithfulness even if reference_answer confirms them. "
        "Answer Correctness: reference_answer ONLY; ignore retrieved_context. "
        "5=all required facts accurate/present (equivalent wording is valid), 3=partial, 1=wrong/refusal. "
        "Missing facts or refusal lower correctness even if faithfulness is high. "
        "For example, if the reference says Paris and the context is silent about France, a refusal earns "
        "faithfulness 5 and correctness 1; answering Paris earns faithfulness 1 and correctness 5. "
        "2/4=intermediate. Return a JSON object: first a brief string field reason separately explaining both "
        "scores, then integer fields faithfulness and correctness.",
        json.dumps({"question": qa["question"], "reference_answer": qa["reference_answer"],
                    "candidate_answer": result.answer, "retrieved_context": format_context(result.context)},
                   ensure_ascii=False, separators=(",", ":")),
        max_tokens=512, json_mode=True,
    )
    scores = json.loads(completion.text)
    for name in ("faithfulness", "correctness"):
        if type(scores[name]) is not int or not 1 <= scores[name] <= 5:
            raise ValueError(f"Invalid judge score: {name}")
    return {**scores, "judge_input_tokens": completion.input_tokens,
            "judge_output_tokens": completion.output_tokens, "judge_usd": completion.usd,
            "judge_ms": (perf_counter()-start)*1000}


def generation_row(qa, result, llm):
    assessment = judge(llm, qa, result)
    return {
        "id": qa["id"], "query_type": qa["query_type"], **assessment,
        "generation_ms": result.generation_ms, "total_ms": result.total_ms,
        "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
        "usd": result.usd,
        "answer": result.answer, "citations": result.citations,
    }


def aggregate(rows: list[dict], columns: list[str]) -> dict:
    return {col: mean(row[col] for row in rows) for col in columns}
