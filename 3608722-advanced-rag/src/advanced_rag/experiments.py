"""Shared benchmark orchestration for the executed notebook."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import pandas as pd

from .evaluation import METRICS, retrieval_metrics, retrieval_row, generation_row, aggregate
from .pipeline import AdvancedRAGPipeline, PipelineConfig
from .retrievers import HybridRetriever, reciprocal_rank_fusion
from .llm import PROVIDERS

WEIGHTS = (1.0, .7, .5, .3, 0.0)
DEPTHS = (3, 5, 10, 20)
RETRIEVAL_COLUMNS = [*METRICS, "retrieval_ms", "rerank_ms", "context_ms", "retrieval_input_tokens", "retrieval_output_tokens", "retrieval_usd"]
GENERATION_COLUMNS = ["faithfulness", "correctness", "generation_ms", "total_ms", "input_tokens", "output_tokens", "usd", "judge_input_tokens", "judge_output_tokens", "judge_usd", "judge_ms"]


def elapsed_search(retriever, question, k):
    start = perf_counter()
    ranked = retriever.retrieve(question, k)
    return ranked, (perf_counter() - start) * 1000


def sweep(qa, dense_models, bm25):
    """Run actual component searches once per model, depth and question; reuse in weighted fusions."""
    rows, details = [], {}
    for model, dense in dense_models.items():
        dense.retrieve(qa[0]["question"], 5)
        for depth in DEPTHS:
            dense_hits = [elapsed_search(dense, q["question"], depth) for q in qa]
            bm_hits = [elapsed_search(bm25, q["question"], depth) for q in qa]
            for weight in WEIGHTS:
                records, frequency, overlaps, ranks = [], Counter(), [], {}
                for q, (d, dt), (b, bt) in zip(qa, dense_hits, bm_hits):
                    start = perf_counter()
                    ranked = reciprocal_rank_fusion([d, b], [weight, 1-weight])[:5]
                    fusion_ms = (perf_counter()-start)*1000
                    latency = (dt if weight else 0) + (bt if weight < 1 else 0) + fusion_ms
                    ids = [c.section_id for c in ranked]
                    records.append({"query_type": q["query_type"], **retrieval_metrics(ids, q["relevant_section_ids"]), "retrieval_ms": latency})
                    frequency.update({c.doc_id for c in ranked})
                    left, right = {c.id for c in d}, {c.id for c in b}
                    overlaps.append(len(left & right) / len(left | right))
                    ranks[q["id"]] = ids
                key = (model, depth, weight)
                rows.append({"encoder": model, "k": depth, "w_dense": weight, "w_bm25": round(1-weight, 1),
                             **aggregate(records, [*METRICS, "retrieval_ms"]),
                             "jaccard": sum(overlaps)/len(overlaps),
                             "most_frequent_docs": ", ".join(f"{doc}:{n}" for doc, n in frequency.most_common(3))})
                details[key] = {"frequency": dict(frequency), "rankings": ranks,
                                "by_type": pd.DataFrame(records).groupby("query_type")[list(METRICS)].mean()}
    return pd.DataFrame(rows), details


def select_best(grid, hybrid=True):
    candidates = grid[grid.w_dense.between(.01, .99)] if hybrid else grid
    return candidates.sort_values(["NDCG@5", "Recall@5", "MRR@5", "retrieval_ms"],
                                  ascending=[False, False, False, True]).iloc[0]


def make_hybrid(row, models, bm25):
    return HybridRetriever(models[row.encoder], bm25, (row.w_dense, row.w_bm25), int(row.k), int(row.k))


def get_pipeline(retriever, dense, llm, parents, reranker=None, transform="none", parent=False, compress=False):
    return AdvancedRAGPipeline(retriever, dense, llm, PipelineConfig(transform=transform, parent=parent, compress=compress),
                               reranker=reranker, parents=parents)


def benchmark_retrieval(name, pipeline, qa):
    results = {}
    rows = []
    for question in qa:
        result = pipeline.retrieve(question["question"])
        results[question["id"]] = result
        rows.append({"provider": pipeline.llm.provider, "model": pipeline.llm.model,
                     "pipeline": name, **retrieval_row(question, result)})
    return pd.DataFrame(rows), results


def benchmark_generation(name, pipeline, subset, results, judge, workers=10):
    def evaluate(question):
        result = results[question["id"]]
        retrieval_input, retrieval_output, retrieval_usd = result.input_tokens, result.output_tokens, result.usd
        result = pipeline.generate(result)
        return {"provider": pipeline.llm.provider, "model": pipeline.llm.model, "pipeline": name,
                "judge_provider": judge.provider, "judge_model": judge.model,
                "answer_input_tokens": result.input_tokens - retrieval_input,
                "answer_output_tokens": result.output_tokens - retrieval_output,
                "answer_usd": result.usd - retrieval_usd,
                **generation_row(question, result, judge)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(pool.map(evaluate, subset))


def benchmark(name, pipeline, qa, subset, judge):
    retrieval, results = benchmark_retrieval(name, pipeline, qa)
    generation = benchmark_generation(name, pipeline, subset, results, judge)
    print(f"{pipeline.llm.provider}/{name}: {len(retrieval)} retrieval, {len(generation)} generation/judge; "
          f"shared USD {pipeline.llm.ledger.cost:.6f}", flush=True)
    return retrieval, generation, results


def summary(retrieval, generation):
    keys = ["provider", "pipeline"]
    retr = pd.concat(retrieval).groupby(keys, sort=False)[RETRIEVAL_COLUMNS].mean()
    gen = pd.concat(generation).groupby(keys, sort=False)[GENERATION_COLUMNS].mean()
    return retr.join(gen)


def by_type(retrieval):
    return pd.concat(retrieval).groupby(["provider", "pipeline", "query_type"], sort=False)[list(METRICS)].mean()


def projected_cost(question_count, retrieval_count):
    """Estimate from v1's observed token volumes, with 25% headroom for model differences."""
    # 165 answers, 330 retrievals (60 transformations), 165 judge assessments.
    answer_input, answer_output = 105252, 15310.5
    transform_input, transform_output = 4184, 6599
    judge_input, judge_output = 154581, 19184
    total = 0.0
    for _, _, _, pricing in PROVIDERS.values():
        total += pricing.cost(answer_input * question_count / 15 + transform_input * retrieval_count / 30,
                              answer_output * question_count / 15 + transform_output * retrieval_count / 30)
    total += 2 * PROVIDERS["openai"][3].cost(judge_input * question_count / 15, judge_output * question_count / 15)
    return total * 1.25 + 0.001  # Dialogue allowance.


def examples(qa, results, generation, names, count=4):
    """Select questions with largest observed differences in actual chunk order."""
    questions = {q["id"]: q for q in qa}
    answered = set(generation[0].id)
    candidates = []
    for qid in answered:
        sequences = [[c.id for c in results[name][qid].ranked] for name in names]
        changes = sum(a != b for seq in sequences[1:] for a, b in zip(sequences[0], seq))
        candidates.append((changes, qid))
    rows = []
    for _, qid in sorted(candidates, reverse=True)[:count]:
        for name in names:
            result = results[name][qid]
            rows.append({"id": qid, "question": questions[qid]["question"], "pipeline": name,
                         "order": " → ".join(c.id for c in result.ranked),
                         "answer": result.answer,
                         "citations": "; ".join(result.citations)})
    return pd.DataFrame(rows)


def make_pipelines(qa, models, bm25, rerankers, llm, parents, grid):
    best = select_best(grid)
    hybrid = make_hybrid(best, models, bm25)
    dense = models[best.encoder]
    warm_candidates = hybrid.retrieve(qa[0]["question"], 20)
    for reranker in rerankers.values():
        reranker.rerank(qa[0]["question"], warm_candidates, 5)
    dense_best = select_best(grid[grid.w_dense == 1], hybrid=False)
    other = select_best(grid[grid.encoder != best.encoder])
    other_weights = grid[(grid.encoder == best.encoder) & (grid.k == 5) & (grid.w_dense == .7)].iloc[0]
    other_k = grid[(grid.encoder == best.encoder) & (grid.w_dense == best.w_dense) &
                   (grid.k == (20 if best.k == 3 else 3))].iloc[0]
    pipelines = {
        "Dense": get_pipeline(models[dense_best.encoder], models[dense_best.encoder], llm, parents),
        "Hybrid": get_pipeline(hybrid, dense, llm, parents),
        "mMARCO": get_pipeline(hybrid, dense, llm, parents, reranker=rerankers["mMARCO"]),
        "MS MARCO": get_pipeline(hybrid, dense, llm, parents, reranker=rerankers["MS MARCO"]),
        "Multi-Query": get_pipeline(hybrid, dense, llm, parents, transform="multi"),
        "HyDE": get_pipeline(dense, dense, llm, parents, transform="hyde"),
        "Parent + Compression": get_pipeline(hybrid, dense, llm, parents, parent=True, compress=True),
        "BM25": get_pipeline(bm25, dense, llm, parents),
        "Hybrid (weights=[0.7, 0.3])": get_pipeline(make_hybrid(other_weights, models, bm25), dense, llm, parents),
        "Hybrid (other encoder)": get_pipeline(make_hybrid(other, models, bm25), models[other.encoder], llm, parents),
        f"Hybrid (k={int(other_k.k)})": get_pipeline(make_hybrid(other_k, models, bm25), dense, llm, parents),
    }
    return pipelines


def run_benchmarks(qa, subset, models, bm25, rerankers, generators, judge, parents, grid):
    pipelines, retrieval, generation, results = {}, {}, {}, {}
    for provider, llm in generators.items():
        pipelines[provider] = make_pipelines(qa, models, bm25, rerankers, llm, parents, grid)
        for name, pipeline in pipelines[provider].items():
            key = (provider, name)
            retrieval[key], generation[key], results[key] = benchmark(name, pipeline, qa, subset, judge)
    rerank_summary = summary(list(retrieval.values()), list(generation.values()))
    candidates = rerank_summary.loc["openai"].loc[["mMARCO", "MS MARCO"]]
    winning_reranker = candidates.sort_values(["NDCG@5", "Recall@5"], ascending=False).index[0]
    return pipelines, retrieval, generation, results, winning_reranker
