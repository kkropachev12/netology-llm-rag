from contextvars import ContextVar
import json
from math import log2
from pathlib import Path

import numpy as np
import pytest

from advanced_rag.corpus import Chunk, load_sections, chunk_sections, parent_sections, format_context
from advanced_rag.retrievers import DenseRetriever, BM25Retriever, HybridRetriever, reciprocal_rank_fusion, E5, MINILM
from advanced_rag.rerankers import CrossEncoderReranker
from advanced_rag.query_transforms import condense_query, multi_query, hyde, compress_context
from advanced_rag.pipeline import AdvancedRAGPipeline, PipelineConfig
from advanced_rag.evaluation import retrieval_metrics, stratified_subset, judge
from advanced_rag.llm import Completion, ChatClient, BudgetLedger, Pricing

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def chunks():
    return [
        Chunk("a/one/0", "a", "a/one", "a.md", "One", "HNSW граф. Индекс поиска."),
        Chunk("b/two/0", "b", "b/two", "b.md", "Two", "BM25 лексический поиск."),
        Chunk("c/three/0", "c", "c/three", "c.md", "Three", "Контекст генерации."),
    ]


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.asarray([[1., 0.] if "hnsw" in t.lower() or "граф" in t else [0., 1.] for t in texts])


class FakeLLM:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.usage = ContextVar("test_usage", default=(0, 0, 0.0))
        self.calls = []

    def complete(self, system, user, **options):
        self.calls.append((system, user, options))
        before = self.usage.get()
        self.usage.set((before[0] + 10, before[1] + 3, before[2] + 0.0000025))
        return Completion(next(self.responses), 10, 3, 0.0000025)


def test_corpus_provenance():
    sections = load_sections(DATA)
    children = chunk_sections(sections)
    qa = json.loads((DATA / "eval_qa.json").read_text())
    assert len(sections) == len({s.id for s in sections}) == 30
    assert len({s.doc_id for s in sections}) == 10
    assert len(qa) == 30 and len(stratified_subset(qa)) == 15
    assert {q["query_type"] for q in qa} == {"lexical", "semantic", "complex"}
    assert all(len(c.text) <= 500 for c in children)
    assert len({c.id for c in children}) == len(children)
    parents = {s.id: s for s in sections}
    assert all(c.text in parents[c.section_id].text for c in children)
    assert all(set(q["relevant_section_ids"]) <= parents.keys() for q in qa)
    assert all(set(q["relevant_doc_ids"]) == {parents[s].doc_id for s in q["relevant_section_ids"]} for q in qa)
    assert len(parent_sections(children, parents)) == 30


def test_overlap_and_source(chunks):
    from dataclasses import replace
    section = replace(chunks[0], id="a/one", text="0123456789" * 60)
    children = chunk_sections([section])
    assert len(children) == 2
    assert children[0].text[-100:] == children[1].text[:100]
    assert "a.md / one" in format_context(children)
    with pytest.raises(ValueError):
        chunk_sections([section], 100, 100)


def test_bm25(chunks):
    assert BM25Retriever(chunks).retrieve("HNSW граф", 1) == [chunks[0]]
    assert BM25Retriever(chunks).retrieve("BM25", 1) == [chunks[1]]


@pytest.mark.parametrize("model,prefix", [(E5, "passage: "), (MINILM, "")])
def test_dense_qdrant(chunks, model, prefix):
    fake = FakeEncoder()
    dense = DenseRetriever(chunks, model, encoder=fake)
    assert dense.retrieve("HNSW", 1) == [chunks[0]]
    assert fake.calls[0][0][0] == prefix + chunks[0].text
    assert fake.calls[1][0][0] == ("query: " if prefix else "") + "HNSW"
    dense.retrieve("HNSW", 1, document=True)
    assert fake.calls[-1][0][0] == prefix + "HNSW"
    assert fake.calls[0][1]["normalize_embeddings"]


def test_rrf(chunks):
    a, b, c = chunks
    assert reciprocal_rank_fusion([[a, b], [c, b]], [0.5, 0.5])[0] == b
    assert reciprocal_rank_fusion([[a, b], [c, b]], [0, 1]) == [c, b]
    assert reciprocal_rank_fusion([[a, a], [b]], [0.5, 0.5]) == [a, b]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[a]], [0])


def test_hybrid(chunks):
    dense = DenseRetriever(chunks, encoder=FakeEncoder())
    bm = BM25Retriever(chunks)
    assert HybridRetriever(dense, bm, (1, 0)).retrieve("HNSW", 1) == [chunks[0]]
    assert HybridRetriever(dense, bm, (0, 1)).retrieve("BM25", 1) == [chunks[1]]


def test_cross_encoder(chunks):
    class Encoder:
        def predict(self, pairs, **kwargs):
            assert pairs[0] == ("q", chunks[0].text)
            return [0.1, 0.9, 0.2]
    reranker = CrossEncoderReranker("test", encoder=Encoder())
    assert reranker.rerank("q", chunks, 2) == [chunks[1], chunks[2]]
    assert reranker.rerank("q", [], 2) == []


def test_metrics():
    scores = retrieval_metrics(["x", "a", "a", "b", "z"], ["a", "b", "c"])
    assert scores["Hit@5"] == 1
    assert scores["Recall@5"] == pytest.approx(2/3)
    assert scores["MRR@5"] == 0.5
    assert scores["NDCG@5"] == pytest.approx((1/log2(3)+1/log2(5))/(1+1/log2(3)+1/log2(4)))
    assert not any(retrieval_metrics(["x"], ["a"]).values())


def test_transforms():
    llm = FakeLLM("HNSW recall", '{"queries":["граф","поиск","HNSW"]}', "hypothetical")
    assert condense_query(llm, "q", []) == "q"
    assert condense_query(llm, "его точность?", [{"role": "user", "content": "HNSW"}]) == "HNSW recall"
    assert multi_query(llm, "исходный") == ["исходный", "граф", "поиск", "HNSW"]
    assert llm.calls[-1][2]["json_mode"]
    assert hyde(llm, "q") == "hypothetical"


@pytest.mark.parametrize("queries", ["abc", {"a": 1, "b": 2, "c": 3}, ["a", "b", " "], ["a", "b", 3]])
def test_multi_query_rejects_invalid_queries(queries):
    with pytest.raises(ValueError, match="Expected three search queries"):
        multi_query(FakeLLM(json.dumps({"queries": queries})), "q")


def test_multi_query_deduplicates_in_order():
    llm = FakeLLM('{"queries":["b"," q "," b "]}')
    assert multi_query(llm, "q") == ["q", "b"]


def test_compression(chunks):
    dense = DenseRetriever(chunks, encoder=FakeEncoder())
    compressed = compress_context("HNSW", [chunks[0]], dense, sentences_per_chunk=1)
    assert compressed[0].text == "HNSW граф."
    assert compressed[0].citation == chunks[0].citation


def test_pipeline_and_judge(chunks):
    dense = DenseRetriever(chunks, encoder=FakeEncoder())
    llm = FakeLLM("HNSW [a.md / one]", '{"faithfulness":5,"correctness":4,"reason":"ok"}')
    pipeline = AdvancedRAGPipeline(dense, dense, llm, PipelineConfig(top_k=1, parent=True),
                                   parents={c.section_id: c for c in chunks})
    result = pipeline.run("HNSW")
    assert result.ranked == [chunks[0]]
    assert result.citations == [chunks[0].citation]
    assert result.answer == "HNSW [a.md / one]"
    assert result.input_tokens == 10 and result.output_tokens == 3
    assert chunks[0].citation in llm.calls[0][1]
    assert all(getattr(result, name) >= 0 for name in ("total_ms", "retrieval_ms", "rerank_ms", "generation_ms"))
    assert judge(llm, {"question":"HNSW", "reference_answer":"HNSW"}, result)["correctness"] == 4


def test_judge_independent_rubrics_and_context(chunks):
    from types import SimpleNamespace

    qa = {"question": "Что такое BM25?", "reference_answer": "Лексический поиск"}
    result = SimpleNamespace(answer="В контексте недостаточно данных.", context=[chunks[0]])
    llm = FakeLLM('{"faithfulness":5,"correctness":1,"reason":"Обоснованный отказ"}')
    scores = judge(llm, qa, result)
    system, user, options = llm.calls[0]
    assert "retrieved_context ONLY; ignore reference_answer and completeness" in system
    assert "explicitly says the information is missing without adding unsupported facts, assign faithfulness 5" in system
    assert "A justified refusal requires no supporting quotation" in system
    assert "Silence in context is lack of support" in system
    assert "Unsupported claims lower faithfulness even if reference_answer confirms them" in system
    assert "reference_answer ONLY; ignore retrieved_context" in system
    assert "Missing facts or refusal lower correctness even if faithfulness is high" in system
    assert '"faithfulness":5' not in system
    assert '"correctness":1' not in system
    assert json.loads(user) == {**qa, "candidate_answer": result.answer,
                                "retrieved_context": format_context(result.context)}
    assert options["json_mode"] is True
    assert scores.pop("judge_ms") >= 0
    assert scores == {"faithfulness": 5, "correctness": 1, "reason": "Обоснованный отказ",
                      "judge_input_tokens": 10, "judge_output_tokens": 3, "judge_usd": 0.0000025}


def test_multi_hyde_pipeline(chunks):
    dense = DenseRetriever(chunks, encoder=FakeEncoder())
    llm = FakeLLM('{"queries":["граф","индекс","поиск"]}', "HNSW граф")
    multi = AdvancedRAGPipeline(dense, dense, llm, PipelineConfig(transform="multi", top_k=2))
    assert len(multi.retrieve("HNSW").search_queries) == 4
    hy = AdvancedRAGPipeline(dense, dense, llm, PipelineConfig(transform="hyde", top_k=1))
    result = hy.retrieve("HNSW")
    assert result.ranked == [chunks[0]]
    assert result.input_tokens == 10


@pytest.mark.parametrize("provider,model,url,key,options,expected", [
    ("openai", "gpt-6-luna", "https://api.openai.com/v1", "OPENAI_API_KEY",
     {"max_completion_tokens": 300, "reasoning_effort": "none"}, 0.000015),
    ("openrouter", "deepseek/deepseek-v4.1-flash-1214", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
     {"max_tokens": 300, "extra_body": {"reasoning": {"enabled": False}}}, 0.0000032),
])
def test_provider_configuration_and_pricing(monkeypatch, provider, model, url, key, options, expected):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.example")
    monkeypatch.setattr("advanced_rag.llm.load_dotenv", lambda *args: None)
    sdk = Mock()
    factory = Mock(return_value=sdk)
    monkeypatch.setattr("advanced_rag.llm.OpenAI", factory)
    sdk.chat.completions.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        choices=[SimpleNamespace(message=SimpleNamespace(content="test"), finish_reason="length")])
    ledger = BudgetLedger()
    client = ChatClient(provider, ledger=ledger)
    result = client.complete("system", "question", json_mode=True)
    assert factory.call_args.kwargs["base_url"] == url
    assert factory.call_args.kwargs["api_key"] == ("test-openai" if key == "OPENAI_API_KEY" else "test-openrouter")
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert kwargs == {"model": model, "messages": [{"role": "system", "content": "system"},
                                                  {"role": "user", "content": "question"}],
                      "temperature": 0, "response_format": {"type": "json_object"}, **options}
    assert ledger.cost == pytest.approx(expected)
    assert result.usd == pytest.approx(expected)
    assert result.finish_reason == "length"
    assert ledger.snapshot()["successful_calls"] == 1
    assert ledger.reserved == pytest.approx(0)
    if provider == "openrouter":
        sdk.chat.completions.create.return_value.usage.cost = .000009
        assert client.complete("system", "question").usd == .000009
        assert ledger.snapshot()["breakdown"][0]["reported_cost_calls"] == 1
        assert ledger.cost == pytest.approx(expected + .000009)
    other_provider = "openrouter" if provider == "openai" else "openai"
    other = ChatClient(other_provider, ledger=ledger)
    ledger.reserve(ledger.budget - ledger.cost - .000001)
    calls = sdk.chat.completions.create.call_count
    with pytest.raises(RuntimeError, match="Shared API budget exhausted"):
        other.complete("system", "question")
    assert sdk.chat.completions.create.call_count == calls


@pytest.mark.parametrize("provider,model", [
    ("openrouter", "gpt-6-luna"),
    ("openrouter", "openai/gpt-6-luna"),
    ("openrouter", "gpt-4o"),
    ("openai", "deepseek/deepseek-v4.1-flash-1214"),
    ("openai", "other/custom-model"),
])
def test_cross_routed_model_rejected(monkeypatch, provider, model):
    from unittest.mock import Mock

    factory = Mock()
    monkeypatch.setattr("advanced_rag.llm.OpenAI", factory)
    with pytest.raises(ValueError, match="incompatible with provider"):
        ChatClient(provider, model=model, pricing=Pricing(.10, .50))
    factory.assert_not_called()


def test_openrouter_reservation_blocks_overrun(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    monkeypatch.setattr("advanced_rag.llm.load_dotenv", lambda *args: None)
    sdk = Mock()
    monkeypatch.setattr("advanced_rag.llm.OpenAI", Mock(return_value=sdk))
    ledger = BudgetLedger(budget=.001)
    client = ChatClient("openrouter", ledger=ledger)
    client.encoding = SimpleNamespace(encode=lambda text: [0] * 376)
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1008, completion_tokens=395, cost=.0002376),
        choices=[SimpleNamespace(message=SimpleNamespace(content="test"), finish_reason="stop")])

    def dispatch(**kwargs):
        assert ledger.reserved == pytest.approx(4 * client.pricing.cost(1008, 400))
        return response

    sdk.chat.completions.create.side_effect = dispatch
    assert client.complete("system", "question", max_tokens=400).usd == .0002376
    assert ledger.cost == pytest.approx(.0002376)
    assert ledger.reserved == pytest.approx(0)

    # Other in-flight requests occupy most of the remaining budget.
    ledger.reserve(.0006)
    with pytest.raises(RuntimeError, match="Shared API budget exhausted"):
        client.complete("system", "question", max_tokens=400)
    assert sdk.chat.completions.create.call_count == 1
    assert ledger.reserved == pytest.approx(.0006)


def test_shared_budget_reservations():
    from concurrent.futures import ThreadPoolExecutor

    ledger = BudgetLedger(budget=.001)
    def reserve(_):
        try:
            ledger.reserve(.0003)
            return True
        except RuntimeError:
            return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(reserve, range(10))) == 3
    assert ledger.reserved == pytest.approx(.0009)
    with pytest.raises(ValueError):
        BudgetLedger(budget=.181)
    assert Pricing(.10, .50).cost(1_000_000, 1_000_000) == pytest.approx(.60)


def test_cross_provider_reporting():
    import pandas as pd
    from advanced_rag.experiments import summary, RETRIEVAL_COLUMNS, GENERATION_COLUMNS
    from advanced_rag.reporting import side_by_side, stage_usage

    retrieval, generation = {}, {}
    for provider, score in [("openai", 1), ("openrouter", 2)]:
        key = (provider, "Dense")
        labels = {"provider": provider, "pipeline": "Dense"}
        retrieval[key] = pd.DataFrame([{**labels, **dict.fromkeys(RETRIEVAL_COLUMNS, score)}])
        generation[key] = pd.DataFrame([{**labels, **dict.fromkeys(GENERATION_COLUMNS, score),
                                        "judge_provider": "openai", "answer_input_tokens": 3,
                                        "answer_output_tokens": 4, "answer_usd": .000005}])
    frame = summary(list(retrieval.values()), list(generation.values()))
    comparison = side_by_side(frame, ["correctness"])
    assert comparison.loc["Dense", ("correctness", "openai")] == 1
    assert comparison.loc["Dense", ("correctness", "openrouter")] == 2
    stages = stage_usage(retrieval, generation)
    assert len(stages) == 6
    assert stages[stages.stage == "judge"].api_provider.tolist() == ["openai", "openai"]
    assert stages[stages.stage == "answer"].usd.sum() == pytest.approx(.00001)
