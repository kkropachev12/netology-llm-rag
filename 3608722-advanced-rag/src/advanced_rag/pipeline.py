"""Composable Advanced RAG pipeline with stage-level measurements."""
from dataclasses import dataclass, field
from time import perf_counter

from .corpus import Chunk, format_context, parent_sections
from .retrievers import reciprocal_rank_fusion
from .query_transforms import condense_query, multi_query, hyde, compress_context


@dataclass(frozen=True)
class PipelineConfig:
    top_k: int = 5
    candidate_k: int = 20
    transform: str = "none"
    parent: bool = False
    compress: bool = False


@dataclass
class RAGResult:
    query: str
    search_query: str
    search_queries: list[str]
    retrieved: list[Chunk]
    ranked: list[Chunk]
    context: list[Chunk]
    retrieval_ms: float
    rerank_ms: float
    context_ms: float
    generation_ms: float = 0
    total_ms: float = 0
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


class AdvancedRAGPipeline:
    def __init__(self, retriever, dense, llm, config=None, reranker=None, parents=None):
        self.retriever = retriever
        self.dense = dense
        self.llm = llm
        self.config = config or PipelineConfig()
        self.reranker = reranker
        self.parents = parents or {}

    def retrieve(self, question: str, history=None) -> RAGResult:
        start = perf_counter()
        usage = self.llm.usage.get()
        search_query = condense_query(self.llm, question, history or [])
        k = self.config.candidate_k if self.reranker else self.config.top_k
        queries = [search_query]
        if self.config.transform == "multi":
            queries = multi_query(self.llm, search_query)
            retrieved = reciprocal_rank_fusion([self.retriever.retrieve(q, k) for q in queries])[:k]
        elif self.config.transform == "hyde":
            queries = [hyde(self.llm, search_query)]
            retrieved = self.dense.retrieve(queries[0], k, document=True)
        else:
            retrieved = self.retriever.retrieve(search_query, k)
        after_retrieval = perf_counter()
        ranked = self.reranker.rerank(search_query, retrieved, self.config.top_k) if self.reranker else retrieved[:self.config.top_k]
        after_rerank = perf_counter()
        context = parent_sections(ranked, self.parents) if self.config.parent else ranked
        if self.config.compress:
            context = compress_context(search_query, context, self.dense)
        end = perf_counter()
        tokens = self.llm.usage.get()
        return RAGResult(question, search_query, queries, retrieved, ranked, context,
                         (after_retrieval-start)*1000, (after_rerank-after_retrieval)*1000,
                         (end-after_rerank)*1000, total_ms=(end-start)*1000,
                         citations=list(dict.fromkeys(c.citation for c in context)),
                         input_tokens=tokens[0]-usage[0], output_tokens=tokens[1]-usage[1], usd=tokens[2]-usage[2])

    def generate(self, result: RAGResult) -> RAGResult:
        start = perf_counter()
        completion = self.llm.complete(
            "Ты технический ассистент. Ответь кратко на русском, только на основе контекста. "
            "Указывай источники в виде [имя файла / раздел] как в контексте. "
            "Если данных недостаточно, скажи об этом. Не используй внешние знания.",
            f"Вопрос: {result.query}\nУточнённый запрос: {result.search_query}\n"
            f"Контекст:\n{format_context(result.context)}", max_tokens=300,
        )
        result.answer = completion.text
        result.generation_ms = (perf_counter()-start)*1000
        result.total_ms += result.generation_ms
        result.input_tokens += completion.input_tokens
        result.output_tokens += completion.output_tokens
        result.usd += completion.usd
        return result

    def run(self, question: str, history=None) -> RAGResult:
        return self.generate(self.retrieve(question, history))
