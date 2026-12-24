"""Query transformations and extractive context compression."""
from dataclasses import replace
import json
import re

import numpy as np

from .corpus import Chunk


def condense_query(llm, question: str, history: list[dict]) -> str:
    if not history:
        return question
    return llm.complete(
        "Сформулируй один самостоятельный поисковый запрос на русском. "
        "Сохрани сущности, ограничения и смысл последнего вопроса. Верни только запрос.",
        json.dumps({"history": history, "question": question}, ensure_ascii=False), max_tokens=100,
    ).text.strip()


def multi_query(llm, query: str) -> list[str]:
    result = llm.complete(
        "Сгенерируй ровно три различных поисковых перефразировки, сохрани смысл и технические сущности. "
        'Верни JSON-объект {"queries":["...","...","..."]}.',
        query, max_tokens=200, json_mode=True,
    )
    queries = json.loads(result.text)["queries"]
    if not isinstance(queries, list) or len(queries) != 3 or not all(isinstance(q, str) and q.strip() for q in queries):
        raise ValueError("Expected three search queries")
    return list(dict.fromkeys([query, *(q.strip() for q in queries)]))


def hyde(llm, query: str) -> str:
    return llm.complete(
        "Напиши гипотетический короткий технический абзац, который мог бы ответить на вопрос. "
        "Используй русский язык и технические термины, без ссылок.", query, max_tokens=180,
    ).text.strip()


def compress_context(query: str, chunks: list[Chunk], dense, sentences_per_chunk=3) -> list[Chunk]:
    if not chunks:
        return []
    sentences = [re.split(r"(?<=[.!?])\s+|\n+", c.text.strip()) for c in chunks]
    flattened = [s for group in sentences for s in group]
    vectors = dense.embed(flattened, document=True)
    query_vector = dense.embed([query])[0]
    scores = vectors @ query_vector
    result = []
    offset = 0
    for chunk, group in zip(chunks, sentences):
        ranks = np.argsort(-scores[offset:offset + len(group)], kind="stable")[:sentences_per_chunk]
        result.append(replace(chunk, text=" ".join(group[i] for i in sorted(ranks))))
        offset += len(group)
    return result
