"""Сравнение локальных persistent-хранилищ на общих эмбеддингах."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import os
import time

import chromadb
import numpy as np
import pandas as pd
import psutil
from qdrant_client import QdrantClient, models

TOPICS = [
    ("retrieval", "гибридный поиск BM25 и dense retrieval", "hybrid BM25 and dense retrieval"),
    ("retrieval", "метрики recall и reranking", "recall and reranking metrics"),
    ("index", "индексация HNSW и cosine similarity", "HNSW indexing and cosine similarity"),
    ("index", "метаданные и фильтры векторной базы", "metadata filters in vector databases"),
    ("deployment", "мониторинг latency и пропускной способности", "latency and throughput monitoring"),
    ("deployment", "развёртывание LLM и восстановление", "LLM deployment and disaster recovery"),
    ("parsing", "извлечение таблиц и обработка PDF", "PDF parsing and table extraction"),
    ("parsing", "OCR и сканированные документы", "OCR and scanned documents"),
    ("security", "защита секретов и контроль доступа", "secret management and access control"),
    ("security", "изоляция персональных данных", "personal data isolation"),
]
METHODS = [
    ("пакетная обработка", "batch processing"),
    ("проверка на контрольном наборе", "validation on a held-out dataset"),
    ("сравнение с эталонным поиском", "comparison with exact search"),
    ("анализ задержек и ошибок", "latency and error analysis"),
    ("версионирование конфигурации", "configuration versioning"),
]


@dataclass(frozen=True)
class Record:
    id: int
    text: str
    metadata: dict


@dataclass(frozen=True)
class Query:
    text: str
    filters: dict


def generate_dataset(count: int, seed=42) -> list[Record]:
    rng = np.random.default_rng(seed)
    records = []
    for idx in range(count):
        category, ru, en = TOPICS[int(rng.integers(len(TOPICS)))]
        lang = "ru" if rng.integers(2) == 0 else "en"
        method_ru, method_en = METHODS[int(rng.integers(len(METHODS)))]
        year, priority = int(rng.integers(2022, 2027)), int(rng.integers(1, 4))
        batch, latency = int(rng.integers(16, 513)), int(rng.integers(5, 401))
        if lang == "ru":
            text = (f"Технический отчёт {idx}: {ru}. Метод: {method_ru}. "
                    f"Размер пакета {batch}, p95 {latency} мс. Версия {year}, приоритет {priority}.")
        else:
            text = (f"Technical report {idx}: {en}. Method: {method_en}. "
                    f"Batch size {batch}, p95 {latency} ms. Version {year}, priority {priority}.")
        records.append(Record(idx, text, dict(category=category, lang=lang, year=year, priority=priority)))
    return records


def search_queries() -> list[Query]:
    queries = [Query(ru if i % 2 == 0 else en, {})
               for i, (_, ru, en) in enumerate(TOPICS)]
    queries += [
        Query("извлечение таблиц PDF", {"category": "parsing", "lang": "ru"}),
        Query("HNSW indexing vectors", {"category": "index", "year": 2025}),
        Query("disaster recovery LLM", {"category": "deployment", "priority": 3}),
        Query("контроль доступа к секретам", {"category": "security", "year": 2024}),
        Query("recall reranking", {"category": "retrieval", "lang": "en"}),
    ]
    return queries


def exact_top5(records, vectors, query_vector, filters):
    eligible = np.array([i for i, record in enumerate(records)
                         if all(record.metadata.get(k) == v for k, v in filters.items())], dtype=int)
    scores = vectors[eligible] @ query_vector
    order = np.argsort(-scores, kind="stable")[:5]
    return [records[i].id for i in eligible[order]]


class QdrantStore:
    def __init__(self, path, name, dimension):
        self.client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
        self.name = name
        self.lock = Lock()
        self.client.create_collection(name, vectors_config=models.VectorParams(
            size=dimension, distance=models.Distance.COSINE))

    def insert(self, records, vectors):
        for start in range(0, len(records), 256):
            points = [models.PointStruct(id=record.id, vector=vector.tolist(),
                                        payload={**record.metadata, "text": record.text})
                      for record, vector in zip(records[start:start+256], vectors[start:start+256])]
            self.client.upsert(self.name, points=points, wait=True)

    def search(self, vector, filters):
        query_filter = models.Filter(must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in filters.items()
        ]) if filters else None
        # Local Qdrant использует SQLite. Один клиент, общий lock для потоков.
        with self.lock:
            result = self.client.query_points(self.name, query=vector.tolist(),
                                              query_filter=query_filter, limit=5,
                                              with_payload=False).points
        return [point.id for point in result]

    def close(self):
        self.client.close()


class ChromaStore:
    def __init__(self, path, name, dimension):
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})

    def insert(self, records, vectors):
        for start in range(0, len(records), 256):
            group = records[start:start+256]
            self.collection.add(ids=[str(record.id) for record in group],
                                embeddings=vectors[start:start+256].tolist(),
                                documents=[record.text for record in group],
                                metadatas=[record.metadata for record in group])

    def search(self, vector, filters):
        conditions = [{key: {"$eq": value}} for key, value in filters.items()]
        where = {"$and": conditions} if len(conditions) > 1 else (conditions[0] if conditions else None)
        result = self.collection.query(query_embeddings=[vector.tolist()], where=where,
                                       n_results=5, include=[])
        return [int(value) for value in result["ids"][0]]

    def close(self):
        # Новые версии Chroma имеют close; старые освобождают ресурсы при завершении процесса.
        close = getattr(self.client, "close", None)
        if close:
            close()


def directory_mb(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1_000_000


def jaccard(left, right):
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a | b else 1.0


def timed_search(store, vector, filters):
    started = time.perf_counter()
    ids = store.search(vector, filters)
    return ids, (time.perf_counter()-started)*1000


def stress_test(store, queries, vectors):
    def single(idx):
        idx %= len(queries)
        return timed_search(store, vectors[idx], queries[idx].filters)[1]

    start = time.perf_counter()
    sequential = [single(i) for i in range(20)]
    seq_wall = (time.perf_counter()-start)*1000
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        parallel = list(pool.map(single, range(5)))
    return dict(sequential_wall_ms=seq_wall, sequential_mean_ms=np.mean(sequential),
                sequential_p95_ms=np.percentile(sequential, 95),
                parallel_wall_ms=(time.perf_counter()-start)*1000,
                parallel_mean_ms=np.mean(parallel), parallel_p95_ms=np.percentile(parallel, 95))


def evaluate_search(store, queries, query_vectors, truth):
    rows = []
    results = []
    for query, vector, exact in zip(queries, query_vectors, truth):
        trials = [timed_search(store, vector, query.filters) for _ in range(3)]
        ids = trials[0][0]
        results.append(ids)
        rows.append({
            "query": query.text, "filter": str(query.filters), "filtered": bool(query.filters),
            "mean_ms": np.mean([latency for _, latency in trials]),
            "latencies_ms": [latency for _, latency in trials],
            "stability_overlap": np.mean([len(set(ids) & set(other))/max(len(ids), 1)
                                          for other, _ in trials[1:]]),
            "stability_jaccard": np.mean([jaccard(ids, other) for other, _ in trials[1:]]),
            "recall5": np.mean([len(set(other) & set(exact))/max(len(exact), 1)
                                for other, _ in trials]),
        })
    return rows, results


def benchmark_store(store_type, path, name, records, vectors, queries, query_vectors, truth):
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    start = time.perf_counter()
    store = store_type(path, name, vectors.shape[1])
    try:
        store.insert(records, vectors)
        index_s = time.perf_counter()-start
        rss_delta = (process.memory_info().rss-baseline)/1_000_000
        rows, results = evaluate_search(store, queries, query_vectors, truth)
        stress = stress_test(store, queries, query_vectors)
    finally:
        store.close()
    latencies = [ms for row in rows for ms in row["latencies_ms"]]
    summary = dict(db=store_type.__name__.removesuffix("Store"), collection=name,
                   docs=len(records), index_s=index_s, docs_s=len(records)/index_s,
                   rss_delta_mb=rss_delta, disk_mb=directory_mb(path),
                   mean_ms=np.mean(latencies), p95_ms=np.percentile(latencies, 95),
                   unfiltered_mean_ms=np.mean([r["mean_ms"] for r in rows if not r["filtered"]]),
                   filtered_mean_ms=np.mean([r["mean_ms"] for r in rows if r["filtered"]]),
                   stability_overlap=np.mean([r["stability_overlap"] for r in rows]),
                   stability_jaccard=np.mean([r["stability_jaccard"] for r in rows]),
                   recall5=np.mean([r["recall5"] for r in rows]))
    return summary, stress, rows, results


def embed_corpus(records, queries):
    from sentence_transformers import SentenceTransformer
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_start = time.perf_counter()
    model_id = "intfloat/multilingual-e5-small"
    revision = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    try:
        model = SentenceTransformer(model_id, revision=revision, device=device, local_files_only=True)
    except OSError:
        model = SentenceTransformer(model_id, revision=revision, device=device)
    load_s = time.perf_counter()-model_start
    start = time.perf_counter()
    vectors = model.encode(["passage: " + record.text for record in records], batch_size=32,
                           normalize_embeddings=True, show_progress_bar=False)
    embedding_s = time.perf_counter()-start
    start = time.perf_counter()
    query_vectors = model.encode(["query: " + query.text for query in queries],
                                 normalize_embeddings=True, show_progress_bar=False)
    query_embedding_s = time.perf_counter()-start
    assert vectors.shape == (len(records), 384) and query_vectors.shape == (len(queries), 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
    assert np.allclose(np.linalg.norm(query_vectors, axis=1), 1, atol=1e-4)
    return vectors, query_vectors, dict(device=device, dimension=vectors.shape[1], load_s=load_s,
                                       embedding_s=embedding_s, query_embedding_s=query_embedding_s)


def run_vector_benchmark(sizes=(600, 5000)):
    queries = search_queries()
    summaries, stresses, details, embeddings = [], [], [], []
    for count, name in zip(sizes, ("collection_small", "collection_large")):
        records = generate_dataset(count)
        vectors, query_vectors, timing = embed_corpus(records, queries)
        embeddings.append(dict(collection=name, docs=count, **timing))
        truth = [exact_top5(records, vectors, vector, query.filters)
                 for query, vector in zip(queries, query_vectors)]
        paired = []
        for store_type in (QdrantStore, ChromaStore):
            with TemporaryDirectory(prefix="docdb-") as path:
                summary, stress, rows, results = benchmark_store(
                    store_type, path, name, records, vectors, queries, query_vectors, truth)
            summary["end_to_end_s"] = timing["embedding_s"] + summary["index_s"]
            summary["cold_end_to_end_s"] = summary["end_to_end_s"] + timing["load_s"]
            summaries.append(summary)
            stresses.append(dict(db=summary["db"], collection=name, **stress))
            details.extend(dict(db=summary["db"], collection=name, **row) for row in rows)
            paired.append(results)
        overlap = np.mean([len(set(a) & set(b))/max(len(a), 1) for a, b in zip(*paired)])
        agreement = np.mean([jaccard(a, b) for a, b in zip(*paired)])
        for summary in summaries[-2:]:
            summary["cross_db_overlap"] = overlap
            summary["cross_db_jaccard"] = agreement
    return tuple(pd.DataFrame(rows) for rows in (summaries, stresses, details, embeddings))


def plot_vector_benchmark(summary, stress, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, metric, label in zip(axes.flat, ["index_s", "p95_ms", "disk_mb", "recall5", "rss_delta_mb"],
                                 ["Индексация, с", "p95 поиска, мс", "Диск, MB", "Recall@5", "Δ RSS, MB"]):
        summary.pivot(index="collection", columns="db", values=metric).plot.bar(ax=ax, rot=0)
        ax.set(xlabel="", ylabel=label)
    stress.pivot(index="collection", columns="db", values="parallel_wall_ms").plot.bar(ax=axes.flat[-1], rot=0)
    axes.flat[-1].set(xlabel="", ylabel="5 параллельных запросов, мс")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
