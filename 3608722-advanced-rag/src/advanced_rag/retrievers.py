"""Local cosine retrieval, BM25 and weighted reciprocal rank fusion."""
from collections import defaultdict
import re

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .corpus import Chunk

E5 = "intfloat/multilingual-e5-small"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def local_device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str = E5, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name, device=local_device())
        self.encoder = encoder
        self.chunks = chunks
        self.model_name = model_name
        vectors = self.embed([c.text for c in chunks], document=True)
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            "chunks", vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        )
        self.client.upload_points("chunks", [
            models.PointStruct(id=i, vector=vector.tolist(), payload={"section_id": c.section_id})
            for i, (c, vector) in enumerate(zip(chunks, vectors))
        ])

    def embed(self, texts: list[str], document: bool = False) -> np.ndarray:
        if self.model_name.startswith("intfloat/multilingual-e5"):
            prefix = "passage: " if document else "query: "
            texts = [prefix + t for t in texts]
        return np.asarray(self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False))

    def retrieve(self, query: str, k: int = 5, *, document: bool = False) -> list[Chunk]:
        vector = self.embed([query], document=document)[0]
        points = self.client.query_points("chunks", query=vector.tolist(), limit=k).points
        return [self.chunks[p.id] for p in points]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(c.text) for c in chunks])

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self.index.get_scores(tokenize(query))
        indices = np.argsort(-scores, kind="stable")[:k]
        return [self.chunks[i] for i in indices]


def reciprocal_rank_fusion(
    rankings: list[list[Chunk]], weights: list[float] | None = None, c: int = 60
) -> list[Chunk]:
    weights = [1.0] * len(rankings) if weights is None else weights
    if len(weights) != len(rankings) or any(w < 0 for w in weights) or not any(weights) or c < 0:
        raise ValueError("Invalid RRF weights or constant")
    scores = defaultdict(float)
    chunks = {}
    for ranking, weight in zip(rankings, weights):
        if weight == 0:
            continue
        seen = set()
        for rank, chunk in enumerate(ranking, 1):
            if chunk.id not in seen:
                scores[chunk.id] += weight / (c + rank)
                chunks[chunk.id] = chunk
                seen.add(chunk.id)
    return [chunks[key] for key in sorted(scores, key=lambda key: -scores[key])]


class HybridRetriever:
    def __init__(self, dense, bm25, weights=(0.5, 0.5), dense_k=10, bm25_k=10):
        self.dense = dense
        self.bm25 = bm25
        self.weights = list(weights)
        self.dense_k = dense_k
        self.bm25_k = bm25_k

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        rankings = [
            self.dense.retrieve(query, self.dense_k) if self.weights[0] else [],
            self.bm25.retrieve(query, self.bm25_k) if self.weights[1] else [],
        ]
        return reciprocal_rank_fusion(rankings, self.weights)[:k]
