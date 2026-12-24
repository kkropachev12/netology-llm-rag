"""Interchangeable local Cross-Encoder checkpoints."""
from .corpus import Chunk
from .retrievers import local_device

MULTILINGUAL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ENGLISH = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = MULTILINGUAL, encoder=None):
        if encoder is None:
            from sentence_transformers import CrossEncoder
            encoder = CrossEncoder(model_name, device=local_device(), max_length=512)
        self.encoder = encoder
        self.model_name = model_name

    def rerank(self, query: str, chunks: list[Chunk], k: int = 5) -> list[Chunk]:
        if not chunks:
            return []
        scores = self.encoder.predict([(query, c.text) for c in chunks], show_progress_bar=False)
        return [chunk for chunk, _ in sorted(zip(chunks, scores), key=lambda pair: -float(pair[1]))[:k]]
