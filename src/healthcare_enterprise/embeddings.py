"""Pluggable embedding and reranking backends (Phase 3: items 21-23).

Supports Sentence Transformers (e.g., BAAI/bge-small-en-v1.5) when installed, while preserving
deterministic feature hashing as an explicit offline CPU baseline. Never silently substitutes
a requested transformer backend.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "their", "into",
    "about", "after", "before", "over", "under", "been", "being", "what", "which",
    "when", "where", "how", "who", "whom", "can", "could", "should", "would",
})


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class EmbeddingProvider(Protocol):
    backend_name: str
    dim: int

    def embed(self, text: str) -> list[float]: ...


class FeatureHashEmbeddingProvider:
    """Deterministic unigram + bigram signed feature-hashing baseline (offline CPU)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.backend_name = "feature_hash_baseline"

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = tokenize(text)
        if not tokens:
            return [0.0] * self.dim
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return [round(float(x), 6) for x in vec]


class SentenceTransformerEmbeddingProvider:
    """Transformer-based semantic embeddings using Sentence Transformers (BGE / MiniLM)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SentenceTransformerEmbeddingProvider requires 'sentence-transformers'. "
                "Install with: pip install -e '.[ml]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension() or 384)
        self.backend_name = f"sentence_transformers:{model_name}"

    def embed(self, text: str) -> list[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return [round(float(x), 6) for x in vec.tolist()]


def create_embedding_provider(backend: str = "feature_hash", model_name: str = "BAAI/bge-small-en-v1.5") -> EmbeddingProvider:
    if backend == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(model_name=model_name)
    if backend in ("feature_hash", "feature_hash_baseline"):
        return FeatureHashEmbeddingProvider(dim=128)
    raise ValueError(f"Unsupported embedding backend: '{backend}'")
