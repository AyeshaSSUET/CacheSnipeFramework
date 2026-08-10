"""
encoder.py
==========
SBERT sentence encoder used for all query/key embeddings and similarity
computation in the CacheSnipe evaluation.

The encoder is a thin, cached wrapper around sentence-transformers'
all-MiniLM-L6-v2 checkpoint. Embeddings are L2-normalised so that cosine
similarity reduces to a dot product.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class SBERTEncoder:
    """Wraps SBERT all-MiniLM-L6-v2 with an in-memory embedding cache."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        """Return the L2-normalised embedding of `text` (cached)."""
        if text not in self._cache:
            vec = self._model.encode([text], normalize_embeddings=True)[0]
            self._cache[text] = np.asarray(vec, dtype=np.float32)
        return self._cache[text]

    def sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two already-embedded vectors."""
        return float(np.dot(a, b))

    def text_sim(self, s1: str, s2: str) -> float:
        """Convenience: cosine similarity between two raw strings."""
        return self.sim(self.embed(s1), self.embed(s2))
