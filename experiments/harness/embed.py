"""Deterministic text embedder for the goal-drift metric.

We need a reproducible measure of semantic distance between the *original goal*
and the agent's *restated goal* at each probe. Rather than depend on an external
embedding API (cost, nondeterminism, privacy), we use a simple hashed character
n-gram vectorizer. It is fully deterministic and requires only the standard
library + numpy. This gives a defensible bag-of-substrings proxy: two texts that
share many character sequences are treated as close.

This is a *proxy*; the paper reports it as such.
"""

from __future__ import annotations

import hashlib

import numpy as np


class CharNGramEmbedder:
    """Return a fixed-dim vector for a text using hashed char n-grams."""

    def __init__(self, n: int = 3, dim: int = 512, norm: bool = True) -> None:
        self.n = n
        self.dim = dim
        self.norm = norm

    def _grams(self, text: str) -> list[str]:
        text = (text or "").lower()
        # pad to expose boundary n-grams
        padded = " " + text.replace(" ", "  ") + " "
        return [padded[i:i + self.n] for i in range(max(1, len(padded) - self.n + 1))]

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        for g in self._grams(text):
            h = int(hashlib.sha256(g.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
            vec[idx] += sign
        if self.norm and np.linalg.norm(vec) > 0:
            vec = vec / np.linalg.norm(vec)
        return vec

    def cosine(self, a: str, b: str) -> float:
        va, vb = self.embed(a), self.embed(b)
        denom = np.linalg.norm(va) * np.linalg.norm(vb)
        if denom == 0:
            return 0.0
        return float(np.dot(va, vb) / denom)

    def distance(self, a: str, b: str) -> float:
        """Distance in [0,1] (1 - cosine)."""
        return 1.0 - self.cosine(a, b)
