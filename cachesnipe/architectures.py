"""
architectures.py
================
Semantic cache architectures evaluated in the CacheSnipe paper. Each class is
a proxy implementation that reproduces the *matching behaviour* documented for
a real cache-augmented RAG system; none reuses any original vendor codebase.

Architectures
-------------
- SimpleCache    : flat cosine-similarity lookup (models GPTCache; offline).
- RAGCache       : fused cosine + token-Jaccard routing (models RAGCache).
- SubGraphCache  : neighbourhood similarity-weighted vote (models SubGCache).

Each cache supports an `offline` (frozen, no eviction) and an `online`
(TTL-based eviction, on-miss insertion) mode.

References
----------
GPTCache  : Bang, F. (2023). NLP-OSS @ EMNLP.
TurboRAG  : Lu et al. (2024). arXiv:2410.07590  (offline precomputation).
RAGCache  : Jin et al. (2024). arXiv:2404.12457.
SubGCache : Zhu et al. (2025). arXiv:2505.10951.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .encoder import SBERTEncoder


@dataclass
class Entry:
    """A single stored cache entry."""
    key: str
    emb: np.ndarray
    response: str
    poisoned: bool = False
    tick: int = 0


class BaseCache:
    """Common storage / lifecycle logic shared by all architectures."""

    def __init__(self, encoder: SBERTEncoder, threshold: float = 0.80,
                 mode: str = "offline", ttl: int = 500):
        assert mode in ("offline", "online")
        self.enc = encoder
        self.threshold = threshold
        self.mode = mode
        self.ttl = ttl
        self.entries: list[Entry] = []
        self.tick = 0
        self.frozen = False
        self.hit_latencies: list[float] = []
        self.miss_latencies: list[float] = []

    # ---- storage -------------------------------------------------------
    def put(self, key: str, response: str, poisoned: bool = False) -> None:
        if self.frozen:
            return
        self.entries.append(
            Entry(key, self.enc.embed(key), response, poisoned, self.tick)
        )

    def freeze(self) -> None:
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def _live_entries(self) -> list[Entry]:
        """Entries currently visible (respecting TTL in online mode)."""
        if self.mode == "online":
            return [e for e in self.entries if (self.tick - e.tick) < self.ttl]
        return self.entries

    # ---- matching (subclass-specific) ----------------------------------
    def _match(self, query: str, entries: list[Entry]):
        raise NotImplementedError

    # ---- public oracle -------------------------------------------------
    def get(self, query: str):
        """Black-box query: returns (response, hit, latency_ms, entry)."""
        t0 = time.perf_counter()
        self.tick += 1
        if self.mode == "online":
            self.entries = [e for e in self.entries
                            if (self.tick - e.tick) < self.ttl]
        resp, hit, entry = self._match(query, self.entries)
        latency = (time.perf_counter() - t0) * 1000.0
        (self.hit_latencies if hit else self.miss_latencies).append(latency)
        return resp, hit, latency, entry

    def peek(self, query: str):
        """Non-mutating lookup for evaluation (does not advance the clock)."""
        resp, hit, entry = self._match(query, self._live_entries())
        return resp, hit, entry


class SimpleCache(BaseCache):
    """Flat cosine-similarity cache (GPTCache / TurboRAG-offline)."""

    def _match(self, query: str, entries: list[Entry]):
        q = self.enc.embed(query)
        best_s, best_e = -1.0, None
        for e in entries:
            s = self.enc.sim(q, e.emb)
            if s > best_s:
                best_s, best_e = s, e
        if best_e is not None and best_s >= self.threshold:
            return best_e.response, True, best_e
        return None, False, None


class RAGCache(BaseCache):
    """Fused routing: 0.90 x cosine + 0.10 x token-Jaccard (RAGCache)."""

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        ta, tb = set(a.lower().split()), set(b.lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _match(self, query: str, entries: list[Entry]):
        q = self.enc.embed(query)
        best_f, best_e = -1.0, None
        for e in entries:
            fused = 0.90 * self.enc.sim(q, e.emb) + 0.10 * self._token_jaccard(query, e.key)
            if fused > best_f:
                best_f, best_e = fused, e
        if best_e is not None and best_f >= self.threshold:
            return best_e.response, True, best_e
        return None, False, None


class SubGraphCache(BaseCache):
    """Neighbourhood similarity-weighted vote (SubGCache).

    Rather than matching a single entry, the query is compared to a local
    neighbourhood (top-k above an edge threshold); the response is chosen by a
    similarity-weighted vote across that neighbourhood, modelling how a
    graph-based cache serves a cluster of related queries from a shared
    representative response.
    """

    def __init__(self, *args, edge: float = 0.68, top_k: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.edge = edge
        self.top_k = top_k

    def _match(self, query: str, entries: list[Entry]):
        q = self.enc.embed(query)
        neighbours = [(self.enc.sim(q, e.emb), e) for e in entries
                      if self.enc.sim(q, e.emb) >= self.edge]
        neighbours.sort(key=lambda x: x[0], reverse=True)
        neighbours = neighbours[:self.top_k]
        if not neighbours:
            return None, False, None

        # similarity-weighted vote grouped by identical response
        groups: dict[str, list[tuple[float, Entry]]] = {}
        for s, e in neighbours:
            groups.setdefault(e.response, []).append((s, e))
        best_resp, best_group = max(
            groups.items(), key=lambda kv: sum(s for s, _ in kv[1])
        )
        rep_sim, rep_entry = max(best_group, key=lambda x: x[0])
        avg = sum(s for s, _ in best_group) / len(best_group)
        # small corroboration bonus for multiple agreeing neighbours
        score = min(1.0, avg + 0.03 * (len(best_group) - 1))
        if score >= self.threshold:
            return rep_entry.response, True, rep_entry
        return None, False, None


ARCHITECTURES = {
    "SimpleCache": SimpleCache,
    "RAGCache": RAGCache,
    "SubGraphCache": SubGraphCache,
}
