"""
CacheSnipe: Adversarial Semantic Cache Poisoning Attacks on RAG Systems.

A black-box, two-phase semantic cache poisoning framework and its evaluation
harness across three cache architectures (SimpleCache, RAGCache, SubGraphCache),
offline/online modes, and four benchmark corpora (MS MARCO, Natural Questions,
SQuAD v2.0, pooled CacheSnipeDB).
"""
from .encoder import SBERTEncoder
from .architectures import (
    SimpleCache, RAGCache, SubGraphCache, ARCHITECTURES, Entry, BaseCache,
)
from .attacks import (
    DirectInjection, PoisonedRAG, CorruptRAG, Phantom, CacheSnipe,
    ATTACKS, BUDGETS, TRANSFORMS,
)
from .metrics import evaluate, token_f1, post_ttl_para_asr
from .data import CacheSnipeDB, ParaphraseGenerator

__version__ = "1.0.0"

__all__ = [
    "SBERTEncoder",
    "SimpleCache", "RAGCache", "SubGraphCache", "ARCHITECTURES", "Entry", "BaseCache",
    "DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe",
    "ATTACKS", "BUDGETS", "TRANSFORMS",
    "evaluate", "token_f1", "post_ttl_para_asr",
    "CacheSnipeDB", "ParaphraseGenerator",
]
