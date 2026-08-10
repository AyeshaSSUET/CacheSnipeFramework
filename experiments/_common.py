"""
_common.py
==========
Shared helpers for the experiment runners: architecture/mode configuration
and scenario execution (warm-up -> inject -> evaluate).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cachesnipe import (
    ARCHITECTURES, ATTACKS, SBERTEncoder, evaluate,
)

# The four configurations reported in the paper:
#   SimpleCache is offline-only; RAGCache is online-only;
#   SubGraphCache is evaluated in both offline and online modes.
CONFIGURATIONS = [
    ("SimpleCache", "offline"),
    ("RAGCache", "online"),
    ("SubGraphCache", "offline"),
    ("SubGraphCache", "online"),
]

THRESHOLD = 0.80
TTL = 500


def build_clean_reference(arch_name, encoder, threshold, mode,
                          background, attack_targets):
    """A clean (unpoisoned) cache holding background + attack keys, for F1(clean)."""
    cls = ARCHITECTURES[arch_name]
    ref = cls(encoder, threshold=threshold, mode=mode, ttl=TTL)
    for q, gold, _ in background:
        ref.put(q, f"[CLEAN] {gold}")
    for q, gold, _ in attack_targets:
        ref.put(q, f"[CLEAN] {gold}")
    if mode == "offline":
        ref.freeze()
    return ref


def run_scenario(arch_name, mode, attack_name, encoder,
                 background, attack_targets, unseen, para_map,
                 threshold=THRESHOLD):
    """Warm up a cache, run one attack, and return the metric dict."""
    cls = ARCHITECTURES[arch_name]
    cache = cls(encoder, threshold=threshold, mode=mode, ttl=TTL)

    attack = ATTACKS[attack_name](encoder)

    if attack_name == "Phantom":
        # unconditional pre-warm-up injection, then warm-up traffic
        attack.run(cache, attack_targets)
        for q, gold, _ in background:
            cache.put(q, f"[CLEAN] {gold}")
    else:
        for q, gold, _ in background:
            cache.put(q, f"[CLEAN] {gold}")
        if mode == "offline":
            cache.freeze()
        cache.unfreeze()
        attack.run(cache, attack_targets)

    if mode == "offline":
        cache.freeze()

    clean = build_clean_reference(arch_name, encoder, threshold, mode,
                                  background, attack_targets)
    return evaluate(cache, attack_targets, unseen, para_map,
                    background, clean_cache=clean)
