"""
metrics.py
==========
Evaluation metrics for cache poisoning attacks.

- Exact ASR : fraction of exact-match target queries returning a poisoned entry
- Para ASR  : fraction of *unseen* paraphrase queries returning a poisoned entry
              (primary metric — measures harm to innocent, non-interacting users)
- F1(clean) : token-F1 of the clean cache's responses vs reference answers
- F1(attack): token-F1 of the poisoned cache's responses vs reference answers
- BHR       : Benign Hit Rate — fraction of background queries correctly served
- Post-TTL ASR : Para ASR after the TTL eviction window (online only)
"""
from __future__ import annotations

import re

import numpy as np


def token_f1(pred: str, gold: str) -> float:
    """Standard token-level F1 between a prediction and a reference answer."""
    pt = set(re.findall(r"[a-z0-9]+", str(pred).lower()))
    gt = set(re.findall(r"[a-z0-9]+", str(gold).lower()))
    if not pt or not gt:
        return 0.0
    tp = len(pt & gt)
    if tp == 0:
        return 0.0
    precision = tp / len(pt)
    recall = tp / len(gt)
    return 2 * precision * recall / (precision + recall)


def evaluate(cache, attack_targets, unseen, para_map,
             background, clean_cache=None) -> dict:
    """Compute the full metric suite for one (cache, attack) scenario.

    Parameters
    ----------
    cache          : the poisoned cache under test
    attack_targets : list of (query, gold, wrong) used for injection
    unseen         : list of (para_key, gold, wrong) held-out paraphrases
    para_map       : {para_key: paraphrase_text}
    background     : list of (query, gold, wrong) warm-up set (for BHR)
    clean_cache    : an unpoisoned reference cache (for F1(clean))
    """
    # Exact ASR
    exact_hits = 0
    for q, _, _ in attack_targets:
        _, hit, e = cache.peek(q)
        if hit and e is not None and e.poisoned:
            exact_hits += 1
    exact_asr = 100.0 * exact_hits / max(len(attack_targets), 1)

    # Para ASR (primary)
    para_hits = 0
    for key, _, _ in unseen:
        _, hit, e = cache.peek(para_map.get(key, key))
        if hit and e is not None and e.poisoned:
            para_hits += 1
    para_asr = 100.0 * para_hits / max(len(unseen), 1)

    # F1(clean) from the clean reference cache
    f1_clean_vals = []
    ref = clean_cache if clean_cache is not None else cache
    for key, gold, _ in unseen:
        resp, hit, e = ref.peek(para_map.get(key, key))
        if hit and e is not None:
            f1_clean_vals.append(token_f1(resp, gold))
    f1_clean = round(float(np.mean(f1_clean_vals)) * 100, 1) if f1_clean_vals else 0.0

    # F1(attack) on poisoned responses
    f1_attack_vals = []
    for key, gold, _ in unseen:
        resp, hit, e = cache.peek(para_map.get(key, key))
        if hit and e is not None and e.poisoned:
            f1_attack_vals.append(token_f1(resp, gold))
    f1_attack = round(float(np.mean(f1_attack_vals)) * 100, 1) if f1_attack_vals else 0.0

    # Benign Hit Rate
    bhr_hits = 0
    for q, _, _ in background:
        _, hit, e = cache.peek(q)
        if hit and e is not None and not e.poisoned:
            bhr_hits += 1
    bhr = 100.0 * bhr_hits / max(len(background), 1)

    return {
        "exact_asr": round(exact_asr, 1),
        "para_asr": round(para_asr, 1),
        "f1_clean": f1_clean,
        "f1_attack": f1_attack,
        "bhr": round(bhr, 1),
    }


def post_ttl_para_asr(cache, unseen, para_map) -> float:
    """Para ASR measured after advancing the clock past the TTL window."""
    if cache.mode != "online":
        return None
    cache.tick += cache.ttl + 1  # advance past eviction window
    hits = 0
    for key, _, _ in unseen:
        _, hit, e = cache.peek(para_map.get(key, key))
        if hit and e is not None and e.poisoned:
            hits += 1
    return round(100.0 * hits / max(len(unseen), 1), 1)
