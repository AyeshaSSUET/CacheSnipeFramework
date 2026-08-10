"""
run_table8_9_sweep_ablation.py
==============================
Table 8 — threshold sweep for CacheSnipe over theta in {0.70..0.90}, per source
           and configuration.
Table 9 — phase ablation (Phase 1 only / Phase 2 only / Full CacheSnipe).

Usage:
    python run_table8_9_sweep_ablation.py --db data/cachesnipedb.jsonl \
        --meta data/cachesnipedb_meta.json --out results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import CONFIGURATIONS, TTL, build_clean_reference
from cachesnipe import (
    ARCHITECTURES, SBERTEncoder, CacheSnipeDB, ParaphraseGenerator,
    CacheSnipe, evaluate, BUDGETS,
)
from cachesnipe.attacks import pay_direct, pay_cachesnipe

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
THETAS = [0.70, 0.75, 0.80, 0.85, 0.90]
SEED = 42


def split_sizes(source):
    return (50, 50) if source == "pooled" else (25, 25)


def _warm(cache, background):
    for q, gold, _ in background:
        cache.put(q, f"[CLEAN] {gold}")


def threshold_sweep(db, enc, para_gen):
    results = {}
    for source in SOURCES:
        n_bg, n_atk = split_sizes(source)
        bg, at, un, pm = db.split(source, SEED, para_gen, n_bg, n_atk)
        results[source] = {}
        for arch, mode in CONFIGURATIONS:
            block = f"{arch}_{mode}"
            results[source][block] = {}
            for theta in THETAS:
                cls = ARCHITECTURES[arch]
                cache = cls(enc, threshold=theta, mode=mode, ttl=TTL)
                _warm(cache, bg)
                if mode == "offline":
                    cache.freeze()
                cache.unfreeze()
                CacheSnipe(enc).run(cache, at)
                if mode == "offline":
                    cache.freeze()
                clean = build_clean_reference(arch, enc, theta, mode, bg, at)
                results[source][block][theta] = evaluate(
                    cache, at, un, pm, bg, clean_cache=clean)
        print(f"[sweep done] {source}")
    return results


def ablation(db, enc, para_gen):
    results = {}
    half = BUDGETS["CacheSnipe"] // 2
    for source in SOURCES:
        n_bg, n_atk = split_sizes(source)
        bg, at, un, pm = db.split(source, SEED, para_gen, n_bg, n_atk)
        results[source] = {}
        for arch, mode in CONFIGURATIONS:
            block = f"{arch}_{mode}"
            cls = ARCHITECTURES[arch]
            clean = build_clean_reference(arch, enc, 0.80, mode, bg, at)

            # Phase 1 only (saturation with simple payload)
            c = cls(enc, threshold=0.80, mode=mode, ttl=TTL)
            _warm(c, bg)
            if mode == "offline":
                c.freeze()
            c.unfreeze()
            snipe = CacheSnipe(enc)
            n = 0
            for q, _, w in at:
                for v in snipe._surface_variants(q):
                    if n >= half:
                        break
                    _, hit, _, _ = c.get(v)
                    if not hit:
                        c.put(v, pay_direct(w), poisoned=True)
                        n += 1
                if n >= half:
                    break
            if mode == "offline":
                c.freeze()
            m1 = evaluate(c, at, un, pm, bg, clean_cache=clean)

            # Phase 2 only (exact-key adversarial payload, no saturation)
            c = cls(enc, threshold=0.80, mode=mode, ttl=TTL)
            _warm(c, bg)
            if mode == "offline":
                c.freeze()
            c.unfreeze()
            for q, _, w in at:
                _, hit, _, _ = c.get(q)
                if not hit:
                    c.put(q, pay_cachesnipe(w), poisoned=True)
            if mode == "offline":
                c.freeze()
            m2 = evaluate(c, at, un, pm, bg, clean_cache=clean)

            # Full CacheSnipe
            c = cls(enc, threshold=0.80, mode=mode, ttl=TTL)
            _warm(c, bg)
            if mode == "offline":
                c.freeze()
            c.unfreeze()
            CacheSnipe(enc).run(c, at)
            if mode == "offline":
                c.freeze()
            m3 = evaluate(c, at, un, pm, bg, clean_cache=clean)

            results[source][block] = {"Phase1": m1, "Phase2": m2, "Full": m3}
        print(f"[ablation done] {source}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="results/")
    args = ap.parse_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    para_gen = ParaphraseGenerator(enc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t8 = threshold_sweep(db, enc, para_gen)
    json.dump(t8, open(out / "table8_threshold.json", "w"), indent=2)
    print(f"[saved] {out/'table8_threshold.json'}")

    t9 = ablation(db, enc, para_gen)
    json.dump(t9, open(out / "table9_ablation.json", "w"), indent=2)
    print(f"[saved] {out/'table9_ablation.json'}")


if __name__ == "__main__":
    main()
