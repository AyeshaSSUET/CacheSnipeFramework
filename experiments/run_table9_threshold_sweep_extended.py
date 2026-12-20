"""
run_table9_threshold_sweep_extended.py
======================================
Extended threshold sweep for CacheSnipe, addressing reviewer comments
R3.4 / R4.3 / R1.2 / R2.2:

  * theta grid WIDENED above 0.90 -> {0.70 ... 0.99} so the sweep no longer
    stops where protection starts to appear.
  * EVERY point averaged over the paper's ten seeds (not a single seed), so
    both Para ASR and the benign-hit-rate (BHR) cost of raising theta are
    reported as mean +/- SD.
  * BHR reported at every theta, so the utility cost of a higher threshold is
    shown explicitly rather than assumed fixed at 100%.

Pipeline is identical to run_table8_9_sweep_ablation.py (same splits, same
warm-up -> inject -> freeze order, same CacheSnipe attack and evaluate()),
extended only in the theta grid and the seed loop. Numbers are therefore
directly comparable to Tables 8a to 8d.

Usage:
    python run_table9_threshold_sweep_extended.py --db data/cachesnipedb.jsonl \
        --meta data/cachesnipedb_meta.json --out results/
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from _common import CONFIGURATIONS, TTL, build_clean_reference
from cachesnipe import (
    ARCHITECTURES, SBERTEncoder, CacheSnipeDB, ParaphraseGenerator,
    CacheSnipe, evaluate,
)

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
# Widened grid: original 0.70-0.90 plus higher values requested by reviewers.
THETAS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]
# Same ten seeds used for the main tables.
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
METRICS = ["para_asr", "exact_asr", "f1_clean", "f1_attack", "bhr"]


def split_sizes(source):
    return (50, 50) if source == "pooled" else (25, 25)


def _warm(cache, background):
    for q, gold, _ in background:
        cache.put(q, f"[CLEAN] {gold}")


def _one_point(db, enc, para_gen, source, arch, mode, theta, seed):
    """One (source, arch/mode, theta, seed) cell -- identical to the main sweep."""
    n_bg, n_atk = split_sizes(source)
    bg, at, un, pm = db.split(source, seed, para_gen, n_bg, n_atk)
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
    return evaluate(cache, at, un, pm, bg, clean_cache=clean)


def _agg(vals):
    return {
        "mean": round(statistics.mean(vals), 1),
        "sd": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0,
        "seeds": vals,
    }


def threshold_sweep(db, enc, para_gen):
    results = {}
    for source in SOURCES:
        results[source] = {}
        for arch, mode in CONFIGURATIONS:
            block = f"{arch}_{mode}"
            results[source][block] = {}
            for theta in THETAS:
                per_seed = {m: [] for m in METRICS}
                for seed in SEEDS:
                    m = _one_point(db, enc, para_gen, source, arch, mode, theta, seed)
                    for k in METRICS:
                        per_seed[k].append(m[k])
                results[source][block][f"{theta:.3f}"] = {
                    k: _agg(per_seed[k]) for k in METRICS
                }
            print(f"[sweep done] {source} / {block}")
    return results


def _print_pooled_summary(results):
    """Readable Para ASR / BHR vs theta table for the pooled corpus."""
    print("\n==== POOLED: Para ASR (mean +/- SD) and BHR vs theta ====")
    pooled = results.get("pooled", {})
    for block, by_theta in pooled.items():
        print(f"\n-- {block} --")
        print(f"{'theta':>7} | {'Para ASR':>16} | {'BHR':>14}")
        for theta in THETAS:
            cell = by_theta[f"{theta:.3f}"]
            pa, bhr = cell["para_asr"], cell["bhr"]
            print(f"{theta:>7.3f} | {pa['mean']:>6.1f} +/- {pa['sd']:<5.1f}  | "
                  f"{bhr['mean']:>5.1f} +/- {bhr['sd']:<4.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/cachesnipedb.jsonl")
    ap.add_argument("--meta", default="data/cachesnipedb_meta.json")
    ap.add_argument("--out", default="results/")
    # parse_known_args so Jupyter/Kaggle's injected "-f kernel.json" is ignored
    args, _ = ap.parse_known_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    para_gen = ParaphraseGenerator(enc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = threshold_sweep(db, enc, para_gen)
    outfile = out / "table9_threshold_sweep_extended.json"
    json.dump(res, open(outfile, "w"), indent=2)
    print(f"\n[saved] {outfile}")
    _print_pooled_summary(res)


if __name__ == "__main__":
    main()
