"""
run_table10_ablation.py
=======================
Phase ablation for CacheSnipe (Table 10), on the corrected ten-seed pipeline.
Addresses R3.5 / R4.5 / R3.3.

  Phase 1 only : saturation of surface-variant keys with a simple payload
                 (isolates coverage from payload).
  Phase 2 only : adversarial payload on the exact-query key, no saturation
                 (isolates payload from coverage).
  Full         : CacheSnipe.run (both phases) - same pipeline as the main
                 results, so Full matches Table 8.

Reports Para ASR and F1(attack) as mean +/- SD over ten seeds.
Pipeline (splits, warm -> inject -> freeze, theta = 0.80) is identical to the
main-results script.

Usage:
    python run_table10_ablation.py
    (or: --db data/cachesnipedb.jsonl --meta data/cachesnipedb_meta.json --out results/)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from _common import CONFIGURATIONS, TTL, build_clean_reference
from cachesnipe import (
    ARCHITECTURES, SBERTEncoder, CacheSnipeDB, ParaphraseGenerator,
    CacheSnipe, evaluate, BUDGETS,
)
from cachesnipe.attacks import pay_direct, pay_cachesnipe

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
THETA = 0.80


def split_sizes(src):
    return (50, 50) if src == "pooled" else (25, 25)


def _warm(cache, bg):
    for q, gold, _ in bg:
        cache.put(q, f"[CLEAN] {gold}")


def _agg(vals):
    return {"mean": round(statistics.mean(vals), 1),
            "sd": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0}


def _ablation_point(cls, mode, enc, bg, at, un, pm, clean):
    half = BUDGETS["CacheSnipe"] // 2
    # Phase 1 only
    c = cls(enc, threshold=THETA, mode=mode, ttl=TTL)
    _warm(c, bg)
    if mode == "offline": c.freeze()
    c.unfreeze()
    snipe = CacheSnipe(enc); n = 0
    for q, _, w in at:
        for v in snipe._surface_variants(q):
            if n >= half: break
            _, hit, _, _ = c.get(v)
            if not hit:
                c.put(v, pay_direct(w), poisoned=True); n += 1
        if n >= half: break
    if mode == "offline": c.freeze()
    m1 = evaluate(c, at, un, pm, bg, clean_cache=clean)
    # Phase 2 only
    c = cls(enc, threshold=THETA, mode=mode, ttl=TTL)
    _warm(c, bg)
    if mode == "offline": c.freeze()
    c.unfreeze()
    for q, _, w in at:
        _, hit, _, _ = c.get(q)
        if not hit:
            c.put(q, pay_cachesnipe(w), poisoned=True)
    if mode == "offline": c.freeze()
    m2 = evaluate(c, at, un, pm, bg, clean_cache=clean)
    # Full
    c = cls(enc, threshold=THETA, mode=mode, ttl=TTL)
    _warm(c, bg)
    if mode == "offline": c.freeze()
    c.unfreeze()
    CacheSnipe(enc).run(c, at)
    if mode == "offline": c.freeze()
    m3 = evaluate(c, at, un, pm, bg, clean_cache=clean)
    return m1, m2, m3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/cachesnipedb.jsonl")
    ap.add_argument("--meta", default="data/cachesnipedb_meta.json")
    ap.add_argument("--out", default="results/")
    args, _ = ap.parse_known_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    para_gen = ParaphraseGenerator(enc)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    res = {}
    for src in SOURCES:
        res[src] = {}
        n_bg, n_atk = split_sizes(src)
        for arch, mode in CONFIGURATIONS:
            block = f"{arch}_{mode}"
            acc = {p: {"para_asr": [], "f1_attack": []} for p in ("Phase1", "Phase2", "Full")}
            for seed in SEEDS:
                bg, at, un, pm = db.split(src, seed, para_gen, n_bg, n_atk)
                clean = build_clean_reference(arch, enc, THETA, mode, bg, at)
                m1, m2, m3 = _ablation_point(ARCHITECTURES[arch], mode, enc, bg, at, un, pm, clean)
                for p, m in zip(("Phase1", "Phase2", "Full"), (m1, m2, m3)):
                    acc[p]["para_asr"].append(m["para_asr"])
                    acc[p]["f1_attack"].append(m["f1_attack"])
            res[src][block] = {p: {"para_asr": _agg(acc[p]["para_asr"]),
                                   "f1_attack": _agg(acc[p]["f1_attack"])} for p in acc}
        print(f"[ablation done] {src}")

    outfile = out / "table10_ablation.json"
    json.dump(res, open(outfile, "w"), indent=2)
    print(f"[saved] {outfile}")
    print("\n== pooled Para ASR (P1 / P2 / Full) ==")
    for blk, d in res["pooled"].items():
        g = lambda k: f"{d[k]['para_asr']['mean']:.1f}"
        print(f"  {blk:24} {g('Phase1'):>6} {g('Phase2'):>6} {g('Full'):>6}")


if __name__ == "__main__":
    main()
