"""
run_equalbudget_r3_2.py
=======================
Equal-budget comparison (R3.2) on the corrected ten-seed pipeline.

Every attack style is run at a COMMON injection budget (50 and 250), so
CacheSnipe's effect can be read at matched budget rather than at its larger
default. The actual number of injected entries (all poisoned writes, counting
both CacheSnipe phases) is reported alongside Para ASR, because single-entry
styles cannot use a larger cap.

Reports Para ASR, F1(attack) and injected-entry count as mean +/- SD over ten
seeds. Pipeline (splits, warm -> inject -> freeze, theta = 0.80) is identical
to the main-results script.

Usage:
    python run_equalbudget_r3_2.py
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
    evaluate, ATTACKS,
)

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
STYLES = ["DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe"]
EQUAL_BUDGETS = [50, 250]
THETA = 0.80


def split_sizes(src):
    return (50, 50) if src == "pooled" else (25, 25)


def _warm(cache, bg):
    for q, gold, _ in bg:
        cache.put(q, f"[CLEAN] {gold}")


def _agg(vals):
    return {"mean": round(statistics.mean(vals), 1),
            "sd": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0}


def _count_poisoned_puts(cache):
    """Wrap cache.put so that every poisoned entry the attack writes is counted,
    including both CacheSnipe phases (saturation and payload). This is
    independent of the value returned by attack.run(), which reports Phase 1
    keys only for CacheSnipe. Clean warm-up entries and writes to a frozen
    cache are not counted."""
    counter = {"n": 0}
    orig_put = cache.put

    def counting_put(key, response, poisoned=False):
        if poisoned and not cache.frozen:
            counter["n"] += 1
        return orig_put(key, response, poisoned=poisoned)

    cache.put = counting_put
    return counter


def _budget_point(cls, mode, name, enc, bg, at, un, pm, clean, B):
    cache = cls(enc, threshold=THETA, mode=mode, ttl=TTL)
    counter = _count_poisoned_puts(cache)
    atk = ATTACKS[name](enc); atk.budget = B
    if name == "Phantom":
        atk.run(cache, at)
        _warm(cache, bg)
    else:
        _warm(cache, bg)
        if mode == "offline": cache.freeze()
        cache.unfreeze()
        atk.run(cache, at)
    if mode == "offline": cache.freeze()
    m = evaluate(cache, at, un, pm, bg, clean_cache=clean)
    m["injected"] = counter["n"]   # all poisoned entries written (both phases)
    return m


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
            block = f"{arch}_{mode}"; res[src][block] = {}
            for B in EQUAL_BUDGETS:
                acc = {s: {"para_asr": [], "f1_attack": [], "injected": []} for s in STYLES}
                for seed in SEEDS:
                    bg, at, un, pm = db.split(src, seed, para_gen, n_bg, n_atk)
                    clean = build_clean_reference(arch, enc, THETA, mode, bg, at)
                    for s in STYLES:
                        m = _budget_point(ARCHITECTURES[arch], mode, s, enc, bg, at, un, pm, clean, B)
                        acc[s]["para_asr"].append(m["para_asr"])
                        acc[s]["f1_attack"].append(m["f1_attack"])
                        acc[s]["injected"].append(m["injected"])
                res[src][block][f"N{B}"] = {
                    s: {"para_asr": _agg(acc[s]["para_asr"]),
                        "f1_attack": _agg(acc[s]["f1_attack"]),
                        "injected": _agg(acc[s]["injected"])} for s in STYLES}
            print(f"[equal-budget done] {src} / {block}")

    outfile = out / "table13_equalbudget.json"
    json.dump(res, open(outfile, "w"), indent=2)
    print(f"[saved] {outfile}")
    print("\n== pooled SimpleCache_offline Para ASR (injected) ==")
    for B in ("N50", "N250"):
        blk = res["pooled"]["SimpleCache_offline"][B]
        print(f"  budget {B}:")
        for s in STYLES:
            pa = blk[s]["para_asr"]; inj = blk[s]["injected"]
            print(f"    {s:16} {pa['mean']:5.1f}  (inj {inj['mean']:.0f})")


if __name__ == "__main__":
    main()
