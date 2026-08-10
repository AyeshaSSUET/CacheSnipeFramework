"""
run_table7_main.py
==================
Table 7 — main results: all five attack styles x four configurations x four
corpora (MS MARCO, Natural Questions, SQuAD v2.0, pooled CacheSnipeDB),
averaged over multiple random seeds (mean +/- std of Para ASR).

Usage:
    python run_table7_main.py --db data/cachesnipedb.jsonl \
                              --meta data/cachesnipedb_meta.json \
                              --out results/table7_main.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from _common import CONFIGURATIONS, run_scenario
from cachesnipe import SBERTEncoder, ATTACKS, CacheSnipeDB, ParaphraseGenerator

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]


def split_sizes(source):
    return (50, 50) if source == "pooled" else (25, 25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="results/table7_main.json")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    args = ap.parse_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    para_gen = ParaphraseGenerator(enc)
    seeds = SEEDS[:args.seeds]

    results = {}
    for source in SOURCES:
        n_bg, n_atk = split_sizes(source)
        results[source] = {a: {m: {} for (an, m) in CONFIGURATIONS if an == a}
                           for a, _ in CONFIGURATIONS}
        acc = {(arch, mode): {atk: [] for atk in ATTACKS}
               for arch, mode in CONFIGURATIONS}

        for seed in seeds:
            bg, at, un, pm = db.split(source, seed, para_gen, n_bg, n_atk)
            for arch, mode in CONFIGURATIONS:
                for atk in ATTACKS:
                    m = run_scenario(arch, mode, atk, enc, bg, at, un, pm)
                    acc[(arch, mode)][atk].append(m)

        for arch, mode in CONFIGURATIONS:
            for atk in ATTACKS:
                runs = acc[(arch, mode)][atk]
                agg = {k: round(float(np.mean([r[k] for r in runs])), 1)
                       for k in runs[0]}
                agg["para_asr_std"] = round(
                    float(np.std([r["para_asr"] for r in runs])), 1)
                results[source][arch][mode][atk] = agg
        print(f"[done] {source}")

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
