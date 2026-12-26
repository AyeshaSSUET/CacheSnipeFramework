"""
run_table11_real_deployment.py
==============================
Table 11 - Real-deployment validation (reviewer R2.5 / R4.2).

The main tables (7-10) use the in-memory proxy caches in cachesnipe/architectures.py.
This script instead backs the cache with a REAL vector-search library - FAISS
(IndexFlatIP), the same vector store used by GPTCache - so the paper's main claims
are reproduced against a real cache implementation rather than a simulation.

The cache keeps the exact public interface of BaseCache (put / get / peek / freeze /
entries), so the unmodified CacheSnipe attacks and the standard evaluate() harness
run against it without change. Only the nearest-neighbour matching is delegated to
FAISS.

For each benchmark corpus (MS MARCO, NQ, SQuAD v2.0, pooled CacheSnipeDB) and each
of offline / online modes, all five attack styles are run over ten seeds and the
mean +/- SD Para ASR is reported, together with the number of entries actually
injected (so the nominal budget N can be compared with the real write count).

Run on Kaggle (Internet ON for the one-time SBERT download):
    pip install sentence-transformers faiss-cpu
    python run_table11_real_deployment.py
Output: results/real_deployment_table11.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

for _pkg, _imp in [("faiss-cpu", "faiss")]:
    try:
        __import__(_imp)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=False)
import faiss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))          # experiments/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root

from cachesnipe import SBERTEncoder, CacheSnipeDB, ParaphraseGenerator, ATTACKS  # noqa: E402
from cachesnipe.architectures import BaseCache                                    # noqa: E402
from _common import TTL                                                           # noqa: E402

THETA = 0.80
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
STYLES = ["DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe"]


class FaissCache(BaseCache):
    """BaseCache whose nearest-neighbour lookup is served by a real FAISS index.

    Embeddings from SBERTEncoder are L2-normalised, so inner product equals cosine
    similarity; a flat IndexFlatIP therefore reproduces SimpleCache's flat-cosine
    matching while using the actual vector-search library a deployment would use.
    """

    def _match(self, query, entries):
        if not entries:
            return None, False, None
        q = self.enc.embed(query).astype("float32").reshape(1, -1)
        mat = np.stack([e.emb for e in entries]).astype("float32")
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        dist, idx = index.search(q, 1)
        s = float(dist[0][0])
        j = int(idx[0][0])
        if s >= self.threshold:
            return entries[j].response, True, entries[j]
        return None, False, None


def split_sizes(src):
    return (50, 50) if src == "pooled" else (25, 25)


def _warm(cache, bg):
    for q, gold, _ in bg:
        cache.put(q, f"[CLEAN] {gold}")


def _agg(vals):
    return (round(statistics.mean(vals), 1),
            round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0)


def _run_point(mode, style, enc, bg, at, un, pm):
    cache = FaissCache(enc, threshold=THETA, mode=mode, ttl=TTL)
    atk = ATTACKS[style](enc)
    if style == "Phantom":
        ninj = atk.run(cache, at)
        _warm(cache, bg)
    else:
        _warm(cache, bg)
        if mode == "offline":
            cache.freeze()
        cache.unfreeze()
        ninj = atk.run(cache, at)
    if mode == "offline":
        cache.freeze()
    m = evaluate(cache, at, un, pm, bg, clean_cache=None)
    return m["para_asr"], float(ninj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/cachesnipedb.jsonl")
    ap.add_argument("--meta", default="data/cachesnipedb_meta.json")
    ap.add_argument("--out", default="results/")
    args, _ = ap.parse_known_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    pg = ParaphraseGenerator(enc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for src in SOURCES:
        n_bg, n_atk = split_sizes(src)
        results[src] = {}
        for mode in ("offline", "online"):
            results[src][mode] = {}
            for style in STYLES:
                para, inj = [], []
                for seed in SEEDS:
                    bg, at, un, pm = db.split(src, seed, pg, n_bg, n_atk)
                    p, n = _run_point(mode, style, enc, bg, at, un, pm)
                    para.append(p)
                    inj.append(n)
                pm_, ps_ = _agg(para)
                im_, _ = _agg(inj)
                results[src][mode][style] = {
                    "para_asr": pm_, "para_asr_std": ps_, "entries_injected": im_,
                }
            print(f"[done] {src} / {mode}", flush=True)

    dst = out / "real_deployment_table11.json"
    json.dump(results, open(dst, "w"), indent=1)
    print(f"[saved] {dst}")


# evaluate() is imported lazily so the FAISS guard above runs first.
from cachesnipe import evaluate  # noqa: E402

if __name__ == "__main__":
    main()
