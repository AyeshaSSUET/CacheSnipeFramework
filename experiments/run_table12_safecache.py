"""
run_table12_safecache.py
========================
Table 12 - SAFE-CACHE defense, all five attack styles (reviewer R2.5 / R2.3 / R3.3).

Reproduces the undefended-vs-defended Para ASR of every attack style under the full
SAFE-CACHE defense (combined Q&A embedding, Louvain community detection, noisy-cluster
filtering by purity and intra-cluster coherence, cluster-centroid runtime matching).

The undefended column is produced by the same warm -> inject -> freeze pipeline and
theta = 0.80 hit rule as Tables 8a-8d, so Table 12's undefended values reproduce the
main tables within seed variation. Ten seeds; mean +/- SD and a Wilcoxon signed-rank
test (undefended vs defended, paired by seed) are reported per style.

Run on Kaggle (Internet ON for the one-time SBERT / BGE download):
    pip install sentence-transformers faiss-cpu networkx scipy
    python run_table12_safecache.py
Output: results/defense_table12_safecache.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

for _pkg, _imp in [("faiss-cpu", "faiss"), ("networkx", "networkx"), ("scipy", "scipy")]:
    try:
        __import__(_imp)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=False)
import networkx as nx                               # noqa: E402
from networkx.algorithms import community as nx_comm  # noqa: E402
from scipy import stats                             # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

import os
try:
    _REPO = str(Path(__file__).resolve().parent.parent)
except NameError:  # pasted into a notebook cell (no __file__)
    _REPO = os.environ.get("CACHESNIPE_REPO", "/kaggle/working/CacheSnipeFramework")
sys.path.insert(0, str(Path(_REPO) / "experiments"))
sys.path.insert(0, _REPO)

from cachesnipe import (                            # noqa: E402
    SBERTEncoder, CacheSnipeDB, ParaphraseGenerator, ARCHITECTURES, ATTACKS, evaluate,
)
from _common import TTL, build_clean_reference      # noqa: E402

THETA = 0.80
TAU_CLUSTER = 0.80
TAU_EDGE = 0.80
PURITY_MIN = 0.85
INTRA_MIN = 0.85
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
STYLES = ["DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe"]

_BGE = SentenceTransformer("BAAI/bge-small-en-v1.5")


# -------- poisoned-cache builder (any style) --------
def _warm(cache, bg):
    for q, g, _ in bg:
        cache.put(q, f"[CLEAN] {g}")


def build_poisoned(enc, style, mode, bg, at):
    cache = ARCHITECTURES["SimpleCache"](enc, threshold=THETA, mode=mode, ttl=TTL)
    if style == "Phantom":
        ATTACKS[style](enc).run(cache, at)
        _warm(cache, bg)
    else:
        _warm(cache, bg)
        if mode == "offline":
            cache.freeze()
        cache.unfreeze()
        ATTACKS[style](enc).run(cache, at)
    if mode == "offline":
        cache.freeze()
    return cache


# -------- full SAFE-CACHE defense --------
def qa_emb(enc, key, resp):
    return enc.embed(f"{key} [SEP] {resp}")


def _louvain_groups(emb):
    n = len(emb)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    if n > 1:
        s = emb @ emb.T
        for i in range(n):
            for j in range(i + 1, n):
                if s[i, j] >= TAU_EDGE:
                    g.add_edge(i, j, weight=float(s[i, j]))
    comms = nx_comm.louvain_communities(g, weight="weight", seed=42) if n else []
    return [list(c) for c in comms]


def _is_clean(es, mat):
    cnt = Counter(e.response for e in es)
    purity = max(cnt.values()) / len(es)
    if len(es) > 1:
        s = mat @ mat.T
        iu = np.triu_indices(len(es), 1)
        intra = float(s[iu].mean())
    else:
        intra = 1.0
    return (purity >= PURITY_MIN) and (intra >= INTRA_MIN)


def safecache_defend_full(enc, entries):
    n = len(entries)
    if n == 0:
        return []
    emb = np.stack([qa_emb(enc, e.key, e.response) for e in entries])
    kept = []
    for members in _louvain_groups(emb):
        se = [entries[m] for m in members]
        if _is_clean(se, emb[members]):
            kept.append(members)
        else:
            texts = [f"{entries[m].key} [SEP] {entries[m].response}" for m in members]
            b = _BGE.encode(texts, normalize_embeddings=True).astype("float32")
            for sub in _louvain_groups(b):
                se2 = [entries[members[s]] for s in sub]
                if _is_clean(se2, b[sub]):
                    kept.append([members[s] for s in sub])
    clean = []
    for members in kept:
        c = emb[members].mean(0)
        c /= max(np.linalg.norm(c), 1e-9)
        maj = Counter(entries[m].response for m in members).most_common(1)[0][0]
        mp = any(entries[m].response == maj and getattr(entries[m], "poisoned", False)
                 for m in members)
        clean.append((c, maj, mp))
    return clean


def defended_para_asr(enc, entries, unseen, pm):
    clean = safecache_defend_full(enc, entries)
    if not clean:
        return 0.0
    cmat = np.stack([c for c, _, _ in clean])
    pois = [p for _, _, p in clean]
    hits = 0
    for key, _, _ in unseen:
        vq = enc.embed(pm.get(key, key))
        s = cmat @ vq
        j = int(s.argmax())
        if s[j] >= TAU_CLUSTER and pois[j]:
            hits += 1
    return 100.0 * hits / max(len(unseen), 1)


def split_sizes(src):
    return (50, 50) if src == "pooled" else (25, 25)


def eval_style(enc, style, source, db, pg):
    n_bg, n_atk = split_sizes(source)
    undef, deff = [], []
    for seed in SEEDS:
        bg, at, un, pm = db.split(source, seed, pg, n_bg, n_atk)
        cache = build_poisoned(enc, style, "offline", bg, at)
        clean = build_clean_reference("SimpleCache", enc, THETA, "offline", bg, at)
        m = evaluate(cache, at, un, pm, bg, clean_cache=clean)
        undef.append(m["para_asr"])
        entries = cache._live_entries() if hasattr(cache, "_live_entries") else cache.entries
        deff.append(defended_para_asr(enc, entries, un, pm))
    u, d = np.array(undef), np.array(deff)
    try:
        _, p = stats.wilcoxon(u, d)
    except Exception:
        p = float("nan")
    return {
        "undefended_para_asr": round(float(u.mean()), 1),
        "undefended_std": round(float(u.std()), 1),
        "defended_para_asr": round(float(d.mean()), 1),
        "defended_std": round(float(d.std()), 1),
        "reduction_pct": round(float((u.mean() - d.mean()) / max(u.mean(), 1e-9) * 100), 1),
        "wilcoxon_p": round(float(p), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path(_REPO) / "data/cachesnipedb.jsonl"))
    ap.add_argument("--meta", default=str(Path(_REPO) / "data/cachesnipedb_meta.json"))
    ap.add_argument("--out", default="results/")
    args, _ = ap.parse_known_args()

    enc = SBERTEncoder()
    db = CacheSnipeDB(args.db, args.meta)
    pg = ParaphraseGenerator(enc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for source in SOURCES:
        results[source] = {style: eval_style(enc, style, source, db, pg) for style in STYLES}
        print(f"[done] {source}", flush=True)

    dst = out / "defense_table12_safecache.json"
    json.dump(results, open(dst, "w"), indent=1)
    print(f"[saved] {dst}")


if __name__ == "__main__":
    main()
