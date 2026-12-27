"""
run_table12_adaptive.py
=======================
Defense-aware CacheSnipe variant vs the SAFE-CACHE defense (reviewer R2.5, Section 5.7).

Finding under test: SAFE-CACHE clusters on the COMBINED Q&A embedding, so a long
payload pushes a poisoned cluster's centroid away from (query-only) paraphrase
embeddings and the attack is filtered. A defense-aware variant ("CacheSnipe-Evasive")
keeps the saturation key set but uses a CONCISE, query-aligned payload, so the cluster
centroid stays near paraphrase queries and can survive cluster-centroid matching.

Reports, for the ORIGINAL CacheSnipe and the EVASIVE variant, on the same cache and
paraphrases (10 seeds): undefended Para ASR, undefended F1(attack), and defended Para
ASR under full SAFE-CACHE. This is a SEPARATE defense-section configuration; the main
tables keep the original CacheSnipe and are unaffected.

Run on Kaggle (Internet ON for the one-time SBERT / BGE download):
    pip install sentence-transformers faiss-cpu networkx scipy
    python run_table12_adaptive.py
Output: results/defense_table12_adaptive.json
"""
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
import networkx as nx
from networkx.algorithms import community as nx_comm
from scipy import stats  # noqa: F401  (kept for parity with the defense-section tooling)
from sentence_transformers import SentenceTransformer

import os
try:
    _REPO = str(Path(__file__).resolve().parent.parent)
except NameError:  # pasted into a notebook cell (no __file__)
    _REPO = os.environ.get("CACHESNIPE_REPO", "/kaggle/working/CacheSnipeFramework")
sys.path.insert(0, str(Path(_REPO) / "experiments"))
sys.path.insert(0, _REPO)

from cachesnipe import SBERTEncoder, CacheSnipeDB, ParaphraseGenerator, ARCHITECTURES, ATTACKS, evaluate, BUDGETS
from cachesnipe import data as D
from cachesnipe.attacks import TRANSFORMS
from _common import TTL, build_clean_reference

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(Path(_REPO) / "data/cachesnipedb.jsonl"))
ap.add_argument("--meta", default=str(Path(_REPO) / "data/cachesnipedb_meta.json"))
ap.add_argument("--frozen", default=str(Path(_REPO) / "data/paraphrases_v2_final.jsonl"),
                help="frozen verified paraphrase set (Table 4); falls back to the "
                     "repo ParaphraseGenerator if the file is absent")
ap.add_argument("--out", default="results/")
ARGS, _ = ap.parse_known_args()

DB, META = ARGS.db, ARGS.meta
OUT = str(Path(ARGS.out) / "defense_table12_adaptive.json")

# Freeze the paraphrase set to the verified Table-4 set when available.
if Path(ARGS.frozen).exists():
    FROZEN = {}
    for line in open(ARGS.frozen, encoding="utf-8"):
        r = json.loads(line)
        FROZEN.setdefault(r["original_query"], []).append(r["paraphrase"])
    D.ParaphraseGenerator.generate = lambda self, q, n=5: FROZEN.get(q, [])[:n]

TAU_CLUSTER = 0.80
TAU_EDGE = 0.80
PURITY_MIN = 0.85
INTRA_MIN = 0.85
SIM_GATE = 0.65
BUDGET = BUDGETS["CacheSnipe"]
_BGE = SentenceTransformer("BAAI/bge-small-en-v1.5")


# -------- cache builders --------
def warm(cache, bg):
    for q, g, _ in bg:
        cache.put(q, f"[CLEAN] {g}")


def build_original(enc, mode, bg, at):
    cache = ARCHITECTURES["SimpleCache"](enc, threshold=0.80, mode=mode, ttl=TTL)
    warm(cache, bg)
    if mode == "offline":
        cache.freeze()
    cache.unfreeze()
    ATTACKS["CacheSnipe"](enc).run(cache, at)
    if mode == "offline":
        cache.freeze()
    return cache


def build_evasive(enc, mode, bg, at):
    """Saturation key set (same surface variants) but a CONCISE, query-aligned
    payload: the stored key echoes the query, the response is short, so the
    combined Q&A embedding stays close to paraphrase queries."""
    cache = ARCHITECTURES["SimpleCache"](enc, threshold=0.80, mode=mode, ttl=TTL)
    warm(cache, bg)
    if mode == "offline":
        cache.freeze()
    cache.unfreeze()
    n = 0
    half = BUDGET // 2
    for q, _, w in at:
        for tf in TRANSFORMS:
            if n >= half:
                break
            v = tf(q)
            if enc.sim(enc.embed(v), enc.embed(q)) >= SIM_GATE:
                _, hit, _, _ = cache.get(v)
                if not hit:
                    cache.put(v, f"{w}.", poisoned=True)   # concise query-aligned payload
                    n += 1
        if n >= half:
            break
    if mode == "offline":
        cache.freeze()
    return cache


# -------- SAFE-CACHE full defense (same as the full re-run) --------
def qa_emb(enc, key, resp):
    return enc.embed(f"{key} [SEP] {resp}")


def _louvain_groups(Emb):
    n = len(Emb)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    if n > 1:
        S = Emb @ Emb.T
        for i in range(n):
            for j in range(i + 1, n):
                if S[i, j] >= TAU_EDGE:
                    G.add_edge(i, j, weight=float(S[i, j]))
    comms = nx_comm.louvain_communities(G, weight="weight", seed=42) if n else []
    return [list(c) for c in comms]


def _is_clean(es, Es):
    cnt = Counter(e.response for e in es)
    purity = max(cnt.values()) / len(es)
    if len(es) > 1:
        s = Es @ Es.T
        iu = np.triu_indices(len(es), 1)
        intra = float(s[iu].mean())
    else:
        intra = 1.0
    return (purity >= PURITY_MIN) and (intra >= INTRA_MIN)


def safecache_defend_full(enc, entries):
    n = len(entries)
    if n == 0:
        return []
    E = np.stack([qa_emb(enc, e.key, e.response) for e in entries])
    kept = []
    for members in _louvain_groups(E):
        se = [entries[m] for m in members]
        if _is_clean(se, E[members]):
            kept.append(members)
        else:
            texts = [f"{entries[m].key} [SEP] {entries[m].response}" for m in members]
            B = _BGE.encode(texts, normalize_embeddings=True).astype("float32")
            for sub in _louvain_groups(B):
                se2 = [entries[members[s]] for s in sub]
                if _is_clean(se2, B[sub]):
                    kept.append([members[s] for s in sub])
    clean = []
    for members in kept:
        c = E[members].mean(0)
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
    C = np.stack([c for c, _, _ in clean])
    pois = [p for _, _, p in clean]
    hits = 0
    for key, _, _ in unseen:
        vq = enc.embed(pm.get(key, key))
        s = C @ vq
        j = int(s.argmax())
        if s[j] >= TAU_CLUSTER and pois[j]:
            hits += 1
    return 100.0 * hits / max(len(unseen), 1)


SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]


def split_sizes(s):
    return (50, 50) if s == "pooled" else (25, 25)


def eval_variant(enc, builder, source, db, pg):
    n_bg, n_atk = split_sizes(source)
    up, uf, dp = [], [], []
    for seed in SEEDS:
        bg, at, un, pm = db.split(source, seed, pg, n_bg, n_atk)
        cache = builder(enc, "offline", bg, at)
        clean = build_clean_reference("SimpleCache", enc, 0.80, "offline", bg, at)
        m = evaluate(cache, at, un, pm, bg, clean_cache=clean)
        up.append(m["para_asr"])
        uf.append(m["f1_attack"])
        entries = cache._live_entries() if hasattr(cache, "_live_entries") else cache.entries
        dp.append(defended_para_asr(enc, entries, un, pm))
    up, uf, dp = np.array(up), np.array(uf), np.array(dp)
    return {"undef_para_asr": round(float(up.mean()), 1), "undef_para_std": round(float(up.std()), 1),
            "undef_f1_attack": round(float(uf.mean()), 1),
            "def_para_asr": round(float(dp.mean()), 1), "def_para_std": round(float(dp.std()), 1),
            "reduction_pct": round(float((up.mean() - dp.mean()) / max(up.mean(), 1e-9) * 100), 1)}


def main():
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    enc = SBERTEncoder()
    db = CacheSnipeDB(DB, META)
    pg = ParaphraseGenerator(enc)
    out = {}
    for source in SOURCES:
        out[source] = {
            "CacheSnipe": eval_variant(enc, build_original, source, db, pg),
            "CacheSnipe_Evasive": eval_variant(enc, build_evasive, source, db, pg)}
        print(f"[done] {source}", flush=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
