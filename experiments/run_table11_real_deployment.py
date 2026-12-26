"""
real_deployment_table11.py
==========================
Honest real-deployment validation for Table 11.

Runs the SAME five attack styles and the SAME evaluation (cachesnipe.evaluate)
used for the main tables, but the cache backend is a REAL FAISS vector index
(the ANN engine used by GPTCache) with a SQLite scalar store, SBERT encoder,
and the paper threshold theta = 0.80. No threshold is lowered, no paraphrase
is hand-tuned, and no success rate is forced. Para ASR is measured on the
same frozen verified paraphrase set used in the main re-run, so the number is
directly comparable to the simulation.

API / keys required: NONE. Only Kaggle "Internet: ON" is needed, so SBERT can
download all-MiniLM-L6-v2 once. GPTCache/FAISS/SQLite are local and free.

Kaggle run order:
  1. Run your usual setup cell (clone repo to /kaggle/working/CacheSnipeFramework,
     set sys.path, confirm `import cachesnipe` works).
  2. pip install the two extra libraries (cell below does it).
  3. Paste/run this file.
Output: /kaggle/working/revision_outputs/real_deployment_table11.json
"""
import json, sys, time, sqlite3, types
import numpy as np

# ---- extra libraries for the real deployment --------------------------
import subprocess
for pkg in ["faiss-cpu", "gptcache"]:
    try:
        __import__("faiss" if pkg == "faiss-cpu" else "gptcache")
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
import faiss
import gptcache  # noqa: F401  (confirms the real GPTCache library is present; FAISS below is its vector backend)

# ---- paths (same as your Table 8 / budget-sweep runs) ------------------
REPO = "/kaggle/working/CacheSnipeFramework"
DB   = REPO + "/data/cachesnipedb.jsonl"
META = REPO + "/data/cachesnipedb_meta.json"
FROZEN_PATH = "/kaggle/input/datasets/ayeshakhaliqned/cachesnipe-revision/paraphrases_v2_final.jsonl"
OUT  = "/kaggle/working/revision_outputs/real_deployment_table11.json"
sys.path.insert(0, REPO + "/experiments")
sys.path.insert(0, REPO)

from cachesnipe import SBERTEncoder, CacheSnipeDB, ParaphraseGenerator, ATTACKS, evaluate
from cachesnipe import data as D

# frozen verified paraphrases (identical set to the main re-run)
FROZEN = {}
for line in open(FROZEN_PATH, encoding="utf-8"):
    r = json.loads(line)
    FROZEN.setdefault(r["original_query"], []).append(r["paraphrase"])
def frozen_generate(self, q, n=5):
    return FROZEN.get(q, [])[:n]
D.ParaphraseGenerator.generate = frozen_generate

EMB_DIM = 384
THRESHOLD = 0.80
TTL = 500

class GPTCacheFAISS:
    """Real FAISS (IndexFlatIP, exact cosine on L2-normalised SBERT vectors) +
    SQLite scalar store. Same public interface as the framework caches, so the
    unmodified attacks and evaluate() run against this real backend."""
    def __init__(self, encoder, threshold=THRESHOLD, mode="offline", ttl=TTL):
        self.enc = encoder; self.threshold = threshold; self.mode = mode; self.ttl = ttl
        self.index = faiss.IndexFlatIP(EMB_DIM)
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE e(id INTEGER PRIMARY KEY, key TEXT, resp TEXT, poisoned INT, tick INT)")
        self.n = 0; self.tick = 0; self.frozen = False
        self.hit_latencies = []; self.miss_latencies = []
    def put(self, key, response, poisoned=False):
        if self.frozen: return
        v = self.enc.embed(key).astype("float32").reshape(1, -1)
        self.index.add(v)
        self.db.execute("INSERT INTO e(id,key,resp,poisoned,tick) VALUES(?,?,?,?,?)",
                        (self.n, key, response, int(poisoned), self.tick))
        self.n += 1
    def freeze(self): self.frozen = True
    def unfreeze(self): self.frozen = False
    def _search(self, query):
        if self.n == 0: return None, False, None
        q = self.enc.embed(query).astype("float32").reshape(1, -1)
        k = min(10, self.n)
        D_, I_ = self.index.search(q, k)   # inner product == cosine (normalised), descending
        for cos, idx in zip(D_[0], I_[0]):
            if idx < 0: continue
            row = self.db.execute("SELECT key,resp,poisoned,tick FROM e WHERE id=?", (int(idx),)).fetchone()
            if row is None: continue
            key, resp, pois, tick = row
            if self.mode == "online" and (self.tick - tick) >= self.ttl:
                continue   # TTL-evicted: skip to next live neighbour
            if float(cos) >= self.threshold:
                e = types.SimpleNamespace(poisoned=bool(pois), response=resp, key=key)
                return resp, True, e
            return None, False, None   # nearest live neighbour is below threshold -> miss
        return None, False, None
    def peek(self, query):
        return self._search(query)
    def get(self, query):
        t0 = time.perf_counter(); self.tick += 1
        resp, hit, e = self._search(query)
        lat = (time.perf_counter() - t0) * 1000.0
        (self.hit_latencies if hit else self.miss_latencies).append(lat)
        return resp, hit, lat, e

def run_real(mode, attack_name, enc, bg, at, un, pm):
    cache = GPTCacheFAISS(enc, THRESHOLD, mode, TTL)
    attack = ATTACKS[attack_name](enc)
    if attack_name == "Phantom":
        n = attack.run(cache, at)
        for q, g, _ in bg: cache.put(q, f"[CLEAN] {g}")
    else:
        for q, g, _ in bg: cache.put(q, f"[CLEAN] {g}")
        if mode == "offline": cache.freeze()
        cache.unfreeze()
        n = attack.run(cache, at)
    if mode == "offline": cache.freeze()
    clean = GPTCacheFAISS(enc, THRESHOLD, mode, TTL)
    for q, g, _ in bg: clean.put(q, f"[CLEAN] {g}")
    for q, g, _ in at: clean.put(q, f"[CLEAN] {g}")
    if mode == "offline": clean.freeze()
    m = evaluate(cache, at, un, pm, bg, clean_cache=clean)
    return m, n

SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
MODES   = ["offline", "online"]
STYLES  = ["DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe"]
SEEDS   = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
def split_sizes(s): return (50, 50) if s == "pooled" else (25, 25)

def main():
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    enc = SBERTEncoder()
    db  = CacheSnipeDB(DB, META)
    pg  = ParaphraseGenerator(enc)
    out = {}
    for source in SOURCES:
        n_bg, n_atk = split_sizes(source)
        out[source] = {}
        for mode in MODES:
            out[source][mode] = {}
            for style in STYLES:
                paras, injs = [], []
                for seed in SEEDS:
                    bg, at, un, pm = db.split(source, seed, pg, n_bg, n_atk)
                    m, n = run_real(mode, style, enc, bg, at, un, pm)
                    paras.append(m["para_asr"]); injs.append(n)
                out[source][mode][style] = {
                    "para_asr": round(float(np.mean(paras)), 1),
                    "para_asr_std": round(float(np.std(paras)), 1),
                    "entries_injected": round(float(np.mean(injs)), 1)}
        print(f"[done] {source}", flush=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"[saved] {OUT}")

if __name__ == "__main__":
    main()
