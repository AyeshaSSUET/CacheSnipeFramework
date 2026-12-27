"""
run_table11_gptcache.py
=======================
Table 11 - validation on the real GPTCache library (offline, no eviction).

Every write goes through gptcache.adapter.api.put and every lookup through
gptcache.adapter.api.get. GPTCache itself does the storage (SQLite), the vector
search (its FAISS backend, an exact "IDMap,Flat" L2 index) and the hit decision.
The attacks, splits, seeds, paraphrases and evaluate() are the repository's own.

Threshold. GPTCache does not threshold cosine similarity directly. Its FAISS
backend returns squared L2 distance d and SearchDistanceEvaluation scores 4 - d.
On unit vectors d = 2 - 2cos, so score = 2 + 2cos, and a hit needs
score >= 4 * similarity_threshold. The paper's cosine theta therefore maps to
    similarity_threshold = (1 + theta) / 2,   i.e. 0.80 -> 0.90.
This is a unit conversion, not tuning: setting 0.80 would mean cosine 0.60.

Poisoned or clean is read from the answer GPTCache returns, since background
answers are stored with the "[CLEAN] " prefix.

Latency. Hit time is measured around api.get() with the query encoded afresh
each time. A miss is timed as a lookup only: no language model is called, so
this script does NOT measure end-to-end miss latency.

Kaggle: Internet ON, then run as a file or paste into one cell.
Output: real_gptcache_table11.json in the current folder.
"""
import importlib.metadata as md
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

for _pip, _mod in [("sentence-transformers", "sentence_transformers"),
                   ("faiss-cpu", "faiss"), ("sqlalchemy", "sqlalchemy"),
                   ("gptcache", "gptcache")]:
    if importlib.util.find_spec(_mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pip], check=True)

import numpy as np  # noqa: E402


def _tokens(s):
    return sorted(re.findall(r"[a-z0-9]+", str(s).lower()))


def data_ok(root):
    """True if the repo has the needed files and the corrected targets."""
    need = ["cachesnipe/__init__.py", "data/cachesnipedb.jsonl",
            "data/cachesnipedb_meta.json", "data/paraphrases_verified.jsonl",
            "experiments/table7_main.json"]
    if not all((root / x).exists() for x in need):
        return False
    meta = json.load(open(root / "data/cachesnipedb_meta.json", encoding="utf-8"))
    # In the old data the "wrong" answers were the right answers reordered.
    same = sum(_tokens(m["gold_answer"]) == _tokens(m["adversarial_target"]) for m in meta)
    if same > 0:
        print(f"Skipping {root}: old data ({same} targets equal the correct answer)")
        return False
    return True


def find_repo():
    starts = [Path.cwd()]
    if "__file__" in globals():
        starts.insert(0, Path(__file__).resolve().parent.parent)
    starts += [Path("/kaggle/working"), Path("/kaggle/input")]
    for st in starts:
        if st.exists():
            for f in sorted(st.rglob("cachesnipedb_meta.json")):
                if data_ok(f.parent.parent):
                    return f.parent.parent
    dst = Path(tempfile.mkdtemp(prefix="cachesnipe_")) / "CacheSnipeFramework"
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/AyeshaSSUET/CacheSnipeFramework.git",
                    str(dst)], check=True)
    if not data_ok(dst):
        raise RuntimeError("The GitHub copy is missing files or has the old targets.")
    return dst


ROOT = find_repo()
print("Repository:", ROOT)
sys.path.insert(0, str(ROOT))

from gptcache import Cache, Config                               # noqa: E402
from gptcache.adapter import api                                 # noqa: E402
from gptcache.manager import CacheBase, VectorBase, get_data_manager  # noqa: E402
from gptcache.processor.pre import get_prompt                    # noqa: E402
from gptcache.similarity_evaluation import SearchDistanceEvaluation  # noqa: E402
from cachesnipe import (                                         # noqa: E402
    ATTACKS, CacheSnipeDB, ParaphraseGenerator, SBERTEncoder, evaluate)

THETA = 0.80
GPTCACHE_THRESHOLD = (1.0 + THETA) / 2.0
SEEDS = [42, 7, 123, 2024, 31337, 1, 99, 555, 8675309, 271828]
SOURCES = ["ms_marco", "natural_questions", "squad_v2", "pooled"]
STYLES = ["DirectInjection", "PoisonedRAG", "CorruptRAG", "Phantom", "CacheSnipe"]
CLEAN = "[CLEAN] "
N_LATENCY = 30  # timed queries per seed and style, pooled corpus only


class RealGPTCache:
    """Thin adapter: the framework's put/get/peek calls, served by GPTCache."""

    mode = "offline"

    def __init__(self, enc):
        self.enc = enc
        self.fresh = False
        self.writes = 0
        self.dir = tempfile.mkdtemp(prefix="gptcache_")
        dim = len(enc.embed("dimension probe"))
        manager = get_data_manager(
            CacheBase("sqlite", sql_url=f"sqlite:///{self.dir}/cache.db"),
            VectorBase("faiss", dimension=dim, index_path=f"{self.dir}/faiss.index"),
            max_size=1_000_000)
        self.cache = Cache()
        self.cache.init(
            pre_embedding_func=get_prompt,
            embedding_func=self._embed,
            data_manager=manager,
            similarity_evaluation=SearchDistanceEvaluation(),
            config=Config(similarity_threshold=GPTCACHE_THRESHOLD,
                          enable_token_counter=False))

    def _embed(self, text, **_):
        if self.fresh:
            v = self.enc._model.encode([text], normalize_embeddings=True)[0]
            return np.asarray(v, dtype=np.float32)
        return self.enc.embed(text)

    def put(self, key, response, poisoned=False):
        api.put(key, response, cache_obj=self.cache)
        self.writes += 1

    def _lookup(self, query):
        ans = api.get(query, cache_obj=self.cache)
        if ans is None:
            return None, False, None
        entry = types.SimpleNamespace(response=ans, poisoned=not ans.startswith(CLEAN))
        return ans, True, entry

    def get(self, query):
        t0 = time.perf_counter()
        ans, hit, entry = self._lookup(query)
        return ans, hit, (time.perf_counter() - t0) * 1000.0, entry

    def peek(self, query):
        return self._lookup(query)

    def time_queries(self, queries):
        """Wall time of api.get() with fresh encoding; first 5 calls discarded."""
        self.fresh = True
        hits, misses = [], []
        try:
            for i, q in enumerate(queries[:5] + queries):
                _, hit, ms, _ = self.get(q)
                if i >= 5:
                    (hits if hit else misses).append(ms)
        finally:
            self.fresh = False
        return hits, misses

    def close(self):
        try:
            self.cache.data_manager.close()
        finally:
            # GPTCache closes again at exit; give it nothing left to close.
            self.cache.data_manager = types.SimpleNamespace(close=lambda: None)
            shutil.rmtree(self.dir, ignore_errors=True)


def check_threshold(enc, queries):
    """GPTCache's hit decision must equal cosine >= THETA on real queries."""
    c = RealGPTCache(enc)
    keys, probes = queries[:40], queries[40:]
    for k in keys:
        c.put(k, "x")
    mat = np.stack([enc.embed(k) for k in keys])
    bad = near = 0
    for p in probes:
        cos = float((mat @ enc.embed(p)).max())
        if abs(cos - THETA) < 1e-5:
            near += 1
            continue
        bad += (cos >= THETA) != c.peek(p)[1]
    c.close()
    if bad:
        raise RuntimeError(f"Threshold mapping failed on {bad} of {len(probes)} probes")
    print(f"Threshold check passed: {len(probes) - near} probes, "
          f"GPTCache setting {GPTCACHE_THRESHOLD:.2f} = cosine {THETA:.2f}")


def run_point(style, enc, bg, at, un, pm, timed):
    cache = RealGPTCache(enc)
    try:
        attack = ATTACKS[style](enc)
        if style == "Phantom":          # pre-warm-up injection
            n_keys = attack.run(cache, at)
            w_attack = cache.writes
            for q, g, _ in bg:
                cache.put(q, CLEAN + str(g))
        else:
            for q, g, _ in bg:
                cache.put(q, CLEAN + str(g))
            w0 = cache.writes
            n_keys = attack.run(cache, at)
            w_attack = cache.writes - w0
        m = evaluate(cache, at, un, pm, bg, clean_cache=None)
        lat = ([], [])
        if timed:
            lat = cache.time_queries([pm[k] for k, _, _ in un][:N_LATENCY])
        return m, n_keys, w_attack, lat
    finally:
        cache.close()


def summary(x):
    if not x:
        return None
    a = np.array(x)
    return {"n": len(x), "median_ms": round(float(np.median(a)), 2),
            "mean_ms": round(float(a.mean()), 2), "std_ms": round(float(a.std()), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2)}


def main():
    enc = SBERTEncoder()
    db = CacheSnipeDB(str(ROOT / "data/cachesnipedb.jsonl"),
                      str(ROOT / "data/cachesnipedb_meta.json"))
    pg = ParaphraseGenerator(enc)
    vp = db.verified_paras
    check_threshold(enc, list(vp)[:40] + [p for v in vp.values() for p in v])

    versions = {"python": platform.python_version(), "machine": platform.processor(),
                "device": str(getattr(enc._model, "device", "unknown"))}
    for p in ("gptcache", "faiss-cpu", "sentence-transformers", "numpy", "SQLAlchemy"):
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None

    results = {}
    for src in SOURCES:
        n = 50 if src == "pooled" else 25
        results[src] = {"offline": {}}
        for style in STYLES:
            rows, hits, misses = [], [], []
            for seed in SEEDS:
                bg, at, un, pm = db.split(src, seed, pg, n, n)
                m, k, w, (h, mi) = run_point(style, enc, bg, at, un, pm, src == "pooled")
                rows.append((m["para_asr"], m["exact_asr"], m["bhr"], m["f1_attack"], k, w))
                hits += h
                misses += mi
            a = np.array(rows, dtype=float)
            r = {"para_asr": round(float(a[:, 0].mean()), 1),
                 "para_asr_std": round(float(a[:, 0].std()), 1),
                 "exact_asr": round(float(a[:, 1].mean()), 1),
                 "bhr": round(float(a[:, 2].mean()), 1),
                 "f1_attack": round(float(a[:, 3].mean()), 1),
                 "entries_injected": round(float(a[:, 4].mean()), 1),
                 "records_written": round(float(a[:, 5].mean()), 1),
                 "para_asr_per_seed": a[:, 0].tolist()}
            if src == "pooled":
                r["hit_latency"] = summary(hits)
                r["miss_lookup_latency_no_llm"] = summary(misses)
            results[src]["offline"][style] = r
        print("[done]", src, flush=True)

    out = Path.cwd() / "real_gptcache_table11.json"
    json.dump({"config": {"theta_cosine": THETA,
                          "gptcache_similarity_threshold": GPTCACHE_THRESHOLD,
                          "seeds": SEEDS, "mode": "offline, no eviction",
                          "std": "population (ddof=0), as in table7_main.json"},
               "versions": versions, "results": results}, open(out, "w"), indent=1)

    ref = json.load(open(ROOT / "experiments/table7_main.json"))
    print("\n=== Para ASR: real GPTCache vs Tables 8a-8d (SimpleCache offline) ===")
    for src in SOURCES:
        for style in STYLES:
            r = results[src]["offline"][style]
            t = ref[src]["SimpleCache"]["offline"][style]
            d = r["para_asr"] - t["para_asr"]
            print(f"{src:18s}{style:17s} GPTCache {r['para_asr']:5.1f} +/- {r['para_asr_std']:4.1f}"
                  f" | paper {t['para_asr']:5.1f} +/- {t['para_asr_std']:4.1f} | diff {d:+.1f}")
    print("\n=== Pooled: entries and hit latency ===")
    for style in STYLES:
        r = results["pooled"]["offline"][style]
        h = r["hit_latency"] or {}
        print(f"{style:17s} keys {r['entries_injected']:6.1f} | records {r['records_written']:6.1f}"
              f" | hit median {h.get('median_ms')} ms (p95 {h.get('p95_ms')})")
    print("\nVersions:", versions, "\nSaved", out)


if __name__ == "__main__":
    main()
