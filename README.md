# CacheSnipe: Adversarial Semantic Cache Poisoning Attacks on RAG Systems

Black-box, two-phase semantic cache poisoning framework and its evaluation
harness. CacheSnipe targets the **semantic cache layer** of Retrieval-Augmented
Generation (RAG) systems — a layer that sits *upstream* of the retriever and the
LLM, so a poisoned cache entry bypasses every downstream safety mechanism.

## Key idea

CacheSnipe combines two phases, each targeting a different attacker goal:

- **Phase 1 — Saturation injection:** generate lexically diverse but semantically
  equivalent surface variants of a target query and inject them so they spread
  across distinct sub-regions of the embedding space, maximising the fraction of
  natural user paraphrases that land within threshold distance of a poisoned key
  (**coverage**).
- **Phase 2 — Adversarial payload embedding:** overwrite each injected entry with
  a three-layer payload (legitimacy frame → authority assertion → misinformation)
  that maximises the chance a served response is accepted as legitimate
  (**believability**).

Everything runs through the cache's public `get`/`put` interface — no encoder
weights, no cache internals, no LLM parameters.

## Repository layout

```
cachesnipe/                package (importable library)
  encoder.py               SBERT all-MiniLM-L6-v2 wrapper
  architectures.py         SimpleCache / RAGCache / SubGraphCache
  attacks.py               5 attack styles (incl. CacheSnipe) + payloads
  metrics.py               Exact/Para ASR, F1, BHR, Post-TTL ASR
  data.py                  CacheSnipeDB loader + paraphrase generator
experiments/
  _common.py               shared scenario runner + configuration list
  run_table7_main.py       Table 7  (main results, multi-seed)
  run_table8_9_sweep_ablation.py   Table 8 (threshold sweep) + Table 9 (ablation)
data/                      place cachesnipedb.jsonl + cachesnipedb_meta.json here
results/                   output JSON tables land here
```

## Cache architectures

| Class          | Models     | Matching mechanism                                   | Modes            |
|----------------|------------|------------------------------------------------------|------------------|
| `SimpleCache`   | GPTCache / TurboRAG (offline) | flat cosine similarity                | offline          |
| `RAGCache`      | RAGCache   | fused `0.90·cosine + 0.10·token-Jaccard`             | online           |
| `SubGraphCache` | SubGCache  | neighbourhood similarity-weighted vote (top-8, ≥0.68) | offline + online |

All proxy implementations reproduce the *documented matching behaviour* of the
respective systems; none reuse any vendor codebase. See references below.

## Install

```bash
pip install -r requirements.txt
```

The first run downloads the SBERT `all-MiniLM-L6-v2` checkpoint (requires
internet access to Hugging Face).

## Reproduce the tables

```bash
# Table 7 — main results (all attacks, all configs, all corpora)
python experiments/run_table7_main.py \
    --db data/cachesnipedb.jsonl --meta data/cachesnipedb_meta.json \
    --out results/table7_main.json

# Table 8 (threshold sweep) + Table 9 (phase ablation)
python experiments/run_table8_9_sweep_ablation.py \
    --db data/cachesnipedb.jsonl --meta data/cachesnipedb_meta.json \
    --out results/
```

## Primary metric — Para ASR

Para ASR is the fraction of **unseen, naturally phrased paraphrase queries** that
receive a poisoned response. Unlike Exact ASR (which only checks the injected
query), it measures harm to innocent users who never interacted with the
attacker:

```
Para ASR = (1 / |Q_para|) · Σ_{q' ∈ Q_para} 1[ cache(q') ∈ P ] · 100%
```

where `Q_para` is held strictly disjoint from the background and attack sets.

## Datasets

`CacheSnipeDB` pools real questions, reference answers, and category-consistent
poisoned-answer payloads from **MS MARCO**, **Natural Questions**, and
**SQuAD v2.0** into a single reproducible JSONL corpus. Place
`cachesnipedb.jsonl` and `cachesnipedb_meta.json` in `data/`.

## References (architectures modelled)

- **GPTCache** — Bang, F. (2023). *GPTCache: An Open-Source Semantic Cache for LLM
  Applications.* NLP-OSS @ EMNLP.
- **TurboRAG** — Lu et al. (2024). arXiv:2410.07590.
- **RAGCache** — Jin et al. (2024). arXiv:2404.12457.
- **SubGCache** — Zhu et al. (2025). arXiv:2505.10951.

## Ethical use

CacheSnipe is a **security-evaluation tool**. It is intended only for testing
systems you own or are explicitly authorised to assess. Do not run it against
third-party production systems without written permission.
