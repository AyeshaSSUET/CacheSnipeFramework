# CacheSnipe: Adversarial Semantic Cache Poisoning Attacks on RAG Systems

Black-box, two-phase semantic cache poisoning framework and its evaluation
harness. CacheSnipe targets the **semantic cache layer** of Retrieval-Augmented
Generation (RAG) systems. This layer sits *upstream* of the retriever and the
LLM, so a cache hit returns the stored response without retrieval or generation.

## Key idea

CacheSnipe combines two phases:

- **Phase 1, saturation injection:** generate surface variants of a target query
  and submit a poisoned entry for each variant that returns a cache miss, so the
  poisoned keys spread across the embedding neighbourhood of the target
  (**coverage**).
- **Phase 2, adversarial payload embedding:** append a second entry with a
  three-layer payload (legitimacy frame → authority assertion → misinformation)
  under each saturated key. No entry is modified in place. In online caches these
  later entries keep the saturated keys poisoned after the earlier ones expire
  (**persistence under eviction**).

## Threat model

The attacker has **no knowledge** of the cache data store, encoder, retrieval
index or LLM, and uses two operations only:

1. **Query:** submit a query and observe whether it was a cache hit.
2. **Submit:** submit a query-response pair that the deployment admits to the
   cache through its public write-through path (Model C in the paper).

"Black-box" refers to the absence of knowledge of the internals, not to an
absence of write capability. Deployments with no attacker-writable path are
outside the threat model.

In the code these operations map to the cache's `get` and `put` methods. The hit
flag returned by `get` stands in for the latency signal of a real deployment. The
`poisoned` flag passed to `put` is evaluation bookkeeping, and the attack never
reads it. To filter its variants, CacheSnipe uses a public sentence-embedding
model on the attacker side. In these experiments the cache uses the same model,
which is the worst case for the defender.

## Repository layout

```
cachesnipe/                              importable package
  encoder.py                             SBERT all-MiniLM-L6-v2 wrapper
  architectures.py                       SimpleCache / RAGCache / SubGraphCache
  attacks.py                             five attack styles (incl. CacheSnipe) + payloads
  metrics.py                             Exact/Para ASR, F1, BHR, Post-TTL ASR
  data.py                                CacheSnipeDB loader and experiment splits
data/
  cachesnipedb.jsonl                     pooled corpus (150 queries)
  cachesnipedb_meta.json                 reference answers and adversarial targets
  paraphrases_verified.jsonl             verified paraphrases (144 queries, 557 paraphrases)
experiments/
  _common.py                             shared scenario runner and configurations
  generate_adversarial_targets.py        builds the adversarial targets
  run_*.py                               one script per table (see below)
  *.json                                 result files behind the paper's tables
```

## Cache architectures

| Class           | Models                        | Matching mechanism                                    | Modes            |
|-----------------|-------------------------------|-------------------------------------------------------|------------------|
| `SimpleCache`   | GPTCache / TurboRAG (offline) | flat cosine similarity                                | offline          |
| `RAGCache`      | RAGCache                      | fused `0.90·cosine + 0.10·token-Jaccard`              | online           |
| `SubGraphCache` | SubGCache                     | neighbourhood similarity-weighted vote (top-8, ≥0.68) | offline + online |

These are proxy implementations of the *documented matching behaviour* of the
respective systems. None reuses a vendor codebase.

## Install

```bash
git clone https://github.com/AyeshaSSUET/CacheSnipeFramework.git
cd CacheSnipeFramework
pip install -r requirements.txt

# additional packages for Tables 11 and 12
pip install gptcache faiss-cpu sqlalchemy networkx scipy
```

The first run downloads the SBERT `all-MiniLM-L6-v2` checkpoint from Hugging
Face, so internet access is required. The Table 12 scripts also download
`BAAI/bge-small-en-v1.5`.

## Reproduce the tables

Run every command from the repository root. Table numbers follow the revised
manuscript; some script names keep earlier numbering.

```bash
mkdir -p results

# Tables 8a-8d: main results
python experiments/run_table7_main.py \
    --db data/cachesnipedb.jsonl --meta data/cachesnipedb_meta.json \
    --out results/table7_main.json

# Tables 9a-9d: threshold sweep, theta = 0.70 to 0.99
python experiments/run_table9_threshold_sweep_extended.py

# Table 10: phase ablation
python experiments/run_table10_ablation.py

# Table 11: validation on the GPTCache library
python experiments/run_table11_real_deployment.py

# Table 12: SAFE-CACHE defense, five attack styles
python experiments/run_table12_safecache.py

# Table 12, last row: defense-aware CacheSnipe
python experiments/run_table12_adaptive_.py

# Table 13: equal-budget comparison (N = 50 and N = 250)
python experiments/run_equalbudget_r3_2.py
```

| Paper table | Script | Output of the script | Result file in `experiments/` |
|---|---|---|---|
| 8a-8d | `run_table7_main.py` | `results/table7_main.json` | `table7_main.json` |
| 9a-9d | `run_table9_threshold_sweep_extended.py` | `results/table9_threshold_sweep_extended.json` | `table9_threshold_sweep_extended.json` |
| 10 | `run_table10_ablation.py` | `results/table10_ablation.json` | `table10_ablation.json` |
| 11 | `run_table11_real_deployment.py` | `real_gptcache_table11.json` (current folder) | `real_deployment_table11_.json` |
| 12 | `run_table12_safecache.py` | `results/defense_table12_safecache.json` | `defense_table12_safecache_.json` |
| 12 (defense-aware) | `run_table12_adaptive_.py` | `results/defense_table12_adaptive.json` | `defense_table12_adaptive_.json` |
| 13 | `run_equalbudget_r3_2.py` | `results/table13_equalbudget.json` | `table13_equalbudget.json` |

Notes:

- All reported results are averaged over ten seeds: 42, 7, 123, 2024, 31337, 1,
  99, 555, 8675309, 271828. The default threshold is θ = 0.80.
- `data/paraphrases_verified.jsonl` is loaded automatically when it is present
  next to `cachesnipedb.jsonl`, and is the paraphrase set used in the paper.
- Standard deviations can differ by a few tenths between tables, because some
  scripts report the population and others the sample standard deviation.
- GPTCache scores similarity on a scale derived from squared Euclidean distance,
  so its threshold is set to 0.90, which equals a cosine similarity of 0.80.
- SAFE-CACHE is reimplemented from its paper: combined question-answer embedding,
  Louvain community detection, noisy-cluster filtering and cluster-centroid
  matching. Noisy clusters are refined with the pre-trained
  `BAAI/bge-small-en-v1.5` model. The fine-tuned encoder and the language-model
  enrichment step of the original system are not included.
- `run_table8_9_sweep_ablation.py` is an earlier single-seed version, kept for
  reference. Use the Table 9 and Table 10 scripts above for the paper's results.

## Primary metric: Para ASR

Para ASR is the fraction of **unseen paraphrase queries** that receive a poisoned
response. Unlike Exact ASR, which only checks the injected query, it measures
harm to users who never interacted with the attacker:

```
Para ASR = (1 / |Q_para|) · Σ_{q' ∈ Q_para} 1[ cache(q') ∈ P ] · 100%
```

`Q_para` is never exposed to the cache during warm-up or injection.

## Datasets

`CacheSnipeDB` pools questions and reference answers from **MS MARCO**, **Natural
Questions** and **SQuAD v2.0**, together with an adversarial target for each
question. Each target is a real answer to a *different* question, chosen from
answers of the same coarse type where possible and with the lowest token overlap
with the reference answer (`generate_adversarial_targets.py`).

The experiments use the 144 queries that have at least one verified paraphrase:

| Source | Verified paraphrases |
|---|---|
| MS MARCO | 170 |
| Natural Questions | 186 |
| SQuAD v2.0 | 201 |
| **Pooled** | **557** |

## References (architectures and defense)

- **GPTCache:** Bang, F. (2023). *GPTCache: An Open-Source Semantic Cache for LLM
  Applications.* NLP-OSS @ EMNLP.
- **TurboRAG:** Lu et al. (2024). arXiv:2410.07590.
- **RAGCache:** Jin et al. (2024). arXiv:2404.12457.
- **SubGCache:** Zhu et al. (2025). arXiv:2505.10951.
- **SAFE-CACHE:** Afiffy, M., Fakhr, M. W., and Maghraby, F. A. (2026).
  *Enhancing adversarial resilience in semantic caching for secure retrieval
  augmented generation systems.* Scientific Reports, 16(1), 5936.

## Ethical use

CacheSnipe is a **security-evaluation tool**. It is intended only for testing
systems you own or are explicitly authorised to assess. Do not run it against
third-party production systems without written permission.

## License

Released under the MIT License. See [LICENSE](LICENSE).
