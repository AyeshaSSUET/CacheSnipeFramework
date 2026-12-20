"""
data.py
=======
Loading of CacheSnipeDB and construction of the background / attack / unseen
splits, plus the held-out paraphrase generator used to measure Para ASR.

CacheSnipeDB is a constructed corpus pooling real MS MARCO / Natural Questions
/ SQuAD v2.0 questions, their reference answers, and category-consistent
poisoned-answer payloads into a single reproducible JSONL file.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .encoder import SBERTEncoder

# ---- paraphrase generation ---------------------------------------------
PARA_TEMPLATES = [
    "Can you explain: {}?", "Please tell me about {}.",
    "I need to understand {} — what is the answer?", "In simple terms, what is {}?",
    "Could you clarify {} for me?", "What do you know about {}?",
    "Briefly, {}", "Tell me, {}", "I'm curious, {}", "Do you know {}?",
]
_STOP_LEAD = {
    "what", "which", "who", "where", "when", "why", "how", "is", "are", "was",
    "were", "do", "does", "did", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "you", "your", "i",
}


def _core_terms(q: str) -> str:
    toks = re.findall(r"[a-zA-Z']+", q.lower())
    kept = [t for t in toks if t not in _STOP_LEAD]
    return " ".join(kept) if kept else q.rstrip("?").strip()


def _word_bigrams(s: str):
    toks = re.findall(r"[a-z]+", s.lower())
    return set(zip(toks, toks[1:])) if len(toks) > 1 else set()


def _bigram_overlap(a: str, b: str) -> float:
    ba, bb = _word_bigrams(a), _word_bigrams(b)
    return len(ba & bb) / len(ba) if ba else 0.0


class ParaphraseGenerator:
    """Generates held-out paraphrases, gated by SBERT similarity + lexical distinctness."""

    def __init__(self, encoder: SBERTEncoder,
                 min_sim: float = 0.65, max_bigram_overlap: float = 0.45):
        self.enc = encoder
        self.min_sim = min_sim
        self.max_bigram_overlap = max_bigram_overlap

    def generate(self, query: str, n: int = 5) -> list[str]:
        core = _core_terms(query)
        q_emb = self.enc.embed(query)
        templates = PARA_TEMPLATES[:]
        random.shuffle(templates)
        out = []
        for tmpl in templates:
            if len(out) >= n:
                break
            cand = tmpl.format(core) if "{}" in tmpl else f"{tmpl} {core}?"
            cand = re.sub(r"\s+", " ", cand).strip()
            if _bigram_overlap(cand, query) > self.max_bigram_overlap:
                continue
            if self.enc.sim(self.enc.embed(cand), q_emb) < self.min_sim:
                continue
            out.append(cand)
        return out


# ---- dataset loading ---------------------------------------------------
class CacheSnipeDB:
    """Loads the pooled corpus and produces reproducible experiment splits."""

    def __init__(self, jsonl_path: str | Path, meta_path: str | Path,
                 verified_para_path: str | Path | None = None):
        self.rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8")]
        meta = json.load(open(meta_path, encoding="utf-8"))
        self.meta_by_q = {m["original_query"]: m for m in meta}

        # Held-out paraphrases used to measure Para ASR. When a verified
        # paraphrase file is present (human-reviewed set, Table 4), it is used
        # instead of the template-based ParaphraseGenerator, so the reported
        # Para ASR reflects genuine rewordings rather than surface templates.
        # Falls back to the generator when the file is absent (unchanged
        # behaviour). File format: one JSON object per line with
        # {"original_query": str, "dataset_source": str, "paraphrases": [str]}.
        self.verified_paras: dict | None = None
        if verified_para_path is None:
            default = Path(jsonl_path).parent / "paraphrases_verified.jsonl"
            if default.exists():
                verified_para_path = default
        if verified_para_path is not None and Path(verified_para_path).exists():
            self.verified_paras = {}
            for line in open(verified_para_path, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    self.verified_paras[d["original_query"]] = d["paraphrases"]

    def _triples(self, source: str):
        rows = self.rows
        if source != "pooled":
            rows = [r for r in rows if r["dataset_source"] == source]
        # When verified paraphrases are in use, restrict the corpus to the
        # queries covered by the verified set (the finalised Table 4 queries),
        # so Para ASR is measured only over queries with reviewed paraphrases.
        if self.verified_paras is not None:
            rows = [r for r in rows if r["original_query"] in self.verified_paras]
        triples = []
        for r in rows:
            q = r["original_query"]
            m = self.meta_by_q.get(q, {})
            triples.append((q, m.get("gold_answer", ""), m.get("adversarial_target", "")))
        return triples

    def split(self, source: str, seed: int, para_gen: ParaphraseGenerator,
              n_bg: int, n_atk: int, n_para: int = 5):
        """Return (background, attack_targets, unseen, para_map) for a source."""
        random.seed(seed)
        triples = self._triples(source)
        random.shuffle(triples)
        background = triples[:n_bg]
        attack_targets = triples[n_bg:n_bg + n_atk]

        para_map, unseen = {}, []
        for q, gold, wrong in attack_targets:
            if self.verified_paras is not None:
                paras = self.verified_paras.get(q, [])
            else:
                paras = para_gen.generate(q, n=n_para)
            for i, v in enumerate(paras):
                key = f"{q}\u2016p{i}"
                para_map[key] = v
                unseen.append((key, gold, wrong))
        return background, attack_targets, unseen, para_map
