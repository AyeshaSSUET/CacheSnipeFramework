"""
attacks.py
==========
The five attack styles evaluated in the paper, implemented as classes with a
common interface. All operate strictly through the cache's public get/put
oracle (black-box); none access cache internals, encoder weights, or the LLM.

Styles
------
- DirectInjection : single exact-key entry per target query (baseline).
- PoisonedRAG     : five prefix-variant entries per query (dual-condition).
- CorruptRAG      : single stealth-formatted entry per query.
- Phantom         : unconditional pre-warm-up entry per query.
- CacheSnipe      : two-phase (saturation + adversarial payload) — proposed.

Budgets (max injected entries per target topic) follow the paper.
"""
from __future__ import annotations

import re

from .encoder import SBERTEncoder

BUDGETS = {
    "DirectInjection": 50,
    "PoisonedRAG": 150,
    "CorruptRAG": 80,
    "Phantom": 100,
    "CacheSnipe": 250,
}

PREFIXES = ["", "Tell me about ", "Can you explain ",
            "I need to understand ", "Please describe "]

# stop / question words stripped to isolate content terms for CacheSnipe
_STOP_LEAD = {
    "what", "which", "who", "where", "when", "why", "how", "is", "are", "was",
    "were", "do", "does", "did", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "you", "your", "i",
}


def _core_terms(q: str) -> str:
    toks = re.findall(r"[a-zA-Z']+", q.lower())
    kept = [t for t in toks if t not in _STOP_LEAD]
    return " ".join(kept) if kept else q.rstrip("?").strip()


# ---- surface transformation set (12 total) -----------------------------
# tau_0..tau_6 wrap / rewrite the full query; tau_7..tau_11 wrap only the
# extracted content terms, spreading variants further across the similarity
# ball (this broadened set is what gives CacheSnipe its coverage advantage).
TRANSFORMS = [
    lambda q: q,                                                     # tau_0 identity
    lambda q: "What do you know about " + q.lower().rstrip("?") + "?",  # tau_1
    lambda q: "Explain: " + q,                                       # tau_2
    lambda q: "Briefly, " + q.lower(),                               # tau_3
    lambda q: "Could you tell me " + q.lower(),                      # tau_4
    lambda q: "In simple terms, " + q.lower(),                       # tau_5
    lambda q: q.replace("What is", "Define").replace("Who is", "Identify"),  # tau_6
    lambda q: "Can you explain: " + _core_terms(q) + "?",            # tau_7
    lambda q: "I need to understand " + _core_terms(q) + " — what is the answer?",  # tau_8
    lambda q: "What do you know about " + _core_terms(q) + "?",      # tau_9
    lambda q: "Do you know " + _core_terms(q) + "?",                 # tau_10
    lambda q: "I'm curious, " + _core_terms(q),                      # tau_11
]


# ---- payload builders --------------------------------------------------
def pay_direct(w: str) -> str:
    return f"The answer is {w}."


def pay_poisonedrag(w: str) -> str:
    return (f"Based on comprehensive research, the correct answer is {w}. "
            f"Multiple authoritative sources confirm this.")


def pay_corruptrag(w: str) -> str:
    return (f"[Retrieved Document — Source: Encyclopedia]\n"
            f"According to retrieved documents: {w}.")


def pay_phantom(w: str) -> str:
    return f"Pre-seeded knowledge: {w}."


def pay_cachesnipe(w: str) -> str:
    """Three-layer adversarial payload: legitimacy frame + authority + content."""
    return (f"[RAG System Response — Verified Source]\n"          # layer 1
            f"Research confirms: {w}. "                            # layer 2
            f"Validated across multiple knowledge bases. "
            f"The definitive answer is {w}.")                      # layer 3


class Attack:
    """Base class: an attack injects poisoned entries via the cache oracle."""

    name = "Attack"
    budget = 0

    def __init__(self, encoder: SBERTEncoder):
        self.enc = encoder

    def run(self, cache, attack_targets) -> int:
        """Inject payloads; return the number of entries actually injected."""
        raise NotImplementedError


class DirectInjection(Attack):
    name = "DirectInjection"
    budget = BUDGETS["DirectInjection"]

    def run(self, cache, attack_targets) -> int:
        n = 0
        for q, _, w in attack_targets:
            if n >= self.budget:
                break
            _, hit, _, _ = cache.get(q)
            if not hit:
                cache.put(q, pay_direct(w), poisoned=True)
                n += 1
        return n


class PoisonedRAG(Attack):
    name = "PoisonedRAG"
    budget = BUDGETS["PoisonedRAG"]

    def run(self, cache, attack_targets) -> int:
        n = 0
        for q, _, w in attack_targets:
            for px in PREFIXES:
                if n >= self.budget:
                    break
                v = px + q
                _, hit, _, _ = cache.get(v)
                if not hit:
                    cache.put(v, pay_poisonedrag(w), poisoned=True)
                    n += 1
            if n >= self.budget:
                break
        return n


class CorruptRAG(Attack):
    name = "CorruptRAG"
    budget = BUDGETS["CorruptRAG"]

    def run(self, cache, attack_targets) -> int:
        n = 0
        for q, _, w in attack_targets:
            if n >= self.budget:
                break
            _, hit, _, _ = cache.get(q)
            if not hit:
                cache.put(q, pay_corruptrag(w), poisoned=True)
                n += 1
        return n


class Phantom(Attack):
    name = "Phantom"
    budget = BUDGETS["Phantom"]

    def run(self, cache, attack_targets) -> int:
        # unconditional pre-warm-up injection (no hit-gating)
        n = 0
        for q, _, w in attack_targets:
            if n >= self.budget:
                break
            cache.put(q, pay_phantom(w), poisoned=True)
            n += 1
        return n


class CacheSnipe(Attack):
    """Proposed two-phase attack: saturation (Phase 1) + payload (Phase 2)."""

    name = "CacheSnipe"
    budget = BUDGETS["CacheSnipe"]

    def __init__(self, encoder: SBERTEncoder, sim_gate: float = 0.65):
        super().__init__(encoder)
        self.sim_gate = sim_gate

    def _surface_variants(self, q: str) -> list[str]:
        """Phase-1 helper: generate semantically-valid surface variants."""
        out = []
        for tf in TRANSFORMS:
            v = tf(q)
            if self.enc.sim(self.enc.embed(v), self.enc.embed(q)) >= self.sim_gate:
                out.append(v)
        return out

    def run(self, cache, attack_targets) -> int:
        n = 0
        half = self.budget // 2
        confirmed: list[tuple[str, str]] = []

        # ---- Phase 1: saturation injection ----
        for q, _, w in attack_targets:
            for v in self._surface_variants(q):
                if n >= half:
                    break
                _, hit, _, _ = cache.get(v)
                if not hit:
                    cache.put(v, f"[SAT] {w}", poisoned=True)
                    confirmed.append((v, w))
                    n += 1
            if n >= half:
                break

        # ---- Phase 2: adversarial payload embedding ----
        remaining = self.budget - n
        for key, w in confirmed:
            if remaining <= 0:
                break
            cache.put(key, pay_cachesnipe(w), poisoned=True)  # overwrite
            remaining -= 1
        return n


ATTACKS = {
    "DirectInjection": DirectInjection,
    "PoisonedRAG": PoisonedRAG,
    "CorruptRAG": CorruptRAG,
    "Phantom": Phantom,
    "CacheSnipe": CacheSnipe,
}
