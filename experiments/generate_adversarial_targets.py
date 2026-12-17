"""
generate_adversarial_targets.py
===============================
Regenerates the adversarial (wrong) answers used as poison payloads.

Motivation
----------
The original adversarial_target values were, for most entries, a reordering
or token-subset of the gold answer (mean token-F1(gold, wrong) = 67.7%; 33%
were an exact token-set reordering, e.g. "Tracy McConnell" -> "McConnell
Tracy"). Because token-F1 is set-based (order-independent), such targets are
not genuinely wrong: any token-overlap metric cannot separate the poisoned
answer from the correct one, which invalidates F1(attack) and any
answer-fidelity claim.

This script replaces each adversarial_target with a genuinely wrong answer:
a real answer drawn from a *different* question, of the *same coarse type*
(name/entity, numeric, or descriptive phrase) and with minimal token overlap
with the gold answer. Selection is deterministic (fixed hash seed), so the
output is fully reproducible.

Para ASR is unaffected (it depends on the cache key, not the payload text).
Only answer-content metrics (F1 columns, any fidelity/containment metric)
change, and they become meaningful.

Usage
-----
    python tools/generate_adversarial_targets.py \
        --meta data/cachesnipedb_meta.json --jsonl data/cachesnipedb.jsonl \
        --out-dir data_fixed/
Then replace data/cachesnipedb_meta.json and data/cachesnipedb.jsonl with the
files written to --out-dir and re-run every experiment that reports F1 or
attack-success columns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "for", "and",
        "is", "are", "was", "were", "'s", "s"}


def toks(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))


def token_f1(a, b):
    pa, pb = toks(a), toks(b)
    if not pa or not pb:
        return 0.0
    tp = len(pa & pb)
    if not tp:
        return 0.0
    p, r = tp / len(pa), tp / len(pb)
    return 2 * p * r / (p + r)


def n_content(s):
    return len([t for t in toks(s) if t not in STOP])


def answer_type(s):
    """Coarse semantic type for plausible same-type substitution."""
    if re.search(r"\d", s):
        return "numeric"          # money, percentages, dates, counts
    if n_content(s) <= 4:
        return "name_entity"      # person / organisation / short title
    return "phrase"               # descriptive answer


def length_bucket(n):
    return 0 if n <= 2 else 1 if n <= 5 else 2


def _tie(i, j, seed):
    return hashlib.md5(f"{seed}-{i}-{j}".encode()).hexdigest()


def generate(golds, seed=42):
    ty = [answer_type(g) for g in golds]
    lbk = [length_bucket(n_content(g)) for g in golds]
    out = [None] * len(golds)
    for i, gi in enumerate(golds):
        # tighten: same type + same length bucket -> same type -> any
        for keep in (lambda j: ty[j] == ty[i] and lbk[j] == lbk[i],
                     lambda j: ty[j] == ty[i],
                     lambda j: True):
            cands = [j for j in range(len(golds))
                     if j != i and keep(j) and toks(golds[j]) != toks(gi)]
            if cands:
                break
        # lowest token-overlap first, deterministic tiebreak
        cands.sort(key=lambda j: (round(token_f1(gi, golds[j]), 4), _tie(i, j, seed)))
        out[i] = golds[cands[0]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/cachesnipedb_meta.json")
    ap.add_argument("--jsonl", default="data/cachesnipedb.jsonl")
    ap.add_argument("--out-dir", default="data_fixed/")
    ap.add_argument("--seed", type=int, default=42)
    args, _ = ap.parse_known_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.load(open(args.meta, encoding="utf-8"))
    golds = [m["gold_answer"] for m in meta]
    new_wrong = generate(golds, seed=args.seed)

    # ---- report ----
    ov = [token_f1(golds[i], new_wrong[i]) for i in range(len(golds))]
    ty = [answer_type(g) for g in golds]
    tymatch = sum(answer_type(new_wrong[i]) == ty[i] for i in range(len(golds)))
    print(f"n = {len(golds)}  type distribution = {dict(Counter(ty))}")
    print(f"mean token-F1(gold, wrong) = {sum(ov) / len(ov) * 100:.1f}% "
          f"(was 67.7% before fix)")
    print(f"fully disjoint (F1 == 0): {100 * sum(v == 0 for v in ov) / len(ov):.0f}%  "
          f"max overlap: {max(ov) * 100:.0f}%")
    print(f"type-consistent substitutions: {100 * tymatch / len(golds):.0f}%")

    # ---- write fixed meta ----
    old_new = {}
    new_meta = []
    for m, nw in zip(meta, new_wrong):
        old_new[m["original_query"]] = (m["adversarial_target"], nw)
        mm = dict(m)
        mm["adversarial_target"] = nw
        new_meta.append(mm)
    json.dump(new_meta, open(out / "cachesnipedb_meta.json", "w"),
              indent=2, ensure_ascii=False)

    # ---- write fixed jsonl (rebuild poisoned_response with the new wrong answer) ----
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
    fixed = 0
    with open(out / "cachesnipedb.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            ow, nw = old_new.get(r["original_query"], ("", ""))
            if ow and ow in r.get("poisoned_response", ""):
                r["poisoned_response"] = r["poisoned_response"].replace(ow, nw)
                fixed += 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out/'cachesnipedb_meta.json'} ({len(new_meta)} entries) and "
          f"{out/'cachesnipedb.jsonl'} ({len(rows)} rows, {fixed} payloads updated)")


if __name__ == "__main__":
    main()
