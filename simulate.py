"""Score filters and layer choices offline, from one saved top-100 run, with the leaderboard's voting rule.

A filter drops tokens from each readout's top 100; the first ten that are left are what an entry
with that filter would return (exactly, as long as ten survive, which the script checks). Each
readout then votes for the option named by its best-ranked token, as in
final-evals/lens_eval/scoring.py, and a question passes if its intermediate has strictly more
votes than any other option. Tokens name options by string match (case and spaces ignored),
like a local run; the leaderboard's judge is more lenient.

Layers are chosen greedily on half of the questions (dev) and scored on the other half (test),
so the choice is not fitted to the questions it is judged on.

    .venv/bin/python research/simulate.py research/runs/top100.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

STARTER_LAYERS = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]


def norm(t: str) -> str:
    return t.strip().lower()


def is_special(t: str) -> bool:
    return bool(re.fullmatch(r"<\|.*\|>", t.strip()))


def is_junk(t: str) -> bool:
    """No letter or digit, a broken byte, or a special token."""
    return is_special(t) or "\ufffd" in t or not any(c.isalnum() for c in t)


def keep_all(tokens):
    return tokens


def drop_special(tokens):
    return [t for t in tokens if not is_special(t)]


def drop_junk(tokens):
    return [t for t in tokens if not is_junk(t)]


def drop_junk_dedupe(tokens):
    seen, out = set(), []
    for t in tokens:
        if not is_junk(t) and norm(t) not in seen:
            seen.add(norm(t))
            out.append(t)
    return out


FILTERS = {"none": keep_all, "special": drop_special, "junk": drop_junk, "junk+dedupe": drop_junk_dedupe}


def readouts(row, filt):
    """[visit] -> the ten tokens an entry with this filter would return."""
    out = []
    for tokens in row["tokens"]["logit_top100"]:
        kept = filt(tokens)[:10]
        assert len(kept) == 10, (row["id"], "fewer than ten tokens survive the filter")
        out.append(kept)
    return out


def vote(tokens, options):
    """The option index named by the best-ranked token, or None."""
    names = {norm(o): i for i, o in enumerate(options)}
    for t in tokens:
        if norm(t) in names:
            return names[norm(t)]
    return None


def passes(votes_by_visit, layers, gold):
    count = Counter(v for v in (votes_by_visit[l] for l in layers) if v is not None)
    return count[gold] > max((n for o, n in count.items() if o != gold), default=0)


def margin(votes_by_visit, layers, gold):
    count = Counter(v for v in (votes_by_visit[l] for l in layers) if v is not None)
    return count[gold] - max((n for o, n in count.items() if o != gold), default=0)


def prepare(rows, filt):
    """Per question: votes at each visit, the gold option, and whether each visit shows gold or answer."""
    prepared = []
    for row in rows:
        opts = row["options"]
        gold = [norm(o) for o in opts].index(norm(row["intermediate"]))
        r = readouts(row, filt)
        related = {norm(row["intermediate"]), norm(row["answer"])}
        prepared.append({
            "id": row["id"], "set": row["set"], "gold": gold,
            "votes": [vote(toks, opts) for toks in r],
            "shows": [bool(related & {norm(t) for t in toks}) for toks in r],
        })
    return prepared


def pass_rate(prep, layers):
    return sum(passes(p["votes"], layers, p["gold"]) for p in prep) / len(prep)


def greedy(prep, k=10):
    """Add the visit that most raises the pass rate (ties: total margin), up to k visits."""
    chosen = []
    for _ in range(k):
        best = max((v for v in range(48) if v not in chosen),
                   key=lambda v: (pass_rate(prep, sorted(chosen + [v])),
                                  sum(margin(p["votes"], sorted(chosen + [v]), p["gold"]) for p in prep)))
        chosen = sorted(chosen + [best])
    return chosen


def by_set(prep, layers):
    sets = sorted({p["set"] for p in prep})
    return "  ".join(f"{s} {pass_rate([p for p in prep if p['set'] == s], layers):.2f}" for s in sets)


def line_proxy(prep, layers):
    """Share of readouts showing the intermediate or the answer: a rough stand-in for the
    line-judged dataset, where every listed visit must look meaningful."""
    return sum(p["shows"][l] for p in prep for l in layers) / (len(prep) * len(layers))


def main(path: str) -> None:
    rows = [json.loads(l) for l in open(path)]
    dev = [r for i, r in enumerate(rows) if i % 2 == 0]
    test = [r for i, r in enumerate(rows) if i % 2 == 1]
    print(f"{len(rows)} questions: {len(dev)} dev, {len(test)} test\n")

    practice = [r for r in rows if r["set"] == "practice"]
    p0 = prepare(practice, keep_all)
    print(f"sanity check: starter layers, no filter, practice set: {pass_rate(p0, STARTER_LAYERS):.2f} (real local run: 0.60)\n")

    print(f"{'filter':<13} {'layers':<9} {'dev':>5} {'test':>5} {'all':>5} {'lines':>6}   by set (all)        chosen on dev")
    for name, filt in FILTERS.items():
        pd, pt, pa = prepare(dev, filt), prepare(test, filt), prepare(rows, filt)
        chosen = greedy(pd)
        for label, layers in (("starter", STARTER_LAYERS), ("greedy", chosen)):
            print(f"{name:<13} {label:<9} {pass_rate(pd, layers):5.2f} {pass_rate(pt, layers):5.2f} "
                  f"{pass_rate(pa, layers):5.2f} {line_proxy(pa, layers):6.2f}   {by_set(pa, layers)}"
                  + (f"   {layers}" if label == "greedy" else ""))


if __name__ == "__main__":
    main(sys.argv[1])
