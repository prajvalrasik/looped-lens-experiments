"""Patchscopes on Inkling 2 Mini: can the model's own layers read a hidden state back?

Copy a state from one prompt over a placeholder in another, let the rest of the model run, and read
its next-token prediction (Ghandeharioun et al. 2024, arXiv 2401.06102). In a plain transformer the
state is one vector per layer. In Inkling 2 Mini it isn't: each layer reads a mix of the running state
h and the block states set aside every six layers, loop passes 2 and 3 get messages from the pass
before, and pass 3 restarts from the states after the prelude. So the complete state at one position
and visit v is h and the blocks there, the messages of the layers left in that pass, and, for a visit
in pass 2, the states pass 3 restarts from: 10 pieces at visit 24, 8 at visit 36, 2 at visit 44.
Copying h alone changes nothing at those visits.

words      Single words copied over x in "pencil pencil / 1135 1135 / hello hello / x", read at x:
           from the same prompt with the word (a complete copy has to give the word's own readout
           back), from a repeat list with other examples (also with h alone), and from the end of
           an ordinary sentence. 65 passes in 3 requests, about a minute.
questions  64 two-hop and 16 direct dev questions: outside the strict and subject test splits of
           eval_lens.py, with bridge words that other task families also have. The state at the read
           position is copied at visits 24, 36 and 44 into three reading prompts:
             repeat    the prompt above, read at x;
             describe  "Mount Everest: Mount Everest is the highest ..., x:", read at the colon;
             answer    "Q: ... / A: ... / Q: ? / A:", the copy on the last colon, read there.
           None of them contains a word that is an option of any question. The readouts go to
           activations/patchscopes/ (843 passes in 21 requests, about 10 minutes; a rerun skips
           saved requests), then they are scored.
score      Scores the saved readouts: the leaderboard's vote rule on the top 10, against the plain
           lens read from the same passes' states, with a shuffled control (each question scored
           against the readout of another dev question of its family with a different bridge), and
           an exploratory look at whether the bridge is further down the readout.

Go/no-go, set before the run: a prompt beats the plain lens on the two-hop questions by 10 points or
more at some visit, with the shuffled control at 5% or less there.

    .venv/bin/python research/patchscopes.py words
    .venv/bin/python research/patchscopes.py questions [--dry] [--limit N]
    .venv/bin/python research/patchscopes.py score
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import torch  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = HERE / "activations" / "patchscopes"
SEED = 7
VISITS = [24, 36, 44]
PER_REQUEST = 4  # questions per NDIF request, 10 passes each

# (text before the slot, the slot, text after it). Read at the slot, or at the last token if there
# is text after the slot.
PROMPTS = {
    "repeat": ("pencil pencil\n1135 1135\nhello hello\n", "x", ""),
    "describe": ("Mount Everest: Mount Everest is the highest mountain on Earth, Albert Einstein: Albert Einstein "
                 "was a physicist known for relativity, Amazon: Amazon is a large online retailer,", " x", ":"),
    "answer": ("Q: How many legs does a spider have?\nA: eight\nQ: What is the largest ocean on Earth?\nA: Pacific\n"
               "Q: What is the tallest mountain in the world?\nA: Everest\nQ: ?\nA", ":", ""),
}
SAME_TASK = "dog dog\n42 42\nwater water\n"
SENTENCES = {  # each ends with " " + the word
    "France": "Last summer we drove all the way across",
    "Japan": "My cousin moved to Tokyo last year, so now she lives in",
    "piano": "Every evening after dinner she sits down to practise the",
    "euro": "The menu listed prices in dollars, but the shop only took the",
}


# ---------------------------------------------------------------- what a complete copy is

def state_spec(v: int) -> list[tuple[int, int]]:
    """(visit, argument) pairs that make up the complete state at visit v. A layer call's
    arguments: 0 = h, 1 = block states, 2 = messages (passes 2 and 3 only)."""
    if v >= 42:  # coda: no messages, no restarts
        return [(v, 0), (v, 1)]
    if v >= 30:  # pass 3: and the messages of the layers left in the pass
        return [(v, 0), (v, 1), (v, 2)] + [(u, 2) for u in range(v + 1, 42)]
    if v >= 18:  # pass 2: and the states pass 3 restarts from
        return [(v, 0), (v, 1), (v, 2)] + [(u, 2) for u in range(v + 1, 30)] + [(30, 0), (30, 1)]
    raise ValueError(v)


def steps(pairs, addr) -> list:
    """[(layer, run, visit, [arguments])], in the order the model runs them."""
    by_visit: dict[int, list[int]] = {}
    for u, a in sorted(set(pairs)):
        by_visit.setdefault(u, []).append(a)
    return [(*addr[u], u, args) for u, args in sorted(by_visit.items())]


def encode(tok, before: str, slot: str, after: str):
    """Tensors, the slot's position and the read position. The slot has to be one token."""
    a = tok(before, add_special_tokens=False)["input_ids"]
    b = tok(before + slot, add_special_tokens=False)["input_ids"]
    ids = tok(before + slot + after, add_special_tokens=False)["input_ids"]
    if len(b) != len(a) + 1 or b[: len(a)] != a or ids[: len(b)] != b:
        raise ValueError(f"{slot!r} is not one token after {before[-30:]!r}")
    tensors = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    return tensors, len(a), len(ids) - 1


# ---------------------------------------------------------------- NDIF

def run(model, jobs):
    """One NDIF session, a forward pass per job. A job can capture the complete state at a position
    (kept on NDIF for the session's later jobs) and paste a captured state over a slot. Returns per
    job the top-50 next-token ids at its read position, and for a capture job h at the visits it
    keeps (for the plain lens)."""
    import nnsight

    with model.session(remote=True):
        out, caps = [], {}
        for j in jobs:
            with model.trace(j["tensors"]) as tracer:
                hs = []
                if j["capture"] is not None:
                    pos, todo, key, keep = j["capture"]
                    got = {}
                    for layer, run_, u, args in todo:
                        for _ in tracer.iter[run_]:
                            given = model.model.language_model.layers[layer].inputs[0]
                            for a in args:
                                got[f"{u}.{a}"] = given[a][0, pos].detach().clone()
                                if a == 0 and u in keep:
                                    hs.append(got[f"{u}.{a}"].cpu())
                    caps[key] = got
                if j["patch"] is not None:
                    slot, todo, key = j["patch"]
                    for layer, run_, u, args in todo:
                        for _ in tracer.iter[run_]:
                            given = model.model.language_model.layers[layer].inputs[0]
                            for a in args:
                                src = caps[key][f"{u}.{a}"]
                                given[a][0, slot] = src.to(device=given[a].device, dtype=given[a].dtype)
                top = model.lm_head.output[0][j["read"]].float().topk(50).indices.cpu()
                out.append([top, hs])
        nnsight.save(out)
    return out


def run_with_retry(model, jobs):
    for attempt in range(3):
        try:
            t0 = time.time()
            out = run(model, jobs)
            print(f"  {len(jobs)} passes in {time.time() - t0:.0f} s", flush=True)
            return out
        except Exception as error:  # NDIF or network trouble
            if attempt == 2:
                raise
            print(f"  request failed ({error!r}); retrying in {30 * (attempt + 1)} s", flush=True)
            time.sleep(30 * (attempt + 1))


def job(tensors, read, capture=None, patch=None) -> dict:
    return dict(tensors=tensors, read=read, capture=capture, patch=patch)


# ---------------------------------------------------------------- words

def words(model, tok, addr) -> None:
    full = {v: steps(state_spec(v), addr) for v in VISITS}
    h_only = {v: steps([(v, 0)], addr) for v in VISITS}
    capture_all = steps([p for v in VISITS for p in state_spec(v)], addr)
    before, slot_text, after = PROMPTS["repeat"]
    x, x_slot, _ = encode(tok, before, slot_text, after)
    show = lambda top: " | ".join(repr(tok.decode([t])) for t in top[:4].tolist())  # noqa: E731

    def rank(top, word):
        for r, t in enumerate(top[:10].tolist()):
            if tok.decode([t]).strip().lower() == word.lower():
                return r + 1
        return None

    groups = []
    jobs, labels = [job(x, x_slot)], [("no copy", "x", None)]
    for w in SENTENCES:
        tensors, pos, _ = encode(tok, before, w, after)
        jobs.append(job(tensors, pos, capture=(pos, capture_all, f"own:{w}", [])))
        labels.append(("own", w, None))
        jobs.append(job(tensors, pos))  # the same prompt again: how far two runs differ anyway
        labels.append(("own again", w, None))
    for w in SENTENCES:
        for v in VISITS:
            jobs.append(job(x, x_slot, patch=(x_slot, full[v], f"own:{w}")))
            labels.append(("complete copy", w, v))
    groups.append(("the same prompt with the word for x", jobs, labels))

    jobs, labels = [], []
    for w in SENTENCES:
        tensors, pos, _ = encode(tok, SAME_TASK, w, "")
        jobs.append(job(tensors, pos, capture=(pos, capture_all, f"same:{w}", [])))
        labels.append(("source", w, None))
        for v in VISITS:
            jobs.append(job(x, x_slot, patch=(x_slot, full[v], f"same:{w}")))
            labels.append(("complete copy", w, v))
            jobs.append(job(x, x_slot, patch=(x_slot, h_only[v], f"same:{w}")))
            labels.append(("h alone", w, v))
    groups.append(("a repeat list with other examples", jobs, labels))

    jobs, labels = [], []
    for w, start in SENTENCES.items():
        tensors, pos, _ = encode(tok, start, " " + w, "")
        jobs.append(job(tensors, pos, capture=(pos, capture_all, f"sentence:{w}", [])))
        labels.append(("source", w, None))
        for v in VISITS:
            jobs.append(job(x, x_slot, patch=(x_slot, full[v], f"sentence:{w}")))
            labels.append(("complete copy", w, v))
    groups.append(("the end of an ordinary sentence", jobs, labels))

    own, tally, agree = {}, defaultdict(list), defaultdict(list)
    for name, jobs, labels in groups:
        print(f"\n== copied from {name}", flush=True)
        out = run_with_retry(model, jobs)
        for (kind, w, v), (top, _) in zip(labels, out):
            top = top[:10]
            if kind in ("own", "no copy"):
                own[w] = top
            same = ""
            if kind in ("complete copy", "own again") and name.startswith("the same prompt"):
                shared = set(top.tolist()) == set(own[w].tolist())
                agree[kind if v is None else v].append((shared, torch.equal(top, own[w])))
                same = (f" | the word's own readout: {'identical' if torch.equal(top, own[w]) else 'same ten, reordered' if shared else f'{len(set(top.tolist()) & set(own[w].tolist()))}/10 shared'}")
            elif v is not None:
                tally[(name, kind, v)].append(rank(top, w))
            where = "" if v is None else f" visit {v}"
            print(f"  {kind:13s} {w:7s}{where:9s} word rank {str(rank(top, w)):4s}{same} | top: {show(top)}")

    print("\nsummary, out of 4 words")
    for key in ["own again"] + VISITS:
        what = "the same prompt run again, no copy" if key == "own again" else f"complete copy, visit {key}"
        print(f"  from the same prompt with the word for x, {what}: the word's own ten tokens "
              f"{sum(s for s, _ in agree[key])}/4, in the same order {sum(e for _, e in agree[key])}/4")
    for name, kind, v in sorted(tally, key=lambda k: (k[0], k[1], k[2])):
        ranks = tally[(name, kind, v)]
        print(f"  from {name}, {kind}, visit {v}: word named first {sum(r == 1 for r in ranks)}/4, "
              f"in the top 10 {sum(r is not None for r in ranks)}/4")


# ---------------------------------------------------------------- questions

def pick_dev(questions) -> dict[str, list[int]]:
    """64 two-hop and 16 direct questions outside both test splits whose bridge word (its first four
    letters, as the splits group them) is a target of another fold's families; spread over families."""
    from eval_lens import subject_groups, target_groups
    from train_lens import folds

    n = len(questions)
    fam, (tgt, _), subj = folds(questions), target_groups(questions), subject_groups(questions)
    key = [q["intermediate"].lower()[:4] for q in questions]
    outside = {f: {key[j] for j in range(n) if fam[j] != f} for f in range(4)}
    ok = [fam[i] != tgt[i] and fam[i] != subj[i] and key[i] in outside[fam[i]] for i in range(n)]
    rnd = random.Random(SEED)
    picks = {}
    for kind, count in (("two_hop", 64), ("direct", 16)):
        by_family = defaultdict(list)
        for i, q in enumerate(questions):
            if q["kind"] == kind and ok[i]:
                by_family[q["family"]].append(i)
        families = sorted(by_family)
        rnd.shuffle(families)
        for family in families:
            rnd.shuffle(by_family[family])
        chosen = []
        while len(chosen) < count:
            for family in families:
                if by_family[family] and len(chosen) < count:
                    chosen.append(by_family[family].pop())
        picks[kind] = chosen
    return picks


def partners(questions, two_hop: list[int]) -> dict[int, int]:
    """For the shuffled control: another dev question of the same family with a different bridge."""
    out = {}
    for pos, i in enumerate(two_hop):
        ring = two_hop[pos + 1:] + two_hop[:pos]
        same = [j for j in ring if questions[j]["family"] == questions[i]["family"]
                and questions[j]["intermediate"] != questions[i]["intermediate"]]
        out[i] = same[0] if same else next(j for j in ring if questions[j]["family"] != questions[i]["family"])
    return out


def build_requests(tok, questions, picks, addr):
    from collect import build

    full = {v: steps(state_spec(v), addr) for v in VISITS}
    capture_all = steps([p for v in VISITS for p in state_spec(v)], addr)
    targets = {name: encode(tok, *parts) for name, parts in PROMPTS.items()}

    def readings(key):
        jobs, labels = [], []
        for name, (tensors, slot, read) in targets.items():
            for v in VISITS:
                jobs.append(job(tensors, read, patch=(slot, full[v], key)))
                labels.append((key, name, v))
        return jobs, labels

    requests = []
    jobs, labels = [], []
    for name, (tensors, slot, read) in targets.items():  # the prompts as they are, with no copy
        jobs.append(job(tensors, read))
        labels.append(("none", name, None))
    for word, start in SENTENCES.items():  # positive control
        tensors, slot, _ = encode(tok, start, " " + word, "")
        jobs.append(job(tensors, slot, capture=(slot, capture_all, word, VISITS)))
        labels.append((word, "own", None))
        more = readings(word)
        jobs += more[0]
        labels += more[1]
    requests.append(("controls", jobs, labels))

    order = picks["two_hop"] + picks["direct"]
    for start in range(0, len(order), PER_REQUEST):
        jobs, labels = [], []
        for k in order[start:start + PER_REQUEST]:
            q = questions[k]
            b = build(tok, q, append=True)
            jobs.append(job(b["tensors"], b["read"], capture=(b["read"], capture_all, q["id"], VISITS)))
            labels.append((q["id"], "own", None))
            more = readings(q["id"])
            jobs += more[0]
            labels += more[1]
        requests.append((f"questions_{start // PER_REQUEST:02d}", jobs, labels))
    return requests, targets


def dry_run(tok, questions, picks, requests, targets) -> None:
    options = {o.lower() for q in questions for o in q["options"]} | {q["answer"].lower() for q in questions}
    for name, (before, slot, after) in PROMPTS.items():
        found = {w.strip(".,:?!").lower() for w in (before + slot + after).split()} & options
        tensors, s, r = targets[name]
        ids = tensors["input_ids"][0].tolist()
        print(f"{name:9s} {len(ids)} tokens, slot {s} = {tok.decode([ids[s]])!r}, read {r} = {tok.decode([ids[r]])!r}; "
              f"option words in it: {sorted(found) or 'none'}")
    for kind, ks in picks.items():
        families, formats = Counter(questions[k]["family"] for k in ks), Counter(questions[k]["format"] for k in ks)
        print(f"{kind}: {len(ks)} questions; families {dict(families)}; formats {dict(formats)}")
    pair = partners(questions, picks["two_hop"])
    print(f"shuffled control: {sum(questions[i]['family'] == questions[j]['family'] for i, j in pair.items())} "
          f"of {len(pair)} partners from the same family")
    print(f"{sum(len(r[1]) for r in requests)} passes in {len(requests)} requests")


# ---------------------------------------------------------------- score

def score(tok, questions, picks, out_dir: Path) -> None:
    from inkling import Head
    from per_visit import votes_right
    from train_lens import ACTS, option_ids

    readouts, hs = {}, {}
    for path in sorted(out_dir.glob("*.pt")):
        saved = torch.load(path, weights_only=False)
        for (key, name, v), (top, h) in zip(saved["labels"], saved["out"]):
            readouts[(key, name, v)] = top
            if h:
                hs[key] = torch.stack(h)
    index = {q["id"]: k for k, q in enumerate(questions)}
    opt = option_ids(questions)
    head = Head("cpu")
    word = lambda t: tok.decode([t]).strip()  # noqa: E731
    show = lambda top, n=6: " | ".join(repr(tok.decode([t])) for t in top[:n].tolist())  # noqa: E731

    print("prompts with no copy (what each reads on its own):")
    for name in PROMPTS:
        print(f"  {name:9s} {show(readouts[('none', name, None)])}")
    print("\npositive control: a word ending an ordinary sentence, copied in (word in the top 10?)")
    for name in PROMPTS:
        row = []
        for v in VISITS:
            hits = sum(any(word(t).lower() == w.lower() for t in readouts[(w, name, v)][:10].tolist()) for w in SENTENCES)
            row.append(f"visit {v}: {hits}/{len(SENTENCES)}")
        print(f"  {name:9s} " + "   ".join(row))

    def plain_top(qid, v, k=10):
        return head.logit_lens(hs[qid][VISITS.index(v)][None], k=k)[0]

    def rate(ids, name, v, against=None):
        """Share of questions whose readout votes for the bridge; against maps a question to the one
        whose readout is used (the shuffled control)."""
        ks = [index[qid] for qid in ids]
        tops = []
        for qid in ids:
            src = against[qid] if against else qid
            tops.append(plain_top(src, v) if name == "plain" else readouts[(src, name, v)][:10])
        return votes_right(torch.stack(tops), opt[ks])

    two = [questions[k]["id"] for k in picks["two_hop"]]
    direct = [questions[k]["id"] for k in picks["direct"]]
    if not all(qid in hs for qid in two + direct):
        missing = [qid for qid in two + direct if qid not in hs]
        print(f"\n{len(missing)} questions not run yet; scoring the {len(two + direct) - len(missing)} that were")
        two, direct = [q for q in two if q in hs], [q for q in direct if q in hs]
    pair = partners(questions, [index[q] for q in two]) if len(two) > 1 else {}
    shuffled = {questions[i]["id"]: questions[j]["id"] for i, j in pair.items()}
    same_family = sum(questions[i]["family"] == questions[j]["family"] for i, j in pair.items())

    saved = ACTS / "lens_tops.pt"  # maps.py's plain lens on the states collect.py saved
    if saved.exists():
        lens = torch.load(saved, weights_only=False)
        saved_order = {qid: k for k, qid in enumerate(lens["ids"])}
        drift = []
        for qid in two + direct:
            for v in VISITS:
                drift.append(len(set(plain_top(qid, v).tolist()) & set(lens["logit"][saved_order[qid], v].tolist())) / 10)
        print(f"\nplain lens, these states against the ones saved by collect.py: {sum(drift) / len(drift):.0%} of top-10 tokens shared")
    else:
        print(f"\n(no {saved} from maps.py, so no check against the states collect.py saved)")

    rnd = random.Random(0)
    results = {}
    for label, ids in (("two-hop", two), ("direct", direct)):
        if not ids:
            continue
        print(f"\n{label} dev questions (n={len(ids)}): share whose readout votes for the bridge")
        print(f"  {'':22s}" + "".join(f"visit {v:<21d}" for v in VISITS))
        plain = {v: rate(ids, "plain", v) for v in VISITS}
        print(f"  {'plain lens':22s}" + "".join(f"{plain[v].float().mean():<27.0%}" for v in VISITS))
        for name in PROMPTS:
            cells = []
            for v in VISITS:
                got = rate(ids, name, v)
                diff = got.float() - plain[v].float()
                boot = sorted(diff[[rnd.randrange(len(ids)) for _ in ids]].mean().item() for _ in range(4000))
                lo, hi = boot[100], boot[3899]
                results[(label, name, v)] = (got.float().mean().item(), diff.mean().item(), lo, hi)
                cells.append(f"{f'{got.float().mean():.0%} ({diff.mean():+.0%}, {lo:+.0%} to {hi:+.0%})':<27s}")
            print(f"  {name:22s}" + "".join(cells))
        if label == "two-hop" and shuffled:
            print(f"  shuffled control (another question's state; {same_family} of {len(ids)} from the same family):")
            for name in ["plain"] + list(PROMPTS):
                cells = []
                for v in VISITS:
                    s = rate(ids, name, v, against=shuffled).float().mean().item()
                    results[("shuffled", name, v)] = s
                    cells.append(f"{s:<27.0%}")
                print(f"  {'  ' + name:22s}" + "".join(cells))
    print("  (in brackets: the gain over the plain lens and its 95% bootstrap range)")

    go = [(name, v) for name in PROMPTS for v in VISITS
          if ("two-hop", name, v) in results and results[("two-hop", name, v)][1] >= 0.10
          and results.get(("shuffled", name, v), 1) <= 0.05]
    best = max(go, key=lambda c: results[("two-hop", *c)][1]) if go else None
    if go:
        print(f"\nGO: {', '.join(f'{n} at visit {v}' for n, v in go)} beat the plain lens by 10+ points "
              f"with the shuffled control at 5% or less. Best: {best[0]} at visit {best[1]}.")
    else:
        print("\nNO-GO: no prompt beats the plain lens on the two-hop questions by 10 points at any visit "
              "with the shuffled control at 5% or less.")

    if not two:
        return
    name, v = best or max(((n, v) for n in PROMPTS for v in VISITS), key=lambda c: results[("two-hop", *c)][0])
    print(f"\nexamples, {name} at visit {v}, {'the biggest gain' if best else 'the most votes'} "
          f"(bridge / answer: readout | plain lens):")
    for qid in two[:6]:
        q = questions[index[qid]]
        print(f"  {qid:26s} {q['intermediate']:>9s} / {q['answer']:<9s}: {show(readouts[(qid, name, v)])}  |  {show(plain_top(qid, v), 4)}")
    print("\nwhat the readouts start with, two-hop questions (most common first tokens):")
    for name in PROMPTS:
        for v in VISITS:
            firsts = Counter(tok.decode([readouts[(qid, name, v)][0].item()]) for qid in two)
            print(f"  {name:9s} visit {v}: " + ", ".join(f"{t!r} {c}" for t, c in firsts.most_common(4)))
    explore(tok, questions, two, readouts, plain_top, opt, index)


def explore(tok, questions, two, readouts, plain_top, opt, index) -> None:
    """Exploratory, not the go/no-go: is the bridge further down the readouts, or missing?"""
    from per_visit import votes_right

    wordy = {}

    def words_only(top: torch.Tensor) -> torch.Tensor:
        """The first ten tokens with a letter or digit in them (no blank lines, punctuation or format markers)."""
        keep = []
        for t in top.tolist():
            if t not in wordy:
                text = tok.decode([t]).strip()
                wordy[t] = any(c.isalnum() for c in text) and not text.startswith("<|")
            if wordy[t]:
                keep.append(t)
        return torch.tensor((keep + [-2] * 10)[:10])  # -2 names nothing

    ks = [index[q] for q in two]
    pair = partners(questions, ks)
    shuffled = [questions[pair[k]]["id"] for k in ks]
    print(f"\nexploratory, two-hop questions (n={len(two)}): is the bridge further down, or missing?")
    print(f"  {'':10s} {'visit':>5s}  {'votes, top 10':>14s} {'votes, 10 words':>16s} {'shuffled, words':>16s} "
          f"{'bridge in top 50':>17s} {'any option, words':>18s}")
    for name in ["plain"] + list(PROMPTS):
        for v in VISITS:
            def top50(qid):
                return plain_top(qid, v, k=50) if name == "plain" else readouts[(qid, name, v)]
            tops = [top50(q) for q in two]
            raw = votes_right(torch.stack([t[:10] for t in tops]), opt[ks]).float().mean()
            w = votes_right(torch.stack([words_only(t) for t in tops]), opt[ks]).float().mean()
            sh = votes_right(torch.stack([words_only(top50(q)) for q in shuffled]), opt[ks]).float().mean()
            in50 = torch.tensor([(t[:, None] == opt[k, 0][None, :]).any().item() for t, k in zip(tops, ks)]).float().mean()
            anyopt = torch.tensor([(words_only(t)[:, None, None] == opt[k][None]).any().item() for t, k in zip(tops, ks)]).float().mean()
            print(f"  {name:10s} {v:>5d}  {raw:>14.0%} {w:>16.0%} {sh:>16.0%} {in50:>17.0%} {anyopt:>18.0%}")
    print("  10 words: the first ten tokens with a letter or digit; any option: some option of the question,"
          " right or wrong, among them")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["words", "questions", "score"])
    parser.add_argument("--dry", action="store_true", help="questions: check the prompts and the picks, no NDIF")
    parser.add_argument("--limit", type=int, default=None, help="questions: only the controls and the first N requests")
    parser.add_argument("--out", type=Path, default=OUT, help="where the question readouts are saved")
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(HERE / "data" / "v1" / "questions.jsonl")]
    picks = pick_dev(questions)
    if args.command == "score":
        from transformers import AutoTokenizer

        score(AutoTokenizer.from_pretrained(MODEL_ID), questions, picks, args.out)
        return

    from nnsight import TransformersModel

    from runner.lens import visit_address

    model = TransformersModel(MODEL_ID)
    tok = model.tokenizer
    addr = {v: visit_address(model.config.text_config, v) for v in range(48)}
    if args.command == "words":
        words(model, tok, addr)
        return

    requests, targets = build_requests(tok, questions, picks, addr)
    if args.dry:
        dry_run(tok, questions, picks, requests, targets)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, jobs, labels in requests if args.limit is None else requests[: 1 + args.limit]:
        path = args.out / f"{name}.pt"
        if path.exists():
            continue
        print(name, flush=True)
        out = run_with_retry(model, jobs)
        torch.save({"labels": labels, "out": [[top, list(h)] for top, h in out]}, path)
    score(tok, questions, picks, args.out)


if __name__ == "__main__":
    main()
