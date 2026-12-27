"""Held-out checks of the trained lenses (research/train_lens.py).

check:     at a few visits, over all four folds of held-out task families, how often a readout
           names the intermediate and votes for it, against the starter; with less training data
           (does more data help?); and on a strict split where the lens never had the intermediate
           as a target (does it read the model, or recall pairings it was trained on?).
seen:      subjects held out, split by whether the target word was trained on elsewhere.
vote:      the leaderboard's rule on out-of-fold readouts at every visit (train_lens.py cv): pass
           rates by kind and format, at the starter's visits and at visits chosen on the other folds.
agnostic:  ridge maps fitted with no word labels, onto visit 44's state, read with the plain lens.
binding:   a quarter of the binding pairs held out, everything else trained on.

    .venv/bin/python research/eval_lens.py check [--visits 24 36 44]
    .venv/bin/python research/eval_lens.py vote lens_oof_h_r32.pt
    .venv/bin/python research/eval_lens.py binding --visits 24 36 44 46
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from inkling import HIDDEN, N_VISITS  # noqa: E402
from maps import STARTER_VISITS, Namer, passes  # noqa: E402
from train_lens import ACTS, DATA, DEVICE, Head, features, folds, load, train_visit  # noqa: E402

KINDS = ("direct", "two_hop", "binding")
FORMATS = ("chat", "chat_nosys", "raw", "raw_qa", "cloze")


def target_groups(questions, k: int = 4, seed: int = 1) -> tuple[list[int], dict[str, int]]:
    """Group of each question by its intermediate's first four letters, so the targets of a held-out
    group, and the words formed from them (Japan, Japanese), are never trained on."""
    keys = sorted({q["intermediate"].lower()[:4] for q in questions})
    random.Random(seed).shuffle(keys)
    group = {key: i % k for i, key in enumerate(keys)}
    return [group[q["intermediate"].lower()[:4]] for q in questions], group


def subjects(questions) -> list[str]:
    """What each question is about: the last fact-table entity in its prompt (few-shot examples come
    first), else its item (family, intermediate, answer)."""
    import re
    import facts as F
    names = set(F.ATHLETE_SPORT) | set(F.MUSICIAN_INSTRUMENT) | set(F.LANDMARK_COUNTRY) | set(F.PERSON_COUNTRY)
    names |= set(F.COUNTRY_CAPITAL) | set(F.COUNTRY_CAPITAL.values()) | set(F.COUNTRY_LANGUAGE) | set(F.COUNTRY_CURRENCY)
    names |= set(F.COLORS) | set(F.ANIMAL_YOUNG) | set(F.OPPOSITES) | {w[0] for w in F.WORKS}
    pattern = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b", re.I)
    out = []
    for q in questions:
        found = pattern.findall(q["prompt"])
        out.append(found[-1].lower() if found else f"{q['family']}|{q['intermediate']}|{q['answer']}")
    return out


def subject_groups(questions, k: int = 4, seed: int = 2) -> list[int]:
    subj = subjects(questions)
    keys = sorted(set(subj))
    random.Random(seed).shuffle(keys)
    group = {key: i % k for i, key in enumerate(keys)}
    return [group[s] for s in subj]


def without_held_out(questions, opt_ids: torch.Tensor, key_group: dict[str, int], f: int) -> torch.Tensor:
    """Option ids with the held-out group's words taken out of the wrong options, so training never
    pushes a held-out target down."""
    out = opt_ids.clone()
    for k, q in enumerate(questions):
        ordered = [q["intermediate"]] + [o for o in q["options"] if o != q["intermediate"]]
        for j, word in enumerate(ordered[1:], start=1):
            if key_group.get(word.lower()[:4]) == f:
                out[k, j] = -1
    return out


@torch.no_grad()
def per_question(head, lens, x, opt_ids, idx):
    """(names, votes): a naming token of the intermediate is in the top 10; and it also outranks
    every other option's naming tokens, so this readout's vote goes to the intermediate."""
    names, votes = [], []
    for s in range(0, len(idx), 256):
        b = idx[s:s + 256]
        z = x[b][:, :HIDDEN] if lens is None else lens(x[b])
        logits = head.logits(z)
        ids = opt_ids[b]
        top = logits.topk(10, dim=-1).indices
        hit = (top.unsqueeze(-1) == ids[:, 0].unsqueeze(1)).any(-1).any(-1)
        picked = logits.gather(1, ids.clamp(min=0).reshape(len(b), -1)).reshape(ids.shape)
        best = picked.masked_fill(ids < 0, float("-inf")).amax(-1)
        names.append(hit.cpu())
        votes.append((hit & (best[:, 0] > best[:, 1:].amax(-1))).cpu())
    return torch.cat(names), torch.cat(votes)


def check(args) -> None:
    questions, h, opt_cpu = load()
    n = len(questions)
    fam = torch.tensor(folds(questions))
    tgt_list, key_group = target_groups(questions)
    tgt = torch.tensor(tgt_list)
    subj = torch.tensor(subject_groups(questions))
    kind = [q["kind"] for q in questions]
    head = Head(DEVICE)
    opt_ids = opt_cpu.to(DEVICE)
    strict_mask, subject_mask = fam == tgt, fam == subj
    masked = {f: without_held_out(questions, opt_cpu, key_group, f).to(DEVICE) for f in range(4)}
    # how often a test question's target is also a target in its training set
    seen = []
    for f in range(4):
        trained = {questions[k]["intermediate"].lower()[:4] for k in torch.where((fam != f) & (subj != f))[0].tolist()}
        seen += [questions[k]["intermediate"].lower()[:4] in trained for k in torch.where(subject_mask & (fam == f))[0].tolist()]
    print(f"{n} questions; strict split tests {int(strict_mask.sum())} (family and target held out), subject split "
          f"tests {int(subject_mask.sum())} (family and subject held out; its target was trained on for "
          f"{sum(seen) / len(seen):.0%}); rank {args.rank}, wd {args.wd}, {args.epochs} epochs")
    settings = [f"family {int(fr * 100)}%" for fr in args.fracs] + ["strict", "subject"]
    for visit in args.visits:
        x = features(h, visit, "h").to(DEVICE)
        res = {}
        everyone = torch.arange(n)
        res["starter"] = per_question(head, None, x, opt_ids, everyone.to(DEVICE))
        for setting in settings:
            names, votes = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
            gen = torch.Generator().manual_seed(0)
            for f in range(4):
                train_ids = opt_ids
                if setting == "strict":
                    train, test = torch.where((fam != f) & (tgt != f))[0], torch.where((fam == f) & (tgt == f))[0]
                    train_ids = masked[f]
                elif setting == "subject":
                    train, test = torch.where((fam != f) & (subj != f))[0], torch.where((fam == f) & (subj == f))[0]
                else:
                    frac = int(setting.split()[1][:-1]) / 100
                    train, test = torch.where(fam != f)[0], torch.where(fam == f)[0]
                    train = train[torch.randperm(len(train), generator=gen)[: int(frac * len(train))]]
                lens = train_visit(head, x, train_ids, train.to(DEVICE), rank=args.rank, epochs=args.epochs,
                                   lr=args.lr, weight_decay=args.wd, option_weight=1.0)
                a, b = per_question(head, lens, x, opt_ids, test.to(DEVICE))
                names[test], votes[test] = a, b
            res[setting] = (names, votes)

        def row(label, sel):
            cells = []
            for kd in ("all",) + KINDS:
                m = sel & torch.tensor([kd == "all" or k == kd for k in kind])
                if m.sum() == 0:
                    continue
                nm, vt = res[label]
                cells.append(f"{kd} {nm[m].float().mean():.0%}/{vt[m].float().mean():.0%}")
            return f"  {label:<11} " + "  ".join(cells)

        print(f"\nvisit {visit} (names it / votes for it), all questions, out of fold:")
        for label in ["starter"] + [f"family {int(fr * 100)}%" for fr in args.fracs]:
            print(row(label, torch.ones(n, dtype=torch.bool)))
        full = f"family {int(args.fracs[-1] * 100)}%"
        print(f"visit {visit}, strict test questions only (target never trained on):")
        for label in ("starter", full, "strict"):
            print(row(label, strict_mask))
        print(f"visit {visit}, subject test questions only (subject never seen, target may be):")
        for label in ("starter", full, "subject"):
            print(row(label, subject_mask))


def seen(args) -> None:
    """Subject split only: questions whose subject was never seen, by whether their target word was
    a training target. Separates reading a known word's representation from recalling pairings."""
    questions, h, opt_cpu = load()
    n = len(questions)
    fam = torch.tensor(folds(questions))
    subj = torch.tensor(subject_groups(questions))
    head = Head(DEVICE)
    opt_ids = opt_cpu.to(DEVICE)
    key = [q["intermediate"].lower()[:4] for q in questions]
    tested, known = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    for f in range(4):
        train = torch.where((fam != f) & (subj != f))[0]
        trained = {key[k] for k in train.tolist()}
        for k in torch.where((fam == f) & (subj == f))[0].tolist():
            tested[k], known[k] = True, key[k] in trained
    print(f"subject split: {int(tested.sum())} test questions, target trained on for {int((tested & known).sum())}")
    for visit in args.visits:
        x = features(h, visit, "h").to(DEVICE)
        base = per_question(head, None, x, opt_ids, torch.arange(n).to(DEVICE))
        names, votes = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        for f in range(4):
            train, test = torch.where((fam != f) & (subj != f))[0], torch.where((fam == f) & (subj == f))[0]
            lens = train_visit(head, x, opt_ids, train.to(DEVICE), rank=args.rank, epochs=args.epochs,
                               lr=args.lr, weight_decay=args.wd, option_weight=1.0)
            names[test], votes[test] = per_question(head, lens, x, opt_ids, test.to(DEVICE))
        for label, m in (("target trained on", tested & known), ("target never trained on", tested & ~known)):
            two = m & torch.tensor([q["kind"] == "two_hop" for q in questions])
            print(f"visit {visit:>2} {label:<24} n={int(m.sum()):>3}: starter {base[1][m].float().mean():.0%} votes, "
                  f"lens {votes[m].float().mean():.0%} votes ({names[m].float().mean():.0%} names) | two-hop n={int(two.sum())}: "
                  f"starter {base[1][two].float().mean():.0%}, lens {votes[two].float().mean():.0%}")


def vote(args) -> None:
    from transformers import AutoTokenizer

    questions = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    order = {q["id"]: k for k, q in enumerate(questions)}
    oof = torch.load(ACTS / args.file)
    assert oof["ids"] == [q["id"] for q in questions]
    st = torch.load(ACTS / "lens_tops.pt")
    starter = torch.empty_like(oof["tops"])
    for i, qid in enumerate(st["ids"]):
        starter[order[qid]] = st["logit"][i]
    namer = Namer(AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini"))
    n = len(questions)
    fam = folds(questions)

    def all_votes(tops):
        return [[namer.vote(tops[k, v].tolist(), q["options"]) for v in range(N_VISITS)] for k, q in enumerate(questions)]

    lenses = {"starter": all_votes(starter), "trained": all_votes(oof["tops"])}

    def passed(votes, visits):
        return [passes([votes[k][v] for v in visits], q["intermediate"]) for k, q in enumerate(questions)]

    def greedy(votes, sel):
        chosen, best_rate, best_set = [], -1.0, []
        while len(chosen) < 10:
            scores = []
            for v in range(N_VISITS):
                if v in chosen:
                    continue
                trial = sorted(chosen + [v])
                ok = [passes([votes[k][u] for u in trial], questions[k]["intermediate"]) for k in sel]
                scores.append((sum(ok) / len(sel), v))
            rate, v = max(scores)
            chosen.append(v)
            if rate > best_rate:
                best_rate, best_set = rate, sorted(chosen)
        return best_set

    def report(label, ok):
        cells = [f"all {sum(ok) / n:.0%}"]
        for kd in KINDS:
            sel = [k for k, q in enumerate(questions) if q["kind"] == kd]
            cells.append(f"{kd} {sum(ok[k] for k in sel) / len(sel):.0%}")
        pairs = defaultdict(list)
        for k, q in enumerate(questions):
            if q["pair"]:
                pairs[q["pair"]].append(ok[k])
        cells.append(f"pairs-both {sum(all(v) for v in pairs.values()) / len(pairs):.0%}")
        fmts = [f"{fm} {sum(ok[k] for k, q in enumerate(questions) if q['format'] == fm) / sum(q['format'] == fm for q in questions):.0%}" for fm in FORMATS]
        print(f"  {label:<30} " + "  ".join(cells) + "   | " + "  ".join(fmts))

    print(f"{n} questions; every readout below comes from a lens that never saw the question's family")
    for name, votes in lenses.items():
        report(f"{name}, starter visits", passed(votes, STARTER_VISITS))
    for name, votes in lenses.items():
        ok = [False] * n
        picks = []
        for f in range(4):
            sel = [k for k in range(n) if fam[k] != f]
            visits = greedy(votes, sel)
            picks.append(visits)
            res = passed(votes, visits)
            for k in range(n):
                if fam[k] == f:
                    ok[k] = res[k]
        report(f"{name}, visits picked elsewhere", ok)
        print(f"    visits picked per fold: {picks}")


def agnostic(args) -> None:
    """A lens trained with no word labels: ridge-map the state at visit v onto the state at visit 44
    (where the plain logit lens reads best), then read the result with the plain logit lens. Scored
    on held-out families, and on the target-held-out split where the per-word lens reads nothing."""
    from inkling import rms
    questions, h, opt_cpu = load()
    n = len(questions)
    fam = torch.tensor(folds(questions))
    tgt = torch.tensor(target_groups(questions)[0])
    two = torch.tensor([q["kind"] == "two_hop" for q in questions])
    head = Head(DEVICE)
    opt_ids = opt_cpu.to(DEVICE)
    goal = rms(h[:, 44].float())
    for visit in args.visits:
        x = rms(h[:, visit].float())
        base = per_question(head, None, x.to(DEVICE), opt_ids, torch.arange(n).to(DEVICE))[1]
        for split in ("family", "strict"):
            sel = torch.ones(n, dtype=torch.bool) if split == "family" else fam == tgt
            cells = [f"starter {base[sel].float().mean():.0%} (two-hop {base[sel & two].float().mean():.0%})"]
            for lam in args.lams:
                z = x.clone()
                tested = torch.zeros(n, dtype=torch.bool)
                for f in range(4):
                    if split == "family":
                        train, test = torch.where(fam != f)[0], torch.where(fam == f)[0]
                    else:
                        train, test = torch.where((fam != f) & (tgt != f))[0], torch.where((fam == f) & (tgt == f))[0]
                    X, Y = x[train].double(), (goal[train] - x[train]).double()
                    mx, my = X.mean(0), Y.mean(0)
                    Xc = X - mx
                    W = torch.linalg.solve(Xc.T @ Xc + lam * len(train) * torch.eye(HIDDEN, dtype=torch.float64), Xc.T @ (Y - my))
                    z[test] = x[test] + ((x[test].double() - mx) @ W + my).float()
                    tested[test] = True
                votes = per_question(head, None, z.to(DEVICE), opt_ids, torch.where(tested)[0].to(DEVICE))[1]
                full = torch.zeros(n, dtype=torch.bool)
                full[torch.where(tested)[0]] = votes
                cells.append(f"ridge {lam:g}: {full[sel].float().mean():.0%} (two-hop {full[sel & two].float().mean():.0%})")
            print(f"visit {visit:>2} {split:<6} votes: " + " | ".join(cells), flush=True)


def binding(args) -> None:
    """Pairs with their words covered: hold out a quarter of the binding pairs (both members), train
    on everything else, including the other pairs, so names and objects are trained targets."""
    questions, h, opt_cpu = load()
    n = len(questions)
    head = Head(DEVICE)
    opt_ids = opt_cpu.to(DEVICE)
    pairs = sorted({q["pair"] for q in questions if q["pair"]})
    random.Random(3).shuffle(pairs)
    group = {p: i % 4 for i, p in enumerate(pairs)}
    pg = torch.tensor([group[q["pair"]] if q["pair"] else -1 for q in questions])
    fam_of = [q["family"] for q in questions]
    print(f"{len(pairs)} pairs ({int((pg >= 0).sum())} questions), a quarter held out per fold; "
          f"families {sorted({fam_of[k] for k in range(n) if pg[k] >= 0})}")
    for visit in args.visits:
        x = features(h, visit, "h").to(DEVICE)
        base = per_question(head, None, x, opt_ids, torch.arange(n).to(DEVICE))
        names, votes = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        for f in range(4):
            train, test = torch.where(pg != f)[0], torch.where(pg == f)[0]
            lens = train_visit(head, x, opt_ids, train.to(DEVICE), rank=args.rank, epochs=args.epochs,
                               lr=args.lr, weight_decay=args.wd, option_weight=1.0)
            names[test], votes[test] = per_question(head, lens, x, opt_ids, test.to(DEVICE))

        def both(v):
            by = defaultdict(list)
            for k, q in enumerate(questions):
                if q["pair"]:
                    by[q["pair"]].append(bool(v[k]))
            return sum(all(x) for x in by.values()) / len(by)

        sel = pg >= 0
        fams = "  ".join(f"{fm} {base[1][sel & torch.tensor([g == fm for g in fam_of])].float().mean():.0%}->"
                         f"{votes[sel & torch.tensor([g == fm for g in fam_of])].float().mean():.0%}"
                         for fm in sorted({fam_of[k] for k in range(n) if pg[k] >= 0}))
        print(f"visit {visit:>2}: votes starter {base[1][sel].float().mean():.0%} -> lens {votes[sel].float().mean():.0%} "
              f"(names {base[0][sel].float().mean():.0%} -> {names[sel].float().mean():.0%}); both of a pair vote right: "
              f"{both(base[1]):.0%} -> {both(votes):.0%} | {fams}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["check", "seen", "vote", "agnostic", "binding"])
    parser.add_argument("--lams", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    parser.add_argument("file", nargs="?", default="lens_oof_h_r32.pt")
    parser.add_argument("--visits", type=int, nargs="+", default=[24, 36, 44])
    parser.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1.0)
    args = parser.parse_args()
    {"check": check, "seen": seen, "vote": vote, "agnostic": agnostic, "binding": binding}[args.command](args)


if __name__ == "__main__":
    main()
