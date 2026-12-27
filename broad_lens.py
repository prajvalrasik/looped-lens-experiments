"""The broad-text pilot: lenses trained on ordinary text with no word labels, scored on our questions.

For visits 12, 24 and 36, a ridge map takes the state onto a later state, fitted on every saved
position of 600 Wikipedia passages (research/activations/text_v1, collect_text.py), and the result is
read with the model's own norm and unembedding. Two targets:

  to44   the state entering visit 44, where the plain logit lens reads our questions best
  final  the state the model reads its own output from (a tuned lens, fitted in state space)

The ridge strength is chosen on held-out passages (one in ten), never on our questions. Then all 2,512
questions are read at that visit (research/activations/v1). These lenses never saw any question, so
every question is held out from them: family, subject and target word alike.

    .venv/bin/python research/broad_lens.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from eval_lens import FORMATS, KINDS, per_question, target_groups  # noqa: E402
from inkling import HIDDEN, rms  # noqa: E402
from train_lens import ACTS, DEVICE, Head, folds, load  # noqa: E402

TEXT = Path(__file__).parent / "activations" / "text_v1"
TEXT_VISITS = [12, 24, 36, 44]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1]


def load_text():
    chunks = [torch.load(p) for p in sorted(TEXT.glob("chunk_*.pt"))]
    owner, offset = [], 0
    for c in chunks:
        owner.append(c["owner"] + offset)
        offset += len(c["ids"])
    return torch.cat([c["h"] for c in chunks]), torch.cat([c["final"] for c in chunks]), torch.cat(owner)


class Ridge:
    """Ridge for z = x + (x - mx) W + my fitted to targets y, float64 on the CPU. The Gram matrix is
    computed once and shared by every target and strength."""

    def __init__(self, x: torch.Tensor):
        self.x = x
        X = x.double()
        self.mx = X.mean(0)
        self.Xc = X - self.mx
        self.G = self.Xc.T @ self.Xc

    def fit(self, y: torch.Tensor, lams: list[float]):
        R = (y - self.x).double()
        my = R.mean(0)
        B = self.Xc.T @ (R - my)
        eye = torch.eye(HIDDEN, dtype=torch.float64) * len(self.x)
        return [(self.mx.float(), torch.linalg.solve(self.G + lam * eye, B).float(), my.float()) for lam in lams]


def apply(x: torch.Tensor, m) -> torch.Tensor:
    mx, W, my = m
    return x + (x - mx) @ W + my


@torch.no_grad()
def top1(head: Head, z: torch.Tensor) -> torch.Tensor:
    return torch.cat([head.logits(z[s:s + 512].to(DEVICE)).argmax(-1).cpu() for s in range(0, len(z), 512)])


def main() -> None:
    h_text, final, owner = load_text()
    n_passages = int(owner.max()) + 1
    val = (owner % 10) == 7
    print(f"{len(owner)} positions from {n_passages} passages; {int(val.sum())} held out for choosing the ridge strength")
    head = Head(DEVICE)

    questions, h_q, opt_cpu = load()
    n = len(questions)
    opt_ids = opt_cpu.to(DEVICE)
    fam = torch.tensor(folds(questions))
    strict = fam == torch.tensor(target_groups(questions)[0])
    kind = [q["kind"] for q in questions]
    fmt = [q["format"] for q in questions]
    everyone = torch.arange(n).to(DEVICE)

    def summary(votes: torch.Tensor, names: torch.Tensor) -> str:
        cells = [f"all {names.float().mean():.0%}/{votes.float().mean():.0%}"]
        for kd in KINDS:
            m = torch.tensor([k == kd for k in kind])
            cells.append(f"{kd} {votes[m].float().mean():.0%}")
        cells.append(f"strict-subset {votes[strict].float().mean():.0%}")
        return "  ".join(cells)

    for visit in (12, 24, 36):
        col = TEXT_VISITS.index(visit)
        x_text = rms(h_text[:, col].float())
        x_q = rms(h_q[:, visit].float())
        base_names, base_votes = per_question(head, None, x_q.to(DEVICE), opt_ids, everyone)
        print(f"\nvisit {visit} (questions: names/votes, then votes by kind; held-out text: top-1 agreement with the target)")
        print(f"  {'starter':<16} {summary(base_votes, base_names)}")
        on_train, on_all = Ridge(x_text[~val]), Ridge(x_text)
        for target_name, target in (("to44", rms(h_text[:, 3].float())), ("final", rms(final.float()))):
            want = top1(head, target[val])
            plain = (top1(head, x_text[val]) == want).float().mean().item()
            scored = [((top1(head, apply(x_text[val], m)) == want).float().mean().item(), lam)
                      for lam, m in zip(LAMS, on_train.fit(target[~val], LAMS))]
            agree, lam = max(scored)
            m = on_all.fit(target, [lam])[0]  # refit on all passages with the chosen strength
            z = apply(x_q, m)
            names, votes = per_question(head, None, z.to(DEVICE), opt_ids, everyone)
            by_fmt = "  ".join(f"{f} {votes[torch.tensor([g == f for g in fmt])].float().mean():.0%}" for f in FORMATS)
            print(f"  {target_name + f' (ridge {lam:g})':<16} {summary(votes, names)}   | text agreement {agree:.0%} "
                  f"(plain lens {plain:.0%}) | {by_fmt}", flush=True)


def curve() -> None:
    """Does more text help? Fit on a quarter, a half and all of the training passages (ridge strength
    re-chosen on the held-out passages each time) and read the questions at visits 24 and 36."""
    h_text, final, owner = load_text()
    val = (owner % 10) == 7
    head = Head(DEVICE)
    questions, h_q, opt_cpu = load()
    opt_ids = opt_cpu.to(DEVICE)
    strict = torch.tensor(folds(questions)) == torch.tensor(target_groups(questions)[0])
    two = torch.tensor([q["kind"] == "two_hop" for q in questions])
    everyone = torch.arange(len(questions)).to(DEVICE)
    train_passages = sorted(set(owner[~val].tolist()))
    for visit in (24, 36):
        col = TEXT_VISITS.index(visit)
        x_text, x_q = rms(h_text[:, col].float()), rms(h_q[:, visit].float())
        for target_name, target in (("to44", rms(h_text[:, 3].float())), ("final", rms(final.float()))):
            want = top1(head, target[val])
            cells = []
            for frac in (0.25, 0.5, 1.0):
                keep = set(train_passages[: int(frac * len(train_passages))])
                rows = torch.tensor([o in keep for o in owner.tolist()]) & ~val
                fits = Ridge(x_text[rows]).fit(target[rows], LAMS)
                scored = [((top1(head, apply(x_text[val], m)) == want).float().mean().item(), i) for i, m in enumerate(fits)]
                agree, best = max(scored)
                votes = per_question(head, None, apply(x_q, fits[best]).to(DEVICE), opt_ids, everyone)[1]
                cells.append(f"{int(frac * 100)}% ({int(rows.sum())} positions): text {agree:.0%}, questions {votes.float().mean():.0%} "
                             f"(two-hop {votes[two].float().mean():.0%}, strict {votes[strict].float().mean():.0%})")
            print(f"visit {visit} {target_name}: " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    curve() if "--curve" in sys.argv else main()
