"""Train a lens for each layer visit, and test it only on task families it never saw.

A lens for visit v maps what the leaderboard hands it (h, and the blocks set aside) to the model's
own output layer: logits = lm_head(norm(z)), with

    z = rms(h) + U_v (V_v^T x) + b_v,    x = [rms(h); rms(block) for each block]   (variant "hb")
                                         x = rms(h)                                 (variant "h")

U_v starts at zero, so an untrained lens is exactly the starter lens. The output layer is frozen.
Training asks for two things, matching how the leaderboard scores a readout:

  1. name the intermediate: -log of the total probability of the tokens that name it;
  2. rank it above the other options (the final answer of a two-hop question, the other half of a
     pair): cross-entropy over the five options, each scored by logsumexp over its naming tokens.

Families are split into 4 folds (by kind, seeded). A lens is trained on 3 folds and its readouts
are taken on the 4th, so every question gets readouts from lenses that never saw its family.

    .venv/bin/python research/train_lens.py pilot                 # fold 0, visits 24 36 44, both variants
    .venv/bin/python research/train_lens.py cv --variant hb       # all folds and visits -> out-of-fold top-10
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from inkling import BLOCK_SOURCES, HIDDEN, N_VISITS, VOCAB, rms  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data" / "v1" / "questions.jsonl"
ACTS = HERE / "activations" / "v1"
WEIGHTS = HERE / "weights" / "inkling_head.safetensors"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
UNIQUE_VISITS = [v for v in range(N_VISITS) if v not in (18, 30)]  # h there equals h at visit 6


# ---------------------------------------------------------------- data

def load():
    """Questions, h [n, 48, hidden] (bf16, CPU) in question order, and naming ids per option."""
    questions = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    order = {q["id"]: k for k, q in enumerate(questions)}
    h = torch.empty(len(questions), N_VISITS, HIDDEN, dtype=torch.bfloat16)
    for path in sorted(ACTS.glob("chunk_*.pt")):
        chunk = torch.load(path)
        for i, qid in enumerate(chunk["ids"]):
            h[order[qid]] = chunk["h"][i]
    return questions, h, option_ids(questions)


def option_ids(questions) -> torch.Tensor:
    """[n, 5, 8] token ids that name each option (padded with -1), the intermediate's first."""
    cache = HERE / "data" / "v1" / "option_ids.json"
    if cache.exists():
        table = json.loads(cache.read_text())
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
        words = sorted({o for q in questions for o in q["options"]} | {q["answer"] for q in questions})
        table = {}
        for word in words:
            forms = [word] if word.isdigit() else list(dict.fromkeys([word, word.lower(), word[:1].upper() + word[1:]]))
            ids = set()
            for form in forms:
                for variant in (form, " " + form):
                    pieces = [t for t in tok(variant, add_special_tokens=False)["input_ids"] if tok.decode([t]).strip()]
                    if pieces and (len(pieces) == 1 or len(tok.decode([pieces[0]]).strip()) >= 4):
                        ids.add(pieces[0])
            table[word] = sorted(ids)
        cache.write_text(json.dumps(table))
    out = torch.full((len(questions), 5, 8), -1, dtype=torch.long)
    for k, q in enumerate(questions):
        ordered = [q["intermediate"]] + [o for o in q["options"] if o != q["intermediate"]]
        for j, word in enumerate(ordered):
            ids = table[word][:8]
            out[k, j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def folds(questions, k: int = 4, seed: int = 0) -> list[int]:
    """Fold of each question: families dealt to folds in turn, within each kind, after a shuffle."""
    rnd = random.Random(seed)
    fold_of = {}
    for kind in ("direct", "two_hop", "binding"):
        fams = sorted({q["family"] for q in questions if q["kind"] == kind})
        rnd.shuffle(fams)
        start = len(fold_of)
        for i, f in enumerate(fams):
            fold_of[f] = (start + i) % k
    return [fold_of[q["family"]] for q in questions]


def features(h: torch.Tensor, visit: int, variant: str) -> torch.Tensor:
    """x for a visit: rms(h) alone, or with the normalized blocks set aside, flattened. fp32."""
    parts = [rms(h[:, visit])]
    if variant == "hb":
        parts += [rms(h[:, b]) for b in BLOCK_SOURCES[visit]]
    return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------- model

class Head:
    def __init__(self, device: str):
        from safetensors import safe_open
        with safe_open(str(WEIGHTS), framework="pt") as f:
            self.unembed = f.get_tensor("model.llm.unembed.weight")[:VOCAB].to(device=device, dtype=torch.bfloat16)
            self.norm_weight = f.get_tensor("model.llm.norm.weight").float().to(device)

    def logits(self, z: torch.Tensor) -> torch.Tensor:
        """lm_head(norm(z)), fp32 out; the big multiply in bf16 as on NDIF."""
        zn = self.norm_weight * rms(z)
        return (zn.to(torch.bfloat16) @ self.unembed.T).float()


class LowRankLens(torch.nn.Module):
    def __init__(self, in_dim: int, rank: int):
        super().__init__()
        self.V = torch.nn.Parameter(torch.randn(in_dim, rank) / in_dim ** 0.5)
        self.U = torch.nn.Parameter(torch.zeros(rank, HIDDEN))
        self.b = torch.nn.Parameter(torch.zeros(HIDDEN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :HIDDEN] + (x @ self.V) @ self.U + self.b


def losses(logits: torch.Tensor, opt_ids: torch.Tensor):
    """(name loss, option loss) per example. opt_ids [b, 5, 8], -1 padded, intermediate first."""
    mask = opt_ids >= 0
    picked = logits.gather(1, opt_ids.clamp(min=0).reshape(len(logits), -1)).reshape(opt_ids.shape)
    picked = picked.masked_fill(~mask, float("-inf"))
    per_option = torch.logsumexp(picked, dim=-1)  # [b, 5]
    name = torch.logsumexp(logits, dim=-1) - per_option[:, 0]
    has = mask.any(-1)
    per_option = per_option.masked_fill(~has, float("-inf"))
    option = torch.logsumexp(per_option, dim=-1) - per_option[:, 0]
    return name, option


def train_visit(head: Head, x: torch.Tensor, opt_ids: torch.Tensor, train: torch.Tensor, *, rank: int, epochs: int,
                lr: float, weight_decay: float, option_weight: float, batch: int = 256, seed: int = 0) -> LowRankLens:
    torch.manual_seed(seed)
    lens = LowRankLens(x.shape[1], rank).to(x.device)
    opt = torch.optim.AdamW(lens.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * -(-len(train) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        perm = train[torch.randperm(len(train))]
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            name, option = losses(head.logits(lens(x[idx])), opt_ids[idx])
            loss = (name + option_weight * option).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return lens


@torch.no_grad()
def readouts(head: Head, lens: LowRankLens | None, x: torch.Tensor, idx: torch.Tensor, k: int = 10) -> torch.Tensor:
    out = []
    for s in range(0, len(idx), 512):
        z = x[idx[s:s + 512]]
        z = lens(z) if lens is not None else z[:, :HIDDEN]
        out.append(head.logits(z).topk(k, dim=-1).indices.cpu())
    return torch.cat(out)


@torch.no_grad()
def quick_metrics(head, lens, x, opt_ids, idx):
    """hit@10 (a naming token of the intermediate in the top 10), option accuracy (the
    intermediate's best naming token outranks every other option's), and the name loss."""
    z = x[idx][:, :HIDDEN] if lens is None else lens(x[idx])
    logits = head.logits(z)
    ids = opt_ids[idx]
    top = logits.topk(10, dim=-1).indices
    hit = (top.unsqueeze(-1) == ids[:, 0].unsqueeze(1)).any(-1).any(-1)
    name, _ = losses(logits, ids)
    picked = logits.gather(1, ids.clamp(min=0).reshape(len(idx), -1)).reshape(ids.shape)
    best = picked.masked_fill(ids < 0, float("-inf")).amax(-1)
    acc = best[:, 0] > best[:, 1:].amax(-1)
    return hit.float().mean().item(), acc.float().mean().item(), name.mean().item()


# ---------------------------------------------------------------- commands

def pilot(args) -> None:
    questions, h, opt_ids = load()
    fold = torch.tensor(folds(questions))
    kinds = [q["kind"] for q in questions]
    head = Head(DEVICE)
    opt_ids = opt_ids.to(DEVICE)
    test = torch.where(fold == 0)[0]
    train = torch.where(fold != 0)[0]
    fams = sorted({questions[i]["family"] for i in test.tolist()})
    print(f"fold 0 held out: {len(test)} questions, families {', '.join(fams)}; training on {len(train)}")
    by_kind = {kd: torch.tensor([i for i in test.tolist() if kinds[i] == kd]) for kd in ("direct", "two_hop", "binding")}
    for visit in args.visits:
        for variant in ("h", "hb"):
            x = features(h, visit, variant).to(DEVICE)
            t0 = time.time()
            lens = train_visit(head, x, opt_ids, train.to(DEVICE), rank=args.rank, epochs=args.epochs, lr=args.lr,
                               weight_decay=args.wd, option_weight=args.option_weight)
            took = time.time() - t0
            for name, model in (("starter", None), (variant, lens)):
                if name == "starter" and variant == "hb":
                    continue
                cells = []
                for kd, idx in [("all", test)] + [(k, v) for k, v in by_kind.items() if len(v)]:
                    hit, acc, nll = quick_metrics(head, model, x, opt_ids, idx.to(DEVICE))
                    cells.append(f"{kd} hit {hit:.0%} rank {acc:.0%}")
                tr_hit, tr_acc, _ = quick_metrics(head, model, x, opt_ids, train[:600].to(DEVICE))
                print(f"visit {visit:>2} {name:>7}: " + " | ".join(cells) + f"   (train hit {tr_hit:.0%}){'' if name == 'starter' else f'  {took:.0f} s'}", flush=True)


def cv(args) -> None:
    questions, h, opt_ids = load()
    fold = torch.tensor(folds(questions))
    head = Head(DEVICE)
    opt_ids = opt_ids.to(DEVICE)
    out = torch.empty(len(questions), N_VISITS, 10, dtype=torch.long)
    t0 = time.time()
    for n, visit in enumerate(UNIQUE_VISITS):
        x = features(h, visit, args.variant).to(DEVICE)
        for f in range(4):
            train = torch.where(fold != f)[0].to(DEVICE)
            test = torch.where(fold == f)[0]
            lens = train_visit(head, x, opt_ids, train, rank=args.rank, epochs=args.epochs, lr=args.lr,
                               weight_decay=args.wd, option_weight=args.option_weight)
            out[test, visit] = readouts(head, lens, x, test.to(DEVICE))
        if visit == 6:
            out[:, 18], out[:, 30] = out[:, 6], out[:, 6]
        print(f"visit {visit:>2} done ({n + 1}/{len(UNIQUE_VISITS)}, {(time.time() - t0) / 60:.0f} min)", flush=True)
    path = ACTS / f"lens_oof_{args.variant}_r{args.rank}.pt"
    torch.save({"ids": [q["id"] for q in questions], "tops": out, "args": vars(args)}, path)
    print(f"saved out-of-fold readouts to {path}")


def sweep(args) -> None:
    """Held-out fold args.fold; grid over rank, weight decay, epochs; variant h. Pick on this fold."""
    questions, h, opt_ids = load()
    fold = torch.tensor(folds(questions))
    kinds = [q["kind"] for q in questions]
    head = Head(DEVICE)
    opt_ids = opt_ids.to(DEVICE)
    test = torch.where(fold == args.fold)[0]
    train = torch.where(fold != args.fold)[0].to(DEVICE)
    two = torch.tensor([i for i in test.tolist() if kinds[i] == "two_hop"])
    print(f"fold {args.fold} held out: {len(test)} questions ({len(two)} two-hop), families "
          + ", ".join(sorted({questions[i]['family'] for i in test.tolist()})))
    for visit in args.visits:
        x = features(h, visit, args.variant).to(DEVICE)
        hit, acc, _ = quick_metrics(head, None, x, opt_ids, test.to(DEVICE))
        print(f"visit {visit:>2} starter: hit {hit:.0%} rank {acc:.0%}")
        for rank in (8, 32, 128):
            for wd in (0.05, 1.0):
                for epochs in (4, 12):
                    lens = train_visit(head, x, opt_ids, train, rank=rank, epochs=epochs, lr=args.lr,
                                       weight_decay=wd, option_weight=args.option_weight)
                    hit, acc, nll = quick_metrics(head, lens, x, opt_ids, test.to(DEVICE))
                    thit, tacc, _ = quick_metrics(head, lens, x, opt_ids, two.to(DEVICE))
                    print(f"visit {visit:>2} rank {rank:>3} wd {wd:<4} epochs {epochs:>2}: hit {hit:.0%} rank-acc {acc:.0%} "
                          f"name-loss {nll:.2f} | two-hop hit {thit:.0%} rank-acc {tacc:.0%}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["pilot", "cv", "sweep"])
    parser.add_argument("--variant", default="hb", choices=["h", "hb"])
    parser.add_argument("--visits", type=int, nargs="+", default=[24, 36, 44])
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--option-weight", type=float, default=1.0)
    args = parser.parse_args()
    {"pilot": pilot, "cv": cv, "sweep": sweep}[args.command](args)


if __name__ == "__main__":
    main()
