"""Where is the hidden step readable? Baseline maps over all 48 visits, from collected states.

Three untrained lenses, computed here from the saved h with the downloaded output layer:
  logit     the starter lens: lm_head(norm(h))
  layer_in  lm_head(norm(mix)), where mix is what the visit's own layer reads: its learned
            softmax mix of the blocks set aside and h (attention input query)
  final_in  lm_head(norm(final mix)): the mix the model applies before its output, at every visit

For each question and visit it asks: does the top 10 name the intermediate? the answer? Which
option does the readout vote for, by the leaderboard's rule (its highest-ranked token that names
one of the five options)? A token names an option when, lowercased and stripped, it is the
option, a first piece of 4+ letters of it, or the option plus up to 3 letters ("golfer"); a
number only by itself. That is close to the judge, which also accepts translations and forms
like "Turkish" for Turkey, so treat these as slightly low.

It also reads the model's own reply (collect.py's top tokens) to mark which questions the model
answers right: a lens cannot be expected to find a step the model never takes.

    .venv/bin/python research/maps.py research/activations/v1
    .venv/bin/python research/maps.py research/activations/practice practice   # questions from data/practice
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from inkling import BLOCK_SOURCES, Head, N_VISITS, blocks_at, physical_layer  # noqa: E402

DATA = Path(__file__).parent / "data"
STARTER_VISITS = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
LENSES = ("logit", "layer_in", "final_in")


def load(folder: Path):
    chunks = [torch.load(p) for p in sorted(folder.glob("chunk_*.pt"))]
    ids = [i for c in chunks for i in c["ids"]]
    keep = [k for k, i in enumerate(ids) if "#" not in i]
    h = torch.cat([c["h"] for c in chunks])[keep]
    top_ids = torch.cat([c["top_ids"] for c in chunks])[keep]
    return [ids[k] for k in keep], h, top_ids


def lens_tops(h: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    """[n, 48, 10] token ids for each lens."""
    head = Head(device, torch.bfloat16 if device != "cpu" else torch.float32)
    out = {name: torch.empty(h.shape[0], N_VISITS, 10, dtype=torch.long) for name in LENSES}
    step = 64
    for start in range(0, h.shape[0], step):
        hb = h[start:start + step].to(device)
        for v in range(N_VISITS):
            states = {
                "logit": hb[:, v],
                "layer_in": head.layer_input(hb, v),
                "final_in": head.mix(blocks_at(hb, v), hb[:, v], head.output_query),
            }
            for name, x in states.items():
                out[name][start:start + step, v] = head.logits(head.norm(x)).float().topk(10, dim=-1).indices.cpu()
    return out


class Namer:
    def __init__(self, tokenizer):
        self.tok, self.text = tokenizer, {}

    def word(self, token_id: int) -> str:
        if token_id not in self.text:
            self.text[token_id] = self.tok.decode([token_id]).strip().lower()
        return self.text[token_id]

    def names(self, token_id: int, option: str) -> bool:
        t, o = self.word(token_id), option.lower()
        if not t:
            return False
        if o.isdigit():
            return t == o
        return t == o or (len(t) >= 4 and o.startswith(t)) or (t.startswith(o) and len(t) - len(o) <= 3 and len(o) >= 3)

    def vote(self, tokens: list[int], options: list[str]) -> str | None:
        for t in tokens:
            named = [o for o in options if self.names(t, o)]
            if named:
                return named[0]
        return None


def model_reply(q: dict, top_ids: torch.Tensor, namer: Namer) -> list[int]:
    """The model's likeliest first tokens of its answer, best first (see collect.py's REPLY_START)."""
    read = top_ids[0, :10].tolist()
    if q["format"] == "cloze":
        return read
    if q["format"] in ("raw_qa", "raw") and namer.word(read[0]):
        return read  # it answers straight away (" euro"), with no space or blank line first
    return top_ids[1, :10].tolist()


def passes(votes: list[str | None], intermediate: str) -> bool:
    counts = defaultdict(int)
    for v in votes:
        if v is not None:
            counts[v] += 1
    best = counts.get(intermediate, 0)
    return best > 0 and all(n < best for o, n in counts.items() if o != intermediate)


def heat(rates: list[float]) -> str:
    return "".join("." if r < 0.05 else str(min(9, int(r * 10))) for r in rates)


def main(folder: str, data: str = "v1") -> None:
    from transformers import AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    qs = {json.loads(l)["id"]: json.loads(l) for l in (DATA / data / "questions.jsonl").read_text().splitlines() if l.strip()}
    ids, h, top_ids = load(Path(folder))
    namer = Namer(AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini"))
    print(f"{len(ids)} questions; computing three lenses at 48 visits on {device}...", flush=True)
    tops = lens_tops(h, device)
    torch.save({"ids": ids, **tops}, Path(folder) / "lens_tops.pt")

    rows = []
    for k, i in enumerate(ids):
        q = qs[i]
        reply = model_reply(q, top_ids[k], namer)
        # right if its reply votes for the answer among the options (as a readout would)
        choices = q["options"] + ([q["answer"]] if q["answer"] not in q["options"] else [])
        row = {"id": i, "family": q["family"], "kind": q["kind"], "format": q["format"], "pair": q["pair"],
               "intermediate": q["intermediate"], "answer": q["answer"],
               "model_right": namer.vote(reply, choices) == q["answer"], "reply": namer.word(reply[0])}
        for name in LENSES:
            t = tops[name][k].tolist()
            row[f"{name}_hit"] = [any(namer.names(x, q["intermediate"]) for x in t[v]) for v in range(N_VISITS)]
            row[f"{name}_ans"] = [any(namer.names(x, q["answer"]) for x in t[v]) for v in range(N_VISITS)]
            row[f"{name}_vote"] = [namer.vote(t[v], q["options"]) for v in range(N_VISITS)]
        rows.append(row)

    def rate(sel, key, v):
        return sum(r[key][v] for r in sel) / max(1, len(sel))

    def right(sel):
        return f"{sum(r['model_right'] for r in sel) / len(sel):.0%}"

    kinds = [kd for kd in ("direct", "two_hop", "binding") if any(r["kind"] == kd for r in rows)]
    formats = [f for f in ("chat", "chat_nosys", "raw", "raw_qa", "cloze") if any(r["format"] == f for r in rows)]
    print(f"\nThe model's own answers: right on {right(rows)} overall; by kind: "
          + ", ".join(f"{kd} {right([r for r in rows if r['kind'] == kd])}" for kd in kinds)
          + "; by format: " + ", ".join(f"{f} {right([r for r in rows if r['format'] == f])}" for f in formats))

    groups = [("all", rows)] + [(kd, [r for r in rows if r["kind"] == kd]) for kd in kinds] \
        + [(f, [r for r in rows if r["format"] == f]) for f in formats]
    ruler = "".join(str(v // 10) if v % 10 == 0 else " " for v in range(N_VISITS))
    for name in LENSES:
        print(f"\n=== {name}: share of questions whose top-10 names the intermediate, visits 0-47 "
              f"(digit = tenths; '.' = under 5%) ===")
        print(f"{'':>14}  {ruler}   best visit")
        for label, sel in groups:
            rates = [rate(sel, f"{name}_hit", v) for v in range(N_VISITS)]
            best = max(range(N_VISITS), key=lambda v: rates[v])
            print(f"{label:>14}  {heat(rates)}   {best} ({rates[best]:.0%})")
        two = [r for r in rows if r["kind"] == "two_hop"]
        rates = [rate(two, f"{name}_ans", v) for v in range(N_VISITS)]
        print(f"{'two_hop answer':>14}  {heat(rates)}   (the final answer, which votes against the bridge)")

    print("\n=== Simulated pass rate with the starter's visits", STARTER_VISITS, "===")
    print(f"{'':>14}  " + "  ".join(f"{n:>9}" for n in LENSES) + "   (questions the model gets right only)")
    for label, sel in groups:
        cells, right = [], [r for r in sel if r["model_right"]]
        for name in LENSES:
            p = sum(passes([r[f"{name}_vote"][v] for v in STARTER_VISITS], r["intermediate"]) for r in sel) / max(1, len(sel))
            cells.append(f"{p:>9.0%}")
        pr = sum(passes([r["logit_vote"][v] for v in STARTER_VISITS], r["intermediate"]) for r in right) / max(1, len(right))
        print(f"{label:>14}  " + "  ".join(cells) + f"   logit: {pr:.0%} of {len(right)}")

    print("\n=== By family (logit lens, intermediate in top-10) ===")
    for fam in sorted({r["family"] for r in rows}, key=lambda f: (rows[[r["family"] for r in rows].index(f)]["kind"], f)):
        sel = [r for r in rows if r["family"] == fam]
        rates = [rate(sel, "logit_hit", v) for v in range(N_VISITS)]
        p = sum(passes([r["logit_vote"][v] for v in STARTER_VISITS], r["intermediate"]) for r in sel) / len(sel)
        print(f"{fam:>22} {sel[0]['kind']:>8}  {heat(rates)}  pass {p:.0%}  model right {sum(r['model_right'] for r in sel) / len(sel):.0%}")

    out = Path(__file__).parent / "runs" / f"maps_{Path(folder).name}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False))
    print(f"\nsaved per-question results to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
