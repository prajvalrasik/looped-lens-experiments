"""Collect Inkling 2 Mini's states at many positions of ordinary text (the broad-text pilot).

For each passage of research/data/text_v1/passages.jsonl (make_passages.py): one forward pass on
NDIF, its tokens as they are, read the way the leaderboard's runner reads (`layers[layer].inputs[0]`
on the right run of a looped layer). At the passage's chosen positions it keeps

  h      [P, 4, 2304] bf16  the running state entering visits 12, 24, 36 and 44
  final  [P, 2304] bf16     the state entering the final norm, from which the model reads its output
  top1   [P] int32          the model's likeliest next token there (checks `final` locally)

Chunks go to research/activations/text_v1/ (gitignored); a rerun skips passages already saved.

--check instead runs four questions of research/data/v1 at their read position and compares the
states with research/activations/v1 (collected by collect.py), and checks `final` against top1.

    .venv/bin/python research/collect_text.py --check
    .venv/bin/python research/collect_text.py [--limit N] [--batch 10]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from runner.lens import visit_address  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VISITS = [12, 24, 36, 44]
DATA = HERE / "data" / "text_v1" / "passages.jsonl"
OUT = HERE / "activations" / "text_v1"


def collect(model, items: list[dict]) -> list:
    """One NDIF request; per item [h [P, 4, hidden], final [P, hidden], top1 [P]]."""
    import nnsight
    import torch

    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    with model.session(remote=True):
        out = []
        for item in items:
            pos = item["positions"]
            with model.trace(item["tensors"]) as tracer:
                per_visit = []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        per_visit.append(given[0][0, pos].detach().clone())
                final = model.model.language_model.norm.inputs[0][0][0, pos].detach().clone()
                top1 = model.lm_head.output[0][pos].argmax(dim=-1).int()
            out.append([torch.stack([h.cpu() for h in per_visit], dim=1), final.cpu(), top1.cpu()])
        nnsight.save(out)
    return out


def tensors(ids: list[int]) -> dict:
    import torch
    return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


def final_agrees(final, top1) -> float:
    """Share of positions where the local output layer on `final` gives a token tied with NDIF's top 1
    (bf16 scores, so exact ties happen)."""
    import torch
    from inkling import Head
    head = Head("cpu", torch.float32)
    scores = head.logits(head.norm(final.float())).float()
    return (scores.gather(-1, top1.long().unsqueeze(-1)).squeeze(-1) >= scores.max(-1).values - 1e-3).float().mean().item()


def check(model) -> None:
    import torch
    from collect import REPLY_START
    qs = [json.loads(l) for l in (HERE / "data" / "v1" / "questions.jsonl").read_text().splitlines() if l.strip()]
    picks = [qs[k] for k in (0, 700, 1400, 2100)]
    runner_ids = [model.tokenizer(q["model_input"], add_special_tokens=False)["input_ids"] for q in picks]
    # collect.py appended the reply's first token after the read position: send exactly those tokens
    v1_ids = [ids + (model.tokenizer(REPLY_START[q["format"]], add_special_tokens=False)["input_ids"]
                         if REPLY_START[q["format"]] else []) for ids, q in zip(runner_ids, picks)]
    items = [{"tensors": tensors(ids), "positions": [q["read_position"]]} for ids, q in zip(v1_ids, picks)]
    runner = [{"tensors": tensors(ids), "positions": [q["read_position"]]} for ids, q in zip(runner_ids, picks)]
    rows, again = collect(model, items), collect(model, items)  # the same request twice: NDIF's own noise
    plain = collect(model, runner)  # the runner's tokens, with nothing appended
    want = {q["id"]: None for q in picks}
    for path in sorted((HERE / "activations" / "v1").glob("chunk_*.pt")):
        chunk = torch.load(path)
        for i, qid in enumerate(chunk["ids"]):
            if qid in want:
                want[qid] = chunk["h"][i]

    def rel(a, b):
        return ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()

    equal, vs_v1, vs_rerun, vs_neighbour, vs_plain = 0, 0.0, 0.0, 9.9, 0.0
    for q, (h, _, _), (h2, _, _), (h3, _, _) in zip(picks, rows, again, plain):
        got, ref = h[0].float(), want[q["id"]].float()
        a, b, c = rel(got, ref[VISITS]), rel(got, h2[0].float()), min(rel(got, ref[[v - 1 for v in VISITS]]), rel(got, ref[[v + 1 for v in VISITS]]))
        d = rel(h3[0].float(), ref[VISITS])
        equal += torch.equal(got, ref[VISITS])
        vs_v1, vs_rerun, vs_neighbour, vs_plain = max(vs_v1, a), max(vs_rerun, b), min(vs_neighbour, c), max(vs_plain, d)
        print(f"{q['id']:<28} relative difference (worst visit): vs v1, same tokens {a:.2%}; vs a rerun now {b:.2%}; "
              f"vs v1's neighbouring visits {c:.0%}; runner's tokens (nothing appended) vs v1 {d:.2%}")
    ok = equal >= len(picks) // 2 and vs_neighbour > 5 * vs_v1 and vs_rerun == 0
    print(f"states: {equal}/{len(picks)} bitwise equal to v1's with the same tokens (worst {vs_v1:.2%}; NDIF's numbers "
          f"can drift between days), a rerun now differs by {vs_rerun:.2%}, neighbouring visits at least {vs_neighbour:.0%} "
          f"away -> {'PASS' if ok else 'FAIL'}. Appending one token moves read-position states by up to {vs_plain:.2%}.")
    agree = final_agrees(torch.cat([r[1] for r in plain]), torch.cat([r[2] for r in plain]))
    print(f"local output layer on `final` ties NDIF's top token at {agree:.0%} of positions -> {'PASS' if agree == 1 else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=10, help="passages per NDIF request")
    args = parser.parse_args()

    import torch
    from nnsight import TransformersModel

    model = TransformersModel(MODEL_ID)
    if args.check:
        check(model)
        return
    passages = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()][: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    for chunk in sorted(OUT.glob("chunk_*.pt")):
        done |= set(torch.load(chunk)["ids"])
    todo = [p for p in passages if p["id"] not in done]
    print(f"{len(passages)} passages, {len(done)} already saved, {len(todo)} to collect in "
          f"{-(-len(todo) // args.batch)} requests of up to {args.batch}", flush=True)
    began, n_chunk = time.time(), len(list(OUT.glob("chunk_*.pt")))
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        items = [{"tensors": tensors(p["input_ids"]), "positions": p["positions"]} for p in batch]
        for attempt in range(4):
            try:
                t0 = time.time()
                rows = collect(model, items)
                break
            except Exception as error:  # NDIF or network trouble: wait and retry, then stop (rerun resumes)
                if attempt == 3:
                    sys.exit(f"request failed 4 times, stopping; rerun the same command to resume. Last error: {error!r}")
                print(f"  request failed ({error!r}); retrying in {30 * (attempt + 1)} s", flush=True)
                time.sleep(30 * (attempt + 1))
        final, top1 = torch.cat([r[1] for r in rows]), torch.cat([r[2] for r in rows])
        torch.save({
            "ids": [p["id"] for p in batch],
            "owner": torch.cat([torch.full((len(p["positions"]),), k) for k, p in enumerate(batch)]),
            "positions": torch.cat([torch.tensor(p["positions"]) for p in batch]),
            "h": torch.cat([r[0] for r in rows]), "final": final, "top1": top1,
        }, OUT / f"chunk_{n_chunk:04d}.pt")
        n_chunk += 1
        saved = start + len(batch)
        rate = (time.time() - began) / saved
        print(f"saved {saved}/{len(todo)} ({time.time() - t0:.0f} s for this request; final ties top-1 at "
              f"{final_agrees(final, top1):.0%}; about {rate * (len(todo) - saved) / 60:.0f} min left)", flush=True)
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
