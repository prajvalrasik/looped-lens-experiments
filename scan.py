"""Read every one of the 48 layer visits with several lenses, and show where each finds the hidden step.

The leaderboard reads only the 10 visits an entry names. To choose those visits, and to compare
lenses fairly, this reads all 48 on each question, with every lens named, in one NDIF request per
batch of questions. It captures the states the same way the leaderboard's runner does
(runner/lens.py), wipes the prompts, and calls each lens on NDIF. Only token ids come back.

    .venv/bin/python research/scan.py research/questions/two_hop                 # both lenses
    .venv/bin/python research/scan.py research/questions/* --lenses logit_lens mixed_lens
    .venv/bin/python research/scan.py research/questions/direct --dry-run       # no NDIF call

A question's hidden step is `intermediate` (and its final `answer`), from make_questions.py or the
practice set's private file. A lens "finds" a word at a visit when one of its ten tokens, stripped
and lowercased, is that word. This is stricter than the judge, which also accepts inflections and
translations, so treat it as a lower bound.

Everything read is written to research/runs/<name>.jsonl for later analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "submission"), str(ROOT)]

from runner.lens import cleanup_inputs, model_inputs, token_strings, visit_address  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VISITS = list(range(48))
BATCH = 10  # questions per NDIF request: 48 visits x lenses calls each


def load_questions(folders: list[str]) -> list[dict]:
    questions = []
    for folder in folders:
        for line in (Path(folder) / "questions.jsonl").read_text().splitlines():
            if line.strip():
                q = json.loads(line)
                q["set"] = Path(folder).name
                questions.append(q)
    return questions


def read_all(model, lenses: list, questions: list[dict]) -> list:
    """One NDIF request: a forward pass per question, the prompts wiped, then every lens on every
    visit. Returns [question][lens][visit] -> ten token ids."""
    import nnsight

    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    inputs = [(model_inputs(model, q), q["read_position"]) for q in questions]
    best = []
    with model.session(remote=True):
        states = []
        for tensors, position in inputs:
            with model.trace(tensors) as tracer:
                per_visit = []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        per_visit.append((given[0][0, position].detach().clone(), given[1][0, position].detach().clone()))
            states.append(per_visit)
        cleanup_inputs(inputs)
        given = tensors = position = None
        for question in states:
            per_lens = []
            for lens in lenses:
                per_lens.append([torch_ids(lens(model, h, bs, v)) for (h, bs), v in zip(question, VISITS)])
            best.append(per_lens)
        nnsight.save(best)
    return best


TOPK = 10  # tokens kept per readout; --topk raises it for research lenses


def torch_ids(token_ids):
    import torch
    return torch.as_tensor(token_ids).flatten()[:TOPK].cpu()


def norm(text: str) -> str:
    return text.strip().strip(".,!?\"'").lower()


def ranges(visits: list[int]) -> str:
    """[3, 4, 5, 9] -> '3-5 9'."""
    out, start = [], None
    for i, v in enumerate(visits):
        if start is None:
            start = v
        if i + 1 == len(visits) or visits[i + 1] != v + 1:
            out.append(f"{start}" if start == v else f"{start}-{v}")
            start = None
    return " ".join(out) or "-"


def report(rows: list[dict], lens_names: list[str]) -> None:
    for target in ("intermediate", "answer"):
        print(f"\n=== Where each lens finds the {target} (visits with it in the top 10) ===")
        for row in rows:
            if target == "answer" and row["answer"] == row["intermediate"]:
                continue
            print(f"\n{row['id']}  [{row['set']}]  {target}: {row[target]!r}")
            for name in lens_names:
                hits = [v for v in VISITS if norm(row[target]) in {norm(t) for t in row["tokens"][name][v]}]
                print(f"  {name:>14}: {ranges(hits)}")
    print("\n=== Share of questions with the intermediate in the top 10, by visit ===")
    print("visit  " + "  ".join(f"{n:>14}" for n in lens_names))
    for v in VISITS:
        shares = []
        for name in lens_names:
            k = sum(norm(r["intermediate"]) in {norm(t) for t in r["tokens"][name][v]} for r in rows)
            shares.append(f"{k}/{len(rows)}")
        print(f"{v:>5}  " + "  ".join(f"{s:>14}" for s in shares))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", help="folders holding a questions.jsonl")
    parser.add_argument("--lenses", nargs="+", default=["logit_lens", "mixed_lens"], help="functions of submission/lenses.py")
    parser.add_argument("--module", default="lenses", help="module holding the lenses: lenses (submission/) or probes (research/)")
    parser.add_argument("--topk", type=int, default=10, help="tokens kept per readout (the leaderboard keeps 10)")
    parser.add_argument("--no-report", action="store_true", help="save the run without printing the report")
    parser.add_argument("--name", default=None, help="name of the run file in research/runs/")
    parser.add_argument("--dry-run", action="store_true", help="build the inputs and stop before calling NDIF")
    args = parser.parse_args()

    global TOPK
    TOPK = args.topk
    sys.path.insert(0, str(Path(__file__).parent))
    import importlib
    lens_module = importlib.import_module(args.module)
    import nnsight
    from nnsight import TransformersModel

    lenses = [getattr(lens_module, name) for name in args.lenses]
    questions = load_questions(args.folders)
    model = TransformersModel(MODEL_ID)
    tokenizer = model.tokenizer
    for q in questions:  # the same check the runner makes before it reads anything
        ids = tokenizer(q["model_input"], add_special_tokens=False)["input_ids"]
        assert token_strings(tokenizer, [ids[q["read_position"]]])[0] == q["read_token"], q["id"]
    print(f"{len(questions)} questions, {len(lenses)} lenses x {len(VISITS)} visits, in {-(-len(questions) // BATCH)} NDIF requests")
    if args.dry_run:
        print("dry run: inputs built and checked; nothing sent")
        return

    nnsight.register(lens_module)
    rows = []
    for start in range(0, len(questions), BATCH):
        batch = questions[start:start + BATCH]
        began = time.time()
        result = read_all(model, lenses, batch)
        print(f"read {start + len(batch)} of {len(questions)} questions ({time.time() - began:.0f} s)", flush=True)
        for q, per_lens in zip(batch, result):
            rows.append({
                "id": q["id"], "set": q["set"], "intermediate": q["intermediate"], "answer": q.get("answer", q["intermediate"]), "options": q.get("options"),
                "tokens": {name: [token_strings(tokenizer, ids.tolist()) for ids in per_visit] for name, per_visit in zip(args.lenses, per_lens)},
            })

    runs = Path(__file__).parent / "runs"
    runs.mkdir(exist_ok=True)
    path = runs / f"{args.name or time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if not args.no_report:
        report(rows, args.lenses)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
