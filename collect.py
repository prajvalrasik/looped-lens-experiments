"""Collect Inkling 2 Mini's states on NDIF for training lenses, and download them.

For each question it runs one forward pass, the way the leaderboard's runner does
(runner/lens.py: the question's tokens as they are, `layers[layer].inputs[0]` on the right run
of a looped layer), and keeps, at the read position:

  h        [48, 2304] bf16  the running state entering each of the 48 visits. block_states
                            are not kept: each block set aside is the running state entering a
                            boundary visit, so inkling.blocks_at rebuilds them (--check tests it).
  top_ids  [2, 50] int32    the model's 50 likeliest next tokens, with log-probabilities
  top_lp   [2, 50] float16  (softcap applied), at the read position and at the reply's first
                            word. To reach that word, the token the model writes first is
                            appended after the read position (REPLY_START: <|content_text|> in
                            the chat formats, a space after "A:", a blank line after a raw
                            question; a cloze needs none). The model attends causally, so the
                            states at the read position do not change (up to bf16 rounding in
                            kernels that see one more token; --check measures it).

Questions are saved in chunks under research/activations/<name>/ (gitignored). A rerun skips
questions already saved, so a stopped run can be continued with the same command.

--check also saves, for comparison by research/check_collect.py, what the runner would hand a
lens (block_states at every visit), the starter lens's top-10 computed on NDIF, and the first
three questions again without the appended token.

    .venv/bin/python research/collect.py research/data/v1 --name check --spread 24 --check
    .venv/bin/python research/collect.py research/data/v1 --name v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

from runner.lens import token_strings, visit_address  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VISITS = list(range(48))
TOPK = 50
REPLY_START = {"chat": "<|content_text|>", "chat_nosys": "<|content_text|>", "raw_qa": " ", "raw": "\n\n", "cloze": ""}


def build(tokenizer, question: dict, append: bool) -> dict:
    import torch

    ids = tokenizer(question["model_input"], add_special_tokens=False)["input_ids"]
    position = question["read_position"]
    if token_strings(tokenizer, [ids[position]])[0] != question["read_token"] or position != len(ids) - 1:
        raise ValueError(f"{question['id']}: read position does not match the tokens")
    start = REPLY_START[question["format"]]
    if append and start:
        extra = tokenizer(start, add_special_tokens=False)["input_ids"]
        assert len(extra) == 1, (start, extra)
        ids = ids + extra
    return {"tensors": {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)},
            "read": position, "last": len(ids) - 1}


def collect(model, built: list[dict], check: bool) -> list:
    """One NDIF request: a forward pass per question; returns, per question,
    [h [48, hidden], top ids [2, k], top log-probs [2, k]] (+ [blocks per visit, lens top-10] with check)."""
    import nnsight
    import torch

    addresses = [visit_address(model.config.text_config, v) for v in VISITS]
    softcap = float(model.config.text_config.final_logit_softcapping)
    with model.session(remote=True):
        out = []
        for item in built:
            read, last = item["read"], item["last"]
            with model.trace(item["tensors"]) as tracer:
                per_visit, per_blocks = [], []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        given = model.model.language_model.layers[layer].inputs[0]
                        per_visit.append(given[0][0, read].detach().clone())
                        if check:
                            per_blocks.append(given[1][0, read].detach().clone())
                logits = model.lm_head.output[0][[read, last]].float()
                logprobs = torch.log_softmax(softcap * torch.tanh(logits / softcap), dim=-1)
                top = logprobs.topk(TOPK, dim=-1)
                top_ids, top_lp = top.indices.int().cpu(), top.values.half().cpu()
            row = [torch.stack([h.cpu() for h in per_visit]), top_ids, top_lp]
            if check:
                lens_top = [model.lm_head(model.model.language_model.norm(h)).float().topk(10).indices.cpu() for h in per_visit]
                row += [[b.cpu() for b in per_blocks], torch.stack(lens_top)]
            out.append(row)
        nnsight.save(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", help="folder holding a questions.jsonl from make_dataset.py")
    parser.add_argument("--name", required=True, help="research/activations/<name>/")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--spread", type=int, default=None, help="only N questions spread evenly over the file")
    parser.add_argument("--batch", type=int, default=25, help="questions per NDIF request")
    parser.add_argument("--check", action="store_true", help="also save what check_collect.py compares")
    args = parser.parse_args()

    import torch
    from nnsight import TransformersModel

    questions = [json.loads(line) for line in (Path(args.folder) / "questions.jsonl").read_text().splitlines() if line.strip()]
    questions = questions[: args.limit]
    if args.spread:
        questions = questions[:: max(1, len(questions) // args.spread)][: args.spread]
    out_dir = Path(__file__).parent / "activations" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for chunk in sorted(out_dir.glob("chunk_*.pt")):
        done |= set(torch.load(chunk)["ids"])
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(questions)} questions, {len(done)} already saved, {len(todo)} to collect in "
          f"{-(-len(todo) // args.batch)} requests of up to {args.batch}", flush=True)

    model = TransformersModel(MODEL_ID)
    tokenizer = model.tokenizer
    jobs = [(q, True) for q in todo]
    if args.check:  # the first three again, without the appended token
        jobs += [(q, False) for q in todo[:3]]

    began, n_chunk = time.time(), len(list(out_dir.glob("chunk_*.pt")))
    for start in range(0, len(jobs), args.batch):
        batch = jobs[start:start + args.batch]
        built = [build(tokenizer, q, append) for q, append in batch]
        for attempt in range(4):
            try:
                t0 = time.time()
                rows = collect(model, built, args.check)
                break
            except Exception as error:  # NDIF or network trouble: wait and retry, then stop (rerun resumes)
                if attempt == 3:
                    sys.exit(f"request failed 4 times, stopping; rerun the same command to resume. Last error: {error!r}")
                print(f"  request failed ({error!r}); retrying in {30 * (attempt + 1)} s", flush=True)
                time.sleep(30 * (attempt + 1))
        record = {
            "ids": [q["id"] + ("" if append else "#no-append") for q, append in batch],
            "h": torch.stack([r[0] for r in rows]),
            "top_ids": torch.stack([r[1] for r in rows]),
            "top_lp": torch.stack([r[2] for r in rows]),
            "positions": torch.tensor([[b["read"], b["last"]] for b in built]),
        }
        if args.check:
            record["blocks"] = [r[3] for r in rows]
            record["lens_top"] = torch.stack([r[4] for r in rows])
        torch.save(record, out_dir / f"chunk_{n_chunk:04d}.pt")
        n_chunk += 1
        saved = start + len(batch)
        rate = (time.time() - began) / saved
        print(f"saved {saved}/{len(jobs)} ({time.time() - t0:.0f} s for this request; "
              f"about {rate * (len(jobs) - saved) / 60:.0f} min left)", flush=True)
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
