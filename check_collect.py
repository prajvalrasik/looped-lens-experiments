"""Check a --check run of collect.py before trusting the collector and the local output layer.

1. Indexing: h at visits 6, 18 and 30 must be identical (passes 2 and 3 restart from layer 5).
2. Blocks: inkling.blocks_at, rebuilt from the saved h, must equal the block_states the runner's
   own read returned, at every visit, bit for bit.
3. Output layer: the starter lens computed here, from the saved h and the downloaded weights, must
   give NDIF's top-10. bf16 rounding can swap near-tied tokens, so swaps are reported with their
   logit gap.
4. Causality: h at the read position must not change when <|content_text|> is appended.

    .venv/bin/python research/check_collect.py research/activations/check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from inkling import BLOCK_SOURCES, Head, blocks_at  # noqa: E402

QUESTIONS = Path(__file__).parent / "data" / "v1" / "questions.jsonl"


def main(folder: str) -> None:
    from transformers import AutoTokenizer

    chunks = [torch.load(p) for p in sorted(Path(folder).glob("chunk_*.pt"))]
    ids = [i for c in chunks for i in c["ids"]]
    h = torch.cat([c["h"] for c in chunks])  # [n, 48, hidden]
    lens_top = torch.cat([c["lens_top"] for c in chunks])
    blocks = [b for c in chunks for b in c["blocks"]]
    top_ids = torch.cat([c["top_ids"] for c in chunks])
    print(f"{len(ids)} rows, h {tuple(h.shape)} {h.dtype}")
    ok = True

    same = all(torch.equal(h[i, 6], h[i, 18]) and torch.equal(h[i, 6], h[i, 30]) for i in range(len(ids)))
    print(f"1. h at visits 6, 18, 30 identical: {same}")
    ok &= same

    bad = [(ids[i], v) for i in range(len(ids)) for v in range(48)
           if blocks[i][v].shape != blocks_at(h[i], v).shape or not torch.equal(blocks[i][v], blocks_at(h[i], v))]
    counts = sorted({len(s) for s in BLOCK_SOURCES})
    print(f"2. block_states rebuilt from h match the runner's at every visit: {not bad} "
          f"({len(ids) * 48} checked; block counts seen {counts})" + (f"; first mismatches {bad[:5]}" if bad else ""))
    ok &= not bad

    # NDIF's lm_head multiplies in bf16 and rounds the scores to bf16, so exact ties are common and
    # are broken arbitrarily. Agreement means: every token of NDIF's top-10 scores at least the 10th
    # best score here, with the same bf16 arithmetic.
    head = Head("cpu", torch.bfloat16)
    flat = h.reshape(-1, h.shape[-1])
    scores = head.logits(head.norm(flat)).reshape(*lens_top.shape[:2], -1)
    tenth = scores.topk(10, dim=-1).values[..., -1:]
    valid = (scores.gather(-1, lens_top) >= tenth).all(-1)
    top1 = scores.gather(-1, lens_top[..., :1]).squeeze(-1) >= scores.max(-1).values
    exact = (scores.float().topk(10, dim=-1).indices == lens_top).all(-1)
    exact32 = Head("cpu", torch.float32)
    s32 = exact32.logits(exact32.norm(flat)).reshape(*lens_top.shape[:2], -1)
    shortfall = (s32.topk(10, dim=-1).values[..., -1:] - s32.gather(-1, lens_top)).clamp(min=0).amax(-1)
    print(f"3. NDIF's top-10 is a valid top-10 of the local bf16 scores (ties allowed): {valid.float().mean():.1%}; "
          f"NDIF's top-1 ties the best: {top1.float().mean():.1%}; identical lists {exact.float().mean():.1%}; "
          f"largest fp32 shortfall of an NDIF token below the 10th: {shortfall.max():.3f}")
    ok &= bool(valid.all()) and bool(top1.all())

    pairs = [(ids.index(i.split("#")[0]), k) for k, i in enumerate(ids) if i.endswith("#no-append")]
    for a, b in pairs:
        diff = (h[a].float() - h[b].float()).abs().max().item()
        scale = h[a].float().abs().max().item()
        per_visit = (h[a].float() - h[b].float()).abs().amax(-1)
        first = next((v for v in range(48) if per_visit[v] > 0), None)
        print(f"4. {ids[a]}: max |h with append - h without| = {diff:.3g} (states up to {scale:.3g}); "
              f"first visit that differs: {first}; read-position top-5 same: "
              f"{top_ids[a, 0, :5].tolist() == top_ids[b, 0, :5].tolist()}")
        ok &= diff <= 0.02 * scale

    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    qs = {json.loads(l)["id"]: json.loads(l) for l in QUESTIONS.read_text().splitlines()}
    print("\nThe model's own next tokens (read position | first word of the reply):")
    for k, i in enumerate(ids):
        if i.endswith("#no-append"):
            continue
        q = qs[i]
        read = [tok.decode([t]) for t in top_ids[k, 0, :3].tolist()]
        reply = [tok.decode([t]) for t in top_ids[k, 1, :3].tolist()]
        print(f"  {i:>26} [{q['format']:>10}] answer {q['answer']!r:>14} | {read} | {reply}")
    print(f"\n{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main(sys.argv[1])
