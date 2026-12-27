"""Passages of ordinary text for the broad-text pilot: lenses trained with no word labels.

Takes paragraphs of WikiText-2 (raw, train split; CC BY-SA 3.0), one from each of 600 Wikipedia
articles, lightly detokenized and cut to about 150 tokens. Half are given as plain text, half inside
the chat format the practice questions use, so that lenses also see the states at the chat's special
tokens, where most questions are read. For each passage it picks up to 64 positions to read: random
positions of the passage itself (not the first few tokens, nor the system prompt every chat passage
shares) and its last tokens.

    .venv/bin/python -I research/make_passages.py research/corpus/wikitext-2-raw-v1/train-00000-of-00001.parquet

Writes research/data/text_v1/passages.jsonl.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).resolve().parent / "data" / "text_v1"
N_PASSAGES, MAX_TOKENS, N_POSITIONS, SEED = 600, 150, 64, 20261227
CHAT = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>{text}<|end_message|><|message_model|>")


def clean(line: str) -> str:
    s = line.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([,.;:!?)\]])", r"\1", s)
    s = re.sub(r"([(\[]) ", r"\1", s)
    return s.replace(" 's", "'s").replace(" n't", "n't")


def articles(lines: list[str]) -> list[tuple[str, list[str]]]:
    out, title, paras = [], None, []
    for line in lines:
        if re.match(r"^ = [^=].* = \n?$", line):
            if title is not None:
                out.append((title, paras))
            title, paras = line.strip(" =\n"), []
        elif line.strip() and not line.startswith(" ="):
            paras.append(line)
    if title is not None:
        out.append((title, paras))
    return out


def main(parquet: str) -> None:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    lines = pq.read_table(parquet).to_pydict()["text"]
    rnd = random.Random(SEED)
    picks = []
    for title, paras in articles(lines):
        good = [p for p in paras if len(p.split()) >= 60]
        if good:
            picks.append((title, good[0]))
    rnd.shuffle(picks)
    picks = picks[:N_PASSAGES]
    prefix_len = len(tok(CHAT.split("{text}")[0], add_special_tokens=False)["input_ids"])

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (title, para) in enumerate(picks):
        ids = tok(clean(para), add_special_tokens=False)["input_ids"][:MAX_TOKENS]
        text = tok.decode(ids)
        fmt = "raw" if i % 2 == 0 else "chat"
        model_input = text if fmt == "raw" else CHAT.format(text=text)
        input_ids = tok(model_input, add_special_tokens=False)["input_ids"]
        n = len(input_ids)
        r = random.Random(SEED + i)
        if fmt == "raw":
            tail, pool = [n - 1], list(range(8, n - 1))
        else:  # the last passage token, <|end_message|>, <|message_model|>
            tail, pool = [n - 3, n - 2, n - 1], list(range(prefix_len + 4, n - 3))
        positions = sorted(r.sample(pool, min(len(pool), N_POSITIONS - len(tail))) + tail)
        rows.append({"id": f"wiki-{i:04d}", "source": "wikitext-2-raw-v1/train", "title": title, "format": fmt,
                     "model_input": model_input, "input_ids": input_ids, "positions": positions})
    with open(OUT / "passages.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    lengths = sorted(len(r["input_ids"]) for r in rows)
    print(f"{len(rows)} passages ({sum(r['format'] == 'chat' for r in rows)} in chat format), "
          f"{sum(len(r['positions']) for r in rows)} positions; tokens per passage median {lengths[len(lengths) // 2]}, "
          f"min {lengths[0]}, max {lengths[-1]}")
    print("example:", rows[0]["title"], "|", rows[0]["model_input"][:200].replace("\n", " "))
    print("example:", rows[1]["title"], "|", rows[1]["model_input"][-160:].replace("\n", " "))


if __name__ == "__main__":
    main(sys.argv[1])
