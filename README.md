# Looped lens experiments

My experiments for NDIF's [Looped Lens Challenge](https://ndif.us/looped-lens-challenge/), December 2026.

The challenge is about reading [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) from the inside. A lens takes the model's hidden state at one layer and turns it into tokens, and the goal is to catch the words the model works out but never writes. Ask it "Which currency would you pay with in the country that is home to the Eiffel Tower?" and it has to get to *France* before it can say *euro*. Inkling 2 Mini makes this harder than usual because it's looped: layers 6 to 17 run three times, so each token goes through 48 layer visits.

I wanted to know whether a small trained lens can read that hidden step in the middle of the loop, and whether it still works on words it hasn't seen.

The full write-up is [reading-hidden-steps.pdf](reading-hidden-steps.pdf). The main results:

- Trained lenses read the hidden step much earlier than the plain logit lens. On two-step questions, halfway through the second loop pass, they vote for the bridge word on 49% of questions, against 7% for the plain lens. Each question is read by lenses that never saw its task family.
- That only works for words the lens was trained on. With question subjects held out, votes go from 10% to 44% when the target word was trained on elsewhere, and stay at 5% when it never was.
- Lenses fitted without word labels on 38,400 positions of Wikipedia text didn't get around this. A ridge map read no more than the plain lens, and a tuned-lens style map read less.
- NDIF can return states up to 11% apart for the same tokens sent at different times, so a one-question change in a score isn't worth much.

![Votes for the bridge word at each layer visit, plain logit lens vs trained lenses](figures/two_hop_by_visit.png)

![Votes for the intermediate with subjects held out, split by whether the target word was trained on](figures/known_vs_new_words.png)

If you evaluate a trained lens on synthetic questions, hold out the target words, not just the task families or subjects. Here those two splits overstated how well the lens generalizes mid-loop by more than 20 points.

After the write-up I also tried letting the model read its own state ([Patchscopes](https://arxiv.org/abs/2401.06102)): copy the state over a placeholder in another prompt and see what the rest of the model makes of it. There's no training, so no word list to be limited by. On Inkling 2 Mini this only works if you copy the whole state: h, the block states, the messages between loop passes and the state the last pass restarts from. Copying h alone does nothing at visits 24, 36 and 44. With the whole state, the model reads back which word a state holds in the middle of the loop. But at the end of a question it mostly reads out how the reply will start, not the hidden step. On 64 two-step questions it voted for the bridge less often than the plain lens at every visit: 11% at best, against 41% for the plain lens at the same visit. The details are in `NOTES.md`.

## Running it

The scripts live inside a copy of the challenge's starter repository, as its `research/` folder, and use its Python environment:

```bash
git clone https://github.com/ndif-team/looped-lens-challenge
cd looped-lens-challenge
git clone https://github.com/prajvalrasik/looped-lens-experiments research
uv sync
```

I ran everything against the starter at commit `59aa1a3`, on a MacBook Air (M5, 24 GB). Collecting states needs an NDIF API key; everything after that runs locally. Run the scripts from the starter's root with `.venv/bin/python research/<script>.py`:

1. `make_dataset.py` writes the 2,512 questions (already in `data/v1/`).
2. `fetch_weights.py` downloads just the output layer (926 MB) from the model's weights file.
3. `collect.py` runs each question on NDIF and saves the state at all 48 visits (532 MB, about 65 minutes). Do a small `--check` run first and look at it with `check_collect.py`.
4. `maps.py` scores the plain logit lens at every visit (output in `runs/maps_v1.txt`).
5. `train_lens.py cv --variant h --rank 32 --wd 1.0 --epochs 12` trains a lens per visit, out of fold (about 47 minutes).
6. `eval_lens.py` has the held-out checks: `check`, `seen`, `vote`, `agnostic` and `binding`.
7. `make_passages.py`, `collect_text.py` and `broad_lens.py` are the Wikipedia pilot. They need the WikiText-2 training split as a parquet file.
8. `per_visit.py` and `make_figures.py` make the figures above. The second needs matplotlib: `uv run --no-sync --with matplotlib python research/make_figures.py`.
9. `patchscopes.py` is the Patchscopes test: `words` runs the copy checks on single words, `questions` runs the 80 dev questions on NDIF (about 10 minutes) and scores them, and `score` scores the saved readouts again. Scoring needs the output layer from step 2.

The exact command for each step is in its script's docstring.

## What's where

| File | What it does |
|---|---|
| `inkling.py` | the pieces of Inkling 2 Mini a lens needs locally (output layer, block states) |
| `facts.py`, `make_dataset.py` | fact tables and the question generator |
| `collect.py`, `check_collect.py`, `collect_text.py` | collecting states on NDIF, and checking them |
| `maps.py`, `train_lens.py`, `eval_lens.py`, `broad_lens.py` | the lenses and how they're scored |
| `patchscopes.py` | letting the model read its own state (Patchscopes), with the checks that a copy carries the whole state |
| `NOTES.md` | my lab notebook, in the order things happened |
| `runs/` | text output from the main runs |
| `scan.py`, `simulate.py`, `probes.py`, `make_questions.py` | first-day scripts, from checking whether filtering the starter's tokens could help (it couldn't) |

Model states, weights and the WikiText corpus aren't in the repo. The scripts rebuild them.

## Thanks

To NDIF for hosting the model and running the challenge. I used Claude Code as a coding and analysis assistant along the way.

MIT license.
