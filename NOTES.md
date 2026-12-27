# Research notes

My working notes from the challenge, in the order I wrote them. Numbers are from the day each run was made. For the write-up I re-scored the per-visit curves with one rule throughout (votes counted from option token ids), so a few figures there differ from the ones here by a point or two.

## 2026-12-27: is a token filter worth building? No.

Setup: 82 questions (10 practice, 44 direct, 28 two-step), top-100 logit-lens tokens at all 48
layer visits, saved once (`runs/top100.jsonl`, from `scan.py --module probes --topk 100`). All
filters and layer sets scored offline with the leaderboard's voting rule (`simulate.py`). The
simulator reproduces the real local run exactly (starter lens, practice: 0.60).

| Matching | Filter | Starter layers, all 82 | direct | practice | two-step |
|---|---|---|---|---|---|
| strict | none | 0.50 | 0.45 | 0.60 | 0.54 |
| strict | drop junk + dedupe | 0.51 | 0.48 | 0.60 | 0.54 |
| prefix (closer to the judge) | none | 0.60 | 0.66 | 0.60 | 0.50 |
| prefix | drop junk + dedupe | 0.63 | 0.70 | 0.70 | 0.50 |

- Junk tokens cast no votes, so dropping them only frees slots: +0.01 to +0.03.
- Choosing layers greedily on half the questions does not carry over to the other half (overfits).
- 31 of 41 failures (strict) have no vote at all. Two causes:
  1. Word pieces and translations (` swim`, `游泳`, ` drum`): the leaderboard's judge likely accepts them.
  2. Days, months and arithmetic: the logit lens shows the topic (` week`, ` calendar`,
     ` multiplication`), never the answer. At the read position the model's next token is
     `<|content_thinking|>`, so the plain lens decodes "what kind of problem", not "Tuesday".
- Two-step questions fail when later visits vote for the final answer (Rome over Italy).
- `mixed_lens` (the model's own block mix + norm + unembed) is worse than the plain lens before
  visit 43: it outputs the same few tokens (`<|content_thinking|>`, ` STOP`) for every question.

Conclusion: the gain has to come from a trained lens that maps the state to the answer, not from
post-processing the plain one.

## 2026-12-27: recon before planning the trained lens

### What the five scored datasets are (from the public leaderboard API, 1,396 Phase 2 submissions)

Inferred from the step size of each dataset's scores, and consistent with "a submission is 450 judge
calls" (50 + 4 x 100):

| Dataset | Questions | Scoring | Starter | Best of 80 teams |
|---|---|---|---|---|
| A | 50 | no options, judged line by line (judge-only images); score = mean share of accepted lines, so every listed visit counts | 0.214 | 0.988 |
| B | 100 | multiple choice, plurality vote | 0.78 | 0.98 |
| C | 100 | multiple choice | 0.25 | 0.93 |
| D | 100 | multiple choice | 0.67 | 1.00 |
| E | 100 in 50 pairs | multiple choice, a pair passes only if both pass | 0.02 | 0.16 |

- A's scores sit on a 1/(50 x visits read) grid (Bleep: 9 visits, A = 435/450 = 0.9667). B-D on 1/100, E on 1/50.
- Correction to an earlier guess: the hard dataset (E) is the paired one, not an image one. A has images,
  but only the judge sees them, and trained lenses score ~0.99 there.
- E stays at about 0.02 whatever visits are read (by number of coda visits, by single visits): no layer
  choice cracks it. Its questions are hard for every current lens.
- Leaders read [24, 34, 36, 40, 42-47]; their gains on A and C come from the lens function, not the visits.
- Gains spread fast: C best went 0.65 -> 0.93 between Dec 21 and 23; teams above 0.70 went 1 -> 16.

### What the leading teams published (MIT; read, not copied)

- Phase 1 winners (arihantbansal "Run-On", wakamex "restart maps") edited a state and re-ran the rest of
  the model, which re-read the prompt. wakamex showed such maps act as function vectors (a constant vector
  does as well). Phase 2 wipes the prompt and passes only the read position's state, so this no longer works.
- Phase 2 #1 interpretune: per-visit affine map on h (2304 x 2304, identity init) plus a correction from
  [h; block states] (RMS-normalized, shared down/up projection, per-visit scale/shift); CE on the
  intermediate token; 42,101 prompts in 31 families, both prompt formats. Held-out-family proxy 0.354 vs
  starter 0.049. Code: interpretune/looped-lens-dynamics.
- boundedblunders: label-free. Low-rank maps at visits 43-47 trained with KL to the model's own first
  reply token (after `<|message_model|><|content_text|>`), plus a gate that leaves already-readable
  formats (plain text, reply-started chat) unchanged.
- arihantbansal: rank-32 bias-free linear edits generalized better than MLPs or higher rank; prompt-format
  variety (`A:` few-shot, `Answer:` suffix, no system prompt) breaks lenses trained on one format; they
  tracked role-flip and counterfactual pairs (candidates for what E's pairs are).

### Architecture facts that matter for a lens (modeling_inkling2_loop.py)

- A layer's input is not h: it is a softmax mix, with the layer's own learned query, over the
  RMS-normalized [block states..., h] (`attention_input`, then `mlp_input`).
- At a block boundary (visits 6, 12, 18, 24, 30, 36, 42) h is the completed block, which is then archived;
  the next partial state starts from one layer's output (norm drops from ~200 to ~12). So h alone is
  rich at boundaries and thin right after them.
- Passes 2 and 3 restart from the pre-loop states and get messages from the previous pass.

### Practicalities

- The unembedding is bf16 [201024, 2304], 926 MB, inside the single 19.5 GB safetensors file; it can be
  fetched alone with an HTTP range request (header: 148,408 bytes). Final norm is bf16; mixing queries f32.
- This NDIF account is not yet admitted (leaderboard: 403 "not registered"): local runs only, for now.

## 2026-12-27: Stage 1, data and baselines

### Facts checked against NDIF (research/check_collect.py on 24 questions, all pass)

- **Blocks are copies of h.** Each block set aside is the running state entering a
  block-boundary visit (0, 6, 12, 18, 24, 30, 36, 42). The block_states a lens gets at visit v are
  `h` at the visits in `inkling.BLOCK_SOURCES[v]`, e.g. [0, 30, 36, 42] at visits 43-47. Rebuilt
  from saved h they match the runner's bit for bit at all 1,296 visit checks. So the collector
  saves only h at 48 visits (221 KB per question).
- **Visits 18 and 30 carry nothing new:** h there equals h at visit 6 (passes restart).
- **The downloaded output layer is right.** NDIF multiplies in bf16 and rounds scores to bf16, so
  exact ties are common and broken arbitrarily: identical top-10 lists only ~51%, but NDIF's
  top-10 is a valid top-10 of the local bf16 scores in 100% of cases and its top-1 always ties the
  best. lm_head is the unembedding's first 200,058 rows (padding dropped at load).
- **NDIF is not bitwise deterministic across requests:** the same question differs by about 1-3
  (on values up to ~200, i.e. bf16 rounding) from visit 1 on. One run gave identical states with
  and without an appended token, another did not. Harmless for training; do not chase it.
- **Full-attention layers (5, 11, 17, 23) mix the blocks three ways** (queries, keys, values:
  attn_queries [3, 2304]). The rest are sliding-window layers with one mix.
- **The model's next token at a chat read position is a control token** (<|content_thinking|>,
  then <|content_text|>), even at "Thinking effort level: 0". After a forced <|content_text|> it
  writes its answer. In "Q: ... A:" it often writes a bare space first; in a raw question, a
  blank line. collect.py appends that first token to see the reply (REPLY_START) and saves the
  read position's predictions too; maps.py picks whichever holds the answer.

### Data: research/data/v1 (make_dataset.py, seeded)

2,512 questions, 32 families: direct 1,256, two-hop 976 (the bridge is the intermediate, the
final answer is a wrong option), binding 280 (140 pairs sharing a context, answers swapped).
Formats: chat 868, raw 548, raw_qa 408, cloze 395, chat_nosys 293. Prompts median 24 tokens.
Answers that no single token names are dropped (first pieces count only with 4+ letters, and
not when the piece is an everyday word: "Well" for Wellington, "Roman" for Romania). Numbers are
single tokens up to 999, written without the leading space (" 42" is " " + "42").

### End-to-end check on the practice set

maps.py on our own collection of the 10 practice questions gives the starter lens 60% with the
starter's visits, the official local score exactly; the model answers all 10 right. Compared
with the readouts of an earlier official local run (a different forward pass), 63/100 top-10
sets are identical: most gaps are '�' tokens (many byte tokens decode to the same text, so
text comparisons pick the wrong id), the rest are late-visit near-ties moved by NDIF's run-to-run
variation. The same-request comparison (check_collect.py, 100%) is the strict test.

### Collection and baseline maps (research/activations/v1, research/runs/maps_v1.txt)

All 2,512 questions collected in about 65 minutes (84 requests of 30, ~1.5 s a question, no
failures; 532 MB). The model's own answer is right on 65% (direct 70%, two-hop 56%, pairs 74%;
"raw" reads low, 32%, because its reply often starts with other words).

Untrained lenses, starter visits [12, 24, 34, 35, 36, 43, 44, 45, 46, 47], our vote simulation:

| | logit (starter) | layer_in | final_in |
|---|---|---|---|
| all | 54% | 34% | 51% |
| direct | 71% | 42% | 67% |
| two-hop | 43% | 29% | 40% |
| binding (each question) | 21% | 15% | 21% |
| binding pairs, both pass | 14% | | |

- **Nothing is readable before visit 42** except blips at the block boundaries 24 and 36 (the
  completed block). Peak at visit 44: direct 65%, two-hop bridge 68%, pairs 19%.
- **Two-hop fails because the answer competes.** The bridge is named at some starter visit in
  75% of two-hop questions, yet 43% of those fail, 97% of them because the final answer gets as
  many votes or more: both are readable at visits 43-46 (bridge 55-68%, answer 44-49%). When the
  model gets a two-hop question wrong, the starter passes more often (53% vs 35%): no answer
  competes.
- **Choosing visits alone does not help:** greedy choices on half the families do no better than
  the starter's on the other half (58/49/56% vs 61/51/55%).
- **Mixing in the blocks without training hurts** (layer_in 34%); final_in is the starter minus.
- Our difficulty profile resembles the leaderboard's: direct ~ B/D (starter 0.78/0.67), pairs
  both-pass 14% ~ E (0.02); our two-hop (43%) is easier than C (0.25).
- Formats: raw_qa reads best (85% at visit 44), chat 52%, raw 48%; numbers and names are rarely
  readable at all (arithmetic 14-19% pass, compare 14%).

Implication for Stage 2: train per-visit lenses that also make the loop passes (6-41) readable,
and train the intermediate to outrank the competing options (two-hop answer, pair partner).

## 2026-12-27: Stage 2, trained lenses and how far to trust them

**Where the challenge stands.** Phase 2 opened on December 9 and has no published end date; prizes
are paid once the competition ends, "which may be after the New Year". Board on December 26:
81 teams, 1,405 submissions, top 0.778, #10 0.734, #25 0.666, #50 0.540, starter 0.387. The leaders
score 0.85-1.00 on A-D and 0.00-0.10 on E. Our account is still waitlisted (403 on December 27).

**The lens** (research/train_lens.py). For each visit, z = rms(h) + U V^T x + b with x = rms(h)
(adding the blocks, variant "hb", was slightly worse everywhere in the pilot), U zero at start so an
untrained lens is the starter, the model's own norm and unembedding frozen. Loss: -log P(tokens
naming the intermediate) + cross-entropy over the five options (each option's score is the
logsumexp of its naming tokens). Rank 32, AdamW, weight decay 1.0, 12 epochs, one-cycle lr 3e-3;
a lens trains in about 8 s on the M5. A rank/decay/epochs sweep on fold 1 was flat.

**Held-out families, four folds** (research/eval_lens.py check; "names it" = a naming token in the
top 10, "votes" = it also outranks every other option's tokens, so the readout votes for it):

| visit | starter names/votes | trained, 25% data | 50% | 100% | two-hop, starter -> trained |
|---|---|---|---|---|---|
| 24 | 7% / 7% | 30% / 24% | 34% / 28% | 37% / 31% | 7% -> 48% votes |
| 36 | 25% / 22% | 43% / 35% | 45% / 37% | 49% / 41% | 21% -> 54% |
| 44 | 60% / 49% | 62% / 54% | 64% / 55% | 67% / 59% | 41% -> 67% |

More data still helps (about +3 to +4 points per doubling). Binding stays unreadable (0-3% before
visit 44, about 20% at 44, trained or not). Train hit is about 100%: the lens overfits.

**Does it read the model, or recall what it was trained on?** Two stricter splits, each holding out
the family too (research/eval_lens.py check, seen):

- *Subject held out* (no question about the Eiffel Tower in training, though France may be a
  target through other subjects). Split by whether the target word was ever a training target:

  | | visit 24 votes | visit 36 votes | two-hop at 24 |
  |---|---|---|---|
  | target trained on (343) | starter 10% -> lens 44% | 27% -> 54% | 9% -> 51% |
  | target never trained on (265) | 5% -> 5% | 20% -> 18% | 3% -> 2% |

- *Target held out* (the intermediate, and words formed from it, never a training target; held-out
  words also removed from the wrong options so training never pushes them down): visit 24 votes
  7% -> 10%, visit 36 18% -> 18%, visit 44 48% -> 40%, below the starter.

So the lens reads a real representation, not subject-to-target pairings: given a word it knows, it
finds that word mid-loop on questions about subjects it never saw, and finds two-hop bridges at
visit 24 (halfway through pass 2), before the plain lens can read the answer. But it is a decoder for the words it was
trained on, not a general translator: on new words it reads nothing, and late it steers toward its
trained words and loses to the starter. An earlier target-held-out run that left held-out words
among the wrong options was worse still (visit 44 votes 38%).

**Consequences.** (1) On the hidden sets a trained lens of this kind helps exactly as far as their
intermediates are among its trained words: coverage of likely intermediates matters more than
anything else. (2) Scores of trained lenses on familiar words overstate how well they read the model;
the target-held-out split is the honest test of a general lens. (3) Open question: would a lens
trained word-agnostically (e.g. map the state at visit v onto the state at visit 44, where the
plain logit lens already reads, on every position of generic text) generalize to new words?

**A lens with no word labels has the same limit** (research/eval_lens.py agnostic). Ridge-map the
state at visit v onto the state at visit 44, read with the plain logit lens; ridge 0.01 / 0.1 / 1:

| votes | starter | family held out | target held out |
|---|---|---|---|
| visit 24 | 7% | 21% / 19% / 13% | 11% / 10% / 8% (starter 7%) |
| visit 36 | 22% | 33% / 33% / 30% | 22% / 22% / 21% (starter 18%) |

With about 2,000 examples in 2,304 dimensions, any lens learns the concepts its data covers, labels
or not. A general reader needs far broader data: many positions of varied text (tuned-lens style),
which means collecting activations at every position, not just the read position.

**The leaderboard's vote, out of fold** (research/eval_lens.py vote; a lens at every visit, rank 32;
every question read only by lenses that never saw its family; 47 minutes of training in all):

| | all | direct | two-hop | binding | pairs both | chat | chat_nosys | raw | raw_qa | cloze |
|---|---|---|---|---|---|---|---|---|---|---|
| starter, starter visits | 54% | 71% | 43% | 21% | 14% | 55% | 68% | 41% | 60% | 54% |
| trained, starter visits | 61% | 68% | 64% | 22% | 10% | 59% | 72% | 53% | 71% | 60% |
| trained, visits picked on other folds | 61% | 68% | 63% | 23% | 11% | 60% | 73% | 52% | 71% | 57% |

Visits picked on the other folds: 43-47, plus 24, 34 or 36 in some folds.

**Go/no-go: not met.** The plan asked for about +25 points on held-out families in every style. We
get +7 overall: every style improves (+4 to +12), two-hop by +21 (the option loss lets the bridge
outvote the answer), direct drops 3 and pairs 4. And by the strict test even this gain depends on the
hidden sets' intermediates being among our trained words. Decision: do not package this lens yet
(Stage 3 waits); next, test whether a lens trained on broad text, read at every position, can read
words it was never trained on.

## 2026-12-27: broad-text pilot (lenses with no word labels, trained on ordinary text)

**Data.** research/make_passages.py: one paragraph from each of 600 Wikipedia articles (WikiText-2
raw, train; CC BY-SA 3.0; the 6.4 MB parquet in research/corpus/, gitignored), lightly
detokenized, cut to about 150 tokens; half as plain text, half inside the practice chat format (so
lenses also see the states at <|end_message|> and <|message_model|>). Up to 64 positions each,
38,400 in all. research/collect_text.py keeps, at those positions, the states entering visits 12, 24,
36 and 44, the state entering the final norm, and the model's top next token.

**NDIF's numbers are not fixed** (collect_text.py --check). Identical requests sent back to back
give bitwise-identical states. The same tokens sent at other times can differ: recollected with
Stage 1's exact tokens a day later, three of four questions matched bitwise and one differed by up to
11% (relative L2, worst visit); a request without the appended token matched Stage 1 for one question
in one run and differed by 6% in the next, minutes later. Appending one token after the read
position (as collect.py did, for the reply's first word) moved read-position states by 6-12% for these
four. Likely cause: bf16 rounding that depends on sequence length and server-side batching,
amplified by expert routing (a near-tie between experts flips). Consequences: the states the
leaderboard hands a lens move by up to about 10% between runs for some questions, so a lens must be
robust to that and one-question score changes are noise; training data should use the runner's exact
tokens (Stage 1's v1 states carry the appended token). This also explains the practice readouts that
differed from the official ones (63/100 identical sets).

**Collection.** 600 passages in 60 requests (about 15 s each, 11.8 MB), no failures; 845 MB. The
local output layer on the saved final states gives NDIF's top token at 100% of positions with NDIF's
bf16 rounding (98-100% in fp32: near-ties).

**Results** (research/broad_lens.py; research/runs/broad_lens_v1.txt). Ridge strength chosen on
held-out passages, never on our questions. Votes for the intermediate on all 2,512 questions, none
ever seen by these lenses (strict subset in brackets):

| | visit 12 | visit 24 | visit 36 | held-out text, top-1 agreement with target (plain lens) |
|---|---|---|---|---|
| starter | 1% | 7% (7%) | 22% (18%) | |
| map onto visit 44's state | 0% | 5% (4%) | 23% (20%) | 14% / 14% / 18% (2-6%) |
| map onto the final state (tuned lens) | 0% | 1% (1%) | 4% (3%) | 25% / 23% / 27% (1-3%) |
| per-word lens, Stage 2 (family held out) | | 31% | 41% | |

Learning curve (8,640 -> 17,280 -> 34,560 training positions): text agreement rises a few points,
questions stay flat (visit 24, map onto 44: 5 / 4 / 5%; visit 36: 20 / 20 / 23%).

**Verdict: no-go.** Lenses trained on ordinary text with no word labels do learn to translate
mid-loop states (5-10x better next-token agreement on held-out text), but that does not surface the
hidden step in our questions, and more text does not change it. The tuned-lens version is worse: it
learns to predict the model's next token, which at most read positions is a formatting token that
opens the reply; even on cloze questions, where the next token is the answer, it reads 6% at visit
36. So the hidden steps the per-word lens reads mid-loop are not stored in a form a general
translator recovers: reading them takes examples of each word as an intermediate.

**Pairs with their words covered** (research/eval_lens.py binding). The family split held out whole
binding families, so names and objects had never been trained targets. Holding out a quarter of the
pairs instead and training on everything else:

| visit | votes, starter -> lens | names | both of a pair vote right |
|---|---|---|---|
| 24 | 0% -> 15% | 0% -> 34% | 0% -> 1% |
| 36 | 0% -> 22% | 0% -> 40% | 0% -> 5% |
| 44 | 19% -> 37% | 19% -> 53% | 15% -> 22% |
| 46 | 15% -> 33% | 15% -> 52% | 12% -> 16% |

The bound entity is in the state mid-loop (named a third of the time at visits 24-36), but the lens
rarely ranks it above the other entity in the prompt; both halves of a pair right in one readout tops
out at 22%. Our pairs are only a guess at dataset E (starter 0.02 there, 14% here), so this says
nothing firm about E.

## Where this leaves the project (2026-12-27)

1. Only a per-word trained lens reads hidden steps mid-loop, and it needs each word as a training
   target; label-free lenses (in-domain ridge, broad-text ridge, tuned lens) do not. A leaderboard
   entry therefore rests on covering the likely intermediates, which the leaders presumably do.
2. The findings stand on their own as a research result: per-word lenses read mid-loop
   intermediates even for unseen subjects, not for unseen words; general translators recover none of
   it; NDIF's states drift by up to about 10% between runs. The held-out-target split is the honest
   test of any trained lens.
3. Ready when the account is admitted: a broad-coverage per-word lens (many more intermediate words,
   collected with the runner's exact tokens), packaged with weights on the Hugging Face Hub.

## 2026-12-27: Patchscopes (letting the model read its own state)

**Why.** Every lens here that read hidden steps mid-loop needed those words as training targets.
Patchscopes (Ghandeharioun et al. 2024, arXiv 2401.06102) needs no training: copy a state from one
prompt over a placeholder in another, let the rest of the model run, and read what it predicts at
the placeholder. If the model's own layers could read the hidden step out of a mid-loop state, that
would work for any word.

**A copy has to carry the whole state** (research/patchscopes.py words;
research/runs/patchscopes_words.txt). In a plain transformer the state at a position and layer is one
vector. Here each layer also reads the block states, loop passes 2 and 3 get messages from the pass
before, and pass 3 restarts from the states after the prelude. So the complete state at visit v is h
and the blocks there, the messages of the layers left in that pass, and, for a visit in pass 2, the
states pass 3 restarts from: 10 pieces at visit 24, 8 at visit 36, 2 at visit 44. Four words (France,
Japan, piano, euro) copied over the x in "pencil pencil / 1135 1135 / hello hello / x" at visits 24,
36 and 44, read at x:

- From the same prompt with the word in place of x, the copy gives back the word's own top 10
  exactly, in all 12 cases. Running the same prompt twice also gave identical readouts. One earlier
  run of this check had 6 of the 12 with the same ten tokens in a slightly different order, about the
  size of NDIF's run-to-run noise (see the broad-text pilot).
- From a list with other examples ("dog dog / 42 42 / water water / France"), the word is named first
  in 11 of 12 and is in the top 10 in all 12. Copying h alone instead: 0 of 12; it reads like a bare x.
- From the end of an ordinary sentence ("Last summer we drove all the way across France"), the word
  is named first in 4, 1 and 0 of 4 at visits 24, 36 and 44 (in the top 10: 4, 3, 0). By visit 44 the
  copy reads the sentence's next token ('.', ' and').

So with the whole state copied, the model's own layers can tell which word a state holds in the
middle of the loop.

**The test** (research/patchscopes.py questions; research/runs/patchscopes_questions.txt). 64 two-hop
and 16 direct dev questions: outside the strict and subject test splits, with bridge words that other
families also have, spread over families (seed 7). The complete state at the read position, copied at
visits 24, 36 and 44 into three reading prompts, none containing an option word of any question:

| prompt | text | the copy goes on | reads on its own |
|---|---|---|---|
| repeat | the list above | x | '\n', ' x' |
| describe | "Mount Everest: Mount Everest is the highest mountain on Earth, Albert Einstein: ..., Amazon: ..., x:" | x, read at the colon | ' x', ' The' |
| answer | "Q: How many legs does a spider have? / A: eight / ... / Q: ? / A:" | the last colon | ' What', ' How' |

The rule, set before the run: go if a prompt beats the plain lens on the two-hop questions by 10
points or more at some visit, with a shuffled control at 5% or less there. The plain lens reads the
same passes' states; the shuffled control scores each question against the readout of another
question of its family with a different bridge. 843 passes in 21 requests, no failures. The plain lens
on these states shared 95% of its top-10 tokens with the states collect.py saved.

Positive control, a sentence's last word copied in, in the top 10 (of 4) at visits 24 / 36 / 44:
repeat 4 / 3 / 0, describe 4 / 4 / 0, answer 0 / 0 / 0. So the answer prompt can't show a plain word
even when the state holds one.

**Results.** Share of questions whose top 10 votes for the bridge:

| | visit 24 | visit 36 | visit 44 |
|---|---|---|---|
| two-hop (64): plain lens | 6% | 22% | 41% |
| repeat | 0% | 3% | 8% |
| describe | 0% | 0% | 0% |
| answer | 0% | 2% | 11% |
| direct (16): plain lens | 12% | 31% | 69% |
| repeat | 6% | 19% | 31% |
| describe | 0% | 0% | 0% |
| answer | 6% | 19% | 31% |

No prompt beats the plain lens at any visit. On two-hop questions the 95% bootstrap range of the
difference is below zero at every visit (at visit 44: repeat -33 points, -45 to -20; describe -41,
-53 to -30; answer -30, -42 to -17). The shuffled control is 0-5% throughout.

**Why it fails.** At the end of a question the copy reads as the start of a reply. The most common
first tokens at visit 36, of 64: repeat '\n' 23, <|content_thinking|> 17; describe ' The' 47, ' A' 15;
answer ':' 22, '\n' 14. Looking past those doesn't rescue it (exploratory, outside the rule): counting
votes over the first ten tokens with a letter or digit, the best prompt reaches 19% at visit 44
(answer) against 42% for the plain lens, and the bridge is anywhere in the top 50 for 44% (repeat,
answer) against 95%. The bridge is in these states, since the plain lens finds it. The copy mostly
carries what the model was about to write, as with the sentences at visit 44.

**Verdict: no-go.** With the complete state, the model's own layers read which word a mid-loop state
holds, but not the hidden step at the end of a question, which is where the leaderboard reads. That
puts the model's own read-back with the other label-free methods in point 1 above. Not tried: reading
at the subject's position instead of the end (as in "Hopping Too Late", Biran et al. 2024). A
leaderboard lens can't choose where to read, so it wouldn't change an entry.
