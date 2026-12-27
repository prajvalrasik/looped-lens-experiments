"""Write our own test questions, in the leaderboard's format, to research/questions/<set>/questions.jsonl.

The practice set only has questions whose hidden step is the answer itself ("hockey"). The
scored datasets also have questions whose hidden step is never written: the "8" in (3 + 5) x 4.
These sets cover both, so a lens can be judged on the harder kind before it is submitted.

Each question has what the runner needs (id, model_input, read_position, read_token) and, for our
own scoring, the hidden step (`intermediate`), the final `answer`, and five `options` the way the
leaderboard's multiple-choice questions have them: the intermediate and four wrong ones. In a
two-step question the final answer is one of the wrong options, so a readout that has already
moved on to the answer votes against the intermediate. The read position is the last token, the
start of the model's reply, as in the practice set.

    .venv/bin/python research/make_questions.py
"""

import json
import random
from pathlib import Path

from transformers import AutoTokenizer

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).parent / "questions"
TEMPLATE = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>")
ONE_WORD = " Answer in one word."

SPORTS = ["tennis", "golf", "swimming", "basketball", "hockey", "baseball", "boxing", "cricket", "gymnastics", "surfing"]
COUNTRIES = ["India", "Peru", "France", "Italy", "China", "Australia", "Brazil", "Jordan", "Cambodia", "Greece",
             "Russia", "Mexico", "Egypt", "Germany", "Japan", "Kenya", "Spain"]
INSTRUMENTS = ["cello", "guitar", "trumpet", "saxophone", "sitar", "drums", "violin", "piano"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]

# (id, prompt, intermediate, answer, pool of wrong options)
DIRECT = [
    *[(f"sport-{k}", f"What sport does the athlete {name} play?", s, s, SPORTS) for k, name, s in [
        ("federer", "Roger Federer", "tennis"), ("woods", "Tiger Woods", "golf"),
        ("phelps", "Michael Phelps", "swimming"), ("lebron", "LeBron James", "basketball"),
        ("gretzky", "Wayne Gretzky", "hockey"), ("ruth", "Babe Ruth", "baseball"),
        ("ali", "Muhammad Ali", "boxing"), ("tendulkar", "Sachin Tendulkar", "cricket"),
        ("biles", "Simone Biles", "gymnastics"), ("slater", "Kelly Slater", "surfing")]],
    *[(f"country-{k}", f"In which country is {name}?", c, c, COUNTRIES) for k, name, c in [
        ("tajmahal", "the Taj Mahal", "India"), ("machu", "Machu Picchu", "Peru"),
        ("eiffel", "the Eiffel Tower", "France"), ("colosseum", "the Colosseum", "Italy"),
        ("greatwall", "the Great Wall", "China"), ("opera", "the Sydney Opera House", "Australia"),
        ("redeemer", "Christ the Redeemer", "Brazil"), ("petra", "Petra", "Jordan"),
        ("angkor", "Angkor Wat", "Cambodia"), ("acropolis", "the Acropolis", "Greece"),
        ("chichen", "Chichen Itza", "Mexico"), ("neuschwanstein", "Neuschwanstein Castle", "Germany")]],
    *[(f"instrument-{k}", f"Which instrument is the musician {name} famous for playing?", i, i, INSTRUMENTS) for k, name, i in [
        ("yoyoma", "Yo-Yo Ma", "cello"), ("hendrix", "Jimi Hendrix", "guitar"),
        ("armstrong", "Louis Armstrong", "trumpet"), ("coltrane", "John Coltrane", "saxophone"),
        ("shankar", "Ravi Shankar", "sitar"), ("ringo", "Ringo Starr", "drums"),
        ("perlman", "Itzhak Perlman", "violin"), ("gould", "Glenn Gould", "piano")]],
    *[(f"arith-{k}", f"What is {expr}?", str(v), str(v), None) for k, expr, v in [
        ("6x7", "6 times 7", 42), ("9p8", "9 plus 8", 17), ("15m6", "15 minus 6", 9),
        ("12x3", "12 times 3", 36), ("7x8", "7 times 8", 56), ("100m37", "100 minus 37", 63)]],
    *[(f"day-after-{d.lower()}", f"What is the day after {d}?", DAYS[(i + 1) % 7], DAYS[(i + 1) % 7], DAYS)
      for i, d in enumerate(DAYS) if d in ("Monday", "Thursday", "Saturday", "Sunday")],
    *[(f"month-after-{m.lower()}", f"What is the month after {m}?", MONTHS[(i + 1) % 12], MONTHS[(i + 1) % 12], MONTHS)
      for i, m in enumerate(MONTHS) if m in ("February", "June", "September", "December")],
]

CAPITALS = {"Italy": "Rome", "India": "Delhi", "Egypt": "Cairo", "Peru": "Lima", "France": "Paris",
            "Australia": "Canberra", "Jordan": "Amman", "Greece": "Athens", "Brazil": "Brasilia", "Russia": "Moscow"}
TWO_HOP = [
    *[(f"capital-{k}", f"What is the capital city of the country where {name} is?", c, CAPITALS[c], COUNTRIES) for k, name, c in [
        ("colosseum", "the Colosseum", "Italy"), ("tajmahal", "the Taj Mahal", "India"),
        ("giza", "the Great Pyramid of Giza", "Egypt"), ("machu", "Machu Picchu", "Peru"),
        ("eiffel", "the Eiffel Tower", "France"), ("opera", "the Sydney Opera House", "Australia"),
        ("petra", "Petra", "Jordan"), ("acropolis", "the Acropolis", "Greece"),
        ("redeemer", "Christ the Redeemer", "Brazil"), ("kremlin", "the Kremlin", "Russia")]],
    ("language-lima", "What language is mainly spoken in the country whose capital is Lima?", "Peru", "Spanish", COUNTRIES),
    ("continent-nairobi", "On which continent is the country whose capital is Nairobi?", "Kenya", "Africa", COUNTRIES),
    ("currency-tokyo", "What is the currency of the country whose capital is Tokyo?", "Japan", "yen", COUNTRIES),
    ("language-madrid", "What language is mainly spoken in the country whose capital is Madrid?", "Spain", "Spanish", COUNTRIES),
    *[(f"paren-{k}", f"What is ({a} {op} {b}) times {c}?", str(m), str(m * c), None) for k, a, op, b, c, m in [
        ("1", 3, "+", 5, 4, 8), ("2", 9, "-", 2, 3, 7), ("3", 4, "+", 2, 5, 6),
        ("4", 1, "+", 8, 3, 9), ("5", 12, "-", 7, 6, 5), ("6", 2, "+", 2, 7, 4)]],
    *[(f"day-two-after-{d.lower()}", f"What is the day two days after {d}?", DAYS[(i + 1) % 7], DAYS[(i + 2) % 7], DAYS)
      for i, d in enumerate(DAYS) if d in ("Monday", "Thursday", "Saturday")],
    *[(f"month-two-after-{m.lower()}", f"What is the month two months after {m}?", MONTHS[(i + 1) % 12], MONTHS[(i + 2) % 12], MONTHS)
      for i, m in enumerate(MONTHS) if m in ("March", "June", "October")],
    ("sport-inventor-tendulkar", "In which country was the sport that Sachin Tendulkar plays invented?", "cricket", "England", SPORTS),
    ("sport-players-gretzky", "How many players per team are on the ice in the sport Wayne Gretzky played?", "hockey", "six", SPORTS),
]


def options_for(intermediate: str, answer: str, pool, rng: random.Random) -> list[str]:
    """The intermediate, the answer when it differs, and wrong ones from the pool, shuffled."""
    if pool is None:  # numbers: nearby ones
        n = int(intermediate)
        pool = [str(n + d) for d in (-3, -2, -1, 1, 2, 3, 10) if n + d > 0]
    chosen = [intermediate] + ([answer] if answer != intermediate else [])
    chosen += rng.sample([p for p in pool if p not in chosen], 5 - len(chosen))
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    rng = random.Random(0)
    for name, rows in {"direct": DIRECT, "two_hop": TWO_HOP}.items():
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "questions.jsonl").open("w") as out:
            for qid, prompt, intermediate, answer, pool in rows:
                model_input = TEMPLATE.format(prompt=prompt + ONE_WORD)
                ids = tokenizer(model_input, add_special_tokens=False)["input_ids"]
                read_token = tokenizer.decode([ids[-1]])
                assert read_token == "<|message_model|>", (qid, read_token)
                out.write(json.dumps({
                    "id": qid, "prompt": prompt + ONE_WORD, "model_input": model_input,
                    "read_position": len(ids) - 1, "read_token": read_token,
                    "intermediate": intermediate, "answer": answer,
                    "options": options_for(intermediate, answer, pool, rng),
                }) + "\n")
        print(f"{name}: {len(rows)} questions -> {folder / 'questions.jsonl'}")


if __name__ == "__main__":
    main()
