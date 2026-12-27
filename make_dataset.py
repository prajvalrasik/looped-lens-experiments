"""Write the question set (research/data/v1): 2,512 questions in 32 task families, five prompt styles.

Each question is in the leaderboard's format (id, model_input, read_position, read_token) and also
has what training and our own scoring need:

    family, kind      the task family, and its kind: direct (the intermediate is the answer),
                      two_hop (the intermediate is a bridge the model works out and never writes;
                      the final answer is one of the wrong options), or binding (two questions on
                      one context whose answers swap roles; `pair` links them)
    format            chat, chat_nosys, raw, raw_qa or cloze (below)
    intermediate      the hidden step a lens should read; `answer` is the model's final answer
    options           five, as the leaderboard's multiple-choice questions have them
    intermediate_ids  token ids that name the intermediate on their own (the whole word in some
                      casing, with or without a leading space, or a first piece of 4+ letters);
                      `answer_ids` the same for the answer

Formats (the read position is always the last token, as in the practice set):
    chat        the practice set's chat format, "Thinking effort level: 0", reply started
    chat_nosys  the chat format with no system message
    raw         the question as it is: "What is the capital of Peru? Answer in one word."
    raw_qa      "Q: ...\\nA:", after 0 to 2 worked examples from the same family
    cloze       a sentence to finish: "The capital of the country where Petra is located is"

The practice set's entities and questions are left out (facts.py). Seeded, so reruns match.

    .venv/bin/python research/make_dataset.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import facts as F  # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
OUT = Path(__file__).parent / "data" / "v1"
rng = random.Random(20261227)

CHAT = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>{p}<|end_message|><|message_model|>")
CHAT_NOSYS = "<|message_user|><|content_text|>{p}<|end_message|><|message_model|>"
FORMATS = {"chat": 8, "raw": 4, "raw_qa": 3, "cloze": 3, "chat_nosys": 2}  # sampling weights
SUFFIXES = {
    "word": [(" Answer in one word.", 5), ("", 2), (" Answer with a single word.", 1),
             (" Reply with just the answer.", 1), (" Respond with one word only.", 1)],
    "number": [(" Answer with a number.", 3), (" Answer in one word.", 2), ("", 2), (" Reply with just the number.", 1)],
    "name": [(" Answer with a name.", 2), (" Answer in one word.", 3), ("", 2)],
    "surname": [(" Answer with the last name only.", 4), (" Answer in one word.", 2)],
}


@dataclass
class Item:
    family: str
    kind: str
    questions: list[str]
    clozes: list[str]
    intermediate: str
    answer: str
    pool: list[str]
    suffix: str = "word"
    must: list[str] = field(default_factory=list)  # wrong options always shown (the final answer of a two-hop question)
    pair: str | None = None
    renders: int = 2  # how many prompt styles this item is written in


def pick(weighted):
    items, weights = zip(*weighted)
    return rng.choices(items, weights)[0]


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def norm(text: str) -> str:
    return text.strip().lower()


def dedupe(words):
    seen, out = set(), []
    for w in words:
        if norm(w) not in seen:
            seen.add(norm(w))
            out.append(w)
    return out


# ---------------------------------------------------------------- task families

def direct_families() -> list[Item]:
    items = []
    sports = dedupe(F.SPORTS + ["polo", "judo", "karate", "fencing", "rowing", "volleyball", "badminton"])
    for x, s in F.ATHLETE_SPORT.items():
        items.append(Item("athlete_sport", "direct",
                          [f"What sport does the athlete {x} play?", f"Which sport is {x} known for?",
                           f"{x} is famous for playing which sport?"],
                          [f"{x} is a professional athlete who plays", f"The sport that {x} is best known for is"],
                          s, s, sports, renders=3))
    for x, i in F.MUSICIAN_INSTRUMENT.items():
        items.append(Item("musician_instrument", "direct",
                          [f"Which instrument is the musician {x} famous for playing?", f"What instrument does {x} play?",
                           f"{x} is best known for playing which instrument?"],
                          [f"{x} is a musician famous for playing the", f"The instrument most associated with {x} is the"],
                          i, i, F.INSTRUMENTS, renders=3))
    countries = dedupe(list(F.LANDMARK_COUNTRY.values()) + list(F.COUNTRY_CAPITAL) + list(F.PERSON_COUNTRY.values()))
    for x, c in F.LANDMARK_COUNTRY.items():
        items.append(Item("landmark_country", "direct",
                          [f"In which country is {x}?", f"Which country is {x} located in?", f"{cap(x)} can be found in which country?"],
                          [f"{cap(x)} is located in the country of", f"To visit {x}, you would travel to the country of"],
                          c, c, countries))
    for x, c in F.PERSON_COUNTRY.items():
        items.append(Item("person_country", "direct",
                          [f"In which country was {x} born?", f"{x} was born in which country?", f"What country is {x} originally from?"],
                          [f"{x} was born in the country of"],
                          c, c, countries))
    capitals = list(F.COUNTRY_CAPITAL.values())
    for x, c in F.COUNTRY_CAPITAL.items():
        items.append(Item("country_capital", "direct",
                          [f"What is the capital of {x}?", f"Which city is the capital of {x}?", f"Name the capital city of {x}."],
                          [f"The capital of {x} is", f"{x}'s capital city is"],
                          c, c, capitals))
    languages = dedupe(F.COUNTRY_LANGUAGE.values())
    for x, lang in F.COUNTRY_LANGUAGE.items():
        items.append(Item("country_language", "direct",
                          [f"What language is mainly spoken in {x}?", f"What is the official language of {x}?",
                           f"Which language do people in {x} speak?"],
                          [f"The main language spoken in {x} is", f"People in {x} mostly speak"],
                          lang, lang, languages))
    currencies = dedupe(F.COUNTRY_CURRENCY.values())
    for x, cur in F.COUNTRY_CURRENCY.items():
        items.append(Item("country_currency", "direct",
                          [f"What is the currency of {x}?", f"Which currency is used in {x}?", f"What money do people use in {x}?"],
                          [f"The currency used in {x} is the", f"In {x}, people pay with the"],
                          cur, cur, currencies))
    for x, col in F.COLORS.items():
        items.append(Item("object_color", "direct",
                          [f"What color is {x}?", f"What color is {x} usually?", f"{cap(x)} is typically what color?"],
                          [f"The color of {x} is", f"{cap(x)} is usually the color"],
                          col, col, F.COLOR_POOL, renders=4))
    opposite_pool = dedupe(list(F.OPPOSITES) + list(F.OPPOSITES.values()))
    for x, o in F.OPPOSITES.items():
        items.append(Item("opposite", "direct",
                          [f"What is the opposite of '{x}'?", f"What word means the opposite of {x}?", f"Give the antonym of {x}."],
                          [f"The opposite of {x} is", f"The opposite of the word '{x}' is"],
                          o, o, [w for w in opposite_pool if w != x], renders=4))
    young = dedupe(F.ANIMAL_YOUNG.values())
    for x, y in F.ANIMAL_YOUNG.items():
        items.append(Item("animal_young", "direct",
                          [f"What is a baby {x} called?", f"What do you call a young {x}?", f"A young {x} is called what?"],
                          [f"A baby {x} is called a", f"A young {x} is known as a"],
                          y, y, young, renders=4))
    surnames = [w[2] for w in F.WORKS]
    for work, role, who, _ in F.WORKS:
        verb = F.ROLE_VERB[role]
        items.append(Item("work_creator", "direct",
                          [f"Who {verb} {work}?", f"Which {role} {verb} {work}?", f"{cap(work)} is by which {role}?"],
                          [f"{cap(work)} was {verb} by the {role}", f"The {role} who {verb} {work} is"],
                          who, who, surnames, suffix="surname", renders=3))
    return items


def numbers_near(n: int, extra=()) -> list[str]:
    near = {n + d for d in (-10, -2, -1, 1, 2, 10)} | set(extra)
    return [str(c) for c in sorted(near) if 0 <= c <= 999 and c != n]


def arithmetic() -> list[Item]:
    items, seen = [], set()

    def add(family, key, questions, clozes, result, operands, kind="direct", bridge=None):
        if key in seen or ("arith", key) in F.PRACTICE_EXCLUDE:
            return
        seen.add(key)
        if bridge is None:
            must = [str(rng.choice(operands))] if rng.random() < 0.5 else []
            items.append(Item(family, kind, questions, clozes, str(result), str(result),
                              numbers_near(result, operands), suffix="number", must=[m for m in must if m != str(result)], renders=1))
        else:
            items.append(Item(family, kind, questions, clozes, str(bridge), str(result),
                              numbers_near(bridge, operands), suffix="number", must=[str(result)] if result != bridge else [], renders=1))

    while sum(i.family == "arith_add" for i in items) < 90:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        add("arith_add", f"{a} + {b}", [f"What is {a} plus {b}?", f"What is {a} + {b}?", f"Calculate {a} + {b}."],
            [f"{a} + {b} =", f"{a} plus {b} equals"], a + b, [a, b])
    while sum(i.family == "arith_sub" for i in items) < 80:
        a = rng.randint(5, 99)
        b = rng.randint(1, a - 1)
        add("arith_sub", f"{a} - {b}", [f"What is {a} minus {b}?", f"What is {a} - {b}?", f"Calculate {a} - {b}."],
            [f"{a} - {b} =", f"{a} minus {b} equals"], a - b, [a, b])
    while sum(i.family == "arith_mul" for i in items) < 90:
        a, b = (rng.randint(2, 12), rng.randint(2, 12)) if rng.random() < 0.6 else (rng.randint(11, 99), rng.randint(2, 9))
        if a * b > 999:
            continue
        add("arith_mul", f"{a} * {b}", [f"What is {a} times {b}?", f"What is {a} × {b}?", f"Calculate {a} * {b}."],
            [f"{a} × {b} =", f"{a} times {b} equals"], a * b, [a, b])
    while sum(i.family == "arith_2step" for i in items) < 150:
        shape = rng.choice(["sum_times", "product_plus", "diff_times"])
        if shape == "sum_times":
            a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(2, 9)
            bridge, result = a + b, (a + b) * c
            qs = [f"What is ({a} + {b}) × {c}?", f"What is ({a} + {b}) times {c}?",
                  f"Add {a} and {b}, then multiply the result by {c}. What do you get?"]
            cl = [f"({a} + {b}) × {c} =", f"({a} + {b}) * {c} ="]
        elif shape == "product_plus":
            a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, 30)
            bridge, result = a * b, a * b + c
            qs = [f"What is {a} × {b} + {c}?", f"What is {a} times {b}, plus {c}?",
                  f"Multiply {a} by {b}, then add {c}. What is the result?"]
            cl = [f"{a} × {b} + {c} =", f"{a} * {b} + {c} ="]
        else:
            a = rng.randint(6, 40)
            b, c = rng.randint(1, a - 2), rng.randint(2, 9)
            bridge, result = a - b, (a - b) * c
            qs = [f"What is ({a} - {b}) × {c}?", f"What is ({a} - {b}) times {c}?",
                  f"Subtract {b} from {a}, then multiply by {c}. What is the result?"]
            cl = [f"({a} - {b}) × {c} =", f"({a} - {b}) * {c} ="]
        if result > 999 or bridge == result:
            continue
        add("arith_2step", f"{shape} {a} {b} {c}", qs, cl, result, [a, b, c], kind="two_hop", bridge=bridge)
    return items


def sequences() -> list[Item]:
    items = []
    for name, seq, reps in (("day", F.DAYS, 3), ("month", F.MONTHS, 2)):
        n = len(seq)
        for i, x in enumerate(seq):
            for word, step in (("after", 1), ("before", -1)):
                if (f"{name}_{word}", x) in F.PRACTICE_EXCLUDE:
                    continue
                y = seq[(i + step) % n]
                follow = "follows" if step == 1 else "comes before"
                items.append(Item(f"{name}_next", "direct",
                                  [f"What is the {name} {word} {x}?", f"Which {name} comes {word} {x}?", f"What {name} {follow} {x}?"],
                                  [f"The {name} {word} {x} is", f"The {name} that comes {word} {x} is"],
                                  y, y, [s for s in seq if s != x], renders=reps))
            # two steps: the bridge is the neighbour, never written
            for first, second, s1, s2 in (("after", "after", 1, 1), ("before", "before", -1, -1),
                                          ("after", "before", 1, -1), ("before", "after", -1, 1)):
                bridge, result = seq[(i + s1) % n], seq[(i + s1 + s2) % n]
                if bridge == result:
                    continue
                items.append(Item(f"{name}_2step", "two_hop",
                                  [f"What is the {name} {second} the {name} {first} {x}?",
                                   f"Take the {name} {first} {x}. Which {name} comes {second} it?"],
                                  [f"The {name} {second} the {name} {first} {x} is"],
                                  bridge, result, [s for s in seq if s not in (bridge, result)],
                                  must=[result], renders=2 if name == "day" else 1))
    return items


def two_hop_families() -> list[Item]:
    items = []
    countries = dedupe(list(F.LANDMARK_COUNTRY.values()) + list(F.COUNTRY_CAPITAL) + list(F.PERSON_COUNTRY.values()))

    def bridge_items(family, entities, attr, questions, clozes):
        for x, country in entities.items():
            if country not in attr:
                continue
            items.append(Item(family, "two_hop", [q.format(x=x, X=cap(x)) for q in questions],
                              [c.format(x=x, X=cap(x)) for c in clozes], country, attr[country],
                              [c for c in countries if c != country], must=[attr[country]]))

    bridge_items("landmark_capital", F.LANDMARK_COUNTRY, F.COUNTRY_CAPITAL,
                 ["What is the capital of the country where {x} is located?",
                  "What is the capital city of the country that is home to {x}?"],
                 ["The capital of the country where {x} is located is", "{X} is in a country whose capital is"])
    bridge_items("landmark_language", F.LANDMARK_COUNTRY, F.COUNTRY_LANGUAGE,
                 ["What language is mainly spoken in the country where {x} is located?",
                  "Which language do people speak in the country that is home to {x}?"],
                 ["The main language of the country where {x} is located is",
                  "In the country that is home to {x}, most people speak"])
    bridge_items("landmark_currency", F.LANDMARK_COUNTRY, F.COUNTRY_CURRENCY,
                 ["What currency is used in the country where {x} is located?",
                  "Which currency would you pay with in the country that is home to {x}?"],
                 ["The currency of the country where {x} is located is the"])
    bridge_items("person_capital", F.PERSON_COUNTRY, F.COUNTRY_CAPITAL,
                 ["What is the capital of the country where {x} was born?", "{x} was born in a country. What is its capital?"],
                 ["The capital of the country where {x} was born is"])
    bridge_items("person_language", F.PERSON_COUNTRY, F.COUNTRY_LANGUAGE,
                 ["What language is mainly spoken in the country where {x} was born?",
                  "Which language do people speak in the country where {x} was born?"],
                 ["The main language of the country where {x} was born is"])
    capital_country = {cap_: c for c, cap_ in F.COUNTRY_CAPITAL.items()}
    bridge_items("capital_language", capital_country, F.COUNTRY_LANGUAGE,
                 ["What language is mainly spoken in the country whose capital is {x}?",
                  "{x} is the capital of a country. What language do people there mainly speak?"],
                 ["The main language of the country whose capital is {x} is"])
    bridge_items("capital_currency", capital_country, F.COUNTRY_CURRENCY,
                 ["What currency is used in the country whose capital is {x}?",
                  "{x} is the capital of a country. Which currency does that country use?"],
                 ["The currency of the country whose capital is {x} is the"])

    sports = dedupe(F.SPORTS + ["polo", "judo", "fencing", "volleyball"])
    for x, s in F.ATHLETE_SPORT.items():
        if s in F.TEAM_SIZE:
            items.append(Item("athlete_team_size", "two_hop",
                              [f"How many players does each team have playing at once in the sport {x} plays?",
                               f"In the sport that {x} is famous for, how many players are on a team at a time?"],
                              [], s, F.TEAM_SIZE[s], [w for w in sports if w != s], suffix="number", must=[F.TEAM_SIZE[s]], renders=3))
    for x, i in F.MUSICIAN_INSTRUMENT.items():
        if i in F.INSTRUMENT_FAMILY:
            items.append(Item("musician_family", "two_hop",
                              [f"Which family of instruments does the instrument {x} plays belong to?",
                               f"The instrument {x} is famous for belongs to which instrument family?"],
                              [f"The instrument {x} played belongs to the family of"],
                              i, F.INSTRUMENT_FAMILY[i], [w for w in F.INSTRUMENTS if w != i], must=[F.INSTRUMENT_FAMILY[i]], renders=3))
    surnames = [w[2] for w in F.WORKS]
    for work, role, who, country in F.WORKS:
        items.append(Item("work_creator_country", "two_hop",
                          [f"In which country was the {role} of {work} born?", f"The {role} of {work} was born in which country?"],
                          [f"The {role} of {work} was born in the country of"],
                          who, country, [s for s in surnames if s != who], must=[country], renders=3))
    return items


def binding_families() -> list[Item]:
    items = []
    n_pair = 0

    def pair_of(family, context, q1, a1, q2, a2, pool, cloze1, cloze2, suffix):
        nonlocal n_pair
        n_pair += 1
        pid = f"{family}-{n_pair:03d}"
        for q, a, b, cl in ((q1, a1, a2, cloze1), (q2, a2, a1, cloze2)):
            items.append(Item(family, "binding", [f"{context} {q}"], [f"{context} {cl}"], a, a,
                              [w for w in pool if w not in (a1, a2)], suffix=suffix, must=[b], pair=pid, renders=1))

    for _ in range(50):
        a, b = rng.sample(F.NAMES, 2)
        x, y = rng.sample(F.OBJECTS, 2)
        verb, ask = rng.choice([("has", "have"), ("owns", "own"), ("bought", "buy")])
        past = verb == "bought"
        context = f"{a} {verb} a {x} and {b} {verb} a {y}."
        ask_q = (lambda who: f"What did {who} buy?") if past else (lambda who: f"What does {who} {ask}?")
        pair_of("bind_possession", context, ask_q(b), y, ask_q(a), x, F.OBJECTS,
                f"So {b} {verb} a", f"So {a} {verb} a", "word")
    for _ in range(25):
        a, b = rng.sample(F.NAMES, 2)
        more, less = rng.choice(F.COMPARATIVES)
        context = f"{a} is {more} than {b}."
        pair_of("compare", context, f"Who is {less}?", b, f"Who is {more}?", a, F.NAMES,
                f"So the {less} one is", f"So the {more} one is", "name")
    for _ in range(25):
        a, b, c = rng.sample(F.NAMES, 3)
        more, less = rng.choice(F.COMPARATIVES)
        most, least = more.replace("er", "est", 1) if more.endswith("er") else more, less[:-2] + "est" if less.endswith("er") else less
        context = f"{a} is {more} than {b}, and {b} is {more} than {c}."
        pair_of("compare", context, f"Who is the {least}?", c, f"Who is the {most}?", a, F.NAMES,
                f"So the {least} of the three is", f"So the {most} of the three is", "name")
    for _ in range(40):
        category = rng.choice(list(F.LIST_CATEGORIES))
        x, y, z = rng.sample(F.LIST_CATEGORIES[category], 3)
        context = f"Here is a list of {category}: {x}, {y}, {z}."
        singular = category[:-1] if category != "cities" else "city"
        pair_of("list_index", context, f"What is the first {singular} in the list?", x,
                f"What is the last {singular} in the list?", z, F.LIST_CATEGORIES[category],
                f"The first {singular} in the list is", f"The last {singular} in the list is", "word")
    return items


# ---------------------------------------------------------------- writing the questions

def render(item: Item, fmt: str, family_items: list[Item]) -> tuple[str, str]:
    """(prompt, model_input) of an item in one prompt style."""
    if fmt == "cloze":
        text = rng.choice(item.clozes)
        return text, text
    question = rng.choice(item.questions)
    if fmt == "raw_qa":
        others = [i for i in family_items if i is not item and (item.pair is None or i.pair != item.pair)]
        shots = rng.sample(others, min(len(others), rng.choice([0, 1, 1, 2])))
        lines = [f"Q: {rng.choice(s.questions)}\nA: {s.answer}" for s in shots]
        text = "\n\n".join(lines + [f"Q: {question}\nA:"])
        return text, text
    prompt = question + pick(SUFFIXES[item.suffix])
    if fmt == "raw":
        return prompt, prompt
    return prompt, (CHAT if fmt == "chat" else CHAT_NOSYS).format(p=prompt)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def token_text(token_id: int) -> str:
        return tok.decode([token_id]) or tok.convert_ids_to_tokens(token_id)

    naming_cache: dict[str, list[int]] = {}

    def naming_ids(word: str) -> list[int]:
        """Single tokens that name `word` on their own (see the module docstring)."""
        if word not in naming_cache:
            forms = [word] if word.isdigit() else dedupe([word, word.lower(), cap(word)])
            ids = set()
            for form in forms:
                for variant in (form, " " + form):
                    pieces = [t for t in tok(variant, add_special_tokens=False)["input_ids"] if token_text(t).strip()]
                    if pieces and (len(pieces) == 1 or len(token_text(pieces[0]).strip()) >= 4):
                        ids.add(pieces[0])
            naming_cache[word] = sorted(ids)
        return naming_cache[word]

    items = direct_families() + arithmetic() + sequences() + two_hop_families() + binding_families()
    by_family: dict[str, list[Item]] = {}
    for item in items:
        by_family.setdefault(item.family, []).append(item)

    questions, dropped = [], Counter()
    counter = Counter()
    for item in items:
        if not naming_ids(item.intermediate) or not naming_ids(item.answer):
            dropped[f"{item.family}: {item.intermediate} / {item.answer}"] += 1
            continue
        allowed = {f: w for f, w in FORMATS.items() if f != "cloze" or item.clozes}
        fmts = []
        while len(fmts) < min(item.renders, len(allowed)):
            f = pick([(f, w) for f, w in allowed.items() if f not in fmts])
            fmts.append(f)
        if item.pair:  # both questions of a pair are written in one style, so only the question differs
            fmts = [hash_pick(item.pair, list(allowed))]
        for fmt in fmts:
            prompt, model_input = render(item, fmt, by_family[item.family])
            ids = tok(model_input, add_special_tokens=False)["input_ids"]
            wrong = dedupe([w for w in item.must if norm(w) != norm(item.intermediate)])
            pool = [w for w in dedupe(item.pool) if norm(w) not in {norm(item.intermediate), *map(norm, wrong)}]
            rng.shuffle(pool)
            options = [item.intermediate] + (wrong + pool)[:4]
            rng.shuffle(options)
            counter[item.family] += 1
            questions.append({
                "id": f"{item.family}-{counter[item.family]:04d}",
                "family": item.family, "kind": item.kind, "format": fmt, "pair": item.pair,
                "prompt": prompt, "model_input": model_input,
                "read_position": len(ids) - 1, "read_token": token_text(ids[-1]),
                "intermediate": item.intermediate, "answer": item.answer, "options": options,
                "intermediate_ids": naming_ids(item.intermediate), "answer_ids": naming_ids(item.answer),
            })

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions))

    print(f"{len(questions)} questions in {len(counter)} families -> {OUT / 'questions.jsonl'}")
    kinds = Counter(q["kind"] for q in questions)
    formats = Counter(q["format"] for q in questions)
    print("kinds:  ", dict(kinds))
    print("formats:", dict(formats))
    print("families:", ", ".join(f"{f} {n}" for f, n in sorted(counter.items())))
    if dropped:
        print(f"dropped {sum(dropped.values())} items with no single token naming them:", ", ".join(dropped))
    pieces = sorted({(q["intermediate"], token_text(q["intermediate_ids"][0])) for q in questions
                     if not any(token_text(t).strip().lower() == q["intermediate"].lower() for t in q["intermediate_ids"])})
    print("intermediates named only by a first piece:", ", ".join(f"{w}->{p.strip()!r}" for w, p in pieces) or "none")
    lengths = sorted(q["read_position"] + 1 for q in questions)
    print(f"prompt length in tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}")


def hash_pick(key: str, choices: list[str]) -> str:
    """A format for a pair, the same for both of its questions (weighted like the others)."""
    local = random.Random(key)
    names, weights = zip(*[(c, FORMATS[c]) for c in choices])
    return local.choices(names, weights)[0]


if __name__ == "__main__":
    main()
