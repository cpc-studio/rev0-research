"""Synthetic multi part prompts: 2 to 5 sub tasks from 5 families, exact answers."""

import json
import random
from pathlib import Path

CAPITALS = {
    "France": "Paris",
    "Peru": "Lima",
    "Japan": "Tokyo",
    "Kenya": "Nairobi",
    "Canada": "Ottawa",
    "Egypt": "Cairo",
    "Spain": "Madrid",
    "Chile": "Santiago",
    "Norway": "Oslo",
    "Italy": "Rome",
    "Greece": "Athens",
    "Poland": "Warsaw",
    "Cuba": "Havana",
    "Iran": "Tehran",
    "Ghana": "Accra",
    "Austria": "Vienna",
    "Portugal": "Lisbon",
    "Sweden": "Stockholm",
    "Russia": "Moscow",
    "Germany": "Berlin",
    "Ireland": "Dublin",
    "Mexico": "Mexico City",
    "China": "Beijing",
    "India": "New Delhi",
    "Thailand": "Bangkok",
    "Turkey": "Ankara",
    "Brazil": "Brasilia",
    "Argentina": "Buenos Aires",
    "Finland": "Helsinki",
    "Denmark": "Copenhagen",
    "Hungary": "Budapest",
    "Lebanon": "Beirut",
    "Morocco": "Rabat",
    "Vietnam": "Hanoi",
    "Colombia": "Bogota",
    "Australia": "Canberra",
    "Belgium": "Brussels",
    "Nigeria": "Abuja",
    "Senegal": "Dakar",
    "Nepal": "Kathmandu",
}
WORDS = [
    "kanban",
    "trunk",
    "head",
    "qwen",
    "parallel",
    "latent",
    "token",
    "agent",
    "lead",
    "batch",
    "cache",
    "fork",
    "spawn",
    "model",
    "prompt",
    "train",
    "loop",
    "lora",
    "query",
    "vector",
]


def task(rng: random.Random) -> tuple[str, str]:
    kind = rng.randrange(5)
    if kind == 0:
        a, b = rng.randint(2, 99), rng.randint(2, 9)
        return (
            (f"What is {a} * {b}?", str(a * b)) if rng.random() < 0.5 else (f"What is {a} + {b * 7}?", str(a + b * 7))
        )
    if kind == 1:
        c = rng.choice(list(CAPITALS))
        return f"What is the capital of {c}?", CAPITALS[c]
    if kind == 2:
        w = rng.choice(WORDS)
        return f"Reverse the word '{w}'.", w[::-1]
    if kind == 3:
        k = rng.randint(1, 99)
        return (
            (f"How many meters in {k} km?", str(k * 1000))
            if rng.random() < 0.5
            else (f"How many minutes in {k} hours?", str(k * 60))
        )
    xs = rng.sample(range(1, 50), rng.randint(3, 4))
    return f"Sort ascending: {' '.join(map(str, xs))}", " ".join(map(str, sorted(xs)))


def example(rng: random.Random) -> dict:
    qs, ans = zip(*(task(rng) for _ in range(rng.randint(2, 5))))
    return {"tasks": list(qs), "answers": list(ans)}


def dep_example(rng: random.Random) -> dict:
    """2 to 4 independent tasks plus 1 or 2 tasks that need an earlier head's numeric answer (solved by Reduce)."""
    while True:
        ex = example(rng)
        k = rng.randint(2, 4)
        ex["tasks"], ex["answers"] = ex["tasks"][:k], ex["answers"][:k]
        nums = [i for i, a in enumerate(ex["answers"]) if a.isdigit()]
        if nums:
            break
    ex["deps"] = [None] * len(ex["tasks"])
    for _ in range(rng.randint(1, min(2, 5 - len(ex["tasks"])))):
        j = rng.choice(nums)
        pos = rng.randint(j + 1, len(ex["tasks"]))
        v = int(ex["answers"][j])
        q, a = (
            (f"Add {(n := rng.randint(1, 99))} to answer {j + 1}.", str(v + n))
            if rng.random() < 0.5
            else (f"Double answer {j + 1}.", str(2 * v))
        )
        # inserting shifts later lines: renumber references that point at or after pos
        for i, d in enumerate(ex["deps"]):
            if d is not None and d >= pos:
                ex["deps"][i] = d + 1
                ex["tasks"][i] = ex["tasks"][i].replace(f"answer {d + 1}.", f"answer {d + 2}.")
        nums = [n_ + (n_ >= pos) for n_ in nums]
        ex["tasks"].insert(pos, q)
        ex["answers"].insert(pos, a)
        ex["deps"].insert(pos, j)
    return ex


def long_task(rng: random.Random) -> tuple[str, str]:
    """Long answers (5 to 15 numbers or words), so heads finish at very different times."""
    kind = rng.randrange(3)
    if kind == 0:
        m, n = rng.randint(2, 12), rng.randint(5, 12)
        return f"List the first {n} multiples of {m}.", " ".join(str(m * i) for i in range(1, n + 1))
    if kind == 1:
        a = rng.randint(1, 80)
        b = a + rng.randint(4, 14)
        return f"Count from {a} to {b}.", " ".join(map(str, range(a, b + 1)))
    w, n = rng.choice(WORDS), rng.randint(3, 8)
    return f"Repeat the word '{w}' {n} times.", " ".join([w] * n)


def hard_example(rng: random.Random) -> dict:
    """Uneven prompts: 1 or 2 long tasks mixed with short ones, 2 to 5 tasks in all."""
    k = rng.randint(2, 5)
    long_n = rng.randint(1, min(2, k))
    items = [long_task(rng) for _ in range(long_n)] + [task(rng) for _ in range(k - long_n)]
    rng.shuffle(items)
    qs, ans = zip(*items)
    return {"tasks": list(qs), "answers": list(ans)}


def main():
    Path("data").mkdir(exist_ok=True)
    for name, n, seed, fn in [
        ("train", 20000, 0, example),
        ("test", 500, 1, example),
        ("train_dep", 8000, 2, dep_example),
        ("test_dep", 300, 3, dep_example),
        ("train_hard", 8000, 4, hard_example),
        ("test_hard", 300, 5, hard_example),
    ]:
        rng = random.Random(seed)
        with open(f"data/{name}.jsonl", "w") as f:
            for _ in range(n):
                f.write(json.dumps(fn(rng)) + "\n")
    print("wrote data/{train,test,train_dep,test_dep,train_hard,test_hard}.jsonl")


if __name__ == "__main__":
    main()
