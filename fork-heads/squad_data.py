"""SQuAD shared context rows: 2 to 5 questions from 2 adjacent paragraphs of one Wikipedia article, inside a context of
neighbouring paragraphs from the same article (about N tokens). Train split for training, validation split for the test.
Writes data/squad_train.jsonl (context fixed at 500 to 1500 tokens) and data/squad_test.jsonl (paragraphs kept, so the
test can rebuild the context at any length)."""

import json
import random
from collections import defaultdict

from datasets import load_dataset

from infer import load_tokenizer


def articles(split):
    by = defaultdict(lambda: defaultdict(list))
    for r in load_dataset("rajpurkar/squad")[split]:
        by[r["title"]][r["context"]].append(r)
    return {t: list(ps.items()) for t, ps in by.items()}


def pick(paras, rng, k):
    i = rng.randrange(len(paras) - 1)
    qs = [(i + j, q) for j in (0, 1) for q in paras[i + j][1]]
    return i, rng.sample(qs, min(k, len(qs)))


def context(tok, paras, i, n):
    """Paragraphs i and i+1, then neighbours added outward until about n tokens, in article order."""
    keep, lo, hi = {i, i + 1}, i - 1, i + 2
    size = lambda: sum(len(tok(paras[j][0]).input_ids) for j in keep)
    while size() < n and (lo >= 0 or hi < len(paras)):
        for j in (hi, lo):
            if 0 <= j < len(paras) and size() < n:
                keep.add(j)
        lo, hi = lo - 1, hi + 1
    return "\n\n".join(paras[j][0] for j in sorted(keep))


def main():
    tok = load_tokenizer()
    rng = random.Random(5)
    train = []
    for paras in articles("train").values():
        for _ in range(3):
            if len(paras) < 3:
                continue
            i, qs = pick(paras, rng, rng.randint(2, 5))
            ctx = context(tok, paras, i, rng.choice([500, 1000, 1500]))
            ans = [q["answers"]["text"][0] for _, q in qs]
            train.append(
                {
                    "context": f"Read this text:\n{ctx}\n\n",
                    "tasks": [q["question"] for _, q in qs],
                    "answers": ans,
                    "gold": ans,
                    "head_q": True,
                }
            )
    rng.shuffle(train)
    test = []
    for title, paras in list(articles("validation").items())[:30]:
        i, qs = pick(paras, rng, 5)
        test.append(
            {
                "title": title,
                "paras": [p for p, _ in paras],
                "i": i,
                "tasks": [q["question"] for _, q in qs],
                "gold": [q["answers"]["text"] for _, q in qs],
            }
        )
    for name, rows in (("train", train), ("test", test)):
        with open(f"data/squad_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(name, len(rows), "prompts", sum(len(r["tasks"]) for r in rows), "questions")


if __name__ == "__main__":
    main()
