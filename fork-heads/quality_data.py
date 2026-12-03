"""QuALITY training rows: a story (cut to 500 to 1500 tokens) shared by 2 to 5 of its multiple choice questions.
Uses the train split only; validate_shared.py tests on the validation split. Writes data/quality_train.jsonl."""

import json
import random
from collections import defaultdict

from datasets import load_dataset

from infer import load_tokenizer

LETTERS = "ABCD"


def main():
    tok = load_tokenizer()
    rng = random.Random(3)
    by = defaultdict(list)
    for r in load_dataset("emozilla/quality")["train"]:
        by[r["article"]].append(r)
    out = []
    for art, qs in by.items():
        ids = tok(art).input_ids
        rng.shuffle(qs)
        i = 0
        while i < len(qs):
            k = rng.randint(2, 5)
            chunk = qs[i : i + k]
            i += k
            if len(chunk) < 2:
                continue
            story = tok.decode(ids[: rng.choice([500, 1000, 1500])])
            tasks = [
                f"{q['question']} " + " ".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(q["options"])) for q in chunk
            ]
            gold = [LETTERS[int(q["answer"])] for q in chunk]
            out.append({"context": f"Read this story:\n{story}\n\n", "tasks": tasks, "answers": gold, "gold": gold})
    rng.shuffle(out)
    with open("data/quality_train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    print(len(by), "stories", len(out), "prompts", sum(len(r["tasks"]) for r in out), "questions")


if __name__ == "__main__":
    main()
