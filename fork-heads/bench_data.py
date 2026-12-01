"""Multi question prompts from two public benchmarks: GSM8K (grade school math, worked answer) and ARC-Easy (science
multiple choice). Each prompt bundles 2 to 5 questions from one benchmark, so a score is still a plain per question
GSM8K or ARC-Easy accuracy. Writes data/bench_{train,test}_{gsm8k,arc}.jsonl."""
import json
import random
import re

from datasets import load_dataset


def gsm8k(row) -> tuple[str, str, str]:
    """Answer is the worked solution on one line (calculator tags removed), ending 'The answer is N.'"""
    work, final = row["answer"].split("####")
    work = re.sub(r"<<[^>]*>>", "", work).replace("\n", " ").strip()
    final = final.strip().replace(",", "")
    return row["question"].replace("\n", " "), f"{work} The answer is {final}.", final


def arc(row) -> tuple[str, str, str]:
    opts = " ".join(f"({l}) {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"]))
    return f"{row['question']} {opts}".replace("\n", " "), row["answerKey"], row["answerKey"]


def bundles(items: list[tuple], rng: random.Random, passes: int) -> list[dict]:
    """Every question lands in `passes` prompts (once per pass), K drawn from 2..5."""
    out = []
    for _ in range(passes):
        order = rng.sample(items, len(items))
        i = 0
        while i < len(order):
            k = rng.randint(2, 5)
            chunk = order[i:i + k]
            i += k
            if len(chunk) < 2:
                continue
            out.append({"tasks": [c[0] for c in chunk], "answers": [c[1] for c in chunk], "gold": [c[2] for c in chunk]})
    return out


def main():
    g = load_dataset("openai/gsm8k", "main")
    a = load_dataset("allenai/ai2_arc", "ARC-Easy")
    rng = random.Random(7)
    sets = {
        "train_gsm8k": bundles([gsm8k(r) for r in g["train"]], rng, 2),
        "train_arc": bundles([arc(r) for r in a["train"]] + [arc(r) for r in a["validation"]], rng, 3),
        "test_gsm8k": bundles([gsm8k(r) for r in g["test"]], rng, 1),
        "test_arc": bundles([arc(r) for r in a["test"]], rng, 1),
    }
    for name, rows in sets.items():
        with open(f"data/bench_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(name, len(rows), "prompts", sum(len(r["tasks"]) for r in rows), "questions")


if __name__ == "__main__":
    main()
