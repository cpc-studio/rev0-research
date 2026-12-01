"""Far out of distribution probes for the fork model. Prints predicted K and every head's answer."""
import json

from infer import fork_generate, load

# (category, tasks as list, or a raw prompt string that bypasses the numbered template)
CASES = [
    ("more heads than trained (6)", ["What is 3 * 3?", "What is the capital of Peru?", "Reverse the word 'lead'.",
                                     "How many meters in 2 km?", "Sort ascending: 4 1 3", "What is 5 + 7?"]),
    ("more heads than trained (8)", [f"What is {i} * 2?" for i in range(11, 19)]),
    ("single task (K=1 never trained)", ["What is the capital of Japan?"]),
    ("unseen capitals", ["What is the capital of Mongolia?", "What is the capital of Iceland?", "What is the capital of Bolivia?"]),
    ("big numbers", ["What is 1234 * 56?", "How many meters in 7500 km?", "Sort ascending: 900 12 455 3 78 61"]),
    ("unseen words", ["Reverse the word 'transformer'.", "Reverse the word 'Chady'.", "Reverse the word 'antidisestablishment'."]),
    ("new task families", ["Translate 'cat' to French.", "What is the opposite of 'hot'?", "How many letters in 'banana'?", "Uppercase the word 'fork'."]),
    ("open ended", ["Name a fruit.", "Write a haiku about rain.", "Why is the sky blue?"]),
    ("other language", ["Quelle est la capitale de l'Italie ?", "Combien font 6 * 7 ?"]),
    ("free text prompt", "Hey, quick ones: what's 9 * 9, what's the capital of Kenya, and can you reverse 'loop'?\n"),
    ("bulleted prompt", "Do these:\n- What is 8 * 8?\n- What is the capital of Egypt?\n"),
    ("dependent tasks", ["What is 6 * 7?", "Add 10 to the previous answer.", "Reverse the digits of answer 1."]),
]


def main():
    tok, model = load()
    out = []
    for cat, tasks in CASES:
        raw = isinstance(tasks, str)
        answers, _ = fork_generate(model, tok, [] if raw else tasks, max_new=32, text=tasks if raw else None)
        n = "?" if raw else len(tasks)
        print(f"\n## {cat}: asked {n}, spawned {len(answers)}")
        for i, a in enumerate(answers):
            q = "" if raw or i >= len(tasks) else tasks[i]
            print(f"  h{i + 1}: {a!r}   <- {q}")
        out.append({"category": cat, "tasks": tasks, "answers": answers})
    json.dump(out, open("ood.json", "w"), indent=2)


if __name__ == "__main__":
    main()
