"""Small validation: does forking pay off when several questions share one long text?

QuALITY (long stories, several multiple choice questions per story), a handful of stories.
For each story truncated to N tokens, the same questions are answered three ways with our trained model:
  fork          story + all questions read once, one head per question decodes off that single cache
  independent   one call per question, each call rereads the whole story (what subagents do), batched
  single        story + all questions read once, one stream answers them in turn
Reports accuracy, tokens read (prefill), KV cache memory and wall clock per story, at each context length.
Usage: uv run validate_shared.py [--stories 20] [--ctx 500,1000,2000,4000]
"""

import argparse
import time
from collections import defaultdict

import torch
from datasets import load_dataset

from infer import _greedy, brief_text, fork_generate, load, prompt_text
from utils import batched, choice_correct, ci, write_json

LETTERS = "ABCD"


def stories(n: int, per: int) -> list[dict]:
    rows = load_dataset("emozilla/quality")["validation"]
    by = defaultdict(list)
    for r in rows:
        by[r["article"]].append(r)
    out = []
    for art, qs in by.items():
        if len(qs) < 3:
            continue
        qs = qs[:per]
        out.append(
            {
                "article": art,
                "tasks": [
                    f"{q['question']} " + " ".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(q["options"]))
                    for q in qs
                ],
                "gold": [LETTERS[int(q["answer"])] for q in qs],
            }
        )
        if len(out) == n:
            break
    return out


def kv_per_token(model) -> int:
    c = model.config
    return c.num_hidden_layers * 2 * c.num_key_value_heads * c.head_dim * 4  # fp32 keys and values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", type=int, default=8)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--ctx", default="1000,2000,4000")
    ap.add_argument("--out", default="results/validate_shared_trained.json")
    args = ap.parse_args()
    tok, model = load()
    kvt = kv_per_token(model)
    data = stories(args.stories, args.per)
    print(len(data), "stories", sum(len(d["tasks"]) for d in data), "questions", flush=True)
    res = {}
    for n in map(int, args.ctx.split(",")):
        for mode in ("fork", "independent", "single"):
            correct, secs, read, kv = [], [], [], []
            for d in data:
                story = tok.decode(tok(d["article"]).input_ids[:n])
                head = f"Read this story:\n{story}\n\n"
                k = len(d["tasks"])
                t = time.time()
                if mode == "fork":
                    got, st = fork_generate(
                        model, tok, d["tasks"], max_new=8, k=k, reduce=False, text=head + prompt_text(d["tasks"])
                    )
                    kv.append(st["kv_bytes"])
                elif mode == "independent":
                    got, st = batched(model, tok, [head + brief_text(q) + "<|ans|>" for q in d["tasks"]], 8)
                    kv.append(st["prefill"] * kvt)
                else:
                    out, _, pre = _greedy(model, tok, head + prompt_text(d["tasks"]), "<|mode_seq|>", 8 * k)
                    got = [x.split(". ", 1)[-1].strip() for x in tok.decode(out).splitlines() if x.strip()]
                    st = {"prefill": pre}
                    kv.append((pre + len(out)) * kvt)
                torch.mps.synchronize()
                secs.append(time.time() - t)
                read.append(st["prefill"])
                correct += [i < len(got) and choice_correct(got[i], g) for i, g in enumerate(d["gold"])]
            acc, half = ci([float(c) for c in correct])
            key = f"{n}/{mode}"
            res[key] = {
                "ctx": n,
                "mode": mode,
                "questions": len(correct),
                "accuracy": acc,
                "ci95": half,
                "tokens_read_per_story": sum(read) / len(read),
                "kv_mb_per_story": sum(kv) / len(kv) / 2**20,
                "seconds_per_story": sum(secs) / len(secs),
                "correct": correct,
            }
            print(
                key,
                f"acc {acc:.3f} +/- {half:.3f}",
                f"read {res[key]['tokens_read_per_story']:.0f} tok",
                f"kv {res[key]['kv_mb_per_story']:.0f} MB",
                f"{res[key]['seconds_per_story']:.2f} s",
                flush=True,
            )
            write_json(res, args.out)
    print(
        "chance level is 25%; QuALITY answers need the story, so near 25% means the model is not using it", flush=True
    )


if __name__ == "__main__":
    main()
