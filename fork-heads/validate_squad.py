"""Small validation on SQuAD: 30 Wikipedia articles, 5 questions each, context rebuilt at several lengths.

Modes, same trained model:
  fork_q        text + question list read once; head i also reads only its own question, then answers
  fork          text + question list read once; head i knows only its number (the version that collapsed on QuALITY)
  independent   one call per question, each call rereads the whole text, batched
  single        text + question list read once, one stream answers in turn
Scores SQuAD exact match and F1 against all reference answers. Writes validate_squad.json.
Usage: uv run validate_squad.py [--ctx 500,1000,2000,4000]
"""

import argparse
import collections
import re
import string
import time

import torch

from infer import _greedy, brief_text, fork_generate, fork_q_generate, load, prompt_text
from squad_data import context
from utils import batched, ci, read_jsonl, write_json


def norm(s: str) -> list[str]:
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def f1(pred: str, golds: list[str]) -> tuple[float, float]:
    best = (0.0, 0.0)
    p = norm(pred)
    for g in golds:
        g = norm(g)
        common = sum((collections.Counter(p) & collections.Counter(g)).values())
        f = 0.0 if not common else 2 * common / (len(p) + len(g))
        best = max(best, (float(p == g), f))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="500,1000,2000,4000")
    ap.add_argument("--modes", default="fork_q,fork,independent,single")
    ap.add_argument("--out", default="results/validate_squad.json")
    args = ap.parse_args()
    tok, model = load()
    data = read_jsonl("data/squad_test.jsonl")
    res = {}
    for n in map(int, args.ctx.split(",")):
        texts = [f"Read this text:\n{context(tok, [(p, None) for p in d['paras']], d['i'], n)}\n\n" for d in data]
        for mode in args.modes.split(","):
            em, f1s, secs, read, kv, samples = [], [], [], [], [], []
            for d, head in zip(data, texts):
                t = time.time()
                if mode == "fork_q":
                    got, st = fork_q_generate(model, tok, d["tasks"], head + prompt_text(d["tasks"]))
                    kv.append(st["kv_bytes"])
                elif mode == "fork":
                    got, st = fork_generate(
                        model,
                        tok,
                        d["tasks"],
                        max_new=16,
                        k=len(d["tasks"]),
                        reduce=False,
                        text=head + prompt_text(d["tasks"]),
                    )
                    kv.append(st["kv_bytes"])
                elif mode == "independent":
                    got, st = batched(model, tok, [head + brief_text(q) + "<|ans|>" for q in d["tasks"]], 16)
                    kv.append(None)
                else:
                    out, _, pre = _greedy(
                        model, tok, head + prompt_text(d["tasks"]), "<|mode_seq|>", 16 * len(d["tasks"])
                    )
                    got = [x.split(". ", 1)[-1].strip() for x in tok.decode(out).splitlines() if x.strip()]
                    st = {"prefill": pre}
                    kv.append(None)
                torch.mps.synchronize()
                secs.append(time.time() - t)
                read.append(st["prefill"])
                for i, g in enumerate(d["gold"]):
                    e, f = f1(got[i] if i < len(got) else "", g)
                    em.append(e)
                    f1s.append(f)
                if len(samples) < 3:
                    samples.append({"q": d["tasks"], "got": got, "gold": [g[0] for g in d["gold"]]})
            key = f"{n}/{mode}"
            (e, eh), (f, fh) = ci(em), ci(f1s)
            res[key] = {
                "ctx": n,
                "mode": mode,
                "questions": len(em),
                "exact": e,
                "exact_ci95": eh,
                "f1": f,
                "f1_ci95": fh,
                "tokens_read_per_article": sum(read) / len(read),
                "seconds_per_article": sum(secs) / len(secs),
                "kv_mb": sum(kv) / len(kv) / 2**20 if kv[0] is not None else None,
                "em": em,
                "samples": samples,
            }
            print(
                key,
                f"exact {e:.3f} +/- {eh:.3f}",
                f"f1 {f:.3f}",
                f"read {res[key]['tokens_read_per_article']:.0f} tok",
                f"{res[key]['seconds_per_article']:.2f} s",
                flush=True,
            )
            write_json(res, args.out)


if __name__ == "__main__":
    main()
