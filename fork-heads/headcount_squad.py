"""Does the model pick its own head count on SQuAD? For each test article, keep the first m questions (m = 2..5),
read text + question list once, emit <|mode_fork|>, and take the model's fork count (argmax over <|fork_k|>).
Reports how often the count equals m, per context length. Writes headcount_squad.json.
Usage: uv run headcount_squad.py [--ctx 500,1000,2000,4000]
"""
import argparse
import collections
import json

import torch

from infer import DEVICE, MAX_HEADS, _step, ids, load, prompt_text
from squad_data import context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="500,1000,2000,4000")
    args = ap.parse_args()
    tok, model = load()
    data = [json.loads(l) for l in open("data/squad_test.jsonl")]
    fork_ids = [ids(tok, f"<|fork_{i}|>") for i in range(1, MAX_HEADS + 1)]
    res = {}
    for n in map(int, args.ctx.split(",")):
        right, total, picks = 0, 0, collections.Counter()
        for d in data:
            head = f"Read this text:\n{context(tok, [(p, None) for p in d['paras']], d['i'], n)}\n\n"
            for m in range(2, len(d["tasks"]) + 1):
                p = tok(head + prompt_text(d["tasks"][:m]), return_tensors="pt").input_ids.to(DEVICE)
                p = torch.cat([p, torch.tensor([[ids(tok, "<|mode_fork|>")]], device=DEVICE)], 1)
                with torch.no_grad():
                    logits, _ = _step(model, p, None)
                k = int(logits[0, fork_ids].argmax()) + 1
                right += k == m
                total += 1
                picks[f"{m}->{k}"] += 1
        res[n] = {"accuracy": right / total, "n": total, "picks": dict(picks)}
        print(n, f"{right}/{total}", dict(picks), flush=True)
    json.dump(res, open("headcount_squad.json", "w"), indent=1)


if __name__ == "__main__":
    main()
