"""Prefix sharing benchmark: stored KV bytes and wall clock, shared prompt cache vs K copies, over prompt length and K."""
import json
import random
import time

import torch

from data import task
from infer import fork_generate, load, prompt_text

FILLER = "The trunk reads this long shared context once before the heads fork. "


def main():
    tok, model = load()
    rng = random.Random(7)
    tasks = [task(rng)[0] for _ in range(8)]
    res = []
    for ctx_tokens in (0, 1000, 4000):
        filler = FILLER * (ctx_tokens // len(tok(FILLER).input_ids)) if ctx_tokens else ""
        for k in (2, 4, 8):
            text = filler + prompt_text(tasks[:k])
            row = {"context_tokens": len(tok(text).input_ids), "k": k}
            outs = {}
            for share in (True, False):
                fork_generate(model, tok, tasks[:k], k=k, text=text, share=share)  # warm up
                t = time.time()
                outs[share], st = fork_generate(model, tok, tasks[:k], k=k, text=text, share=share)
                torch.mps.synchronize() if torch.backends.mps.is_available() else None
                name = "shared" if share else "copied"
                row[f"{name}_mb"] = st["kv_bytes"] / 2**20
                row[f"{name}_s"] = time.time() - t
            assert outs[True] == outs[False], outs
            print(json.dumps({k_: round(v, 3) if isinstance(v, float) else v for k_, v in row.items()}), flush=True)
            res.append(row)
    json.dump(res, open("bench_prefix.json", "w"), indent=2)


if __name__ == "__main__":
    main()
