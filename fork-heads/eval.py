"""Held out eval: fork heads vs single stream vs lead + subagents. Writes results.json, fails under the plan's bars."""
import argparse
import json
import time

import torch

from infer import fork_generate, lead_subagents, load, single_stream

MODES = {"fork": fork_generate, "single": single_stream, "subagents": lead_subagents,
         "fork_no_reduce": lambda m, t, tasks: fork_generate(m, t, tasks, reduce=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--modes", default="fork,single,subagents")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    tok, model = load()
    data = [json.loads(l) for l in list(open(args.data))[:args.limit]]
    res = {}
    for name in args.modes.split(","):
        fn = MODES[name]
        hit = tot = count_ok = dep_hit = dep_tot = 0
        agg = {"steps": 0, "generated": 0, "prefill": 0}
        by_k: dict[int, list[float]] = {}
        t0 = time.time()
        for ex in data:
            t = time.time()
            got, stats = fn(model, tok, ex["tasks"])
            torch.mps.synchronize() if torch.backends.mps.is_available() else None
            by_k.setdefault(len(ex["tasks"]), []).append(time.time() - t)
            count_ok += len(got) == len(ex["answers"])
            hit += sum(g == a for g, a in zip(got, ex["answers"]))
            for i, d in enumerate(ex.get("deps") or []):
                if d is not None:
                    dep_tot += 1
                    dep_hit += i < len(got) and got[i] == ex["answers"][i]
            tot += len(ex["answers"])
            for key in agg:
                agg[key] += stats[key]
        n = len(data)
        res[name] = {"accuracy": hit / tot, "count_accuracy": count_ok / n,
                     "dependent_accuracy": dep_hit / dep_tot if dep_tot else None,
                     **{f"{k}_per_prompt": v / n for k, v in agg.items()},
                     "seconds_per_prompt": (time.time() - t0) / n,
                     "seconds_by_k": {k: sum(v) / len(v) for k, v in sorted(by_k.items())}}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(args.out, "w"), indent=2)
    f = res["fork"]
    assert f["accuracy"] >= 0.90, f"fork sub answer accuracy {f['accuracy']:.3f} < 0.90"
    assert f["count_accuracy"] >= 0.95, f"head count accuracy {f['count_accuracy']:.3f} < 0.95"
    print("eval passed")


if __name__ == "__main__":
    main()
