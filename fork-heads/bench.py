"""Real benchmark numbers: GSM8K and ARC-Easy test sets, bundled 2 to 5 questions per prompt (bench_data.py).

Modes, all greedy, accuracy is per question against the official answer:
  fork          our model, one prompt, K heads decode in parallel off a shared prompt cache
  single        our model, one stream writes all K answers in turn
  independent   our model, one call per question (K calls batched together, no shared context)
  base          untouched Qwen3 0.6B (chat template, thinking off), one call per question, batched
Writes bench.json: accuracy with 95% CI, paired deltas vs fork, decode steps and wall clock per prompt.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from infer import DEVICE, brief_text, fork_generate, ids, load, single_stream

MAX_NEW = {"gsm8k": 256, "arc": 8}
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def score(task: str, out: str, gold: str) -> bool:
    if task == "gsm8k":
        m = re.search(r"\\boxed\{[^0-9-]*(-?[\d,]*\.?\d+)", out) or re.search(r"answer is[:\s*$]*(-?[\d,]*\.?\d+)", out)
        nums = [m.group(1)] if m else NUM.findall(out)
        if not nums:
            return False
        try:
            return abs(float(nums[-1].replace(",", "").rstrip(".")) - float(gold)) < 1e-6
        except ValueError:
            return False
    m = re.search(r"answer is[:\s*]*\(?([A-E1-5])\b", out) or re.search(r"\(?\b([A-E1-5])\b\)?", out)
    return bool(m) and m.group(1) == gold


def batched(model, tok, texts: list[str], max_new: int):
    """K independent calls run as one left padded batch: as parallel as the fork, but nothing shared."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                             eos_token_id=[tok.eos_token_id, ids(tok, "<|im_end|>")])[:, enc.input_ids.shape[1]:].tolist()
    stop = {tok.eos_token_id, ids(tok, "<|im_end|>")}
    rows = [r[:next((i for i, t in enumerate(r) if t in stop), len(r))] for r in gen]
    return [tok.decode(r).strip() for r in rows], {"steps": max(len(r) for r in rows) + 1,
                                                   "generated": sum(map(len, rows)), "prefill": int(enc.attention_mask.sum())}


def base_prompt(tok, task: str, q: str) -> str:
    ask = (f"{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}." if task == "gsm8k"
           else f"{q}\nReply with the letter of the correct option only.")
    return tok.apply_chat_template([{"role": "user", "content": ask}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def run_mode(mode, model, tok, task, tasks):
    n = MAX_NEW[task]
    if mode == "fork":
        return fork_generate(model, tok, tasks, max_new=n)
    if mode == "single":
        return single_stream(model, tok, tasks, max_new=n * len(tasks))
    if mode == "independent":
        return batched(model, tok, [brief_text(q) + "<|ans|>" for q in tasks], n)
    return batched(model, tok, [base_prompt(tok, task, q) for q in tasks], 384 if task == "gsm8k" else 32)


def ci(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1) / len(xs))
    return m, 1.96 * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="prompts per benchmark, 0 = all")
    ap.add_argument("--tasks", default="arc,gsm8k")
    ap.add_argument("--modes", default="fork,single,independent,base")
    ap.add_argument("--out", default="bench.json")
    args = ap.parse_args()
    res = json.load(open(args.out)) if Path(args.out).exists() else {}
    models = {}
    for task in args.tasks.split(","):
        data = [json.loads(l) for l in open(f"data/bench_test_{task}.jsonl")]
        data = data[:args.limit] if args.limit else data
        for mode in args.modes.split(","):
            key = f"{task}/{mode}"
            if key in res and res[key]["prompts"] == len(data):
                print("cached", key, flush=True)
                continue
            which = "base" if mode == "base" else "ours"
            if which not in models:
                models.clear()
                torch.mps.empty_cache()
                models[which] = load(adapter=False) if which == "base" else load()
            tok, model = models[which]
            correct, secs, steps, gen, count_ok, samples = [], [], 0, 0, 0, []
            for i, ex in enumerate(data):
                t = time.time()
                got, st = run_mode(mode, model, tok, task, ex["tasks"])
                torch.mps.synchronize()
                secs.append(time.time() - t)
                steps, gen = steps + st["steps"], gen + st["generated"]
                count_ok += len(got) == len(ex["tasks"])
                correct += [i < len(got) and score(task, got[i], g) for i, g in enumerate(ex["gold"])]
                if i < 3:
                    samples.append({"tasks": ex["tasks"], "got": got, "gold": ex["gold"]})
                if i % 50 == 0:
                    print(key, i, f"acc {sum(correct) / len(correct):.3f}", f"{sum(secs) / len(secs):.2f}s", flush=True)
            acc, half = ci([float(c) for c in correct])
            res[key] = {"prompts": len(data), "questions": len(correct), "accuracy": acc, "ci95": half,
                        "count_accuracy": count_ok / len(data), "steps_per_prompt": steps / len(data),
                        "tokens_per_prompt": gen / len(data), "seconds_per_prompt": sum(secs) / len(secs),
                        "correct": correct, "samples": samples}
            print(key, {k: v for k, v in res[key].items() if k not in ("correct", "samples")}, flush=True)
            json.dump(res, open(args.out, "w"), indent=1)
        f = res.get(f"{task}/fork")
        for mode in args.modes.split(","):
            o = res.get(f"{task}/{mode}")
            if f and o and mode != "fork" and len(o["correct"]) == len(f["correct"]):
                d, h = ci([float(a) - float(b) for a, b in zip(f["correct"], o["correct"])])
                o["fork_minus_this"], o["fork_minus_this_ci95"] = d, h
                o["fork_speedup"] = o["seconds_per_prompt"] / f["seconds_per_prompt"]
                print(f"{task}: fork - {mode} = {d * 100:+.1f} pts (95% CI +/- {h * 100:.1f}), fork {o['fork_speedup']:.2f}x faster", flush=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
