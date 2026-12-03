"""Helpers shared by the scripts: JSON files, batched independent calls, multiple choice scoring, 95% intervals."""

import json
import math
import re
from pathlib import Path

import torch

from infer import DEVICE, ids


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(obj, path: str | Path, indent: int = 1) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def batched(model, tok, texts: list[str], max_new: int):
    """K independent calls run as one left padded batch: as parallel as the fork, but nothing shared."""
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    stop = [tok.eos_token_id, ids(tok, "<|im_end|>")]
    with torch.no_grad():
        gen = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=stop
        )[:, enc.input_ids.shape[1] :].tolist()
    rows = [r[: next((i for i, t in enumerate(r) if t in stop), len(r))] for r in gen]
    stats = {
        "steps": max(len(r) for r in rows) + 1,
        "generated": sum(map(len, rows)),
        "prefill": int(enc.attention_mask.sum()),
    }
    return [tok.decode(r).strip() for r in rows], stats


def choice_correct(out: str, gold: str) -> bool:
    """Multiple choice answer: the first option letter (A to E) or number (1 to 5) in the output."""
    m = re.search(r"answer is[:\s*]*\(?([A-E1-5])\b", out) or re.search(r"\(?\b([A-E1-5])\b\)?", out)
    return bool(m) and m.group(1) == gold


def ci(xs: list[float]) -> tuple[float, float]:
    """Mean and the half width of its 95% confidence interval."""
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1) / len(xs))
    return m, 1.96 * se
