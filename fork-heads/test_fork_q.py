"""Question per head fork (shared prefix, left padded head suffixes) must equal each head's full sequence run alone."""

import torch

from infer import DEVICE, brief_text, fork_q_generate, ids, load, prompt_text
from utils import read_jsonl


def alone(model, tok, text, tasks, i, max_new):  # never stops early, so every head decodes max_new tokens
    k = len(tasks)
    seq = (
        tok(text).input_ids
        + [ids(tok, "<|mode_fork|>"), ids(tok, f"<|fork_{k}|>"), ids(tok, f"<|h_{i + 1}|>")]
        + tok(brief_text(tasks[i]), add_special_tokens=False).input_ids
        + [ids(tok, "<|ans|>")]
    )
    out = []
    x = torch.tensor([seq], device=DEVICE)
    with torch.no_grad():
        for _ in range(max_new):
            t = int(model(input_ids=x).logits[0, -1].argmax())
            out.append(t)
            x = torch.cat([x, torch.tensor([[t]], device=DEVICE)], 1)
    return tok.decode(out).strip()


def main():
    tok, model = load()
    for row in read_jsonl("data/test.jsonl")[:4]:
        tasks = row["tasks"]
        text = prompt_text(tasks)
        got, _ = fork_q_generate(model, tok, tasks, text, max_new=8, stop=False)
        ref = [alone(model, tok, text, tasks, i, 8) for i in range(len(tasks))]
        assert got == ref, (got, ref)
        print("ok", got)
    print("test_fork_q passed")


if __name__ == "__main__":
    main()
