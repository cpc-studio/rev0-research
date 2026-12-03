"""LoRA fine tune Qwen3 0.6B on fork rows (plus the two baseline formats, so all three modes are comparable)."""

import os
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from infer import ADAPTER, DEVICE, SPECIAL, brief_text, ids, lead_text, load, prompt_text, results_text, seq_text
from utils import read_jsonl

BATCH, LR = int(os.environ.get("BATCH", 16)), 2e-4
TRAIN_GLOB = os.environ.get("TRAIN_GLOB", "train*.jsonl")


def rows(tok, ex):
    """Each row is (context, fork target, slot, target); loss only on the fork target and the target."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    eos = [tok.eos_token_id]
    head = ex.get("context", "")  # shared text read before the questions (QuALITY story), empty for bundles
    p, k = enc(head + prompt_text(ex["tasks"])), len(ex["tasks"])
    fork = [ids(tok, "<|mode_fork|>")]
    deps = ex.get("deps") or [None] * k
    out = []
    for i, (a, d) in enumerate(zip(ex["answers"], deps)):
        # head i: prompt <mode_fork> [<fork_K>] <h_i> answer_i <eos>.
        # The fork token is a target, the slot token is given.
        # A head whose task needs another head's answer says <|defer|> and leaves it to Reduce.
        tgt = [ids(tok, "<|defer|>")] if d is not None else enc(" " + a)
        out.append((p + fork, [ids(tok, f"<|fork_{k}|>")], [ids(tok, f"<|h_{i + 1}|>")], tgt + eos))
        if ex.get("head_q"):  # per head question: head i also reads its own short question before answering
            out.append(
                (
                    p + fork,
                    [ids(tok, f"<|fork_{k}|>")],
                    [ids(tok, f"<|h_{i + 1}|>")] + enc(brief_text(ex["tasks"][i])) + [ids(tok, "<|ans|>")],
                    tgt + eos,
                )
            )
        if d is None:
            out.append((enc(head + brief_text(ex["tasks"][i])) + [ids(tok, "<|ans|>")], [], [], enc(" " + a) + eos))
    out.append((p + [ids(tok, "<|mode_seq|>")], [], [], enc(seq_text(ex["answers"])) + eos))
    if any(d is not None for d in deps):
        # Reduce: prompt cache + fork token + every head's output, then write only the deferred lines
        mapped = ["<|defer|>" if d is not None else a for a, d in zip(ex["answers"], deps)]
        ctx = p + fork + [ids(tok, f"<|fork_{k}|>"), ids(tok, "<|mode_reduce|>")] + enc(results_text(mapped))
        tgt = enc("".join(f"{i + 1}. {a}\n" for i, (a, d) in enumerate(zip(ex["answers"], deps)) if d is not None))
        out += [(ctx, [], [], tgt + eos)] * 2  # reduce rows are rare, so they are seen twice
    elif not head:  # lead briefs are not used with a shared story; skipping them keeps long rows affordable
        out.append((p + [ids(tok, "<|mode_lead|>")], [], [], enc(lead_text(ex["tasks"])) + eos))
    return out


def collate(tok, batch):
    seqs = [(c + f + h + t, [-100] * len(c) + f + [-100] * len(h) + t) for c, f, h, t in batch]
    n = max(len(s) for s, _ in seqs)
    x = torch.full((len(seqs), n), tok.pad_token_id)
    y = torch.full((len(seqs), n), -100)
    m = torch.zeros((len(seqs), n), dtype=torch.long)
    for r, (s, lab) in enumerate(seqs):
        x[r, : len(s)], y[r, : len(lab)], m[r, : len(s)] = torch.tensor(s), torch.tensor(lab), 1
    return x.to(DEVICE), y.to(DEVICE), m.to(DEVICE)


def train_lora(model, tok, data, steps: int, out, rank: int = 16, log_every: int = 50):
    """LoRA on the given model; saves the adapter to `out` and returns the merged model."""
    model.train()
    if os.environ.get("CHECKPOINT"):  # long rows: recompute activations instead of storing them
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        trainable_token_indices=[ids(tok, s) for s in SPECIAL],
    )
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 50) * max(0.0, 1 - s / steps))
    t0 = time.time()
    for step in range(steps):
        x, y, m = collate(tok, data[(step * BATCH) % len(data) :][:BATCH])
        # project only target positions through lm_head: full 152k vocab logits for every token run out of memory
        inner = model.base_model.model
        h = inner.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]
        sel = y[:, 1:] != -100
        loss = torch.nn.functional.cross_entropy(inner.lm_head(h[sel]), y[:, 1:][sel])
        loss.backward()
        opt.step(), sched.step(), opt.zero_grad()
        if step % log_every == 0 or step < 10:
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.save_pretrained(out)
    print(f"saved {out} after {steps} steps, {time.time() - t0:.0f}s", flush=True)
    return model.merge_and_unload().eval()


def all_rows(tok, seed: int = 0):
    data = [r for f in sorted(Path("data").glob(TRAIN_GLOB)) for ex in read_jsonl(f) for r in rows(tok, ex)]
    random.Random(seed).shuffle(data)
    return data


def main(steps: int):
    tok, model = load(adapter=False)
    train_lora(model, tok, all_rows(tok), steps, ADAPTER)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1200)
