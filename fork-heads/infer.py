"""Fork decoder: read the prompt once, spawn K heads off the shared KV cache, decode them as one batch.

Also holds the two baselines (single stream, lead + subagents) and the shared token/format helpers.
"""

import copy
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = Path(os.environ.get("ADAPTER", "adapter"))
MAX_HEADS = 8
SPECIAL = (
    [f"<|fork_{k}|>" for k in range(1, MAX_HEADS + 1)]
    + [f"<|h_{k}|>" for k in range(1, MAX_HEADS + 1)]
    + ["<|mode_fork|>", "<|mode_seq|>", "<|mode_lead|>", "<|ans|>", "<|defer|>", "<|mode_reduce|>"]
)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL})
    return tok


def ids(tok, name: str) -> int:
    return tok.convert_tokens_to_ids(name)


def load(adapter: bool | Path = True):
    """adapter: True = $ADAPTER, False = bare base, a Path = that adapter."""
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="cascade")
    # Qwen3 embedding has 267 spare rows past the vocab, new tokens fit without a resize
    assert len(tok) <= model.get_input_embeddings().weight.shape[0]
    path = ADAPTER if adapter is True else adapter
    if path and Path(path).exists():
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
    return tok, model.to(DEVICE).eval()


def prompt_text(tasks: list[str]) -> str:
    return "Answer each:\n" + "".join(f"{i + 1}. {q}\n" for i, q in enumerate(tasks))


def brief_text(q: str) -> str:
    return f"Task: {q}\n"


def seq_text(answers: list[str]) -> str:
    return "".join(f"{i + 1}. {a}\n" for i, a in enumerate(answers))


def lead_text(tasks: list[str]) -> str:
    return "".join(brief_text(q) for q in tasks)


def _step(model, inp, cache):
    out = model(input_ids=inp, past_key_values=cache, use_cache=True)
    return out.logits[:, -1], out.past_key_values


def _decode_rows(model, tok, first, cache, max_new):
    """Greedy decode every row of `first` (B,1) in lockstep. Returns token lists cut at EOS, and steps."""
    eos = tok.eos_token_id
    rows = [[] for _ in range(first.shape[0])]
    done = [False] * len(rows)
    inp, steps = first, 0
    for _ in range(max_new):
        logits, cache = _step(model, inp, cache)
        steps += 1
        nxt = logits.argmax(-1)
        for r, t in enumerate(nxt.tolist()):
            if not done[r]:
                done[r] = t == eos
                if not done[r]:
                    rows[r].append(t)
        if all(done):
            break
        inp = nxt[:, None]
    return rows, steps


class SharedPrefixLayer(DynamicLayer):
    """Prompt KV stored ONCE (batch 1); each head row only stores its own suffix. update() hands attention the
    suffix only, and cascade_attention scores the shared prefix for every head in one matmul."""

    def fork(self, k: int):
        self.pk, self.pv = self.keys, self.values
        self.keys = self.pk.new_empty((k, *self.pk.shape[1:-2], 0, self.pk.shape[-1]))
        self.values = self.pv.new_empty((k, *self.pv.shape[1:-2], 0, self.pv.shape[-1]))

    def get_seq_length(self) -> int:
        return self.pk.shape[-2] + self.keys.shape[-2]


def cascade_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Attention over [shared prefix | own suffix] without materializing K copies of the prefix.

    Prefix scores for all K heads come from one (K*heads) x P matmul against the batch 1 prefix, suffix scores
    from each head's own keys; one softmax over both. Falls back to SDPA when no shared prefix is attached.
    """
    layer = getattr(module, "shared_prefix", None)
    if layer is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
        )
    k, hq, t, d = query.shape
    hkv = key.shape[1]
    q = query.view(k, hkv, hq // hkv, t, d)  # GQA: query head h reads kv head h // group
    sp = torch.einsum("kgqtd,gpd->kgqtp", q, layer.pk[0]) * scaling
    ss = torch.einsum("kgqtd,kgsd->kgqts", q, key) * scaling
    s_len = key.shape[-2]
    # suffix mask: causal inside each head's own suffix, and left padding (per head questions) never attended
    qi = torch.arange(s_len - t, s_len, device=query.device)[:, None]
    allowed = torch.arange(s_len, device=query.device)[None, :] <= qi  # (t, s)
    if SUFFIX_VALID is not None:
        allowed = allowed[None] & SUFFIX_VALID[:, None, -s_len:]  # (k, t, s)
        allowed = allowed[:, None, None]
    ss = ss.masked_fill(~allowed, float("-inf"))
    w = torch.cat([sp, ss], -1).softmax(-1)
    n = sp.shape[-1]
    out = torch.einsum("kgqtp,gpd->kgqtd", w[..., :n], layer.pv[0]) + torch.einsum(
        "kgqts,kgsd->kgqtd", w[..., n:], value
    )
    return out.reshape(k, hq, t, d).transpose(1, 2).contiguous(), None


SUFFIX_VALID = None  # (k, suffix length) bool, set while per head questions are decoding


AttentionInterface.register("cascade", cascade_attention)
# without this, a custom attention gets mask=None and SDPA's is_causal misaligns any multi token chunk over a cache
AttentionMaskInterface.register("cascade", sdpa_mask)


def _attach(model, cache):
    """Point every attention module at its shared prefix layer (None detaches)."""
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.shared_prefix = cache.layers[i] if cache is not None else None


def kv_bytes(cache) -> int:
    """Bytes the cache actually stores (expanded views are free, so only real tensors count)."""
    ts = [
        t
        for layer in cache.layers
        for t in (getattr(layer, "pk", None), getattr(layer, "pv", None), layer.keys, layer.values)
        if t is not None
    ]
    return sum(t.numel() * t.element_size() for t in ts)


@torch.no_grad()
def fork_generate(
    model,
    tok,
    tasks: list[str],
    max_new: int = 16,
    batched: bool = True,
    share: bool = True,
    k: int | None = None,
    reduce: bool = True,
    text: str | None = None,
    head_depth: int | None = None,
):
    """Prefill once, predict K, fork K heads off the prompt cache, then Reduce any head that answered <|defer|>.

    batched=False decodes each head alone (reference for the test). share=False copies the prompt cache K times
    (the original version). k forces the head count. text replaces the numbered template.
    head_depth: heads run only the first L layers then read out (early exit); the trunk prefill stays full depth.
    """
    p = tok(text if text is not None else prompt_text(tasks), return_tensors="pt").input_ids.to(DEVICE)
    p = torch.cat([p, torch.tensor([[ids(tok, "<|mode_fork|>")]], device=DEVICE)], 1)
    logits, cache = _step(model, p, None)
    fork_ids = [ids(tok, f"<|fork_{i}|>") for i in range(1, MAX_HEADS + 1)]
    # count is read off the fork tokens only (constrained); headcount_squad.py measures how often it is right
    k = k or int(logits[0, fork_ids].argmax()) + 1
    _, cache = _step(model, torch.tensor([[fork_ids[k - 1]]], device=DEVICE), cache)
    heads = torch.tensor([[ids(tok, f"<|h_{i}|>")] for i in range(1, k + 1)], device=DEVICE)
    prefix = cache
    if batched:
        if share:
            for layer in cache.layers:
                layer.__class__ = SharedPrefixLayer
                layer.fork(k)
            _attach(model, cache)
        else:
            prefix = copy.deepcopy(cache)
            cache.batch_repeat_interleave(k)
        full = model.config.num_hidden_layers
        model.config.num_hidden_layers = head_depth or full  # Qwen3Model runs self.layers[:num_hidden_layers]
        try:
            rows, steps = _decode_rows(model, tok, heads, cache, max_new)
        finally:
            model.config.num_hidden_layers = full
        kv = kv_bytes(cache)
        if share:  # drop the head suffixes: the batch 1 prompt cache is what Reduce continues from
            _attach(model, None)
            for layer in cache.layers:
                layer.keys, layer.values, layer.__class__ = layer.pk, layer.pv, DynamicLayer
    else:
        rows, steps, kv = [], 0, 0
        for i in range(k):
            r, s = _decode_rows(model, tok, heads[i : i + 1], copy.deepcopy(cache), max_new)
            rows += r
            steps += s
    answers = [tok.decode(r).strip() for r in rows]
    stats = {
        "steps": steps + 2,
        "generated": sum(map(len, rows)) + 1,
        "prefill": p.shape[1],
        "kv_bytes": kv,
        "reduce_steps": 0,
    }
    if reduce and "<|defer|>" in answers:
        answers, rs, rg = _reduce(model, tok, prefix, answers)
        stats["steps"] += rs
        stats["reduce_steps"] = rs
        stats["generated"] += rg
    return answers, stats


def results_text(answers: list[str]) -> str:
    return "".join(f"{i + 1}. {a}\n" for i, a in enumerate(answers))


def _reduce(model, tok, cache, answers: list[str]):
    """Reduce: continue the prompt cache with every head's output and write only the deferred lines."""
    ctx = [ids(tok, "<|mode_reduce|>")] + tok(results_text(answers), add_special_tokens=False).input_ids
    logits, cache = _step(model, torch.tensor([ctx], device=DEVICE), cache)
    first = logits.argmax(-1, keepdim=True)
    if first.item() == tok.eos_token_id:
        return answers, 1, 0
    rows, s = _decode_rows(model, tok, first, cache, 48)
    out = list(answers)
    for line in tok.decode([first.item()] + rows[0]).splitlines():
        n, _, a = line.partition(". ")
        if n.strip().isdigit() and 0 < int(n) <= len(out):
            out[int(n) - 1] = a.strip()
    return out, s + 1, len(rows[0]) + 1


@torch.no_grad()
def _greedy(model, tok, text: str, mode: str, max_new: int):
    p = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    p = torch.cat([p, torch.tensor([[ids(tok, mode)]], device=DEVICE)], 1)
    logits, cache = _step(model, p, None)
    first = logits.argmax(-1, keepdim=True)
    if first.item() == tok.eos_token_id:
        return [], 1, p.shape[1]
    rows, steps = _decode_rows(model, tok, first, cache, max_new)
    return [first.item()] + rows[0], steps + 1, p.shape[1]


def single_stream(model, tok, tasks: list[str], max_new: int = 96):
    """Baseline 1: one stream writes every answer in turn."""
    out, steps, pre = _greedy(model, tok, prompt_text(tasks), "<|mode_seq|>", max_new)
    lines = [x.split(". ", 1)[-1].strip() for x in tok.decode(out).splitlines() if x.strip()]
    return lines, {"steps": steps, "generated": len(out), "prefill": pre}


def lead_subagents(model, tok, tasks: list[str], max_new: int = 160):
    """Baseline 2: the lead writes a brief per sub task in tokens, each subagent re reads its brief."""
    out, lead_steps, pre = _greedy(model, tok, prompt_text(tasks), "<|mode_lead|>", max_new)
    briefs = [x + "\n" for x in tok.decode(out).splitlines() if x.strip()]
    if not briefs:
        return [], {"steps": lead_steps, "generated": len(out), "prefill": pre}
    # subagents run in parallel as one left padded batch, each reading only its own brief
    tok.padding_side = "left"
    enc = tok([b + "<|ans|>" for b in briefs], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        gen = model.generate(
            **enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
        )[:, enc.input_ids.shape[1] :].tolist()
    rows = [r[: r.index(tok.eos_token_id)] if tok.eos_token_id in r else r for r in gen]
    answers = [tok.decode(r).strip() for r in rows]
    return answers, {
        "steps": lead_steps + max(len(r) + 1 for r in rows),
        "generated": len(out) + sum(map(len, rows)),
        "prefill": pre + int(enc.attention_mask.sum()),
    }


if __name__ == "__main__":
    tasks = sys.argv[1:] or ["What is 17 * 4?", "What is the capital of Peru?", "Reverse the word 'kanban'."]
    tok, model = load()
    answers, stats = fork_generate(model, tok, tasks)
    for q, a in zip(tasks, answers):
        print(f"{q} -> {a}")
    print(f"spawned {len(answers)} heads, {stats}")


def fork_q_generate(model, tok, tasks: list[str], text: str, max_new: int = 16, stop: bool = True):
    """Fork with per head questions: the story and question list are read once (shared prefix), then head i reads
    only its own short question (`<|h_i|> Task: q_i <|ans|>`, left padded across heads) and answers."""
    global SUFFIX_VALID
    k = len(tasks)
    p = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    p = torch.cat([p, torch.tensor([[ids(tok, "<|mode_fork|>"), ids(tok, f"<|fork_{k}|>")]], device=DEVICE)], 1)
    _, cache = _step(model, p, None)
    P = p.shape[1]
    suf = [
        [ids(tok, f"<|h_{i + 1}|>")] + tok(brief_text(q), add_special_tokens=False).input_ids + [ids(tok, "<|ans|>")]
        for i, q in enumerate(tasks)
    ]
    T = max(map(len, suf))
    pad = [T - len(s) for s in suf]
    x = torch.tensor([[tok.pad_token_id] * n + s for n, s in zip(pad, suf)], device=DEVICE)
    pos = torch.tensor([[P + max(0, j - n) for j in range(T)] for n in pad], device=DEVICE)
    SUFFIX_VALID = torch.tensor([[j >= n for j in range(T)] for n in pad], device=DEVICE)
    for layer in cache.layers:
        layer.__class__ = SharedPrefixLayer
        layer.fork(k)
    _attach(model, cache)
    eos = tok.eos_token_id if stop else -1
    rows, done, steps = [[] for _ in range(k)], [False] * k, 0
    lens = torch.tensor([len(s) for s in suf], device=DEVICE)
    try:
        with torch.no_grad():
            out = model(input_ids=x, past_key_values=cache, position_ids=pos, use_cache=True)
            for n in range(max_new):
                nxt = out.logits[:, -1].argmax(-1)
                steps += 1
                for r, t_ in enumerate(nxt.tolist()):
                    if not done[r]:
                        done[r] = t_ == eos
                        if not done[r]:
                            rows[r].append(t_)
                if all(done):
                    break
                SUFFIX_VALID = torch.cat([SUFFIX_VALID, torch.ones((k, 1), dtype=torch.bool, device=DEVICE)], 1)
                out = model(
                    input_ids=nxt[:, None],
                    past_key_values=out.past_key_values,
                    position_ids=(P + lens + n)[:, None],
                    use_cache=True,
                )
    finally:
        SUFFIX_VALID = None
        _attach(model, None)
    return [tok.decode(r).strip() for r in rows], {
        "steps": steps + 1,
        "prefill": P + sum(map(len, suf)),
        "kv_bytes": kv_bytes(cache),
    }
