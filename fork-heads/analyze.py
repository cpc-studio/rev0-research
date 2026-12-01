"""Probe the trained fork model: where heads attend, at which layer they know the answer, and what an ablation of the trunk cache does."""
import json
import random

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from infer import ADAPTER, BASE, DEVICE, MAX_HEADS, ids, load_tokenizer, prompt_text

N = 100


def spans(tok, tasks):
    """Token index range of each numbered prompt line."""
    text = prompt_text(tasks)
    enc = tok(text, return_offsets_mapping=True)
    starts = [text.index(f"{i + 1}. {q}") for i, q in enumerate(tasks)]
    ends = [s + len(f"{i + 1}. {q}") for i, (s, q) in enumerate(zip(starts, tasks))]
    out = [[t for t, (a, b) in enumerate(enc.offset_mapping) if a >= s and b <= e] for s, e in zip(starts, ends)]
    return enc.input_ids, out


@torch.no_grad()
def main():
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().to(DEVICE).eval()
    data = [json.loads(l) for l in list(open("data/test.jsonl"))[:N]]
    L = model.config.num_hidden_layers
    own = torch.zeros(L)
    other = torch.zeros(L)
    lens_hits = torch.zeros(L + 1)
    sim_rows = []
    ablate = {"none": 0, "own_line": 0, "other_line": 0}
    tot = 0
    rng = random.Random(0)
    norm, head = model.model.norm, model.lm_head
    for ex in data:
        p, sp = spans(tok, ex["tasks"])
        k = len(ex["tasks"])
        ctx = torch.tensor([p + [ids(tok, "<|mode_fork|>"), ids(tok, f"<|fork_{k}|>")]], device=DEVICE)
        slots = torch.tensor([[ids(tok, f"<|h_{i}|>")] for i in range(1, k + 1)], device=DEVICE)
        gold = torch.tensor([tok(" " + a, add_special_tokens=False).input_ids[0] for a in ex["answers"]], device=DEVICE)
        # one batch: row i = context + slot i (same as the fork decoder's first head step, without a cache)
        x = torch.cat([ctx.expand(k, -1), slots], 1)
        out = model(input_ids=x, output_attentions=True, output_hidden_states=True)
        for l, att in enumerate(out.attentions):  # (k, heads, T, T): read the slot row
            a = att[:, :, -1].mean(1)  # (k, T) averaged over attention heads
            for i in range(k):
                own[l] += a[i, sp[i]].sum().item()
                other[l] += sum(a[i, sp[j]].sum().item() for j in range(k) if j != i) / max(k - 1, 1)
        for l, h in enumerate(out.hidden_states):  # logit lens on the slot position
            lens_hits[l] += (head(norm(h[:, -1])).argmax(-1) == gold).sum().item()
        h = out.hidden_states[-1][:, -1]
        hn = torch.nn.functional.normalize(h, dim=-1)
        sim_rows.append((hn @ hn.T)[~torch.eye(k, dtype=torch.bool, device=DEVICE)].mean().item())
        # causal test: hide a prompt line from one head via the attention mask
        for mode in ablate:
            m = torch.ones_like(x)
            for i in range(k):
                if mode == "own_line":
                    m[i, sp[i]] = 0
                elif mode == "other_line":
                    m[i, sp[rng.choice([j for j in range(k) if j != i])]] = 0
            pred = model(input_ids=x, attention_mask=m).logits[:, -1].argmax(-1)
            ablate[mode] += (pred == gold).sum().item()
        tot += k
    res = {
        "attention_to_own_line_by_layer": (own / tot).tolist(),
        "attention_to_other_line_by_layer": (other / tot).tolist(),
        "logit_lens_first_token_acc_by_layer": (lens_hits / tot).tolist(),
        "mean_cosine_between_heads_final_layer": sum(sim_rows) / len(sim_rows),
        "first_token_acc_ablation": {kk: v / tot for kk, v in ablate.items()},
        "heads_total": tot,
        "max_heads_trained": MAX_HEADS,
    }
    json.dump(res, open("analysis.json", "w"), indent=2)
    print(json.dumps({k: (v if not isinstance(v, list) else [round(x, 3) for x in v]) for k, v in res.items()}, indent=1))
    assert res["first_token_acc_ablation"]["own_line"] < res["first_token_acc_ablation"]["none"]


if __name__ == "__main__":
    main()
