# Fork heads

Code for [Subagents are inefficient. Let the model fork.](https://rev0.codes/research/subagents-are-inefficient)

A small model (Qwen3 0.6B + a rank 16 LoRA adapter) reads a shared context once, then forks into one head per sub task. The heads decode in one batch on top of the same KV cache.

Everything runs with [`uv`](https://docs.astral.sh/uv/) on one Apple silicon machine (MPS, or CPU when MPS is missing).

## Reproduce the SQuAD results

```sh
uv sync
uv run squad_data.py                                        # builds data/squad_train.jsonl and data/squad_test.jsonl
TRAIN_GLOB=squad_train.jsonl uv run train.py                # LoRA adapter, 300 steps, batch 4 (~53 min on an M4 Pro)
uv run validate_squad.py --ctx 500,1000,2000,4000           # every number in the article, written to validate_squad.json
uv run headcount_squad.py                                   # the model picks its own head count on SQuAD (2 to 5 questions)
uv run test_fork_q.py                                       # each forked head decodes exactly as it would alone
```

## Files

- `infer.py`: the model, special tokens, and the decoding modes (fork heads, question per head, one stream, lead plus subagents).
- `train.py`: LoRA training.
- `data.py`: the toy set (2 to 5 short sub tasks per prompt). `squad_data.py`, `quality_data.py`: the SQuAD and QuALITY sets.
- `validate_squad.py`, `validate_shared.py`, `bench*.py`, `eval.py`, `ood.py`, `analyze.py`: evaluations. Their `.json` outputs are the results reported in the article.
- `test_fork.py`, `test_fork_q.py`: equivalence tests between batched heads and each head run alone.

Weights are not included: training takes under an hour.
