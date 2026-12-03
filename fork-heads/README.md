# Fork heads

Code for [Subagents are inefficient. Let the model fork.](https://rev0.codes/research/subagents-are-inefficient)

A small model (Qwen3 0.6B plus a rank 16 LoRA adapter) reads a shared context once, then forks into one head per sub task. The heads decode in one batch on top of the same KV cache.

Everything runs with [`uv`](https://docs.astral.sh/uv/) on one Apple silicon machine (MPS, or CPU when MPS is missing).

## Reproduce the article

```sh
uv sync
uv run squad_data.py                                          # data/squad_train.jsonl and data/squad_test.jsonl
TRAIN_GLOB=squad_train.jsonl BATCH=4 uv run train.py 300      # LoRA adapter in adapter/ (~50 min on an M4 Pro)
uv run validate_squad.py --ctx 500,1000,2000,4000             # every SQuAD number -> results/validate_squad.json
uv run headcount_squad.py                                     # the model picks its own head count -> results/headcount_squad.json
uv run data.py && uv run test_fork_q.py                       # each forked head decodes exactly as it would alone
```

The QuALITY result (too hard for a 0.6B model: every mode answered "C") comes from `quality_data.py` and
`validate_shared.py --stories 20 --ctx 500,1000,2000,4000`, with an adapter trained with
`TRAIN_GLOB=quality_train.jsonl CHECKPOINT=1` (a few hundred steps). Output: `results/validate_shared_trained.json`.

## Files

| File | What it does |
|---|---|
| `infer.py` | Model loading, special tokens, and the decoding modes: fork heads, question per head, one stream, lead plus subagents |
| `train.py` | LoRA training on any `data/*.jsonl` set (`TRAIN_GLOB`, `BATCH`, steps as the first argument) |
| `data.py`, `squad_data.py`, `quality_data.py` | The toy set, SQuAD and QuALITY |
| `validate_squad.py`, `validate_shared.py`, `headcount_squad.py` | Evaluations; their outputs are in `results/` |
| `test_fork.py`, `test_fork_q.py` | Batched heads must decode exactly as each head run alone |
| `utils.py` | Shared helpers: JSON files, batched independent calls, scoring, 95% intervals |

Weights are not included: training takes under an hour.

Lint and format: `uvx ruff check . && uvx ruff format --check .`
