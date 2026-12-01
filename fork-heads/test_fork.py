"""Forking K heads off one shared prompt cache must equal copying the cache K times and decoding each head alone."""
import json

from infer import fork_generate, load


def main():
    tok, model = load()
    for line in list(open("data/test.jsonl"))[:5]:
        tasks = json.loads(line)["tasks"]
        shared, s1 = fork_generate(model, tok, tasks)
        copied, s2 = fork_generate(model, tok, tasks, share=False)
        alone, _ = fork_generate(model, tok, tasks, batched=False)
        assert shared == copied == alone, (tasks, shared, copied, alone)
        assert s1["kv_bytes"] < s2["kv_bytes"], (s1, s2)
        print(f"ok {len(shared)} heads: {shared}  kv {s1['kv_bytes'] // 1024} KiB shared vs {s2['kv_bytes'] // 1024} KiB copied")
    print("test_fork passed")


if __name__ == "__main__":
    main()
