import json
import statistics
import time
import uuid

import requests

from optim.bench import OLLAMA, MODELS, unload, COOLDOWN_S, NS

# ~25 tokens of RAG-style context, repeated to build long prompts
FILLER = ("Retrieved context: inference engineering studies how to serve large "
          "language models efficiently, trading off latency, throughput, memory "
          "and cost. ")
REPS = [4, 20, 40, 80]   # roughly 100, 500, 1000, 2000 prompt tokens
RUNS = 3
NUM_CTX = 4096           # room for the longest prompt (default may truncate)


def prefill(model, reps):
    # Unique id at the START so Ollama can't reuse a cached prefix
    prompt = (f"[run {uuid.uuid4()}]\n" + FILLER * reps +
              "\nQuestion: summarize the context in one sentence.")
    r = requests.post(
        f"{OLLAMA}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"num_predict": 1, "temperature": 0,
                          "num_ctx": NUM_CTX}},
        timeout=300,
    )
    r.raise_for_status()
    d = r.json()
    tokens = d["prompt_eval_count"]
    seconds = d["prompt_eval_duration"] / NS
    return tokens, seconds, tokens / seconds


def main():
    results = {}
    for idx, model in enumerate(MODELS):
        print(f"\n=== {model} ===", flush=True)
        prefill(model, 4)  # warm-up with the same num_ctx (changing it reloads)
        results[model] = []
        for reps in REPS:
            rows = [prefill(model, reps) for _ in range(RUNS)]
            tokens = rows[0][0]
            ttft = statistics.median(r[1] for r in rows)
            tps = statistics.median(r[2] for r in rows)
            results[model].append({"prompt_tokens": tokens,
                                   "ttft_s": round(ttft, 3),
                                   "prefill_tok_per_s": round(tps, 1)})
            print(f"  {tokens:5d} tokens -> TTFT {ttft:.3f}s, "
                  f"{tps:.0f} tok/s", flush=True)
        unload(model)
        if idx < len(MODELS) - 1:
            print(f"  cooling down {COOLDOWN_S}s...", flush=True)
            time.sleep(COOLDOWN_S)

    with open("optim/prefill.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved optim/prefill.json")


if __name__ == "__main__":
    main()