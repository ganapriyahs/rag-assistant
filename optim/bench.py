import json
import statistics
import time

import requests

OLLAMA = "http://localhost:11434"

# fp16 (~6.4 GB) left out on purpose: it exceeds an 8 GB MacBook Air's memory
# and caused the system to swap and hang. That result is itself a finding.
MODELS = [
    "llama3.2:3b-instruct-q8_0",
    "llama3.2:3b-instruct-q4_K_M",
]
PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "What is quantization in machine learning?",
    "Summarize the benefits of batching for LLM inference.",
]
RUNS = 3
MAX_TOKENS = 128      # cap answer length so runs are comparable and bounded
COOLDOWN_S = 30       # MacBook Air has no fan; let it cool between models
NS = 1e9              # Ollama reports durations in nanoseconds


def generate(model, prompt):
    r = requests.post(
        f"{OLLAMA}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": MAX_TOKENS, "temperature": 0},
        },
        timeout=300,
    )
    r.raise_for_status()
    d = r.json()
    return {
        "ttft_s": d["prompt_eval_duration"] / NS,
        "tok_per_s": d["eval_count"] / (d["eval_duration"] / NS),
        "total_s": d["total_duration"] / NS,
    }


def memory_gb(model):
    """How much memory the loaded model occupies, and how much is on the GPU."""
    r = requests.get(f"{OLLAMA}/api/ps", timeout=10)
    for m in r.json().get("models", []):
        if m["name"] == model:
            return round(m["size"] / 1e9, 2), round(m["size_vram"] / 1e9, 2)
    return None, None


def unload(model):
    """keep_alive=0 tells Ollama to free the model from memory immediately."""
    requests.post(f"{OLLAMA}/api/generate",
                  json={"model": model, "keep_alive": 0}, timeout=60)


def main():
    results = {}
    for idx, model in enumerate(MODELS):
        print(f"\n=== {model} ===", flush=True)

        generate(model, "hi")  # warm-up: load time excluded from measurements
        size_gb, gpu_gb = memory_gb(model)
        print(f"  loaded: {size_gb} GB total, {gpu_gb} GB on GPU", flush=True)

        rows = []
        total = len(PROMPTS) * RUNS
        for p in PROMPTS:
            for _ in range(RUNS):
                rows.append(generate(model, p))
                print(f"  run {len(rows)}/{total}: "
                      f"{rows[-1]['tok_per_s']:.1f} tok/s", flush=True)

        summary = {k: round(statistics.median(r[k] for r in rows), 3)
                   for k in rows[0]}
        summary["memory_gb"] = size_gb
        summary["gpu_memory_gb"] = gpu_gb
        results[model] = summary
        print(f"  median: {summary}", flush=True)

        unload(model)
        if idx < len(MODELS) - 1:
            print(f"  cooling down {COOLDOWN_S}s...", flush=True)
            time.sleep(COOLDOWN_S)

    with open("optim/baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved optim/baseline.json")


if __name__ == "__main__":
    main()