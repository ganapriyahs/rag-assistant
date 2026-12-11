# Inference Optimization: Quantizing Llama 3.2 3B for Local RAG

Does 4-bit quantization make a local LLM faster without making it worse?
I benchmarked Llama 3.2 3B at 8-bit (q8_0) and 4-bit (q4_K_M) on a laptop,
measuring speed, memory and answer quality separately, then used the results
to choose the model for this RAG assistant.

**Hardware:** MacBook Air, Apple M3, 8 GB unified memory (100 GB/s memory bandwidth) · **Runtime:** Ollama

## Results at a glance

| Metric | q8_0 | q4_K_M | Change |
|---|---|---|---|
| Decode speed | 26.2 tok/s | 41.9 tok/s | **1.60× faster** |
| Loaded memory | 3.95 GB | 2.55 GB | **35% less** |
| Prefill speed (~1,000 tokens) | 379 tok/s | 361 tok/s | 5% slower |
| Quiz accuracy (80 answers) | 87.5% | 90.0% | no measurable loss |
| Same answer as q8 | n/a | 94% (75/80) | |

fp16 (~6.4 GB) was also tested but did not fit in 8 GB alongside the
operating system: the machine swapped to disk and became unresponsive.
**Quantization is what makes this model deployable on this hardware at all.**

## Finding 1: Decode is memory-bandwidth bound

Generating each token requires reading every weight from memory once, so
decode speed ≈ memory bandwidth ÷ weight size:

| | Weights | Speed | Weights × speed |
|---|---|---|---|
| q8_0 | 3.4 GB | 26.2 tok/s | ~89 GB/s |
| q4_K_M | 2.0 GB | 41.9 tok/s | ~84 GB/s |

Both configurations reach 85–90% of the M3's 100 GB/s memory-bandwidth
peak: decode is limited by how fast weights can be moved, not by compute.
The speedup (1.60×) slightly trails the weight-size reduction (1.7×)
because q4 spends some time dequantizing weights, a cost that becomes
dominant in prefill (Finding 2).

Loaded memory (3.95 / 2.55 GB) also includes the KV cache and runtime
buffers; only the weights are read for each token.

## Finding 2: Prefill reverses the result

| Prompt tokens | q8_0 TTFT | q4_K_M TTFT | q4 vs q8 |
|---|---|---|---|
| ~157 | 0.41 s | 0.43 s | 7% slower |
| ~542 | 1.48 s | 1.54 s | 4% slower |
| ~1,022 | 2.70 s | 2.83 s | 5% slower |
| ~1,984 | 5.86 s | 6.33 s | 8% slower |

Prefill processes the whole prompt in parallel, so each weight read is reused
across hundreds of tokens and the bottleneck shifts from memory to **compute**.
Smaller weights no longer help, and q4 pays an extra cost to dequantize
weights before computing. Same model, same hardware, opposite winner,
depending on the inference phase.

Two further observations:
- Prefill is ~14× faster per token than decode (379 vs 26 tok/s): input
  tokens are cheap, output tokens are expensive.
- Prefill throughput falls ~10% at ~2,000 tokens in both models, consistent
  with attention cost growing quadratically with sequence length.

## Finding 3: q4 wins end-to-end for RAG

End-to-end latency = prefill time + output tokens ÷ decode speed.
q4 loses up to 0.48 s on prefill but saves 0.014 s per output token, so it
is faster overall once answers exceed **~35 tokens** (~9 tokens at a
1,000-token context).

Example (1,000-token retrieved context, 200-token answer):
**q8 10.3 s vs q4 7.6 s, 1.36× faster.** RAG answers are well past
the break-even point, so q4_K_M is the right default for this app.

## Quality evaluation method

- 20 multiple-choice questions on inference and ML concepts
  ([questions.json](questions.json)), scored by exact letter match.
- Answer order shuffled with 4 fixed seeds to control for position bias:
  80 answers per model. `temperature=0` makes every run reproducible
  (re-running produced identical results).
- A single run (seed 42) suggested q4 was worse (85% vs 90%); across all
  seeds, that gap disappeared. The one differing question was sensitive to
  answer position, not to quantization.
- The only stable errors (Q09, Q10) were made by both models, usually with
  the same wrong answer: limitations of the base model, not of quantization.

## Method notes

- Warm-up call before each model so load time is excluded.
- Median of repeated runs; answers capped at 128 tokens for decode tests.
- Each model unloaded (`keep_alive=0`) before the next, plus a 30 s cooldown
  (the fanless laptop throttles when hot).
- Prefill prompts start with a unique ID so Ollama cannot reuse a cached
  prefix and skip the work.

## Limitations

- One machine and one runtime (Ollama); results may differ on NVIDIA GPUs or vLLM.
- 20 questions test general knowledge, not retrieval-grounded answering.
- Prefill prompts used repeated filler text rather than real retrieved passages.
- Single-user only; batching and concurrent load not yet tested.

## Reproduce

```bash
ollama pull llama3.2:3b-instruct-q8_0
ollama pull llama3.2:3b-instruct-q4_K_M
python -m optim.bench                     # decode speed + memory
python -m optim.quality 42                # quality (repeat with seeds 1, 2, 3)
python -m optim.prefill                   # prefill / TTFT vs prompt length
```

Raw results: [baseline.json](baseline.json), [prefill.json](prefill.json),
and `quality_seed*.json`.