# Cached decoding optimizations

Measured on October 28, 2026, comparing `c683099` with engine revision `d5e5468` using the same checkpoints. [Raw sampling results](cached-optimization-20261028-sampling.json) · [Raw greedy results](cached-optimization-20261028-greedy.json)

## Measured results

Speculative throughput increased by **24 to 25% over the previous version** in these MPS trials. The target-only path also benefited from the changes and remained faster than decoding with the draft.

| Block | Previous median throughput | Updated median throughput | Median paired speedup | Updated / target only |
| --- | ---: | ---: | ---: | ---: |
| K=2 | 41.40 tokens/s | 50.58 tokens/s | 1.239× | 0.683× |
| K=4 | 31.89 tokens/s | 39.71 tokens/s | 1.250× | 0.541× |

The reported gain is the median of the new-to-old ratios calculated for each trial. It can differ from the ratio of the two median throughputs. The updated target-only baseline gained around 14 to 15%. Comparisons against the target use this updated baseline.

## Changes

- The draft skips the forward pass after its final proposal before verification. On full acceptance, the engine processes that proposal together with the bonus token. On rejection, it processes only the correction.
- The engine builds one causal mask for all layers. A single token can attend directly to its full prefix. Prefill uses attention's native causal mask.
- Prefill and draft catch-up project only the final hidden state onto the vocabulary. Verification keeps all the logits it needs.
- Target distributions are computed on demand, so proposals after a rejection are skipped when converting logits to probabilities.
- The cache is sized to the prompt and generation budget.

Draft forward passes drop from `proposals + blocks` to `proposals`. The median reduction is 33.6% for K=2 and 20.4% for K=4. For example, the first K=2 trial produced the same 64 tokens while reducing draft calls from 138 to 92.

For “Bonjour, je suis” (4 tokens) with a budget of 64 new tokens, the two FP32 KV caches use **2.52 MiB instead of 19 MiB**. The engine allocates 68 positions instead of 512. This estimate covers only cache keys and values and uses the dimensions of the two models.

## Protocol and correctness

- Target model Baguette SFT with 122,710,784 parameters.
- Distilled nano draft with 16,619,136 parameters and the same tokenizer.
- Apple MPS and PyTorch 2.8.0. Both versions use the same weights and precision.
- Three short prompts, seeds 0, 1, and 2, up to 64 new tokens, and K=2 and K=4, for a total of 18 paired sampling comparisons.
- Temperature 0.5, top-k 20, and top-p 0.95. Each method runs one full warmup per prompt and block size. The order of the four methods alternates across trials, covering the old and new target-only and speculative paths.
- Timings cover generation after model loading. Both versions exclude the initial cache allocation.

All **18 speculative outputs and 18 baseline outputs** match before and after the change, token for token. An additional greedy check uses three prompts, K=1, 2, and 4, and a 32-token budget. All nine speculative outputs match the target-only baseline and the previous version. The best greedy ratio was 0.811× at K=1, below the 1× target-only baseline.

All 28 tests passed. The new cases check final-token projections, cache preservation, rejections across multiple seeds, a proposed and rejected EOS, bonus tokens, and the exact end of the context window.

These measurements apply to the tested models, machine, and prompts. The speculative engine improved, and the target-only baseline remained faster with this draft. The low acceptance rate is a reason to evaluate a better-trained draft.

For the cached engine, `target_seconds` and `draft_seconds` now measure model forward passes only. The previous `target_seconds` also included converting all logits into probabilities. The table uses total generation time, which is comparable between the two versions.

## Reproducing the comparison

Run from the repository with the local model weights available.

```bash
python scripts/benchmark_cached_revision.py \
  --reference c683099 \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --draft-checkpoint ../LLM/runs/specdec-draft-nano/distill-run1/draft-step3000.pt \
  --tokenizer ../LLM/tokenizer.json \
  --draft-tokenizer ../LLM/runs/specdec-draft-nano/tokenizer.json \
  --device mps --output results/recheck-sampling.json
```

For the greedy check, add `--greedy --max-new-tokens 32 --draft-lengths 1 2 4 --seeds 0` and use a different output file. The script reloads only `cache.py` and `cached_generation.py` from the specified Git revision. The two versions share sampling functions and result types. The JSON files record the optimized kernel hashes, settings, trial order, tokens, and raw timings.
