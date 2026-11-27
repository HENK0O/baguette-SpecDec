# Block verification and alternative continuations

Measured on November 27, 2026, on Apple M5 with macOS 27.3, MPS, and PyTorch 2.8.0. The model is Baguette SFT 123M in FP32. All three methods use the same checkpoint, tokenizer, generation settings, and attention cache.

## Results

All three methods produced identical tokens across 84 comparisons. Each table cell reports the median of three paired throughput ratios. The previous version is commit `1573964`.

| Workload | Token limit | Mode | Current / Baguette alone | Current / previous |
| --- | ---: | --- | ---: | ---: |
| Opening phrase (“Bonjour, je suis”) | 64 | Sampling | 1.008× | 0.933× |
| Opening phrase (“Bonjour, je suis”) | 64 | Greedy | 1.198× | 1.115× |
| Explain why it rains | 64 | Sampling | 1.260× | 1.076× |
| Explain why it rains | 64 | Greedy | 1.421× | 1.002× |
| Organize a Python project | 64 | Sampling | 0.930× | 0.974× |
| Organize a Python project | 64 | Greedy | 0.935× | 0.705× |
| Copy the bicycle passage | 64 | Sampling | 0.889× | 0.730× |
| Copy the bicycle passage | 64 | Greedy | 1.261× | 0.977× |
| Copy the library passage | 64 | Sampling | 1.463× | 0.987× |
| Copy the library passage | 64 | Greedy | 4.493× | 1.289× |
| Repeated code | 64 | Sampling | 1.454× | 0.872× |
| Repeated code | 64 | Greedy | 2.558× | 0.999× |
| Repeated CSV | 64 | Sampling | 1.622× | 0.988× |
| Repeated CSV | 64 | Greedy | 3.871× | 1.083× |
| Opening phrase (“Bonjour, je suis”) | 128 | Sampling | 0.910× | 1.630× |
| Opening phrase (“Bonjour, je suis”) | 128 | Greedy | 1.128× | 0.999× |
| Explain why it rains | 128 | Sampling | 1.143× | 1.022× |
| Explain why it rains | 128 | Greedy | 1.591× | 1.103× |
| Organize a Python project | 128 | Sampling | 0.811× | 0.767× |
| Organize a Python project | 128 | Greedy | 1.086× | 0.926× |
| Meal ideas | 96 | Sampling | 1.024× | 0.983× |
| Meal ideas | 96 | Greedy | 0.960× | 1.135× |
| List or tuple | 96 | Sampling | 1.084× | 0.970× |
| List or tuple | 96 | Greedy | 1.228× | 0.883× |
| Copy the train passage | 64 | Sampling | 2.370× | 1.021× |
| Copy the train passage | 64 | Greedy | 2.440× | 0.927× |
| Market hours | 64 | Sampling | 1.111× | 1.082× |
| Market hours | 64 | Greedy | 0.994× | 1.095× |

The engine verified **8 blocks** found by a second lookup after choosing the first token. It saved one Baguette forward pass in five trials compared with the previous version. Both versions made the same number of forward passes in the other 79 trials.

By median throughput, this version outperformed Baguette alone on 11 of 14 greedy cases and 10 of 14 sampling cases. Both speculative versions needed 11 passes for 64 tokens on the greedy library copy. The updated engine beat the previous one in all three trials on that prompt, with a median gain of 29%. The train copy in sampling mode beat the baseline on all three seeds. Its median gain of 2% over the previous engine was within the observed variation. The table includes results near and below 1×.

## Changes

- The first token chosen by the target can help find a different occurrence in the text index. The resulting continuation goes through the usual verification path. The `redirected_blocks` counter records blocks verified after this lookup. The acceptance statistics for such a block include the first token, which has already been confirmed.
- In greedy mode, the engine uses a vectorized argmax and a single transfer to retrieve the choices for the rest of the block. It emits the confirmed prefix and any correction, then ignores later positions.
- In sampling mode, the engine computes distributions together when it uses the reduced preliminary check and has at least three positions left to verify. It still draws tokens in order and stops advancing the random generator at a rejection.

### Verification cost in isolation

On an MPS tensor with 7 rows of 16,384 random FP32 logits, taking the argmax and reading one scalar at each position took a median of **2.432 ms**. Taking the argmax for the block and reading the results once took **0.324 ms**. Filtering and sampling went from **13.834 to 10.301 ms** when the filters were batched. These measurements cover the seven positions of a fully accepted block and exclude the model forward pass. They come from 24 alternating pairs after three warmup pairs. Both variants returned the same choices for each pair given the same seed. During full generation, batched filtering can compute rows that are discarded after a rejection.

## Protocol

- 14 prompt and output length configurations, two modes, and three seeds (0, 1, and 42). For greedy decoding, the seeds label repetitions.
- Both speculative versions use blocks of 8. Sampling uses temperature 0.5, top-k 20, and top-p 0.95. The baseline produces one token at a time with the same cache.
- One warmup generation per method, configuration, and mode. The order rotates across trials. Throughput excludes loading and warmup and includes lookup, cache operations, verification, and sampling.
- The machine was also running a compilation job at times. Timings vary even when the forward pass count is identical. Ratios close to 1× are inconclusive. Repetitive prompts show the clearest gains.
- The raw data includes trial order, timings, token sequences, and engine hashes. [Raw results](lookup-blocks-mps-20261127.json)

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --device mps --previous-ref 1573964 --extended \
  --output results/lookup-blocks-recheck.json
```
