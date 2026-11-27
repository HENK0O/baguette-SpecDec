# Greedy verification after the first confirmed token

Measured on November 27, 2026, on Apple M5 with macOS 27.3, MPS, and PyTorch 2.8.0. The model is Baguette SFT 123M in FP32. All three methods use the same weights, tokenizer, and attention cache.

## What changed

Revision `316fd28` performs two individual token checks on a continuation it has little evidence for. The second check requires a separate Baguette forward pass before block verification begins.

The updated engine can move this check into the greedy verification block once the first token matches. The causal mask preserves the context for each position. The engine emits confirmed tokens up to the first mismatch and writes the correction at that position in the cache.

A rejected block restores both preliminary checks until the engine accepts a full block. A rejection at the second token restores the second check immediately. The existing fallback policy for unproductive blocks still applies to later positions. In sampling mode, the engine keeps both preliminary checks until it has accepted two full blocks.

## Results

All three methods produced identical token sequences across the **24 greedy trials**. Forward pass counts include the initial pass over the prompt. Throughput ratios are the medians of three paired trials. The last column gives the range of the three ratios against the previous engine.

| Workload | Target passes, baseline → previous → current | Current / Baguette alone | Current / previous | Range vs. previous |
| --- | ---: | ---: | ---: | ---: |
| Opening phrase (“Bonjour, je suis”) | 64 → 59 → 58 | 1.020× | 1.401× | 1.035× to 2.105× |
| Explain why it rains | 64 → 42 → 39 | 1.664× | 0.958× | 0.880× to 1.190× |
| Organize a Python project | 64 → 64 → 63 | 0.941× | 1.013× | 1.012× to 1.029× |
| Copy the bicycle passage | 64 → 49 → 47 | 1.370× | 1.078× | 0.959× to 1.080× |
| Copy the library passage | 64 → 11 → 9 | 5.338× | 1.191× | 1.087× to 1.228× |
| Repeated CSV | 64 → 15 → 12 | 4.146× | 1.351× | 1.323× to 1.423× |
| Copy the train passage | 64 → 23 → 19 | 2.849× | 1.060× | 1.005× to 1.223× |
| Market hours | 25 → 22 → 21 | 1.157× | 1.089× | 1.041× to 1.121× |

The library copy and repeated CSV were faster than the previous engine in all three trials, with median gains of **19%** and **35%**, respectively. Forward passes fell on all eight prompts, from **855 to 804** across the 24 trials. The rain prompt illustrates that forward passes vary in cost. It went from 42 to 39 passes, yet its median throughput was slightly below the previous engine. For “Bonjour, je suis”, the timing spread and the reduction of just one pass make it difficult to attribute the throughput gain to the change.

The raw results include prompts, execution order, timings, the `early_greedy_blocks` counter, and every token sequence. [Raw results](greedy-first-match-mps-20261127.json)

## Protocol

- Eight prompts, a budget of 64 new tokens, and three repetitions per prompt. The seeds 0, 1, and 42 identify repetitions in greedy mode.
- Three methods ran in one process. The baseline generates one token at a time with the cache. Both speculative engines use blocks of up to 8 tokens. The two speculative versions differ in how they run verification on top of the same cache.
- Each method ran one full warmup per prompt. Execution order rotated across the three repetitions. Throughput excludes loading and warmup and includes proposal lookup and corrections.
- Other GPU workloads ran on the Mac at times. Timing varies even when forward pass counts are identical. The counts provide a separate measure of work. These prompts come from the previous report and are used to compare revisions.

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --device mps --previous-ref 316fd28 --extended --mode greedy \
  --workloads greeting rain python copy-demo copy-library repeated-csv new-copy alternatives \
  --block-length 8 --output results/greedy-first-match.json
```

## Trial with blocks of 16 tokens

Two repetitive workloads were rerun with a 16-token limit for both speculative engines. All six outputs matched Baguette alone. Timings are paired across methods at that limit. The measurements at 8 and 16 tokens came from separate sessions.

| Workload | Target passes, baseline → previous → current | Current / Baguette alone | Current / previous |
| --- | ---: | ---: | ---: |
| Copy the library passage | 64 → 7 → 5 | 8.689× | 1.512× |
| Repeated CSV | 64 → 12 → 10 | 3.880× | 1.187× |

With the current engine, raising the block limit from 8 to 16 cut forward passes from 9 to 5 on the library copy and from 12 to 10 on the CSV. CSV throughput remained variable. One trial with 16-token blocks ran at 0.69× the speed of the previous engine at the same width. The default remains 8 tokens.

To reproduce this trial, use `--workloads copy-library repeated-csv --block-length 16` in the command above. [Raw results for blocks of 16](greedy-first-match-mps-20261127-k16.json)

## Sampling check

Four comparisons on the Python and library prompts with seeds 0 and 42 produced the same tokens and forward pass counts as before the change. These trials check sampling behavior. Throughput varied across the sampling trials.

To reproduce them, use `--mode sampling --workloads python copy-library --seeds 0 42 --block-length 8`. [Raw sampling results](greedy-first-match-mps-20261127-sampling.json)
