# Adaptive decoding compared with the previous version

Measured on October 28, 2026, on Apple MPS with PyTorch 2.8.0 and Baguette SFT in FP32 with 122,710,784 parameters. The 60 trials include tokens, timings, counters, and method order. [Raw results](adaptive-lookup-mps-20261028.json)

## What changed

- After two fully accepted blocks, the engine reduces its preliminary checks from two to one. Baguette still chooses and verifies the remaining tokens, with one forward pass per verification block. A mismatch restores both checks. The cooldown after unproductive blocks remains in place.
- Short prompts can switch to speculative decoding after generation begins. The engine looks again after 32 generated tokens and every 16 tokens after that to detect repetitions in the output.
- The API and web interface report blocks with reduced preliminary checks and repetitions detected during generation. This version uses the existing checkpoint.

## Results

All 60 outputs match the target-only baseline and the previous version token for token. The “Adaptive / previous” column measures the benefit of this revision. “Adaptive / target” measures the overall speed relative to Baguette alone. Each cell gives the median of three paired throughput ratios. The ratios are calculated per trial before taking the median.

| Workload | Token limit | Mode | Adaptive / target | Adaptive / previous |
| --- | ---: | --- | ---: | ---: |
| Opening phrase (“Bonjour, je suis”) | 64 | Sampling | 0.978× | 1.016× |
| Opening phrase (“Bonjour, je suis”) | 64 | Greedy | 1.051× | 1.084× |
| Explain why it rains | 64 | Sampling | 0.993× | 1.142× |
| Explain why it rains | 64 | Greedy | 1.418× | 1.469× |
| Organize a Python project | 64 | Sampling | 0.978× | 0.995× |
| Organize a Python project | 64 | Greedy | 0.971× | 1.001× |
| Copy the bicycle passage | 64 | Sampling | 1.239× | 1.018× |
| Copy the bicycle passage | 64 | Greedy | 1.241× | 1.042× |
| Copy the library passage | 64 | Sampling | 1.559× | 1.143× |
| Copy the library passage | 64 | Greedy | 4.431× | 1.460× |
| Repeated code | 64 | Sampling | 1.289× | 0.996× |
| Repeated code | 64 | Greedy | 2.336× | 1.148× |
| Repeated CSV | 64 | Sampling | 1.720× | 1.036× |
| Repeated CSV | 64 | Greedy | 3.446× | 1.204× |
| Opening phrase, longer output | 128 | Sampling | 0.957× | 1.008× |
| Opening phrase, longer output | 128 | Greedy | 1.077× | 1.112× |
| Rain explanation, longer output | 128 | Sampling | 1.081× | 1.105× |
| Rain explanation, longer output | 128 | Greedy | 1.496× | 1.537× |
| Python project, longer output | 128 | Sampling | 0.984× | 0.993× |
| Python project, longer output | 128 | Greedy | 1.153× | 1.186× |

For the greedy library copy, generating 64 tokens took **11 target passes, compared with 17 in the previous engine and 64 in the baseline**. Throughput rose by 46% over the previous engine. For the greedy rain prompt, repetition detection cut forward passes from 64 to 42 with a 64-token budget, and from 71 to 45 with a 128-token budget. The longer run stopped early at the end-of-sequence token. Both versions retain Baguette's output, including repetitions.

## Cases with no speedup and limitations

The engine relies on finding reusable text. With sampling and a 64-token budget, all three open-ended prompts showed no median speedup over the target. For “Bonjour” with a 128-token budget, the median ratio was 0.957×, and one trial dropped to 0.910×. Repeated code with sampling ran at a median of 0.996× the previous engine.

Timing differences when the pass count is unchanged include bookkeeping overhead and measurement noise. Running the previous engine, the target, and the adaptive engine in one process still leaves some GPU timing variation. Some prompts can run slower.

These ten configurations reuse the seven prompts from the earlier development set and add three longer budgets for the open-ended prompts. They form a development comparison using the same model, and they measure speed. Repetitions in Baguette's output can be generated faster while retaining the same content.

## Protocol and reproduction

- Three methods were tested: target only with the cache, the lookup engine at commit `6f8cc74`, and the adaptive lookup engine. Both speculative engines use blocks of 8.
- Seven prompts used a budget of 64 tokens. The three open-ended prompts were also tested with a budget of 128. Both modes used seeds 0, 1, and 42. For greedy mode, the seeds label repetitions.
- Each method ran one full warmup per prompt and mode, excluded from throughput. Method order rotates across repetitions and is reversed for greedy mode.
- Sampling uses temperature 0.5, top-k 20, and top-p 0.95. Greedy mode ignores these settings.
- Timings exclude loading and include CPU lookup, cache operations, corrections, and repetition discovery.
- The script loads the lookup file from the older commit with the same shared dependencies. It records the old file's hash and the current engine's hash. A change to the engine during the measurements invalidates the run.
- All 44 tests passed, including rejection with reduced checks, EOS inside an adaptive block, output limits, late repetition discovery, and integration with the Baguette cache.

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --previous-ref 6f8cc74 --device mps \
  --output results/adaptive-recheck.json
```

The old reference must be available in Git history. The earlier measurements describe the implementation tested at that time. [Previous report](lookup-mps-20261028.md)

## Interface verification

The check used a temporary server on port 8767 and local weights. The form sent a request to `POST /api/compare`, the adaptive engine generated the output, and the page displayed the results and counters. The regular server on port 8765 stayed active.

| Case | Observation |
| --- | --- |
| First greedy copy trial after startup | MPS preparation took 1.05 s. Throughput rose from 74.47 to 272.85 tokens/s (3.66×). The outputs matched, with 11 / 0 forward passes and 8 verified blocks, including 6 with reduced preliminary checks. |
| Short rain prompt, greedy, 64 tokens | Throughput rose from 77.20 to 115.68 tokens/s (1.50×). The outputs matched, with 42 / 0 forward passes. The page reported “Répétition détectée pendant la génération” (Repetition detected during generation). |
| API and browser | The page, model information, and comparisons returned HTTP 200. The browser console showed no errors. |
| Settings and documentation | Controls were restored after generation. The interface disabled temperature, top-k, and top-p only in greedy mode and provided documentation about adaptive verification. |

These interface timings come from separate runs from the benchmark medians, which use a full warmup. MPS preparation reduces startup compilation overhead, and compilation and throughput can still vary. Both rain outputs are incorrect and repetitive. The optimization preserves the model's output.
