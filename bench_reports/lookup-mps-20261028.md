# Automatic mode for copying and repeated text

Measured on October 28, 2026, on Apple MPS. The raw trials include full prompts, method order, tokens, and timings. [Raw results](lookup-mps-20261028.json) · [Reproduction script](../scripts/benchmark_lookup.py)

## Results

Automatic mode is faster on the copying and repetitive text cases tested. Short open-ended prompts use the target alone and incur a small bookkeeping overhead. **All 42 Automatic outputs match the baseline token for token** across sampling and greedy modes.

| Workload | Automatic / target, sampling | Automatic / target, greedy |
| --- | ---: | ---: |
| Opening phrase (“Bonjour, je suis”) | 0.999× | 0.969× |
| Explain why it rains | 0.986× | 0.970× |
| Organize a Python project | 0.984× | 0.964× |
| Copy the bicycle passage | 1.234× | 1.202× |
| Copy the library passage | 1.474× | 3.071× |
| Repeated code | 1.294× | 2.048× |
| Repeated CSV | 1.631× | 2.837× |

Each cell reports the median of three paired ratios. Sampling uses seeds 0, 1, and 42. In greedy mode, the seeds label repetitions and produce the same text.

For the library copy with sampling, median throughputs were **71.94 tokens/s for Baguette alone** and **106.07 tokens/s in Automatic mode**. In greedy mode, the medians were **81.82 and 251.25 tokens/s**, respectively. The nano draft was slower than the target-only baseline in every case in this benchmark.

The open-ended cases ran with zero verification blocks and zero draft calls. Their individual ratios ranged from 0.958× to 1.002×. Falling back to standard decoding avoids the large slowdown of the trained draft setup and still incurs some bookkeeping overhead.

## How Automatic mode speeds up decoding

The engine uses available text as the source of its proposals. A CPU index finds groups of 2 to 4 tokens in the prompt and the output generated so far. [Prompt lookup decoding](https://huggingface.co/docs/transformers/assisted_decoding#prompt-lookup-decoding)

The engine first chooses two tokens using ordinary Baguette steps. If they match a known continuation, it verifies the rest in a block. A mismatch keeps these steps on the standard decoding path. After an unproductive verification, a growing cooldown of 8 to 64 tokens pauses further attempts. In this version, a prompt shorter than 32 tokens with no known continuation uses standard generation for the entire request.

Automatic mode runs with the target model alone. The interface loads the trained draft only when the user selects it.

The greedy library copy at seed 42 generated 64 tokens with **17 Baguette forward passes and zero draft passes**, compared with 64 passes in the baseline. The nano draft setup needed 54 target passes and 105 draft passes on the same prompt.

## Sampling correctness

A copied proposal is deterministic. Given a proposal `c`, drawing `y` from the target distribution and accepting when `y == c` is equivalent to accepting with probability `p(c)`. On a mismatch, `y` already follows the residual distribution conditioned on `y != c`.

Every emitted token comes from a target choice. The engine uses the next logits only while the proposed prefix has been confirmed. On the first mismatch, the target choice replaces the proposal and the engine ignores later cache entries. The same logic uses argmax for greedy decoding.

Both paths use the same weights and sampling settings, so Baguette's mistakes and repetitions carry over. Some raw outputs continue past the instruction or repeat themselves. The benchmark measures how quickly the same outputs are produced.

## Protocol and limitations

- Baguette SFT with 122,710,784 parameters, local checkpoint `baguette-123m-sft.pt`, and FP32 precision.
- Apple MPS, PyTorch 2.8.0, and up to 64 new tokens. All methods use the cache.
- Automatic mode uses blocks of 8 and nano uses blocks of 2. Sampling uses temperature 0.5, top-k 20, and top-p 0.95.
- Seven prompts, two modes, and three seeds or repetitions, for 42 comparisons across three methods.
- One full warmup per method, prompt, and mode. Method order rotates and reverses across trials.
- Throughput excludes model loading and warmup. Automatic generation time includes lookup and fallback handling.

The prompts form a small development set. The copying and code examples helped explore the method. The second paragraph and CSV were added later. The library paragraph was chosen for the demo button after these measurements. The gains on repetitive inputs apply to these workloads.

All 38 tests passed, covering the distribution, seed behavior, rejection, EOS, cache boundaries, fallback, and lazy draft loading.

## Interface verification

The interface check covered selecting Automatic mode and a prompt, sending `POST /api/compare`, generating with the local checkpoint, and displaying the outputs and measurements.

| Step or case | Observation |
| --- | --- |
| Page and form | Automatic mode, block size 8, and cache enabled. Temperature, top-k, and top-p remain visible. |
| API | `GET /api/info` and all three tested `POST /api/compare` requests return HTTP 200. |
| Model loading | After the Automatic trials, `draft_parameters` is `null`. Selecting nano sets it to 16,619,136. |
| Open-ended prompt | The interface shows “Aucun bloc réutilisé” (No block reused), identical tokens, and 64 / 0 forward passes. The ratio is displayed as a timing difference. |
| Copy example after an open-ended trial | 67.93 to 95.14 tokens/s (1.40×). 5 verified blocks, 39 / 0 forward passes, and identical tokens. |
| First trial after restart without preparation | 71.31 to 52.92 tokens/s (0.74×), with MPS compilation overhead. |
| First trial after generic preparation | 3.30 s of startup preparation. Throughput then rose from 59.05 to 99.59 tokens/s (1.69×), with identical tokens. |
| Trained draft | Selecting it explicitly loads the model and reports its metrics separately. |
| Browser | No console errors were observed. |

Before accepting requests, the server prepares block shapes from 1 to 16 tokens on synthetic prefixes of 16 and 64 tokens. This preparation uses the BOS token and runs once at startup. The terminal reports its cost. The interface then runs a short 4-token warmup before each comparison and also shows total request time. Other shapes can still trigger MPS compilation, so cold-start performance varies by input. The main table reports throughput after a full warmup.

## Reproducing the results

```bash
python scripts/benchmark_lookup.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --include-draft \
  --draft-checkpoint ../LLM/runs/specdec-draft-nano/distill-run1/draft-step3000.pt \
  --draft-tokenizer ../LLM/runs/specdec-draft-nano/tokenizer.json \
  --device mps --output results/lookup-recheck.json
```

To compare the baseline and Automatic mode only, omit `--include-draft` and both draft paths. The weights are stored outside the repository.
