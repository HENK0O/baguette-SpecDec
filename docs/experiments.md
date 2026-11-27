# Benchmarks and draft training

Run the commands from the repository root. They assume the Baguette source and weights are in `../LLM`. The corresponding flags let you use different paths.

## Comparing methods from the command line

Start with standard decoding.

```bash
python scripts/baseline.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --prompt "Bonjour, je suis" \
  --max-new-tokens 32 --cache
```

Compare it with Automatic mode, which uses prompt lookup and needs only the target checkpoint.

```bash
python scripts/benchmark.py \
  --strategy auto \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --prompt "Bonjour, je suis" \
  --max-new-tokens 64 --draft-lengths 8 \
  --temperature 0.5 --top-k 20 --top-p 0.95
```

This strategy requires the cache and enables it automatically. To run the trained draft experiment, use this command.

```bash
python scripts/benchmark.py \
  --strategy draft \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --draft-checkpoint ../LLM/runs/specdec-draft-nano/distill-run1/draft-step3000.pt \
  --tokenizer ../LLM/tokenizer.json \
  --draft-tokenizer ../LLM/runs/specdec-draft-nano/tokenizer.json \
  --prompt "Bonjour, je suis" \
  --max-new-tokens 64 --draft-lengths 2 4 \
  --temperature 0.5 --top-k 20 --top-p 0.95 --cache
```

The output includes tokens per second, time to first token, acceptance rate, and the throughput ratio relative to standard decoding. A ratio above `1` means speculative decoding is faster.

Add `--greedy` to run a deterministic comparison. In this mode, the benchmark ignores temperature, top-k, and top-p, and checks whether the speculative output matches the target-only output. The flag also works with `scripts/experiments.py`.

A trained draft and the target must use **exactly the same tokenizer**. Using the same checkpoint for both can help check correctness. A speed comparison needs a separate draft that is cheaper to run.

## Nano draft experiments

The draft has **16.6 million parameters** and was distilled from the **123 million parameter** Baguette target. The Apple MPS trials used the cache, three prompts, three seeds per prompt, and up to 64 new tokens.

| Method | Median throughput | Relative speed | Proposed tokens accepted |
| --- | ---: | ---: | ---: |
| Target only | 63.81 tokens/s | 1.00× | — |
| Speculative, blocks of 2 | 40.18 tokens/s | 0.653× | 26.5 % |
| Speculative, blocks of 4 | 30.91 tokens/s | 0.536× | 13.3 % |

The cost of drafting and verification outweighed the benefit of the accepted proposals in this setup. The numbers describe this machine and prompt set. [Benchmark report](../bench_reports/nano-distilled-step3000-mps.md) · [CSV results](../bench_reports/nano-distilled-step3000-mps.csv) · [JSON results](../bench_reports/nano-distilled-step3000-mps.json)

### Cached decoding optimizations

The optimized engine saves one draft forward pass per block, reuses attention masks, and computes only the logits and probabilities it needs. It also sizes the cache for the request.

Across 18 MPS trials on October 28, 2026, speculative throughput improved by **24 to 25% over the previous version** while generating the same tokens. The target-only path also became faster and still outperformed the trained draft setup. Both the benchmark and the interface use these optimizations when the cache is enabled. [Before-and-after report](../bench_reports/cached-optimization-20261028.md)

## Training a compatible draft

The Baguette corpus at `../LLM/data/train.bin` uses a different tokenizer. Rebuild the corpus with the target model's tokenizer before training the draft.

```bash
python scripts/prepare_draft_corpus.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --output-dir ../LLM/data/draft-123m-tokenizer
```

Use an empty output directory. The re-encoded corpus was removed after the experiments to save space. This command recreates it from the local source text.

Run distillation with this command.

```bash
python scripts/distill_draft.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --data-dir ../LLM/data/draft-123m-tokenizer \
  --out-dir ../LLM/runs/specdec-draft-nano/distill \
  --steps 3000 --batch-size 8 --seq-len 128 --device auto
```

The weights and data stay in the local `LLM` directory. The example configuration shows how to run an experiment grid with `scripts/experiments.py`. [Example configuration](../configs/example.json)

## Reproducing the adaptive lookup measurements

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --previous-ref 6f8cc74 --device mps \
  --output results/adaptive-recheck.json
```

This benchmark compares Baguette alone, the old lookup engine, and the current engine. The historical reference must be available in Git. The results record a source hash. Formatting Python changes that hash even when it leaves the algorithm in place.

See the full protocols and raw data in the [benchmark index](../bench_reports/README.md).

[Back to the project](../README.md)
