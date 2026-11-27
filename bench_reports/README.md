# Benchmark reports

Each report records the measurement date and the engine version tested. The raw data includes the prompts, timings, and counters behind the results. The model weights are stored outside this repository.

| Report | Comparison | Raw data |
| --- | --- | --- |
| [Greedy verification after the first token, November 27, 2026](greedy-first-match-mps-20261127.md) | Early verification, previous engine, and target only on Apple M5 | [Blocks of 8](greedy-first-match-mps-20261127.json), [blocks of 16](greedy-first-match-mps-20261127-k16.json), [sampling](greedy-first-match-mps-20261127-sampling.json) |
| [Block verification, November 27, 2026](lookup-blocks-mps-20261127.md) | Updated engine, previous engine, and target only on Apple M5 across 84 trials | [JSON](lookup-blocks-mps-20261127.json) |
| [Adaptive lookup, October 28, 2026](adaptive-lookup-mps-20261028.md) | Adaptive engine, previous lookup, and target only across 60 MPS trials | [JSON](adaptive-lookup-mps-20261028.json) |
| [First Automatic mode, October 28, 2026](lookup-mps-20261028.md) | Lookup, nano draft, and target only across 42 MPS trials | [JSON](lookup-mps-20261028.json) |
| [Cache optimizations, October 28, 2026](cached-optimization-20261028.md) | Cached engine before and after optimization | [Sampling](cached-optimization-20261028-sampling.json), [greedy](cached-optimization-20261028-greedy.json) |
| [Distilled nano draft](nano-distilled-step3000-mps.md) | Target only and the draft after 3,000 distillation steps | [JSON](nano-distilled-step3000-mps.json), [CSV](nano-distilled-step3000-mps.csv) |

The adaptive lookup trials used revision `4adf0e6`, before the code was reformatted. The hashes in the raw files identify the source actually measured. [Measured revision](https://github.com/HENK0O/baguette-SpecDec/tree/4adf0e6)

Performance depends on the prompt, decoding mode, and hardware. These reports use a small development set and include cases that yielded no speedup.

[Back to the project](../README.md)
