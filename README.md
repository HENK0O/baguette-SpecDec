# baguette-SpecDec

Speculative decoding for [Baguette](https://github.com/HENK0O/baguette), with a local web interface for comparing throughput, latency, and generated text.

Baguette verifies several proposed tokens in one forward pass when it can. The project supports two modes.

| Mode | Where proposals come from | Results so far |
| --- | --- | --- |
| **Automatic** | Sequences found in the prompt or generated text | Speeds up copying and repetition. Falls back to standard decoding when no useful sequence is available. |
| **Trained draft** | A small nano model that shares Baguette's tokenizer | Experimental. The current draft was slower than Baguette alone in the benchmarks. |

The benchmarks measure decoding speed using the same Baguette weights.

## Getting started

Use **Python 3.9 or later** and a Baguette checkpoint. Baguette's source code, weights, and data live outside this repository.

The examples assume the following directory layout.

```text
Code/
├── LLM/                      # Baguette repository
│   ├── model.py
│   ├── baguette-123m-sft.pt   # exported model checkpoint
│   └── tokenizer.json
└── baguette-SpecDec/
```

Run these commands from `baguette-SpecDec`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/web_ui.py --baguette-source ../LLM
```

Open [localhost:8765](http://127.0.0.1:8765/). For a first run, keep **Automatique** (Automatic) and a block size of **8 tokens**, then click **Exemple de copie** (Copy example) followed by **Comparer** (Compare). The **Documentation** button explains the settings and metrics.

The server selects MPS, CUDA, or CPU based on the available hardware. On MPS it prepares common block sizes before printing `Interface prête` (Interface ready). It loads the nano draft when that mode is selected.

To use a different checkpoint or tokenizer, pass their paths explicitly.

```bash
python scripts/web_ui.py \
  --baguette-source /path/to/Baguette \
  --target-checkpoint /path/to/model.pt \
  --tokenizer /path/to/tokenizer.json
```

Press `Ctrl+C` to stop the server. If the port is in use, stop the existing server or choose another port with `--port 8766`. Run the script with `--help` to see all options.

## How decoding was sped up

**Automatic** mode uses *Prompt Lookup Decoding*. It indexes sequences in the prompt and the response as it is generated. When the current text matches a passage already seen, Baguette can verify multiple proposed tokens in a single pass using the attention cache.

1. **Find another continuation after a mismatch.** If Baguette chooses a different first token from the proposal, the engine uses that confirmed token to search for another matching passage.
2. **Check greedy choices together.** The GPU computes the most likely token at each position in the block. The program reads the choices back in one transfer and stops at the first mismatch.
3. **Batch the sampling filters.** For a reliable continuation, the engine applies temperature, top-k, and top-p across the block. It then draws tokens in order and stops at the first mismatch, preserving the order of random draws.

In **greedy** mode, the engine can verify a block as soon as the first token matches. It checks the second token inside the block, saving a separate forward pass. After a block is rejected, the engine uses two preliminary checks again until it accepts a full block. In sampling mode, it switches to one preliminary check after two full blocks are accepted.

## Benchmark results

The **24 greedy trials on Apple M5** compare Baguette alone and two versions of SpecDec using the same weights and attention cache. Each block is capped at 8 tokens. All three methods generated identical token sequences in these trials. Throughput ratios are the medians of three paired measurements in the same process.

| Workload | Target forward passes, baseline → previous → current | Throughput vs. Baguette alone | Throughput vs. previous SpecDec |
| --- | ---: | ---: | ---: |
| Copy the library passage | 64 → 11 → 9 | **5.34×** | **1.19×** |
| Repeated CSV | 64 → 15 → 12 | **4.15×** | **1.35×** |
| Copy the train passage | 64 → 23 → 19 | 2.85× | 1.06× |
| Organize a Python project | 64 → 64 → 63 | 0.94× | 1.01× |

Copying and repetition show the clearest gains. The engine makes fewer forward passes on all eight prompts, and throughput also depends on the cost of each block. The rain explanation runs slightly slower than the previous engine in these measurements. The Python prompt remains slower than Baguette alone.

The greedy verification report includes the test setup, raw measurements, and the command to reproduce them. [Greedy verification report](bench_reports/greedy-first-match-mps-20261127.md)

The earlier report covers 84 comparisons of block verification, including sampling trials. [Block verification report](bench_reports/lookup-blocks-mps-20261127.md)

## Repository layout

```text
specdec/        Decoding engines, sampling, and the attention cache
scripts/        Local web server, benchmarks, and training scripts
web/            HTML, CSS, and JavaScript for the interface
configs/        Example experiment configurations
tests/         Unit tests and integration tests with Baguette
bench_reports/  Benchmark reports and raw measurements
docs/          Decoding, experiment, and development guides
```

- [How decoding works](docs/decoding.md)
- [Benchmarks and draft training](docs/experiments.md)
- [Development and checks](docs/development.md)

The attention cache currently supports Baguette models configured with `hybrid=False`.

## Development

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
BAGUETTE_SOURCE=../LLM python -m unittest discover -s tests -v
```

The tests cover acceptance, rejection, end-of-sequence tokens, sampling, and cache updates. The integration tests build small models from Baguette's source code and run without checkpoints. GitHub Actions runs the checks on CPU.
