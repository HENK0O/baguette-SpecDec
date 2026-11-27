# baguette-SpecDec

Speculative decoding for [Baguette](https://github.com/HENK0O/baguette), with a local web interface for comparing throughput, latency, and generated text.

Baguette verifies several proposed tokens in one forward pass when it can. The project supports two modes.

| Mode | Where proposals come from | Results so far |
| --- | --- | --- |
| **Automatic** | Sequences found in the prompt or generated text | Speeds up copying and repetition. Falls back to standard decoding when no useful sequence is available. |
| **Trained draft** | A small nano model that shares Baguette's tokenizer | Experimental. The current draft was slower than Baguette alone in the benchmarks. |

The benchmarks measure decoding speed using the same Baguette weights.

## Demo

![The Baguette interface comparing 1.064 s with 0.455 s for the same output](docs/assets/specdec-demo-clean.png)

*In this greedy decoding run on Apple MPS, SpecDec produced the same output as Baguette alone in 0.455 s instead of 1.064 s.*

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

Open [localhost:8765](http://127.0.0.1:8765/). For a first run, keep **Automatic** and a block size of **8 tokens**, then choose **Copy example** and click **Compare**. **Documentation** explains the settings and results. Use **FR / EN** to switch the interface language.

Open **Advanced settings** to change the block size or sampling settings. After a run, **Benchmark details** shows tokens per second, time to first token, and model calls.

The server selects MPS, CUDA, or CPU based on the available hardware. On MPS it prepares common block sizes before printing `Interface ready`. It loads the nano draft when that mode is selected.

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

## How much faster is it?

In the library example, copying the passage took about **2.51 seconds with Baguette alone** and **0.47 seconds with SpecDec**. Both runs generated the same text.

| What Baguette was asked to do | Generation speed with SpecDec |
| --- | ---: |
| Copy a paragraph about a library | **5.34× as fast** |
| Continue a repeating table | **4.15× as fast** |
| Copy a paragraph about a train | 2.85× as fast |
| Explain how to organize a Python project | About 6% slower |

Each row compares SpecDec with Baguette alone. **2× as fast** means the model produces the same output in half the time. Copying and repeating text show the clearest gains. Open-ended writing can be slower because there may be little text to reuse.

The benchmark ran on an Apple M5 with the model already loaded. It used Greedy mode, which always picks the most likely next token, and capped blocks at 8 tokens. All 24 trials produced identical output tokens across the methods tested. The table uses the median of three paired speed ratios per prompt. The example times are medians for each method. [Full results and reproduction steps](bench_reports/greedy-first-match-mps-20261127.md)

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
