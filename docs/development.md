# Development

## Installation

Install the development dependencies from the repository root in a virtual environment.

```bash
python -m pip install -r requirements-dev.txt
```

Runtime dependencies are listed in `requirements.txt`. The development requirements add the pinned version of Ruff that GitHub Actions uses.

## Python style

```bash
ruff check .
ruff format --check .
```

Run the formatter to apply changes.

```bash
ruff format .
```

The Ruff configuration targets Python 3.9, sets a line length of 100 characters, sorts imports, and checks common errors. CLI scripts add the repository root to the import path before loading `specdec`. The configuration declares that exception in one place. [Ruff configuration](../pyproject.toml)

## Tests

```bash
BAGUETTE_SOURCE=../LLM python -m unittest discover -s tests -v
```

The tests run without large checkpoints. The cache tests build a small model using Baguette's `model.py`. If that file is unavailable, the runner skips the cache test class and runs the other tests.

The workflow checks out only `model.py` from a pinned Baguette revision and runs the tests on CPU with Python 3.11. It also checks formatting and imports. To test a different version of the architecture, update the reference in the workflow and rerun the tests. [GitHub Actions workflow](../.github/workflows/checks.yml)

## Performance measurements

The tests check correctness. Run benchmarks separately on the target hardware. [Experiment commands](experiments.md) · [Benchmark index](../bench_reports/README.md)

The raw results record a hash of the source used for the measurement. Formatting the code changes the hash. Keep historical hashes with their original results and record a new run when measuring a new revision.

## Local files

Git ignores virtual environments, caches, model weights, corpora, and outputs in `results/`. The reports in `bench_reports/` preserve the data needed to check their conclusions. The code and tests are usable without checkpoints.

[Back to the project](../README.md)
