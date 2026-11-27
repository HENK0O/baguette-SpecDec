# How decoding works

Standard decoding produces one token at a time with the target model. Automatic mode indexes short groups of tokens to find continuations in the prompt and the text generated so far. [Prompt lookup decoding](https://huggingface.co/docs/transformers/assisted_decoding#prompt-lookup-decoding)

In greedy mode, block verification starts as soon as the first token matches the proposal. After a rejection, the engine restores the second preliminary check until it accepts a full block. In sampling mode, the engine keeps the second check until it has accepted two full blocks. For short prompts, the engine looks again after generating 32 tokens, then every 16 tokens until it finds a reusable continuation.

Token choices come from Baguette's distributions. The engine keeps proposed tokens while they agree with Baguette. At the first mismatch, it emits Baguette's choice as the correction, discards the rest of the block, and moves the cache back to the correct position. This preserves the target distribution in both greedy and sampling modes.

If the first chosen token differs from the proposal, the index can look for a suffix of at least three tokens that includes that choice. Another occurrence may provide at least three more proposals to verify. In greedy mode, the engine computes the argmax for the entire block at once. In sampling mode, it can compute the filters together and draw tokens in order up to the first mismatch. This avoids consuming random draws for rejected suffixes.

With a trained draft, acceptance follows the rule `min(1, p(x) / q(x))`, where `p` is the target probability and `q` is the draft probability. A residual distribution supplies the correction on rejection. Both engines reuse the attention key-value cache to avoid recomputing the entire prefix.

## Where to find the code

| File | Purpose |
| --- | --- |
| [`baseline.py`](../specdec/baseline.py) | Standard decoding without a cache, used as a simple reference. |
| [`cached_generation.py`](../specdec/cached_generation.py) | Standard and speculative decoding with a cache. |
| [`lookup.py`](../specdec/lookup.py) | Index of reusable sequences, adaptive checks, and fallback. |
| [`speculative.py`](../specdec/speculative.py) | Acceptance and correction with a draft model. |
| [`sampling.py`](../specdec/sampling.py) | Temperature, top-k, top-p, and token sampling. |
| [`cache.py`](../specdec/cache.py) | Writing and repositioning the attention cache. |
| [`loader.py`](../specdec/loader.py) | Loading weights and checking tokenizer compatibility. |

## Current limitations

The cache supports Baguette models with `hybrid=False`. DeltaNet's recurrent state still needs support. The loader uses Baguette's architecture from `model.py`, so the project is specific to Baguette.

Automatic mode depends on sequences already present in the text. When there is nothing useful to copy, it falls back to standard decoding and can incur a small overhead. It uses the same weights and can produce the same errors and repetitions as Baguette.

[Back to the project](../README.md)
