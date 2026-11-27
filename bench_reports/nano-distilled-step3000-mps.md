# First compatible draft on Apple MPS

Measured on September 22, 2026. [Raw CSV results](nano-distilled-step3000-mps.csv) · [Raw JSON results](nano-distilled-step3000-mps.json)

## Models and protocol

- Target model Baguette SFT with 122,710,784 parameters.
- The `nano` draft has 16,619,136 parameters and uses the same tokenizer as the target. It started with a 50-step pretraining pilot, followed by 3,000 distillation steps on 3,072,000 tokens. The final checkpoint had a validation KL divergence of about 2.44.
- Apple MPS with the KV cache enabled for both models.
- Sampling uses temperature 0.5, top-k 20, and top-p 0.95.
- Three French prompts, three seeds per prompt, up to 64 tokens, and one warmup run before measurement. Block sizes are K=2 and K=4.

| Method | Median throughput (tokens/s) | Median speedup | Median acceptance |
|---|---:|---:|---:|
| Target only | 63.81 | 1.00× | — |
| SpecDec K=2 | 40.18 | 0.653× | 26.5 % |
| SpecDec K=4 | 30.91 | 0.536× | 13.3 % |

**The draft setup was slower than target-only decoding** in these trials. For K=2, individual speed ratios ranged from 0.615× to 0.820×. The acceptance rate was too low to offset the cost of draft forward passes and verification. Validation KL divergence fell during training, and this checkpoint still yielded no speedup.

These results describe this machine and a small prompt set. One prompt stopped before 64 tokens for some seeds. The CSV records the exact token count for each run. Speed ratios are calculated per trial and summarized by their median. Broader claims about performance would require more prompts, more repetitions, and a better-trained draft.
