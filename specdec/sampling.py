"""Sampling shared by baseline and, later, speculative decoding.

The order matters: divide logits by temperature, restrict to top-k and top-p,
then normalize. Both draft and target must use the same policy in SpecDec.
"""

from __future__ import annotations

import torch


def seeded_generator(device: torch.device, seed: int) -> torch.Generator | None:
    """Use a local RNG where PyTorch supports one; MPS may require global RNG."""
    try:
        return torch.Generator(device=device.type).manual_seed(seed)
    except RuntimeError:
        torch.manual_seed(seed)
        return None


def probabilities(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Return a normalized distribution for one vocabulary vector [vocab]."""
    if logits.ndim != 1:
        raise ValueError("logits must have shape [vocab]")
    return probability_rows(logits, temperature, top_k, top_p)


def probability_rows(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    """Filter one or more vocabulary rows independently along the last axis."""
    if temperature <= 0:
        raise ValueError("temperature must be positive for stochastic sampling")
    if top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("top_k must be >= 0 and top_p must be in (0, 1]")

    scores = logits.float() / temperature
    if top_k:
        cutoff = torch.topk(scores, min(top_k, scores.size(-1))).values[..., -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if top_p < 1:
        sorted_scores, sorted_ids = torch.sort(scores, descending=True)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        remove = sorted_probs.cumsum(-1) - sorted_probs > top_p
        sorted_scores = sorted_scores.masked_fill(remove, -torch.inf)
        scores = torch.full_like(scores, -torch.inf).scatter(-1, sorted_ids, sorted_scores)
    return torch.softmax(scores, dim=-1)


def sample_token(
    logits: torch.Tensor,
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> int:
    if greedy:
        if logits.ndim != 1:
            raise ValueError("logits must have shape [vocab]")
        return int(torch.argmax(logits).item())
    probs = probabilities(logits, temperature, top_k, top_p)
    return int(torch.multinomial(probs, 1, generator=generator).item())
