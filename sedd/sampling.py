"""Samplers for Score Entropy Discrete Diffusion (SEDD).

Implements:
    - Euler CTMC sampler (tau-leaping)
    - Analytic (Tweedie tau-leaping) sampler
    - Conditional Infilling (arbitrary fixed token mask)
"""

from __future__ import annotations

from typing import Callable
import torch

from sedd.graph import Graph
from sedd.noise import NoiseSchedule


def _sample_categorical(probs: torch.Tensor) -> torch.Tensor:
    """Sample from categorical distributions along the last dimension."""
    probs = probs.clamp(min=0.0)
    z = probs.sum(dim=-1, keepdim=True)
    probs = probs / z.clamp_min(1e-12)
    flat = probs.reshape(-1, probs.shape[-1])
    samples = torch.multinomial(flat, num_samples=1).squeeze(-1)
    return samples.reshape(probs.shape[:-1])


@torch.no_grad()
def sample_sedd(
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    graph: Graph,
    noise: NoiseSchedule,
    shape: tuple[int, ...],
    steps: int = 64,
    sampler: str = "analytic",
    eps: float = 1e-3,
    denoise: bool = True,
    device: torch.device | str = "cpu",
    cond_tokens: torch.Tensor | None = None,
    cond_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate discrete samples from a SEDD model (or exact oracle score).

    Args:
        score_fn: callable (xt, sigma_bar) -> score s(xt, t) = exp(log_score) of shape (*shape, graph.dim)
        graph: UniformGraph or AbsorbingGraph
        noise: NoiseSchedule
        shape: sample shape (B, ...)
        steps: number of reverse diffusion steps (NFE)
        sampler: "analytic" (Tweedie tau-leaping) or "euler"
        eps: final time t_min
        denoise: whether to apply a final denoising projection at t = eps
        device: target torch.device
        cond_tokens: optional clean tokens of shape `shape` for conditional infilling
        cond_mask: optional boolean mask of shape `shape` (True = observed/fixed token)

    Returns:
        Sampled discrete tensor of shape `shape` with values in {0..vocab_size-1}.
    """
    device = torch.device(device)
    x = graph.sample_limit(shape, device=device)

    if cond_tokens is not None and cond_mask is not None:
        cond_tokens = cond_tokens.to(device)
        cond_mask = cond_mask.to(device).bool()
        x = torch.where(cond_mask, cond_tokens, x)

    timesteps = torch.linspace(1.0, eps, steps + 1, device=device)

    for i in range(steps):
        t = timesteps[i].expand(shape[0])
        s = timesteps[i + 1].expand(shape[0])

        sigma_t = noise.total_noise(t)
        sigma_s = noise.total_noise(s)
        dsigma = (sigma_t - sigma_s).clamp_min(0.0)

        score = score_fn(x, sigma_t)

        if sampler == "analytic":
            probs = graph.reverse_step_analytic(x, score, dsigma)
        elif sampler == "euler":
            probs = graph.reverse_step_euler(x, score, dsigma)
        else:
            raise ValueError(f"Unknown sampler: {sampler}")

        x = _sample_categorical(probs)

        if cond_tokens is not None and cond_mask is not None:
            x = torch.where(cond_mask, cond_tokens, x)

    if denoise:
        t_final = torch.full((shape[0],), eps, device=device)
        sigma_final = noise.total_noise(t_final)
        score = score_fn(x, sigma_final)

        if graph.absorb:
            # Resolve any remaining [MASK] tokens by sampling from normalized score over vocab
            is_mask = x == graph.mask_id
            if is_mask.any():
                vocab_scores = score[..., : graph.vocab_size].clamp(min=1e-12)
                resolved = _sample_categorical(vocab_scores)
                x = torch.where(is_mask, resolved, x)
        else:
            # One final analytic denoising step to t = 0
            probs = graph.reverse_step_analytic(x, score, sigma_final)
            x = _sample_categorical(probs)

        if cond_tokens is not None and cond_mask is not None:
            x = torch.where(cond_mask, cond_tokens, x)

    return x
