"""Denoising Score Entropy (DSE) training loss and NELBO likelihood evaluator."""

from __future__ import annotations

import torch
import torch.nn as nn

from sedd.graph import Graph
from sedd.noise import NoiseSchedule


def compute_dse_loss(
    model: nn.Module,
    graph: Graph,
    noise: NoiseSchedule,
    x0: torch.Tensor,
    sampling_eps: float = 1e-3,
    t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample Denoising Score Entropy loss (unbiased NELBO integrand).

    Args:
        model: network mapping (xt, sigma_bar) -> log_score of shape (*xt.shape, graph.dim)
        graph: UniformGraph or AbsorbingGraph
        noise: NoiseSchedule
        x0: clean discrete data of shape (B, ...)
        sampling_eps: minimum time t_min to avoid t=0 singularity
        t: optional pre-sampled times of shape (B,)

    Returns:
        Tensor of shape (B,) containing per-sample DSE loss summed over data dimensions.
    """
    batch_size = x0.shape[0]
    device = x0.device

    if t is None:
        # Stratified uniform sampling in [sampling_eps, 1.0] for lower variance
        u = (torch.arange(batch_size, device=device, dtype=torch.float32) + torch.rand(batch_size, device=device)) / batch_size
        t = sampling_eps + (1.0 - sampling_eps) * u

    sigma_bar, sigma_rate = noise(t)
    xt = graph.sample_transition(x0, sigma_bar)
    log_score = model(xt, sigma_bar)

    # Per-coordinate DSE loss
    coord_loss = graph.score_entropy(log_score, sigma_bar, xt, x0)

    # Multiply by instantaneous noise rate sigma(t) and integrate over (1 - sampling_eps)
    rate_expanded = sigma_rate
    while rate_expanded.ndim < coord_loss.ndim:
        rate_expanded = rate_expanded.unsqueeze(-1)

    weighted = rate_expanded * coord_loss * (1.0 - sampling_eps)
    # Sum over all non-batch dimensions
    return weighted.reshape(batch_size, -1).sum(dim=-1)


@torch.no_grad()
def estimate_nelbo(
    model: nn.Module,
    graph: Graph,
    noise: NoiseSchedule,
    x0: torch.Tensor,
    num_mc: int = 32,
    sampling_eps: float = 1e-3,
) -> torch.Tensor:
    """Monte Carlo estimate of the continuous-time NELBO (NLL upper bound in nats).

    Uses stratified time grid over [sampling_eps, 1.0] for low-variance integration,
    plus the analytical prior KL term at t = 1.0.

    Returns:
        Tensor of shape (B,) containing NELBO in nats per sample.
    """
    model.eval()
    batch_size = x0.shape[0]
    device = x0.device

    total_dse = torch.zeros(batch_size, device=device, dtype=torch.float32)
    # Stratified time points across num_mc evaluations
    for k in range(num_mc):
        t_low = sampling_eps + (1.0 - sampling_eps) * (k / num_mc)
        t_high = sampling_eps + (1.0 - sampling_eps) * ((k + 1) / num_mc)
        t = t_low + (t_high - t_low) * torch.rand(batch_size, device=device)
        total_dse += compute_dse_loss(model, graph, noise, x0, sampling_eps=sampling_eps, t=t)

    dse_integral = total_dse / num_mc
    sigma_max = noise.total_noise(torch.ones(batch_size, device=device))
    prior_kl = graph.prior_kl(x0, sigma_max).reshape(batch_size, -1).sum(dim=-1)
    return dse_integral + prior_kl
