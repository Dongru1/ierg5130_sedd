"""Noise schedules for Continuous-Time Discrete Diffusion (SEDD).

Implements LogLinearNoise and GeometricNoise following Lou, Meng & Ermon (ICML 2024).
"""

from __future__ import annotations

import abc
import math
import torch
import torch.nn as nn


class NoiseSchedule(nn.Module, abc.ABC):
    """Base class for continuous-time noise schedules.

    Defines:
        rate_noise(t)  = sigma(t)  >= 0
        total_noise(t) = sigma_bar(t) = int_0^t sigma(s) ds
    """

    @abc.abstractmethod
    def rate_noise(self, t: torch.Tensor) -> torch.Tensor:
        """Instantaneous noise rate sigma(t)."""

    @abc.abstractmethod
    def total_noise(self, t: torch.Tensor) -> torch.Tensor:
        """Cumulative noise sigma_bar(t) = int_0^t sigma(s) ds."""

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (sigma_bar(t), sigma(t))."""
        return self.total_noise(t), self.rate_noise(t)


class LogLinearNoise(NoiseSchedule):
    """Log-linear noise schedule (default in SEDD).

    sigma_bar(t) = -log(1 - (1 - eps) * t)
    sigma(t)     = (1 - eps) / (1 - (1 - eps) * t)

    Properties:
        exp(-sigma_bar(t)) = 1 - (1 - eps) * t
        At t = 0: exp(-sigma_bar(0)) = 1
        At t = 1: exp(-sigma_bar(1)) = eps
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be in (0, 1), got {eps}")
        self.eps = eps

    def rate_noise(self, t: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.eps) / (1.0 - (1.0 - self.eps) * t)

    def total_noise(self, t: torch.Tensor) -> torch.Tensor:
        return -torch.log1p(-(1.0 - self.eps) * t)


class GeometricNoise(NoiseSchedule):
    """Geometric noise schedule.

    sigma_bar(t) = sigma_min^(1 - t) * sigma_max^t
    sigma(t)     = sigma_bar(t) * log(sigma_max / sigma_min)
    """

    def __init__(self, sigma_min: float = 1e-4, sigma_max: float = 20.0):
        super().__init__()
        if not (0.0 < sigma_min < sigma_max):
            raise ValueError("Require 0 < sigma_min < sigma_max")
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.log_ratio = math.log(sigma_max / sigma_min)

    def total_noise(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_min * torch.exp(t * self.log_ratio)

    def rate_noise(self, t: torch.Tensor) -> torch.Tensor:
        return self.total_noise(t) * self.log_ratio


def build_noise_schedule(name: str, **kwargs) -> NoiseSchedule:
    name = name.lower()
    if name in ("loglinear", "log_linear"):
        return LogLinearNoise(**kwargs)
    if name == "geometric":
        return GeometricNoise(**kwargs)
    raise ValueError(f"Unknown noise schedule: {name}")
