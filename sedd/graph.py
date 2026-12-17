"""CTMC transition graphs for Score Entropy Discrete Diffusion (SEDD).

Implements:
    - UniformGraph: symmetric uniform transition over N discrete tokens.
    - AbsorbingGraph: absorbing [MASK] transition over N tokens + 1 mask state.

Convention:
    Q(x, y) is the instantaneous transition rate from state x to state y,
    so rows sum to zero: sum_y Q(x, y) = 0.
"""

from __future__ import annotations

import abc
import math
import torch
import torch.nn.functional as F


class Graph(abc.ABC):
    """Base class for factorized CTMC transition graphs."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        """Total number of discrete states per coordinate (including [MASK] if any)."""

    @property
    @abc.abstractmethod
    def absorb(self) -> bool:
        """Whether this graph has an absorbing [MASK] state."""

    @abc.abstractmethod
    def rate(self, x: torch.Tensor) -> torch.Tensor:
        """Return Q(y, x) for all y in {0..dim-1}, shaped (*x.shape, dim).

        Note: In the reverse CTMC and Score Entropy loss, we need the column
        Q(y, x) = rate of jumping FROM y TO x.
        """

    @abc.abstractmethod
    def transition(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Return p_{t|0}(y | x) = exp(sigma * Q)_{x, y}, shaped (*x.shape, dim)."""

    @abc.abstractmethod
    def sample_transition(self, x0: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Sample x_t ~ p_{t|0}(. | x0) given cumulative noise sigma."""

    @abc.abstractmethod
    def sample_limit(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Sample from the stationary / prior distribution p_base."""

    @abc.abstractmethod
    def staggered_score(
        self, x0: torch.Tensor, xt: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute exact conditional concrete score p_{t|0}(y | x0) / p_{t|0}(xt | x0)
        for all y in {0..dim-1}, shaped (*xt.shape, dim).
        """

    @abc.abstractmethod
    def score_entropy(
        self,
        log_score: torch.Tensor,
        sigma: torch.Tensor,
        xt: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-coordinate Denoising Score Entropy (without outer sigma_rate factor).

        Args:
            log_score: predicted log concrete score log s_theta(xt, t), (*xt.shape, dim)
            sigma: cumulative noise sigma_bar(t), broadcastable to xt.shape
            xt: corrupted tokens, (*xt.shape)
            x0: clean tokens, (*xt.shape)

        Returns:
            Tensor of shape (*xt.shape) containing the non-negative DSE loss per coordinate.
        """

    @abc.abstractmethod
    def reverse_step_euler(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute one reverse Euler transition distribution p_{s|t}(. | xt), (*xt.shape, dim)."""

    @abc.abstractmethod
    def reverse_step_analytic(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute one reverse Analytic (Tweedie tau-leaping) transition distribution (*xt.shape, dim)."""

    @abc.abstractmethod
    def prior_kl(self, x0: torch.Tensor, sigma_max: torch.Tensor) -> torch.Tensor:
        """Analytical KL divergence D_KL(p_{1|0}(. | x0) || p_base) per coordinate."""

    def rate_matrix(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Explicit (dim, dim) rate matrix Q where Q[x, y] is rate from x -> y."""
        idx = torch.arange(self.dim, device=device)
        # rate(idx) returns Q(y, x) at [x, y], so transpose gives Q[x, y]
        return self.rate(idx).transpose(0, 1)


def _expand_sigma(sigma: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while sigma.ndim < target_ndim:
        sigma = sigma.unsqueeze(-1)
    return sigma


class UniformGraph(Graph):
    """Uniform transition graph: Q = (1/N) 1 1^T - I."""

    def __init__(self, vocab_size: int):
        super().__init__(vocab_size)

    @property
    def dim(self) -> int:
        return self.vocab_size

    @property
    def absorb(self) -> bool:
        return False

    def rate(self, x: torch.Tensor) -> torch.Tensor:
        # Q(y, x) = 1/N for y != x, -(N-1)/N for y == x
        N = self.dim
        edge = torch.full((*x.shape, N), 1.0 / N, device=x.device, dtype=torch.float32)
        edge.scatter_(-1, x.unsqueeze(-1), -(N - 1.0) / N)
        return edge

    def transition(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        N = self.dim
        s = _expand_sigma(sigma.float(), x.ndim + 1)
        alpha = torch.exp(-s)
        off_diag = (1.0 - alpha) / N
        probs = off_diag.expand(*x.shape, N).clone()
        diag = (alpha + off_diag).expand(*x.shape, 1)
        probs.scatter_(-1, x.unsqueeze(-1), diag)
        return probs

    def sample_transition(self, x0: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        s = _expand_sigma(sigma.float(), x0.ndim)
        # With prob (1 - exp(-sigma)), replace by uniform random token in {0..N-1}
        move_prob = -torch.expm1(-s)
        move_mask = torch.rand_like(x0, dtype=torch.float32) < move_prob
        rand_tokens = torch.randint(0, self.dim, x0.shape, device=x0.device, dtype=x0.dtype)
        return torch.where(move_mask, rand_tokens, x0)

    def sample_limit(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.dim, shape, device=device, dtype=torch.long)

    def staggered_score(
        self, x0: torch.Tensor, xt: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        N = self.dim
        s = _expand_sigma(sigma.float(), xt.ndim + 1)
        # p_same / p_diff = 1 + N / (exp(sigma) - 1)
        # p_diff / p_same = (exp(sigma) - 1) / (exp(sigma) - 1 + N)
        expm1_s = torch.expm1(s).clamp_min(1e-12)
        ratio_same_over_diff = 1.0 + N / expm1_s
        ratio_diff_over_same = expm1_s / (expm1_s + N)

        same_mask = (xt == x0).unsqueeze(-1)
        # Default fill: if xt == x0 -> ratio_diff_over_same; if xt != x0 -> 1.0
        scores = torch.where(
            same_mask,
            ratio_diff_over_same.expand(*xt.shape, N),
            torch.ones((*xt.shape, N), device=xt.device, dtype=torch.float32),
        )
        # At y == x0: if xt == x0 -> 1.0; if xt != x0 -> ratio_same_over_diff
        val_at_x0 = torch.where(
            same_mask,
            torch.ones((*xt.shape, 1), device=xt.device, dtype=torch.float32),
            ratio_same_over_diff.expand(*xt.shape, 1),
        )
        scores.scatter_(-1, x0.unsqueeze(-1), val_at_x0)
        return scores

    def score_entropy(
        self,
        log_score: torch.Tensor,
        sigma: torch.Tensor,
        xt: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        N = self.dim
        target_ratio = self.staggered_score(x0, xt, sigma)  # (*xt.shape, N)
        score = torch.exp(log_score.clamp(max=20.0))

        # Mask out diagonal y == xt
        not_diag = 1.0 - F.one_hot(xt, num_classes=N).float()
        # K(a) = a * (log(a) - 1)
        k_term = target_ratio * (torch.log(target_ratio.clamp_min(1e-12)) - 1.0)
        per_y = score - target_ratio * log_score + k_term
        # Weight by Q(y, xt) = 1/N for y != xt
        loss = (per_y * not_diag).sum(dim=-1) / N
        return loss

    def reverse_step_euler(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        N = self.dim
        ds = _expand_sigma(dsigma.float(), xt.ndim + 1)
        not_diag = 1.0 - F.one_hot(xt, num_classes=N).float()
        probs = (ds / N) * score * not_diag
        probs = probs.clamp(min=0.0)
        off_sum = probs.sum(dim=-1, keepdim=True)
        # If step size causes sum > 1, renormalize off-diagonal probabilities safely
        scale = torch.where(off_sum > 1.0, 1.0 / off_sum.clamp_min(1e-12), torch.ones_like(off_sum))
        probs = probs * scale
        stay = (1.0 - probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
        probs.scatter_(-1, xt.unsqueeze(-1), stay)
        return probs

    def reverse_step_analytic(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        """Exact Tweedie tau-leaping step for UniformGraph.

        E = alpha I + ((1 - alpha)/N) 1 1^T, where alpha = exp(-dsigma).
        E^{-1} = alpha^{-1} I - ((alpha^{-1} - 1)/N) 1 1^T.
        p_{s|t}(y | xt) = E_{y, xt} * (E^{-1} s)_y.
        """
        N = self.dim
        ds = _expand_sigma(dsigma.float(), xt.ndim + 1)
        alpha = torch.exp(-ds)
        inv_alpha = torch.exp(ds)

        # Ensure score at xt equals 1.0 by definition of concrete score p_t(xt)/p_t(xt) = 1
        s = score.clone()
        s.scatter_(-1, xt.unsqueeze(-1), 1.0)

        # (E^{-1} s)_y = inv_alpha * s_y - ((inv_alpha - 1) / N) * sum_z s_z
        s_sum = s.sum(dim=-1, keepdim=True)
        e_inv_s = inv_alpha * s - ((inv_alpha - 1.0) / N) * s_sum

        # E_{y, xt} = (1 - alpha)/N for y != xt, alpha + (1 - alpha)/N for y == xt
        e_col = self.transition(xt, dsigma)
        probs = (e_col * e_inv_s).clamp(min=0.0)
        z = probs.sum(dim=-1, keepdim=True)
        probs = torch.where(z > 1e-12, probs / z.clamp_min(1e-12), F.one_hot(xt, N).float())
        return probs

    def prior_kl(self, x0: torch.Tensor, sigma_max: torch.Tensor) -> torch.Tensor:
        """Exact D_KL(p_{1|0}(. | x0) || Uniform(N)) per coordinate."""
        N = self.dim
        s = _expand_sigma(sigma_max.float(), x0.ndim)
        alpha = torch.exp(-s)
        p_diff = (1.0 - alpha) / N
        p_same = alpha + p_diff
        kl = p_same * torch.log((p_same * N).clamp_min(1e-12)) + (N - 1) * p_diff * torch.log(
            (p_diff * N).clamp_min(1e-12)
        )
        return kl.expand_as(x0.float())


class AbsorbingGraph(Graph):
    """Absorbing [MASK] transition graph over N tokens + 1 [MASK] token (index N)."""

    def __init__(self, vocab_size: int):
        super().__init__(vocab_size)
        self.mask_id = vocab_size

    @property
    def dim(self) -> int:
        return self.vocab_size + 1

    @property
    def absorb(self) -> bool:
        return True

    def rate(self, x: torch.Tensor) -> torch.Tensor:
        # Q(y, x):
        #   if x == mask_id: 1 for y != mask_id, 0 for y == mask_id
        #   if x != mask_id: -1 for y == x, 0 elsewhere
        S = self.dim
        is_mask = (x == self.mask_id).unsqueeze(-1)
        mask_col = torch.ones((*x.shape, S), device=x.device, dtype=torch.float32)
        mask_col[..., self.mask_id] = 0.0
        non_mask_col = -F.one_hot(x, num_classes=S).float()
        return torch.where(is_mask, mask_col, non_mask_col)

    def transition(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        S = self.dim
        s = _expand_sigma(sigma.float(), x.ndim + 1)
        alpha = torch.exp(-s)
        move_prob = -torch.expm1(-s)

        probs = torch.zeros((*x.shape, S), device=x.device, dtype=torch.float32)
        probs.scatter_(-1, x.unsqueeze(-1), alpha.expand(*x.shape, 1))
        probs[..., self.mask_id] += move_prob.squeeze(-1)
        # If x is already mask_id, alpha + (1 - alpha) = 1 at mask_id automatically!
        return probs

    def sample_transition(self, x0: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        s = _expand_sigma(sigma.float(), x0.ndim)
        move_prob = -torch.expm1(-s)
        move_mask = torch.rand_like(x0, dtype=torch.float32) < move_prob
        return torch.where(move_mask, torch.full_like(x0, self.mask_id), x0)

    def sample_limit(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return torch.full(shape, self.mask_id, device=device, dtype=torch.long)

    def staggered_score(
        self, x0: torch.Tensor, xt: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        S = self.dim
        s = _expand_sigma(sigma.float(), xt.ndim + 1)
        # For xt == mask_id: ratio at y == x0 is 1 / (exp(sigma) - 1), 1 at mask_id, 0 else
        # For xt != mask_id: only xt == x0 is reachable; ratio is 1 at x0, (exp(sigma)-1) at mask_id
        expm1_s = torch.expm1(s).clamp_min(1e-12)
        inv_expm1 = 1.0 / expm1_s

        scores = torch.zeros((*xt.shape, S), device=xt.device, dtype=torch.float32)
        is_mask = (xt == self.mask_id).unsqueeze(-1)

        # When xt == mask_id
        mask_scores = torch.zeros_like(scores)
        mask_scores.scatter_(-1, x0.unsqueeze(-1), inv_expm1.expand(*xt.shape, 1))
        mask_scores[..., self.mask_id] = 1.0

        # When xt != mask_id (xt == x0)
        clean_scores = F.one_hot(xt, num_classes=S).float()
        clean_scores[..., self.mask_id] = expm1_s.squeeze(-1)

        return torch.where(is_mask, mask_scores, clean_scores)

    def score_entropy(
        self,
        log_score: torch.Tensor,
        sigma: torch.Tensor,
        xt: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Absorbing Denoising Score Entropy per coordinate.

        Only coordinates where xt == mask_id have non-zero Q(y, xt) for y != xt.
        For those coordinates:
            loss = sum_{y != M} s_theta(xt, t)_y
                   - ratio * log s_theta(xt, t)_{x0}
                   + ratio * (log(ratio) - 1)
        where ratio = 1 / (exp(sigma) - 1).
        """
        s = _expand_sigma(sigma.float(), xt.ndim)
        expm1_s = torch.expm1(s).clamp_min(1e-12)
        ratio = 1.0 / expm1_s

        is_mask = (xt == self.mask_id).float()

        # Sum of predicted scores over non-mask tokens y in {0..N-1}
        non_mask_log_score = log_score[..., : self.vocab_size]
        pos_term = torch.exp(non_mask_log_score.clamp(max=20.0)).sum(dim=-1)

        # Negative term at y = x0
        log_s_x0 = non_mask_log_score.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        neg_term = ratio * log_s_x0

        # Constant K(ratio) = ratio * (log(ratio) - 1)
        const_term = ratio * (torch.log(ratio.clamp_min(1e-12)) - 1.0)

        return is_mask * (pos_term - neg_term + const_term)

    def reverse_step_euler(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        S = self.dim
        ds = _expand_sigma(dsigma.float(), xt.ndim + 1)
        is_mask = (xt == self.mask_id).unsqueeze(-1)

        # If xt == mask_id, jump to y != mask_id with prob dsigma * score_y
        jump_probs = torch.zeros((*xt.shape, S), device=xt.device, dtype=torch.float32)
        jump_probs[..., : self.vocab_size] = (ds * score[..., : self.vocab_size]).clamp(min=0.0)
        off_sum = jump_probs[..., : self.vocab_size].sum(dim=-1, keepdim=True)
        scale = torch.where(off_sum > 1.0, 1.0 / off_sum.clamp_min(1e-12), torch.ones_like(off_sum))
        jump_probs[..., : self.vocab_size] *= scale
        jump_probs[..., self.mask_id] = (1.0 - jump_probs[..., : self.vocab_size].sum(dim=-1)).clamp(min=0.0)

        stay_probs = F.one_hot(xt, num_classes=S).float()
        return torch.where(is_mask, jump_probs, stay_probs)

    def reverse_step_analytic(
        self, xt: torch.Tensor, score: torch.Tensor, dsigma: torch.Tensor
    ) -> torch.Tensor:
        """Exact Tweedie tau-leaping step for AbsorbingGraph.

        For xt == mask_id and y != mask_id:
            p_{s|t}(y | mask) = (exp(dsigma) - 1) * score_y
        """
        S = self.dim
        ds = _expand_sigma(dsigma.float(), xt.ndim + 1)
        is_mask = (xt == self.mask_id).unsqueeze(-1)
        factor = torch.expm1(ds).clamp(min=0.0)

        jump_probs = torch.zeros((*xt.shape, S), device=xt.device, dtype=torch.float32)
        jump_probs[..., : self.vocab_size] = (factor * score[..., : self.vocab_size]).clamp(min=0.0)
        off_sum = jump_probs[..., : self.vocab_size].sum(dim=-1, keepdim=True)
        scale = torch.where(off_sum > 1.0, 1.0 / off_sum.clamp_min(1e-12), torch.ones_like(off_sum))
        jump_probs[..., : self.vocab_size] *= scale
        jump_probs[..., self.mask_id] = (1.0 - jump_probs[..., : self.vocab_size].sum(dim=-1)).clamp(min=0.0)

        stay_probs = F.one_hot(xt, num_classes=S).float()
        return torch.where(is_mask, jump_probs, stay_probs)

    def prior_kl(self, x0: torch.Tensor, sigma_max: torch.Tensor) -> torch.Tensor:
        """Exact D_KL(p_{1|0}(. | x0) || p_base) where p_base puts (1-eps) on [MASK]
        and eps/N on each token (with eps = exp(-sigma_max)).
        """
        N = self.vocab_size
        s = _expand_sigma(sigma_max.float(), x0.ndim)
        eps = torch.exp(-s)
        # p_{1|0} has eps on x0 and (1-eps) on mask_id
        # p_base  has eps/N on each token and (1-eps) on mask_id
        # => D_KL = eps * log(N)
        return (eps * math.log(N)).expand_as(x0.float())


def build_graph(name: str, vocab_size: int) -> Graph:
    name = name.lower()
    if name == "uniform":
        return UniformGraph(vocab_size)
    if name in ("absorbing", "absorb", "mask"):
        return AbsorbingGraph(vocab_size)
    raise ValueError(f"Unknown graph type: {name}")
