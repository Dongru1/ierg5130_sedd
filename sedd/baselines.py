"""Baseline discrete generative models for empirical comparison against SEDD.

Implements:
    1. AutoregressiveTransformer: causal Transformer with exact NLL and sequential sampling.
    2. D3PMAbsorbing: discrete-time absorbing diffusion (Austin et al., NeurIPS 2021)
       with x0-parameterization, exact discrete-time VLB, and reverse sampling.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from sedd.models import AdaLNTransformerBlock, SinusoidalTimeEmbedding


class AutoregressiveTransformer(nn.Module):
    """Causal Autoregressive Transformer baseline with exact likelihood evaluation."""

    def __init__(
        self,
        seq_len: int,
        vocab_size: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.bos_id = vocab_size

        self.token_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, L: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """Predict next-token logits of shape (B, L, vocab_size) given clean sequence x0."""
        B, L = x0.shape
        bos = torch.full((B, 1), self.bos_id, device=x0.device, dtype=torch.long)
        inp = torch.cat([bos, x0[:, :-1]], dim=1)
        h = self.token_emb(inp) + self.pos_emb[:, :L, :]
        mask = self._causal_mask(L, x0.device)
        h = self.encoder(h, mask=mask)
        return self.head(self.norm(h))

    def compute_nll(self, x0: torch.Tensor) -> torch.Tensor:
        """Return exact negative log-likelihood in nats per sample, shape (B,)."""
        logits = self.forward(x0)
        nll = F.cross_entropy(logits.reshape(-1, self.vocab_size), x0.reshape(-1), reduction="none")
        return nll.reshape(x0.shape[0], -1).sum(dim=-1)

    @torch.no_grad()
    def sample(self, num_samples: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Sequential ancestral sampling of shape (num_samples, seq_len)."""
        self.eval()
        device = torch.device(device)
        x = torch.full((num_samples, self.seq_len), self.bos_id, device=device, dtype=torch.long)
        out = torch.zeros((num_samples, self.seq_len), device=device, dtype=torch.long)

        for pos in range(self.seq_len):
            inp = x[:, : pos + 1]
            h = self.token_emb(inp) + self.pos_emb[:, : pos + 1, :]
            mask = self._causal_mask(pos + 1, device)
            h = self.encoder(h, mask=mask)
            logits = self.head(self.norm(h[:, -1, :]))
            probs = F.softmax(logits, dim=-1)
            tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            out[:, pos] = tok
            if pos + 1 < self.seq_len:
                x[:, pos + 1] = tok
        return out


class D3PMAbsorbing(nn.Module):
    """Discrete-Time Absorbing Diffusion (D3PM, Austin et al., NeurIPS 2021).

    Uses linear cumulative masking schedule alpha_bar_t = 1 - t / T for t = 1..T,
    where q(x_t = x_0 | x_0) = alpha_bar_t and q(x_t = [MASK] | x_0) = 1 - alpha_bar_t.
    """

    def __init__(
        self,
        seq_len: int,
        vocab_size: int,
        num_timesteps: int = 128,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.num_states = vocab_size + 1
        self.T = num_timesteps

        self.token_emb = nn.Embedding(self.num_states, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.time_emb = SinusoidalTimeEmbedding(d_model)
        self.blocks = nn.ModuleList([
            AdaLNTransformerBlock(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.head = nn.Linear(d_model, vocab_size)

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        """Cumulative survival probability at integer step t in {0..T}."""
        return (1.0 - t.float() / self.T).clamp(min=0.0, max=1.0)

    def predict_x0_logits(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict clean token logits p_theta(x_0 | x_t, t), shape (B, L, vocab_size)."""
        B, L = xt.shape
        x = self.token_emb(xt) + self.pos_emb[:, :L, :]
        # Pass t/T + eps into sinusoidal time embedding
        c = self.time_emb(t.float() / self.T + 1e-4)
        for blk in self.blocks:
            x = blk(x, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.head(x)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar(t).view(-1, 1)
        mask = torch.rand_like(x0, dtype=torch.float32) > ab
        return torch.where(mask, torch.full_like(x0, self.mask_id), x0)

    def compute_loss(self, x0: torch.Tensor) -> torch.Tensor:
        """Exact absorbing D3PM VLB training loss (equivalent to weighted cross-entropy on masked tokens)."""
        B, L = x0.shape
        device = x0.device
        t = torch.randint(1, self.T + 1, (B,), device=device)
        xt = self.q_sample(x0, t)
        logits = self.predict_x0_logits(xt, t)

        is_mask = (xt == self.mask_id).float()
        ce = F.cross_entropy(logits.reshape(-1, self.vocab_size), x0.reshape(-1), reduction="none").reshape(B, L)

        # Exact D3PM absorbing VLB weight:
        # For linear schedule alpha_bar_t = 1 - t/T, for a masked position at step t,
        # the unmasking probability q(x_{t-1} = x_0 | x_t = M, x_0) = (alpha_bar_{t-1} - alpha_bar_t) / (1 - alpha_bar_t) = 1 / t.
        # Summing over t = 1..T gives E_t [ T * (1/t) * CE_masked ] = exact discrete-time NELBO!
        weight = (self.T / t.float()).view(B, 1)
        return (weight * is_mask * ce).sum(dim=-1)

    @torch.no_grad()
    def estimate_nelbo(self, x0: torch.Tensor, num_mc: int = 32) -> torch.Tensor:
        """Monte Carlo estimate of exact discrete-time D3PM NELBO in nats."""
        self.eval()
        B = x0.shape[0]
        device = x0.device
        total = torch.zeros(B, device=device)
        # Stratified integer timesteps
        steps = torch.linspace(1, self.T, num_mc, device=device).round().long().clamp(1, self.T)
        for t_val in steps:
            t = torch.full((B,), int(t_val.item()), device=device, dtype=torch.long)
            xt = self.q_sample(x0, t)
            logits = self.predict_x0_logits(xt, t)
            is_mask = (xt == self.mask_id).float()
            ce = F.cross_entropy(logits.reshape(-1, self.vocab_size), x0.reshape(-1), reduction="none").reshape(B, -1)
            weight = (self.T / t.float()).view(B, 1)
            total += (weight * is_mask * ce).sum(dim=-1)
        return total / num_mc

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        steps: int | None = None,
        device: torch.device | str = "cpu",
        cond_tokens: torch.Tensor | None = None,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reverse absorbing D3PM sampling with optional zero-shot arbitrary-mask infilling."""
        self.eval()
        device = torch.device(device)
        x = torch.full((num_samples, self.seq_len), self.mask_id, device=device, dtype=torch.long)

        if cond_tokens is not None and cond_mask is not None:
            cond_tokens = cond_tokens.to(device)
            cond_mask = cond_mask.to(device).bool()
            x = torch.where(cond_mask, cond_tokens, x)

        n_steps = steps if steps is not None else self.T
        ts = torch.linspace(self.T, 1, n_steps, device=device).round().long().clamp(1, self.T)

        for idx in range(len(ts)):
            t_cur = ts[idx]
            t_prev = ts[idx + 1] if idx + 1 < len(ts) else torch.tensor(0, device=device)
            t_batch = torch.full((num_samples,), int(t_cur.item()), device=device, dtype=torch.long)
            logits = self.predict_x0_logits(x, t_batch)
            p_x0 = F.softmax(logits, dim=-1)

            ab_t = self.alpha_bar(t_cur).item()
            ab_s = self.alpha_bar(t_prev).item()
            unmask_prob = (ab_s - ab_t) / max(1.0 - ab_t, 1e-8)

            is_mask = x == self.mask_id
            if idx == len(ts) - 1:
                unmask = is_mask
            else:
                unmask = is_mask & (torch.rand_like(x, dtype=torch.float32) < unmask_prob)

            sampled = torch.multinomial(p_x0.reshape(-1, self.vocab_size), 1).reshape(num_samples, self.seq_len)
            x = torch.where(unmask, sampled, x)

            if cond_tokens is not None and cond_mask is not None:
                x = torch.where(cond_mask, cond_tokens, x)
        return x
