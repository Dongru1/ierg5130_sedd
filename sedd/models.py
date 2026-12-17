"""Neural architectures for SEDD score networks.

Implements:
    - MLPScoreNet: for low-dimensional synthetic discrete distributions (e.g., 2D grids)
    - DiscreteDiffusionTransformer: AdaLN-Zero Bidirectional Transformer for sequences / images
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for log(sigma_bar) followed by an MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, sigma_bar: torch.Tensor) -> torch.Tensor:
        # Use log(sigma_bar) so features span smoothly across orders of magnitude
        x = torch.log(sigma_bar.float().clamp_min(1e-7))
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = x.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class MLPScoreNet(nn.Module):
    """Residual MLP score network for small fixed-length discrete distributions."""

    def __init__(
        self,
        seq_len: int,
        num_states: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        absorb: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_states = num_states
        self.absorb = absorb

        self.token_emb = nn.Embedding(num_states, hidden_dim // seq_len if hidden_dim >= seq_len * 8 else 32)
        emb_dim = self.token_emb.embedding_dim
        self.in_proj = nn.Linear(seq_len * emb_dim, hidden_dim)
        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)

        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(hidden_dim),
                "fc1": nn.Linear(hidden_dim, hidden_dim * 2),
                "fc2": nn.Linear(hidden_dim * 2, hidden_dim),
                "ada": nn.Linear(hidden_dim, hidden_dim * 2),
            })
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, seq_len * num_states)

    def forward(self, xt: torch.Tensor, sigma_bar: torch.Tensor) -> torch.Tensor:
        """Return predicted log concrete score of shape (B, L, num_states)."""
        B, L = xt.shape
        h = self.token_emb(xt).reshape(B, -1)
        h = self.in_proj(h)
        t_cond = self.time_emb(sigma_bar)

        for blk in self.blocks:
            scale, shift = blk["ada"](F.silu(t_cond)).chunk(2, dim=-1)
            r = blk["norm"](h) * (1.0 + scale) + shift
            r = blk["fc2"](F.silu(blk["fc1"](r)))
            h = h + r

        logits = self.out_proj(self.out_norm(h)).reshape(B, L, self.num_states)

        if self.absorb:
            # Scale absorbing concrete score by 1 / (exp(sigma_bar) - 1) in log-space
            esigm1_log = torch.log(torch.expm1(sigma_bar.float()).clamp_min(1e-7))
            logits = logits - esigm1_log.view(B, 1, 1)

        # Concrete score at y == xt is identically 1 => log_score == 0
        logits = logits.scatter(-1, xt.unsqueeze(-1), 0.0)
        return logits


class AdaLNTransformerBlock(nn.Module):
    """Bidirectional Transformer block with AdaLN-Zero time conditioning."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class DiscreteDiffusionTransformer(nn.Module):
    """Bidirectional AdaLN-Zero Transformer for SEDD on sequences and discrete images."""

    def __init__(
        self,
        seq_len: int,
        num_states: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 6,
        dropout: float = 0.0,
        absorb: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_states = num_states
        self.absorb = absorb

        self.token_emb = nn.Embedding(num_states, d_model)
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
        self.head = nn.Linear(d_model, num_states)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, xt: torch.Tensor, sigma_bar: torch.Tensor) -> torch.Tensor:
        """Return predicted log concrete score of shape (B, L, num_states)."""
        B, L = xt.shape
        x = self.token_emb(xt) + self.pos_emb[:, :L, :]
        c = self.time_emb(sigma_bar)

        for blk in self.blocks:
            x = blk(x, c)

        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        logits = self.head(x)

        if self.absorb:
            esigm1_log = torch.log(torch.expm1(sigma_bar.float()).clamp_min(1e-7))
            logits = logits - esigm1_log.view(B, 1, 1)

        logits = logits.scatter(-1, xt.unsqueeze(-1), 0.0)
        return logits
