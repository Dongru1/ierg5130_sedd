"""Experiment 1: Synthetic Ground-Truth Validation & Empirical Analysis.

Task 1A: 2D Discrete Multimodal Grid (16x16 = 256 states)
    - Exact analytical ground-truth distribution p_data(x1, x2) and entropy H(p_data).
    - Oracle score verification: Analytic vs Euler sampler across NFE in {4, 8, 16, 32, 64}.
    - Learned SEDD-Uniform vs SEDD-Absorb convergence (NELBO vs true entropy, TV & KL).

Task 1B: Structured Discrete Markov Chain (L=32, V=16)
    - Exact analytical true data entropy H_true (nats/token).
    - Compares SEDD-Absorb (LogLinear & Geometric), SEDD-Uniform, D3PM-Absorb, and AR Transformer.
    - Evaluates likelihood tightness (NELBO vs exact NLL vs H_true), sampler NFE tradeoffs, and runtime.
"""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from sedd.baselines import AutoregressiveTransformer, D3PMAbsorbing
from sedd.graph import AbsorbingGraph, UniformGraph
from sedd.losses import compute_dse_loss, estimate_nelbo
from sedd.models import DiscreteDiffusionTransformer, MLPScoreNet
from sedd.noise import GeometricNoise, LogLinearNoise
from sedd.sampling import sample_sedd


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Task 1A: 2D Discrete Multimodal Distribution (16 x 16)
# ---------------------------------------------------------------------------

def build_2d_checkerboard_ring(grid_size: int = 16) -> torch.Tensor:
    """Create a rich 2D multimodal discrete distribution over {0..grid_size-1}^2."""
    xs = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    cx = (grid_size - 1) / 2.0

    # Four Gaussian modes in corners + a central ring
    centers = [
        (3.0, 3.0),
        (3.0, grid_size - 4.0),
        (grid_size - 4.0, 3.0),
        (grid_size - 4.0, grid_size - 4.0),
    ]
    density = torch.zeros((grid_size, grid_size), dtype=torch.float32)
    for mx, my in centers:
        density += 1.2 * torch.exp(-((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * 1.15 ** 2))

    # Add a central ring mode
    r = torch.sqrt((xx - cx) ** 2 + (yy - cx) ** 2)
    density += 0.9 * torch.exp(-((r - 3.6) ** 2) / (2.0 * 0.65 ** 2))

    # Small floor so KL is well-defined everywhere
    density = density + 1e-4
    probs = density / density.sum()
    return probs


def compute_tv_kl(emp_p: torch.Tensor, true_p: torch.Tensor) -> tuple[float, float]:
    tv = 0.5 * (emp_p - true_p).abs().sum().item()
    kl = (true_p * torch.log((true_p.clamp_min(1e-12)) / emp_p.clamp_min(1e-12))).sum().item()
    return tv, kl


def make_2d_oracle_score_fn(p0_2d: torch.Tensor, graph):
    """Exact marginal p_t(x1, x2) and exact concrete score for 2D factorized CTMC."""
    N = p0_2d.shape[0]
    S = graph.dim
    p0_full = torch.zeros((S, S), device=p0_2d.device, dtype=torch.float32)
    p0_full[:N, :N] = p0_2d

    def score_fn(xt: torch.Tensor, sigma_bar: torch.Tensor) -> torch.Tensor:
        # xt: (B, 2), sigma_bar: (B,)
        # All samples in a sampling step share the same sigma_bar; handle unique sigmas cleanly
        B = xt.shape[0]
        device = xt.device
        idx = torch.arange(S, device=device)

        # Compute P for unique sigma values if all equal (fast path)
        if torch.allclose(sigma_bar, sigma_bar[0]):
            P = graph.transition(idx, sigma_bar[0].expand(S))  # (S, S)
            # p_t(a, b) = sum_{i,j} p0(i, j) P(i, a) P(j, b) = (P^T p0 P)_{a, b}
            pt = P.T @ p0_full.to(device) @ P  # (S, S)
            x1, x2 = xt[:, 0], xt[:, 1]
            denom = pt[x1, x2].clamp_min(1e-12).unsqueeze(-1)  # (B, 1)
            # Coordinate 0: p_t(y, x2) / p_t(x1, x2)
            s0 = pt[:, x2].T / denom  # (B, S)
            # Coordinate 1: p_t(x1, y) / p_t(x1, x2)
            s1 = pt[x1, :] / denom  # (B, S)
            return torch.stack([s0, s1], dim=1)  # (B, 2, S)

        # General path (for NELBO with per-sample random t)
        idx_b = idx.unsqueeze(0).expand(B, -1)
        P = graph.transition(idx_b, sigma_bar.unsqueeze(1))  # (B, S, S)
        pt = torch.einsum("bij,ik,bkl->bjl", P.transpose(1, 2), p0_full.to(device), P)  # (B, S, S)
        b_idx = torch.arange(B, device=device)
        x1, x2 = xt[:, 0], xt[:, 1]
        denom = pt[b_idx, x1, x2].clamp_min(1e-12).unsqueeze(-1)
        s0 = pt[b_idx, :, x2] / denom
        s1 = pt[b_idx, x1, :] / denom
        return torch.stack([s0, s1], dim=1)

    return score_fn


def run_task_1a(device: torch.device) -> dict:
    print("\n=== Running Task 1A: 2D Discrete Multimodal Grid (16x16) ===")
    N = 16
    p0_2d = build_2d_checkerboard_ring(N).to(device)
    true_entropy = -(p0_2d * torch.log(p0_2d)).sum().item()
    print(f"True 2D distribution entropy H(p_data) = {true_entropy:.4f} nats")

    noise = LogLinearNoise(eps=1e-3).to(device)
    results = {
        "grid_size": N,
        "true_entropy_nats": true_entropy,
        "true_grid": p0_2d.cpu().tolist(),
        "oracle_nfe": {},
        "learned": {},
    }

    # 1) Oracle verification across NFE & sampler types
    nfe_list = [4, 8, 16, 32, 64]
    num_eval_samples = 20000
    for g_name, graph in [("uniform", UniformGraph(N)), ("absorbing", AbsorbingGraph(N))]:
        oracle_fn = make_2d_oracle_score_fn(p0_2d, graph)
        results["oracle_nfe"][g_name] = {}
        for sampler_name in ["euler", "analytic"]:
            curve = []
            for steps in nfe_list:
                t0 = time.perf_counter()
                samples = sample_sedd(
                    oracle_fn, graph, noise, (num_eval_samples, 2),
                    steps=steps, sampler=sampler_name, device=device,
                )
                elapsed = time.perf_counter() - t0
                flat_idx = samples[:, 0] * N + samples[:, 1]
                emp = torch.bincount(flat_idx, minlength=N * N).float().reshape(N, N)
                emp = emp / emp.sum()
                tv, kl = compute_tv_kl(emp, p0_2d)
                curve.append({"steps": steps, "tv": tv, "kl": kl, "time_s": elapsed})
                print(f"  [Oracle {g_name:9s} | {sampler_name:8s} | NFE={steps:2d}] TV={tv:.4f}, KL={kl:.4f}")
            results["oracle_nfe"][g_name][sampler_name] = curve

    # 2) Train learned MLPScoreNet for Uniform and Absorbing SEDD
    p0_flat = p0_2d.reshape(-1)
    eval_idx = torch.multinomial(p0_flat, num_samples=4000, replacement=True)
    x_eval = torch.stack([eval_idx // N, eval_idx % N], dim=-1).to(device)

    train_steps = 2500
    batch_size = 512

    for g_name, graph in [("uniform", UniformGraph(N)), ("absorbing", AbsorbingGraph(N))]:
        set_seed(42)
        model = MLPScoreNet(seq_len=2, num_states=graph.dim, hidden_dim=256, num_layers=4, absorb=graph.absorb).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)

        history = []
        t_start = time.perf_counter()
        for step in range(1, train_steps + 1):
            model.train()
            idx = torch.multinomial(p0_flat, num_samples=batch_size, replacement=True)
            x0 = torch.stack([idx // N, idx % N], dim=-1)
            loss = compute_dse_loss(model, graph, noise, x0).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % 250 == 0 or step == 1:
                model.eval()
                nelbo = estimate_nelbo(model, graph, noise, x_eval[:1000], num_mc=32).mean().item()
                score_fn = lambda xt, sb, m=model: torch.exp(m(xt, sb).clamp(max=20.0))
                s_eval = sample_sedd(score_fn, graph, noise, (10000, 2), steps=32, sampler="analytic", device=device)
                flat_s = s_eval[:, 0] * N + s_eval[:, 1]
                emp = torch.bincount(flat_s, minlength=N * N).float().reshape(N, N)
                emp = emp / emp.sum()
                tv, kl = compute_tv_kl(emp, p0_2d)
                history.append({"step": step, "train_loss": loss.item(), "nelbo": nelbo, "tv": tv, "kl": kl})
                print(f"  [Learned {g_name:9s} | step={step:4d}] NELBO={nelbo:.4f} (H={true_entropy:.4f}), TV={tv:.4f}, KL={kl:.4f}")

        train_time = time.perf_counter() - t_start

        # Final high-sample density grid & NFE sweep
        model.eval()
        final_nelbo = estimate_nelbo(model, graph, noise, x_eval, num_mc=64).mean().item()
        score_fn = lambda xt, sb, m=model: torch.exp(m(xt, sb).clamp(max=20.0))
        final_samples = sample_sedd(score_fn, graph, noise, (30000, 2), steps=64, sampler="analytic", device=device)
        flat_f = final_samples[:, 0] * N + final_samples[:, 1]
        emp_final = torch.bincount(flat_f, minlength=N * N).float().reshape(N, N)
        emp_final = emp_final / emp_final.sum()
        final_tv, final_kl = compute_tv_kl(emp_final, p0_2d)

        results["learned"][g_name] = {
            "train_time_s": train_time,
            "final_nelbo": final_nelbo,
            "final_tv": final_tv,
            "final_kl": final_kl,
            "history": history,
            "learned_grid": emp_final.cpu().tolist(),
        }

    return results


# ---------------------------------------------------------------------------
# Task 1B: Structured Discrete Markov Chain (L=32, V=16)
# ---------------------------------------------------------------------------

class StructuredMarkovData:
    """Ergodic 1st-order Markov chain with peaked structured transitions and exact likelihood."""

    def __init__(self, vocab_size: int = 16, seq_len: int = 32, seed: int = 123):
        self.V = vocab_size
        self.L = seq_len
        rng = torch.Generator().manual_seed(seed)

        # Initial distribution (peaked)
        init_logits = torch.randn(vocab_size, generator=rng) * 1.2
        self.p_init = F.softmax(init_logits, dim=-1)

        # Transition matrix T[i, j] = P(x_{t+1}=j | x_t=i)
        # Combine cyclic drift (+1, +2 mod V) with random sparse preferences
        logits = torch.randn(vocab_size, vocab_size, generator=rng) * 0.8
        for i in range(vocab_size):
            logits[i, (i + 1) % vocab_size] += 2.6
            logits[i, (i + 2) % vocab_size] += 1.4
            logits[i, i] += 0.8
        self.T = F.softmax(logits, dim=-1)

    def sample(self, num_samples: int, device: torch.device) -> torch.Tensor:
        p_init = self.p_init.to(device)
        T = self.T.to(device)
        seq = torch.zeros((num_samples, self.L), dtype=torch.long, device=device)
        seq[:, 0] = torch.multinomial(p_init, num_samples, replacement=True)
        for pos in range(1, self.L):
            probs = T[seq[:, pos - 1]]
            seq[:, pos] = torch.multinomial(probs, 1).squeeze(-1)
        return seq

    def exact_nll_per_token(self, x: torch.Tensor) -> torch.Tensor:
        """Return exact NLL per token in nats, shape (B,)."""
        p_init = self.p_init.to(x.device).clamp_min(1e-12)
        T = self.T.to(x.device).clamp_min(1e-12)
        nll = -torch.log(p_init[x[:, 0]])
        for pos in range(1, x.shape[1]):
            nll = nll - torch.log(T[x[:, pos - 1], x[:, pos]])
        return nll / x.shape[1]

    def true_entropy_per_token(self) -> float:
        """Analytical average entropy per token (nats/token)."""
        p = self.p_init.clone()
        total_h = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
        row_h = -(self.T * torch.log(self.T.clamp_min(1e-12))).sum(dim=-1)
        for _ in range(1, self.L):
            total_h += (p * row_h).sum().item()
            p = p @ self.T
        return total_h / self.L

    def bigram_tv(self, samples: torch.Tensor, ref_samples: torch.Tensor) -> float:
        """Total Variation distance between empirical bigram distributions."""
        V = self.V
        def _bigrams(s):
            idx = s[:, :-1] * V + s[:, 1:]
            counts = torch.bincount(idx.reshape(-1), minlength=V * V).float()
            return counts / counts.sum()
        p_s = _bigrams(samples)
        p_r = _bigrams(ref_samples)
        return 0.5 * (p_s - p_r).abs().sum().item()


def run_task_1b(device: torch.device) -> dict:
    print("\n=== Running Task 1B: Structured Markov Chain (L=32, V=16) ===")
    L, V = 32, 16
    mc = StructuredMarkovData(vocab_size=V, seq_len=L, seed=123)
    true_h = mc.true_entropy_per_token()
    print(f"Exact true entropy H_true = {true_h:.4f} nats/token (PPL = {math.exp(true_h):.3f})")

    set_seed(42)
    x_train = mc.sample(20000, device)
    x_test = mc.sample(2000, device)

    train_steps = 1500
    batch_size = 256
    d_model, n_heads, n_layers = 128, 4, 4

    results = {
        "seq_len": L,
        "vocab_size": V,
        "true_entropy_nats_per_tok": true_h,
        "true_ppl": math.exp(true_h),
        "models": {},
    }

    # Helper to train SEDD variants
    sedd_configs = [
        ("SEDD-Absorb (LogLinear)", AbsorbingGraph(V), LogLinearNoise(eps=1e-3)),
        ("SEDD-Absorb (Geometric)", AbsorbingGraph(V), GeometricNoise(1e-4, 15.0)),
        ("SEDD-Uniform (LogLinear)", UniformGraph(V), LogLinearNoise(eps=1e-3)),
    ]

    for name, graph, noise in sedd_configs:
        set_seed(42)
        noise = noise.to(device)
        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, absorb=graph.absorb
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)

        t0 = time.perf_counter()
        loss_curve = []
        for step in range(1, train_steps + 1):
            model.train()
            idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
            loss = compute_dse_loss(model, graph, noise, x_train[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 150 == 0 or step == 1:
                loss_curve.append({"step": step, "loss_per_tok": loss.item() / L})
        train_time = time.perf_counter() - t0

        model.eval()
        nelbo_per_tok = (estimate_nelbo(model, graph, noise, x_test, num_mc=32).mean().item()) / L

        score_fn = lambda xt, sb, m=model: torch.exp(m(xt, sb).clamp(max=20.0))
        nfe_eval = {}
        for sampler_name in ["euler", "analytic"]:
            nfe_eval[sampler_name] = []
            for steps in [8, 16, 32, 64]:
                ts = time.perf_counter()
                gen = sample_sedd(score_fn, graph, noise, (1000, L), steps=steps, sampler=sampler_name, device=device)
                gen_time = time.perf_counter() - ts
                oracle_nll = mc.exact_nll_per_token(gen).mean().item()
                bg_tv = mc.bigram_tv(gen, x_test)
                nfe_eval[sampler_name].append({
                    "steps": steps,
                    "oracle_nll": oracle_nll,
                    "bigram_tv": bg_tv,
                    "sample_time_s": gen_time,
                })

        best_64 = nfe_eval["analytic"][-1]
        print(
            f"  [{name:25s}] NELBO={nelbo_per_tok:.4f} (PPL={math.exp(nelbo_per_tok):.3f}) | "
            f"64-step Analytic: OracleNLL={best_64['oracle_nll']:.4f}, BigramTV={best_64['bigram_tv']:.4f}, "
            f"TrainTime={train_time:.1f}s"
        )
        results["models"][name] = {
            "metric_type": "NELBO",
            "nll_per_tok": nelbo_per_tok,
            "ppl": math.exp(nelbo_per_tok),
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "nfe_eval": nfe_eval,
        }

    # Baseline 1: D3PM-Absorb
    set_seed(42)
    d3pm = D3PMAbsorbing(
        seq_len=L, vocab_size=V, num_timesteps=128, d_model=d_model, n_heads=n_heads, n_layers=n_layers
    ).to(device)
    opt = torch.optim.AdamW(d3pm.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)
    t0 = time.perf_counter()
    for step in range(1, train_steps + 1):
        d3pm.train()
        idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
        loss = d3pm.compute_loss(x_train[idx]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(d3pm.parameters(), 1.0)
        opt.step()
        sched.step()
    d3pm_train_time = time.perf_counter() - t0
    d3pm.eval()
    d3pm_nelbo = d3pm.estimate_nelbo(x_test, num_mc=32).mean().item() / L
    d3pm_nfe = []
    for steps in [8, 16, 32, 64]:
        ts = time.perf_counter()
        gen = d3pm.sample(1000, steps=steps, device=device)
        gen_time = time.perf_counter() - ts
        d3pm_nfe.append({
            "steps": steps,
            "oracle_nll": mc.exact_nll_per_token(gen).mean().item(),
            "bigram_tv": mc.bigram_tv(gen, x_test),
            "sample_time_s": gen_time,
        })
    print(
        f"  [{'D3PM-Absorb':25s}] NELBO={d3pm_nelbo:.4f} (PPL={math.exp(d3pm_nelbo):.3f}) | "
        f"64-step: OracleNLL={d3pm_nfe[-1]['oracle_nll']:.4f}, BigramTV={d3pm_nfe[-1]['bigram_tv']:.4f}"
    )
    results["models"]["D3PM-Absorb"] = {
        "metric_type": "NELBO",
        "nll_per_tok": d3pm_nelbo,
        "ppl": math.exp(d3pm_nelbo),
        "train_time_s": d3pm_train_time,
        "nfe_eval": {"default": d3pm_nfe},
    }

    # Baseline 2: Autoregressive Transformer
    set_seed(42)
    ar = AutoregressiveTransformer(
        seq_len=L, vocab_size=V, d_model=d_model, n_heads=n_heads, n_layers=n_layers
    ).to(device)
    opt = torch.optim.AdamW(ar.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)
    t0 = time.perf_counter()
    for step in range(1, train_steps + 1):
        ar.train()
        idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
        loss = ar.compute_nll(x_train[idx]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        opt.step()
        sched.step()
    ar_train_time = time.perf_counter() - t0
    ar.eval()
    with torch.no_grad():
        ar_nll = ar.compute_nll(x_test).mean().item() / L
    ts = time.perf_counter()
    ar_gen = ar.sample(1000, device=device)
    ar_gen_time = time.perf_counter() - ts
    ar_oracle_nll = mc.exact_nll_per_token(ar_gen).mean().item()
    ar_bg_tv = mc.bigram_tv(ar_gen, x_test)
    print(
        f"  [{'Autoregressive (AR)':25s}] NLL  ={ar_nll:.4f} (PPL={math.exp(ar_nll):.3f}) | "
        f"AR(32 steps): OracleNLL={ar_oracle_nll:.4f}, BigramTV={ar_bg_tv:.4f}, Time={ar_gen_time:.3f}s"
    )
    results["models"]["Autoregressive (AR)"] = {
        "metric_type": "Exact NLL",
        "nll_per_tok": ar_nll,
        "ppl": math.exp(ar_nll),
        "train_time_s": ar_train_time,
        "nfe_eval": {
            "ancestral": [{
                "steps": L,
                "oracle_nll": ar_oracle_nll,
                "bigram_tv": ar_bg_tv,
                "sample_time_s": ar_gen_time,
            }]
        },
    }

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 1 on device: {device}")
    os.makedirs("results", exist_ok=True)

    res_1a = run_task_1a(device)
    res_1b = run_task_1b(device)

    out = {"task_1a": res_1a, "task_1b": res_1b}
    out_path = os.path.join("results", "exp1_synthetic.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 1 results to {out_path}")


if __name__ == "__main__":
    main()
