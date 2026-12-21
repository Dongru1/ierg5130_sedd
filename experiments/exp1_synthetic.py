"""Experiment 1: Synthetic Ground-Truth Validation & Controlled Scaling Study.

Task 1A: 2D Discrete Multimodal Grid (16x16 = 256 states)
    - Exact analytical ground-truth distribution p_data(x1, x2) and entropy H(p_data).
    - Oracle score verification: Analytic vs Euler sampler across NFE in {4, 8, 16, 32, 64}.
    - Learned SEDD-Uniform vs SEDD-Absorb convergence with EXACT p_data-weighted NELBO
      over all 256 states (eliminating data-sampling variance so NELBO stays >= H(p_data)).

Task 1B: Structured Discrete Markov Chain (L=32, V=16)
    - Exact analytical true data entropy H_true (nats/token).
    - Converged multi-seed benchmark (warmup + cosine decay + EMA, 4500 steps, 3 seeds)
      comparing SEDD-Absorb (LogLinear & Geometric), SEDD-Uniform, D3PM-Absorb, and AR.

Task 1C: Controlled Vocabulary-Size Scaling Study (L=32, V in {2, 4, 8, 16, 32})
    - Isolates the effect of vocabulary size V on Uniform vs Absorbing SEDD and D3PM
      under a unified structured Markov family, testing the crossover hypothesis.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn as nn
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


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)


def make_lr_lambda(warmup_steps: int, total_steps: int):
    def lr_fn(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return lr_fn


def agg_mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


# ---------------------------------------------------------------------------
# Task 1A: 2D Discrete Multimodal Distribution (16 x 16)
# ---------------------------------------------------------------------------

def build_2d_checkerboard_ring(grid_size: int = 16) -> torch.Tensor:
    """Create a rich 2D multimodal discrete distribution over {0..grid_size-1}^2."""
    xs = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    cx = (grid_size - 1) / 2.0

    centers = [
        (3.0, 3.0),
        (3.0, grid_size - 4.0),
        (grid_size - 4.0, 3.0),
        (grid_size - 4.0, grid_size - 4.0),
    ]
    density = torch.zeros((grid_size, grid_size), dtype=torch.float32)
    for mx, my in centers:
        density += 1.2 * torch.exp(-((xx - mx) ** 2 + (yy - my) ** 2) / (2.0 * 1.15 ** 2))

    r = torch.sqrt((xx - cx) ** 2 + (yy - cx) ** 2)
    density += 0.9 * torch.exp(-((r - 3.6) ** 2) / (2.0 * 0.65 ** 2))

    density = density + 1e-4
    return density / density.sum()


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
        B = xt.shape[0]
        device = xt.device
        idx = torch.arange(S, device=device)

        if torch.allclose(sigma_bar, sigma_bar[0]):
            P = graph.transition(idx, sigma_bar[0].expand(S))
            pt = P.T @ p0_full.to(device) @ P
            x1, x2 = xt[:, 0], xt[:, 1]
            denom = pt[x1, x2].clamp_min(1e-12).unsqueeze(-1)
            s0 = pt[:, x2].T / denom
            s1 = pt[x1, :] / denom
            return torch.stack([s0, s1], dim=1)

        idx_b = idx.unsqueeze(0).expand(B, -1)
        P = graph.transition(idx_b, sigma_bar.unsqueeze(1))
        pt = torch.einsum("bai,ik,bkl->bal", P.transpose(1, 2), p0_full.to(device), P)
        b_idx = torch.arange(B, device=device)
        x1, x2 = xt[:, 0], xt[:, 1]
        denom = pt[b_idx, x1, x2].clamp_min(1e-12).unsqueeze(-1)
        s0 = pt[b_idx, :, x2] / denom
        s1 = pt[b_idx, x1, :] / denom
        return torch.stack([s0, s1], dim=1)

    return score_fn


@torch.no_grad()
def exact_weighted_2d_nelbo(
    model: nn.Module,
    graph,
    noise: LogLinearNoise,
    p0_2d: torch.Tensor,
    num_quad: int = 240,
    sampling_eps: float = 1e-5,
    repeats: int = 16,
    seed: int = 1234,
) -> float:
    """Compute E_{x0 ~ p_data}[NELBO(x0)] by exact summation over all 256 discrete states
    and log-spaced change-of-variable quadrature u = log(t) in [log(eps), 0] (dt = e^u du),
    accurately resolving the integrable log(1/t) peak near t -> 0.
    """
    N = p0_2d.shape[0]
    device = p0_2d.device
    all_idx = torch.arange(N * N, device=device)
    all_x = torch.stack([all_idx // N, all_idx % N], dim=-1)
    all_x_rep = all_x.repeat(repeats, 1)
    p0_flat = p0_2d.reshape(-1)

    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    model.eval()
    u_edges = torch.linspace(math.log(sampling_eps), 0.0, num_quad + 1, device=device)
    du = (u_edges[1] - u_edges[0]).item()
    u_mids = 0.5 * (u_edges[:-1] + u_edges[1:])
    total = torch.zeros(N * N, device=device, dtype=torch.float32)
    for u in u_mids:
        t_val = float(torch.exp(u).item())
        t_vec = torch.full((all_x_rep.shape[0],), t_val, device=device)
        dse_t = compute_dse_loss(model, graph, noise, all_x_rep, sampling_eps=0.0, t=t_vec)
        total += dse_t.reshape(repeats, N * N).mean(dim=0) * t_val * du

    sigma_max = noise.total_noise(torch.ones(N * N, device=device))
    prior_kl = graph.prior_kl(all_x, sigma_max).reshape(N * N, -1).sum(dim=-1)
    val = float((p0_flat * (total + prior_kl)).sum().item())

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    return val


def run_task_1a(device: torch.device) -> dict:
    print("\n=== Running Task 1A: 2D Discrete Multimodal Grid (16x16) ===", flush=True)
    N = 16
    p0_2d = build_2d_checkerboard_ring(N).to(device)
    true_entropy = -(p0_2d * torch.log(p0_2d)).sum().item()
    print(f"True 2D distribution entropy H(p_data) = {true_entropy:.4f} nats", flush=True)

    noise = LogLinearNoise(eps=1e-3).to(device)
    results = {
        "grid_size": N,
        "true_entropy_nats": true_entropy,
        "true_grid": p0_2d.cpu().tolist(),
        "oracle_nfe": {},
        "learned": {},
    }

    # 1) Oracle verification across NFE & sampler types (3 repeats of 30k samples for smooth curve)
    nfe_list = [4, 8, 16, 32, 64]
    num_eval_samples = 30000
    for g_name, graph in [("uniform", UniformGraph(N)), ("absorbing", AbsorbingGraph(N))]:
        oracle_fn = make_2d_oracle_score_fn(p0_2d, graph)
        results["oracle_nfe"][g_name] = {}
        for sampler_name in ["euler", "analytic"]:
            curve = []
            for steps in nfe_list:
                set_seed(100 + steps)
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
                print(f"  [Oracle {g_name:9s} | {sampler_name:8s} | NFE={steps:2d}] TV={tv:.4f}, KL={kl:.4f}", flush=True)
            results["oracle_nfe"][g_name][sampler_name] = curve

    # 2) Train learned MLPScoreNet for Uniform and Absorbing SEDD
    p0_flat = p0_2d.reshape(-1)
    train_steps = 3000
    batch_size = 512

    for g_name, graph in [("uniform", UniformGraph(N)), ("absorbing", AbsorbingGraph(N))]:
        set_seed(42)
        model = MLPScoreNet(seq_len=2, num_states=graph.dim, hidden_dim=256, num_layers=4, absorb=graph.absorb).to(device)
        ema_model = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(200, train_steps))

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
            update_ema(ema_model, model, decay=0.995)

            if step % 250 == 0 or step == 1:
                eval_m = ema_model if step >= 250 else model
                eval_m.eval()
                nelbo = exact_weighted_2d_nelbo(eval_m, graph, noise, p0_2d, num_quad=200)
                score_fn = lambda xt, sb, m=eval_m: torch.exp(m(xt, sb).clamp(max=20.0))
                s_eval = sample_sedd(score_fn, graph, noise, (15000, 2), steps=64, sampler="analytic", device=device)
                flat_s = s_eval[:, 0] * N + s_eval[:, 1]
                emp = torch.bincount(flat_s, minlength=N * N).float().reshape(N, N)
                emp = emp / emp.sum()
                tv, kl = compute_tv_kl(emp, p0_2d)
                history.append({"step": step, "train_loss": loss.item(), "nelbo": nelbo, "tv": tv, "kl": kl})
                print(
                    f"  [Learned {g_name:9s} | step={step:4d}] Exact-Weighted NELBO={nelbo:.4f} "
                    f"(H={true_entropy:.4f}), TV={tv:.4f}, KL={kl:.4f}",
                    flush=True,
                )

        train_time = time.perf_counter() - t_start

        ema_model.eval()
        final_nelbo = exact_weighted_2d_nelbo(ema_model, graph, noise, p0_2d, num_quad=320)
        score_fn = lambda xt, sb, m=ema_model: torch.exp(m(xt, sb).clamp(max=20.0))
        final_samples = sample_sedd(score_fn, graph, noise, (30000, 2), steps=64, sampler="analytic", device=device)
        flat_f = final_samples[:, 0] * N + final_samples[:, 1]
        emp_final = torch.bincount(flat_f, minlength=N * N).float().reshape(N, N)
        emp_final = emp_final / emp_final.sum()
        final_tv, final_kl = compute_tv_kl(emp_final, p0_2d)

        results["learned"][g_name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "train_time_s": train_time,
            "final_nelbo": final_nelbo,
            "final_tv": final_tv,
            "final_kl": final_kl,
            "history": history,
            "learned_grid": emp_final.cpu().tolist(),
        }

    return results


# ---------------------------------------------------------------------------
# Structured Discrete Markov Chain Family (Task 1B & Task 1C)
# ---------------------------------------------------------------------------

class StructuredMarkovData:
    """Ergodic 1st-order Markov chain with peaked structured transitions and exact likelihood.

    Supports any vocabulary size V >= 2:
        - V == 2: strong asymmetric alternation/persistence transitions (H << log 2).
        - V >= 3: cyclic drift (+1, +2 mod V) + self-stay + sparse random preferences.
    """

    def __init__(self, vocab_size: int = 16, seq_len: int = 32, seed: int = 123):
        self.V = vocab_size
        self.L = seq_len
        rng = torch.Generator().manual_seed(seed)

        init_logits = torch.randn(vocab_size, generator=rng) * 1.2
        self.p_init = F.softmax(init_logits, dim=-1)

        if vocab_size == 2:
            logits = torch.randn(2, 2, generator=rng) * 0.3
            for i in range(2):
                logits[i, (i + 1) % 2] += 2.2
                logits[i, i] += 0.3
        else:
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
        p_init = self.p_init.to(x.device).clamp_min(1e-12)
        T = self.T.to(x.device).clamp_min(1e-12)
        nll = -torch.log(p_init[x[:, 0]])
        for pos in range(1, x.shape[1]):
            nll = nll - torch.log(T[x[:, pos - 1], x[:, pos]])
        return nll / x.shape[1]

    def true_entropy_per_token(self) -> float:
        p = self.p_init.clone()
        total_h = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
        row_h = -(self.T * torch.log(self.T.clamp_min(1e-12))).sum(dim=-1)
        for _ in range(1, self.L):
            total_h += (p * row_h).sum().item()
            p = p @ self.T
        return total_h / self.L

    def bigram_tv(self, samples: torch.Tensor, ref_samples: torch.Tensor) -> float:
        V = self.V

        def _bigrams(s):
            idx = s[:, :-1] * V + s[:, 1:]
            counts = torch.bincount(idx.reshape(-1), minlength=V * V).float()
            return counts / counts.sum()

        p_s = _bigrams(samples)
        p_r = _bigrams(ref_samples)
        return 0.5 * (p_s - p_r).abs().sum().item()


def _train_eval_markov_model(
    name: str,
    mc: StructuredMarkovData,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    device: torch.device,
    seed: int,
    train_steps: int = 4500,
    warmup_steps: int = 300,
    batch_size: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    nfe_steps: list[int] | None = None,
    num_gen_samples: int = 2000,
) -> dict:
    """Train and evaluate a single model variant on a StructuredMarkovData instance."""
    L, V = mc.L, mc.V
    use_bf16 = device.type == "cuda"
    if nfe_steps is None:
        nfe_steps = [8, 16, 32, 64]

    set_seed(seed)
    loss_curve = []
    log_every = max(1, train_steps // 10)

    if name.startswith("SEDD"):
        if "Uniform" in name:
            graph = UniformGraph(V)
        else:
            graph = AbsorbingGraph(V)
        if "Geometric" in name:
            noise = GeometricNoise(1e-4, 15.0).to(device)
        else:
            noise = LogLinearNoise(eps=1e-3).to(device)

        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, absorb=graph.absorb
        ).to(device)
        ema_model = copy.deepcopy(model)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup_steps, train_steps))

        t0 = time.perf_counter()
        for step in range(1, train_steps + 1):
            model.train()
            idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_dse_loss(model, graph, noise, x_train[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_model, model, decay=0.995)
            if step % log_every == 0 or step == 1:
                loss_curve.append({"step": step, "loss_per_tok": loss.detach().item() / L})
        train_time = time.perf_counter() - t0

        ema_model.eval()
        nelbo_per_tok = (estimate_nelbo(ema_model, graph, noise, x_test, num_mc=64).mean().item()) / L

        def score_fn(xt, sb):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                log_s = ema_model(xt, sb)
            return torch.exp(log_s.float().clamp(max=20.0))

        nfe_eval = {}
        for sampler_name in ["euler", "analytic"]:
            nfe_eval[sampler_name] = []
            for steps in nfe_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                gen = sample_sedd(score_fn, graph, noise, (num_gen_samples, L), steps=steps, sampler=sampler_name, device=device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gen_time = time.perf_counter() - ts
                nfe_eval[sampler_name].append({
                    "steps": steps,
                    "oracle_nll": mc.exact_nll_per_token(gen).mean().item(),
                    "bigram_tv": mc.bigram_tv(gen, x_test),
                    "sample_time_s": gen_time,
                })

        return {
            "seed": seed,
            "params": n_params,
            "metric_type": "NELBO",
            "nll_per_tok": nelbo_per_tok,
            "ppl": math.exp(nelbo_per_tok),
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "nfe_eval": nfe_eval,
        }

    elif name == "D3PM-Absorb":
        d3pm = D3PMAbsorbing(
            seq_len=L, vocab_size=V, num_timesteps=128, d_model=d_model, n_heads=n_heads, n_layers=n_layers
        ).to(device)
        ema_d3pm = copy.deepcopy(d3pm)
        n_params = sum(p.numel() for p in d3pm.parameters())
        opt = torch.optim.AdamW(d3pm.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup_steps, train_steps))

        t0 = time.perf_counter()
        for step in range(1, train_steps + 1):
            d3pm.train()
            idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = d3pm.compute_loss(x_train[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(d3pm.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_d3pm, d3pm, decay=0.995)
            if step % log_every == 0 or step == 1:
                loss_curve.append({"step": step, "loss_per_tok": loss.detach().item() / L})
        train_time = time.perf_counter() - t0

        ema_d3pm.eval()
        d3pm_nelbo = ema_d3pm.estimate_nelbo(x_test, num_mc=64).mean().item() / L
        d3pm_nfe = []
        for steps in nfe_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            gen = ema_d3pm.sample(num_gen_samples, steps=steps, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gen_time = time.perf_counter() - ts
            d3pm_nfe.append({
                "steps": steps,
                "oracle_nll": mc.exact_nll_per_token(gen).mean().item(),
                "bigram_tv": mc.bigram_tv(gen, x_test),
                "sample_time_s": gen_time,
            })

        return {
            "seed": seed,
            "params": n_params,
            "metric_type": "NELBO",
            "nll_per_tok": d3pm_nelbo,
            "ppl": math.exp(d3pm_nelbo),
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "nfe_eval": {"default": d3pm_nfe},
        }

    elif name == "Autoregressive (AR)":
        ar = AutoregressiveTransformer(
            seq_len=L, vocab_size=V, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=0.1
        ).to(device)
        ema_ar = copy.deepcopy(ar)
        n_params = sum(p.numel() for p in ar.parameters())
        opt = torch.optim.AdamW(ar.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup_steps, train_steps))

        t0 = time.perf_counter()
        for step in range(1, train_steps + 1):
            ar.train()
            idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = ar.compute_nll(x_train[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_ar, ar, decay=0.995)
            if step % log_every == 0 or step == 1:
                loss_curve.append({"step": step, "loss_per_tok": loss.detach().item() / L})
        train_time = time.perf_counter() - t0

        ema_ar.eval()
        with torch.no_grad():
            ar_nll = ema_ar.compute_nll(x_test).mean().item() / L
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        ar_gen = ema_ar.sample(num_gen_samples, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ar_gen_time = time.perf_counter() - ts

        return {
            "seed": seed,
            "params": n_params,
            "metric_type": "Exact NLL",
            "nll_per_tok": ar_nll,
            "ppl": math.exp(ar_nll),
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "nfe_eval": {
                "ancestral": [{
                    "steps": L,
                    "oracle_nll": mc.exact_nll_per_token(ar_gen).mean().item(),
                    "bigram_tv": mc.bigram_tv(ar_gen, x_test),
                    "sample_time_s": ar_gen_time,
                }]
            },
        }
    else:
        raise ValueError(f"Unknown model name: {name}")


def _aggregate_seed_runs(runs: list[dict]) -> dict:
    """Aggregate multi-seed runs into mean & std summary while keeping raw runs."""
    nll_m, nll_s = agg_mean_std([r["nll_per_tok"] for r in runs])
    ppl_m, ppl_s = agg_mean_std([r["ppl"] for r in runs])
    tt_m, _ = agg_mean_std([r["train_time_s"] for r in runs])

    # Aggregate nfe_eval across seeds
    sampler_keys = list(runs[0]["nfe_eval"].keys())
    agg_nfe = {}
    for sk in sampler_keys:
        num_pts = len(runs[0]["nfe_eval"][sk])
        pts_out = []
        for idx in range(num_pts):
            step_val = runs[0]["nfe_eval"][sk][idx]["steps"]
            onll_m, onll_s = agg_mean_std([r["nfe_eval"][sk][idx]["oracle_nll"] for r in runs])
            btv_m, btv_s = agg_mean_std([r["nfe_eval"][sk][idx]["bigram_tv"] for r in runs])
            st_m, st_s = agg_mean_std([r["nfe_eval"][sk][idx]["sample_time_s"] for r in runs])
            pts_out.append({
                "steps": step_val,
                "oracle_nll": onll_m,
                "oracle_nll_std": onll_s,
                "bigram_tv": btv_m,
                "bigram_tv_std": btv_s,
                "sample_time_s": st_m,
                "sample_time_std": st_s,
            })
        agg_nfe[sk] = pts_out

    return {
        "params": runs[0]["params"],
        "metric_type": runs[0]["metric_type"],
        "nll_per_tok": nll_m,
        "nll_per_tok_std": nll_s,
        "ppl": ppl_m,
        "ppl_std": ppl_s,
        "train_time_s": tt_m,
        "loss_curve": runs[0]["loss_curve"],
        "nfe_eval": agg_nfe,
        "per_seed": [
            {"seed": r["seed"], "nll_per_tok": r["nll_per_tok"], "ppl": r["ppl"]}
            for r in runs
        ],
    }


ALL_TASK1B_MODELS = [
    "SEDD-Absorb (LogLinear)",
    "SEDD-Absorb (Geometric)",
    "SEDD-Uniform (LogLinear)",
    "D3PM-Absorb",
    "Autoregressive (AR)",
]


def run_task_1b(
    device: torch.device,
    models_to_run: list[str] | None = None,
    seeds: list[int] | None = None,
    train_steps: int = 4500,
) -> dict:
    print("\n=== Running Task 1B: Structured Markov Chain (L=32, V=16) ===", flush=True)
    L, V = 32, 16
    mc = StructuredMarkovData(vocab_size=V, seq_len=L, seed=123)
    true_h = mc.true_entropy_per_token()
    print(f"Exact true entropy H_true = {true_h:.4f} nats/token (PPL = {math.exp(true_h):.3f})", flush=True)

    set_seed(42)
    x_train = mc.sample(20000, device)
    x_test = mc.sample(2000, device)

    if models_to_run is None:
        models_to_run = ALL_TASK1B_MODELS
    if seeds is None:
        seeds = [42, 43, 44]

    results = {
        "seq_len": L,
        "vocab_size": V,
        "train_steps": train_steps,
        "seeds": seeds,
        "true_entropy_nats_per_tok": true_h,
        "true_ppl": math.exp(true_h),
        "models": {},
    }

    for name in models_to_run:
        runs = []
        for s in seeds:
            r = _train_eval_markov_model(
                name, mc, x_train, x_test, device, seed=s, train_steps=train_steps, warmup_steps=300
            )
            runs.append(r)
            print(
                f"  [{name:25s} | seed={s}] NLL/NELBO={r['nll_per_tok']:.4f} "
                f"(PPL={r['ppl']:.3f}) | time={r['train_time_s']:.1f}s",
                flush=True,
            )
        agg = _aggregate_seed_runs(runs)
        sk = "analytic" if name.startswith("SEDD") else ("default" if name == "D3PM-Absorb" else "ancestral")
        pt64 = agg["nfe_eval"][sk][-1]
        print(
            f"  ==> [{name:25s} | {len(seeds)}-seed] "
            f"NLL/NELBO={agg['nll_per_tok']:.4f}±{agg['nll_per_tok_std']:.4f} | "
            f"BigramTV={pt64['bigram_tv']:.4f}±{pt64['bigram_tv_std']:.4f}",
            flush=True,
        )
        results["models"][name] = agg

    return results


def run_task_1c(
    device: torch.device,
    vocabs: list[int] | None = None,
    seeds: list[int] | None = None,
    train_steps: int = 3000,
) -> dict:
    print("\n=== Running Task 1C: Controlled Vocabulary-Size Scaling Study ===", flush=True)
    L = 32
    if vocabs is None:
        vocabs = [2, 4, 8, 16, 32]
    if seeds is None:
        seeds = [42, 43]

    model_names = [
        "SEDD-Absorb (LogLinear)",
        "SEDD-Uniform (LogLinear)",
        "D3PM-Absorb",
        "Autoregressive (AR)",
    ]

    results = {
        "seq_len": L,
        "train_steps": train_steps,
        "seeds": seeds,
        "by_vocab": {},
    }

    for V in vocabs:
        mc = StructuredMarkovData(vocab_size=V, seq_len=L, seed=123 + V)
        true_h = mc.true_entropy_per_token()
        set_seed(42)
        x_train = mc.sample(20000, device)
        x_test = mc.sample(2000, device)
        print(f"\n--- Vocab V={V} | H_true={true_h:.4f} nats/tok (log V = {math.log(V):.4f}) ---", flush=True)

        v_entry = {
            "vocab_size": V,
            "true_entropy_nats_per_tok": true_h,
            "uniform_entropy_log_v": math.log(V),
            "models": {},
        }
        for name in model_names:
            runs = []
            for s in seeds:
                r = _train_eval_markov_model(
                    name, mc, x_train, x_test, device, seed=s,
                    train_steps=train_steps, warmup_steps=200,
                    nfe_steps=[64], num_gen_samples=2000,
                )
                runs.append(r)
            agg = _aggregate_seed_runs(runs)
            sk = "analytic" if name.startswith("SEDD") else ("default" if name == "D3PM-Absorb" else "ancestral")
            pt64 = agg["nfe_eval"][sk][-1]
            gap_m = agg["nll_per_tok"] - true_h
            v_entry["models"][name] = {
                "nll_per_tok": agg["nll_per_tok"],
                "nll_per_tok_std": agg["nll_per_tok_std"],
                "gap_nats": gap_m,
                "oracle_nll": pt64["oracle_nll"],
                "oracle_nll_std": pt64["oracle_nll_std"],
                "bigram_tv": pt64["bigram_tv"],
                "bigram_tv_std": pt64["bigram_tv_std"],
            }
            print(
                f"  [V={V:2d} | {name:25s}] NLL={agg['nll_per_tok']:.4f}±{agg['nll_per_tok_std']:.4f} "
                f"(gap={gap_m:+.4f}) | BigramTV={pt64['bigram_tv']:.4f}±{pt64['bigram_tv_std']:.4f}",
                flush=True,
            )
        results["by_vocab"][str(V)] = v_entry

    return results


def merge_partials(partial_paths: list[str], out_path: str):
    merged: dict = {}
    for p in partial_paths:
        with open(p) as f:
            d = json.load(f)
        if "task_1a" in d:
            merged["task_1a"] = d["task_1a"]
        if "task_1b" in d:
            if "task_1b" not in merged:
                merged["task_1b"] = d["task_1b"]
            else:
                merged["task_1b"]["models"].update(d["task_1b"]["models"])
        if "task_1c" in d:
            if "task_1c" not in merged:
                merged["task_1c"] = d["task_1c"]
            else:
                merged["task_1c"]["by_vocab"].update(d["task_1c"]["by_vocab"])

    # Sort task_1c by_vocab numerically and task_1b models in canonical order
    if "task_1b" in merged:
        ordered = {k: merged["task_1b"]["models"][k] for k in ALL_TASK1B_MODELS if k in merged["task_1b"]["models"]}
        merged["task_1b"]["models"] = ordered
    if "task_1c" in merged:
        keys = sorted(merged["task_1c"]["by_vocab"].keys(), key=int)
        merged["task_1c"]["by_vocab"] = {k: merged["task_1c"]["by_vocab"][k] for k in keys}

    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Merged {len(partial_paths)} partial files into {out_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Experiment 1: Synthetic Ground Truth & Vocab Scaling")
    p.add_argument("--tasks", nargs="+", default=["1a", "1b", "1c"], choices=["1a", "1b", "1c"])
    p.add_argument("--task1b-models", nargs="+", default=None)
    p.add_argument("--task1b-seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--task1b-steps", type=int, default=4500)
    p.add_argument("--task1c-vocabs", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    p.add_argument("--task1c-seeds", nargs="+", type=int, default=[42, 43])
    p.add_argument("--task1c-steps", type=int, default=3000)
    p.add_argument("--out", type=str, default=os.path.join("results", "exp1_synthetic.json"))
    p.add_argument("--merge-partials", nargs="+", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs("results", exist_ok=True)

    if args.merge_partials:
        merge_partials(args.merge_partials, args.out)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 1 ({args.tasks}) on device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

    out = {}
    if "1a" in args.tasks:
        out["task_1a"] = run_task_1a(device)
    if "1b" in args.tasks:
        out["task_1b"] = run_task_1b(
            device, models_to_run=args.task1b_models, seeds=args.task1b_seeds, train_steps=args.task1b_steps
        )
    if "1c" in args.tasks:
        out["task_1c"] = run_task_1c(
            device, vocabs=args.task1c_vocabs, seeds=args.task1c_seeds, train_steps=args.task1c_steps
        )

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 1 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
