"""Mathematical & numerical correctness tests for SEDD core engine."""

from __future__ import annotations

import math
import unittest
import torch

from sedd.baselines import D3PMAbsorbing
from sedd.graph import AbsorbingGraph, UniformGraph
from sedd.losses import estimate_nelbo
from sedd.noise import GeometricNoise, LogLinearNoise
from sedd.sampling import sample_sedd


class TestSEDDCore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_noise_schedules_derivative(self):
        for sched in [LogLinearNoise(eps=1e-3), GeometricNoise(1e-4, 20.0)]:
            t = torch.linspace(0.01, 0.99, 50, requires_grad=True)
            sigma_bar = sched.total_noise(t)
            (grad_sigma,) = torch.autograd.grad(sigma_bar.sum(), t)
            rate = sched.rate_noise(t.detach())
            self.assertTrue(
                torch.allclose(grad_sigma, rate, rtol=1e-4, atol=1e-4),
                f"Derivative mismatch for {sched.__class__.__name__}",
            )

    def test_graph_rate_and_matrix_exp(self):
        for graph in [UniformGraph(vocab_size=8), AbsorbingGraph(vocab_size=8)]:
            Q = graph.rate_matrix()
            # Row sums of Q must be 0
            self.assertTrue(torch.allclose(Q.sum(dim=-1), torch.zeros(graph.dim), atol=1e-6))
            # Off-diagonals non-negative
            off_diag = Q - torch.diag(torch.diag(Q))
            self.assertTrue((off_diag >= -1e-7).all())

            # Closed-form transition must match matrix_exp(sigma * Q)
            for sigma_val in [0.05, 0.5, 2.0]:
                exact_P = torch.matrix_exp(sigma_val * Q)
                idx = torch.arange(graph.dim)
                sigma = torch.full((graph.dim,), sigma_val)
                analytic_P = graph.transition(idx, sigma)
                self.assertTrue(
                    torch.allclose(analytic_P, exact_P, atol=1e-5),
                    f"Transition mismatch for {graph.__class__.__name__} at sigma={sigma_val}",
                )

    def test_score_entropy_minimum_is_zero(self):
        for graph in [UniformGraph(vocab_size=6), AbsorbingGraph(vocab_size=6)]:
            x0 = torch.randint(0, graph.vocab_size, (256, 4))
            sigma = torch.rand(256) * 2.0 + 0.1
            xt = graph.sample_transition(x0, sigma)
            exact_ratio = graph.staggered_score(x0, xt, sigma)
            exact_log = torch.log(exact_ratio.clamp_min(1e-12))

            loss_opt = graph.score_entropy(exact_log, sigma, xt, x0)
            self.assertTrue(
                torch.allclose(loss_opt, torch.zeros_like(loss_opt), atol=1e-4),
                f"Optimal DSE not zero for {graph.__class__.__name__}: max={loss_opt.max().item()}",
            )

            # Perturbed score must give strictly larger average loss
            perturbed_log = exact_log + 0.3 * torch.randn_like(exact_log)
            loss_pert = graph.score_entropy(perturbed_log, sigma, xt, x0)
            self.assertGreater(loss_pert.mean().item(), loss_opt.mean().item() + 1e-3)

    def test_oracle_1d_sampling_and_nelbo(self):
        """With exact oracle concrete score on a 1D categorical distribution:
        1) Analytic sampler recovers p0 with tiny TV distance.
        2) NELBO closely matches the true Shannon entropy H(p0).
        """
        N = 8
        p0 = torch.tensor([0.30, 0.05, 0.25, 0.02, 0.18, 0.03, 0.12, 0.05])
        true_entropy = -(p0 * torch.log(p0)).sum().item()
        noise = LogLinearNoise(eps=1e-3)

        for graph in [UniformGraph(N), AbsorbingGraph(N)]:
            # Embed p0 into graph.dim
            p0_full = torch.zeros(graph.dim)
            p0_full[:N] = p0

            def oracle_score_fn(xt: torch.Tensor, sigma_bar: torch.Tensor) -> torch.Tensor:
                # Vectorized exact p_t = p0 @ exp(sigma_bar * Q) using graph.transition
                # xt: (B, 1), sigma_bar: (B,)
                B = xt.shape[0]
                idx = torch.arange(graph.dim, device=xt.device).unsqueeze(0).expand(B, -1)
                P = graph.transition(idx, sigma_bar.unsqueeze(1))  # (B, dim, dim)
                pt = torch.einsum("i,bij->bj", p0_full.to(xt.device), P)  # (B, dim)
                denom = pt.gather(-1, xt).clamp_min(1e-12)  # (B, 1)
                return (pt / denom).unsqueeze(1)  # (B, 1, dim)

            # 1) Test Analytic sampler recovery
            samples = sample_sedd(
                oracle_score_fn,
                graph,
                noise,
                shape=(4000, 1),
                steps=16,
                sampler="analytic",
                eps=1e-3,
            ).squeeze(-1)
            counts = torch.bincount(samples, minlength=N).float()
            emp_p = counts / counts.sum()
            tv = 0.5 * (emp_p - p0).abs().sum().item()
            self.assertLess(tv, 0.03, f"Oracle TV too large for {graph.__class__.__name__}: {tv}")

            # 2) Test NELBO vs true entropy H(p0)
            class OracleLogModel(torch.nn.Module):
                def forward(self, xt, sigma_bar):
                    return torch.log(oracle_score_fn(xt, sigma_bar).clamp_min(1e-12))

            x0_eval = torch.multinomial(p0, num_samples=1000, replacement=True).unsqueeze(-1)
            nelbo = estimate_nelbo(OracleLogModel(), graph, noise, x0_eval, num_mc=64).mean().item()
            # NELBO is an upper bound on H(p0), and with exact score should be very tight
            self.assertAlmostEqual(
                nelbo,
                true_entropy,
                delta=0.12,
                msg=f"Oracle NELBO ({nelbo:.4f}) far from H(p0) ({true_entropy:.4f}) for {graph.__class__.__name__}",
            )

    def test_tweedie_exact_bayes_posterior(self):
        """Verify Analytic Tweedie step matches exact Bayes posterior p_{s|t}(y | x_t)
        = p_s(y) * P_{t|s}(x_t | y) / p_t(x_t) in 1D for both Uniform and Absorbing graphs.
        """
        N = 6
        p0 = torch.tensor([0.35, 0.05, 0.25, 0.15, 0.12, 0.08])
        sigma_s = 0.4
        sigma_t = 1.1
        dsigma = sigma_t - sigma_s

        for graph in [UniformGraph(N), AbsorbingGraph(N)]:
            S = graph.dim
            p0_full = torch.zeros(S)
            p0_full[:N] = p0
            idx = torch.arange(S)
            Ps = graph.transition(idx, torch.full((S,), sigma_s))  # (S, S)
            Pt = graph.transition(idx, torch.full((S,), sigma_t))  # (S, S)
            E = graph.transition(idx, torch.full((S,), dsigma))    # (S, S)

            p_s = p0_full @ Ps  # (S,)
            p_t = p0_full @ Pt  # (S,)

            # Test every reachable x_t state (p_t(x_t) > 0)
            xt = torch.arange(S)
            # Exact concrete score s_t(x_t)_y = p_t(y) / p_t(x_t)
            score = p_t.unsqueeze(0) / p_t.unsqueeze(1).clamp_min(1e-12)
            analytic_post = graph.reverse_step_analytic(
                xt, score, torch.full((S,), dsigma)
            )
            # Exact Bayes posterior: post[x_t, y] = p_s(y) * E[y, x_t] / p_t(x_t)
            exact_post = (p_s.unsqueeze(0) * E.T) / p_t.unsqueeze(1).clamp_min(1e-12)
            self.assertTrue(
                torch.allclose(analytic_post, exact_post, atol=1e-5),
                f"Tweedie posterior mismatch for {graph.__class__.__name__}: "
                f"max_err={(analytic_post - exact_post).abs().max().item()}",
            )

    def test_infilling_clamping_invariant(self):
        """Verify zero-shot infilling preserves all observed tokens for SEDD and D3PM."""
        B, L, V = 8, 12, 4
        cond_tokens = torch.randint(0, V, (B, L))
        cond_mask = torch.zeros((B, L), dtype=torch.bool)
        cond_mask[:, :6] = True
        noise = LogLinearNoise(eps=1e-3)

        for graph in [UniformGraph(V), AbsorbingGraph(V)]:
            dummy_score = lambda xt, sb, d=graph.dim: torch.ones((*xt.shape, d), device=xt.device)
            out = sample_sedd(
                dummy_score, graph, noise, (B, L), steps=8, sampler="analytic",
                cond_tokens=cond_tokens, cond_mask=cond_mask,
            )
            self.assertTrue(torch.equal(out[cond_mask], cond_tokens[cond_mask]))

        d3pm = D3PMAbsorbing(seq_len=L, vocab_size=V, num_timesteps=16, d_model=32, n_heads=2, n_layers=1)
        out_d3pm = d3pm.sample(B, steps=8, cond_tokens=cond_tokens, cond_mask=cond_mask)
        self.assertTrue(torch.equal(out_d3pm[cond_mask], cond_tokens[cond_mask]))


if __name__ == "__main__":
    unittest.main()
