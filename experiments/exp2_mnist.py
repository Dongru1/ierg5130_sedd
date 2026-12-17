"""Experiment 2: Real-World Benchmark on Binarized MNIST (14x14 = 196 discrete tokens).

Compares:
    1. SEDD-Absorb (LogLinear)  - Analytic & Euler samplers
    2. SEDD-Uniform (LogLinear) - Analytic & Euler samplers
    3. D3PM-Absorb              - Discrete-time absorbing diffusion baseline
    4. Autoregressive (AR)      - Causal Transformer baseline (exact NLL, 196-step sequential sampling)

Evaluations:
    - Test Negative Log-Likelihood / NELBO in bits per dimension (BPD) and nats/image.
    - Sampling efficiency: Wall-clock time vs NFE in {8, 16, 32, 64, 128} vs AR (196 steps).
    - Sample quality: Frechet-like feature / pixel marginal & classifier-free structural realism +
      a lightweight MNIST CNN classifier accuracy/entropy (Inception-like score on 14x14 MNIST!).
    - Zero-shot Arbitrary Infilling (top-half, left-half, center-box masking) with SEDD-Absorb.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms

from sedd.baselines import AutoregressiveTransformer, D3PMAbsorbing
from sedd.graph import AbsorbingGraph, UniformGraph
from sedd.losses import compute_dse_loss, estimate_nelbo
from sedd.models import DiscreteDiffusionTransformer
from sedd.noise import LogLinearNoise
from sedd.sampling import sample_sedd


MNIST_ROOT = "<DATA_ROOT>/datasets/mnist"


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_binarized_mnist_14x14(device: torch.device):
    """Load MNIST from shared datasets dir, downsample 28x28 -> 14x14, and binarize."""
    tf = transforms.ToTensor()
    train_ds = torchvision.datasets.MNIST(root=MNIST_ROOT, train=True, download=False, transform=tf)
    test_ds = torchvision.datasets.MNIST(root=MNIST_ROOT, train=False, download=False, transform=tf)

    def _process(ds):
        imgs = ds.data.float().unsqueeze(1) / 255.0  # (N, 1, 28, 28)
        down = F.avg_pool2d(imgs, kernel_size=2, stride=2).squeeze(1)  # (N, 14, 14)
        bin_imgs = (down >= 0.35).long()  # crisp binary digits
        labels = ds.targets.long()
        return bin_imgs.reshape(-1, 196).to(device), labels.to(device)

    x_train, y_train = _process(train_ds)
    x_test, y_test = _process(test_ds)
    return x_train, y_train, x_test, y_test


class Mnist14Classifier(nn.Module):
    """Small CNN classifier on 14x14 binarized MNIST to compute quantitative
    sample quality metrics (Classifier Confidence, Class Entropy / Inception-like Score,
    and FID-like feature distance in penultimate layer).
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def features(self, x_seq: torch.Tensor) -> torch.Tensor:
        img = x_seq.float().reshape(-1, 1, 14, 14)
        return self.conv(img)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x_seq))


def train_eval_classifier(x_train, y_train, x_test, y_test, device: torch.device) -> Mnist14Classifier:
    set_seed(0)
    clf = Mnist14Classifier().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    bs = 256
    for epoch in range(8):
        perm = torch.randperm(x_train.shape[0], device=device)
        clf.train()
        for i in range(0, x_train.shape[0], bs):
            idx = perm[i : i + bs]
            logits = clf(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        acc = (clf(x_test).argmax(dim=-1) == y_test).float().mean().item()
    print(f"Evaluator 14x14 MNIST CNN test accuracy: {acc * 100:.2f}%")
    return clf


@torch.no_grad()
def evaluate_sample_quality(clf: Mnist14Classifier, samples: torch.Tensor, real_feats: torch.Tensor) -> dict:
    """Compute:
    - Inception-like Score (IS): exp(E_x[KL(p(y|x) || p(y))]) on 14x14 MNIST (max=10)
    - Frechet Feature Distance (FFD): Frechet distance between penultimate CNN features
    - Mean max-class confidence
    """
    clf.eval()
    feats = clf.features(samples)
    logits = clf.head(feats)
    probs = F.softmax(logits, dim=-1).clamp_min(1e-12)
    py = probs.mean(dim=0, keepdim=True)
    kl = (probs * (torch.log(probs) - torch.log(py))).sum(dim=-1)
    is_score = float(torch.exp(kl.mean()).item())
    mean_conf = float(probs.max(dim=-1).values.mean().item())

    # Frechet distance in 128-dim CNN feature space
    f_gen = feats.cpu().numpy().astype(np.float64)
    f_real = real_feats.cpu().numpy().astype(np.float64)
    mu1, mu2 = f_gen.mean(axis=0), f_real.mean(axis=0)
    s1 = np.cov(f_gen, rowvar=False) + 1e-6 * np.eye(f_gen.shape[1])
    s2 = np.cov(f_real, rowvar=False) + 1e-6 * np.eye(f_real.shape[1])

    from scipy.linalg import sqrtm
    covmean = sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    ffd = float(diff @ diff + np.trace(s1 + s2 - 2.0 * covmean))
    return {"mnist_is": is_score, "mnist_ffd": ffd, "mean_conf": mean_conf}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 2 (Binarized 14x14 MNIST) on device: {device}")
    os.makedirs("results", exist_ok=True)

    x_train, y_train, x_test, y_test = load_binarized_mnist_14x14(device)
    print(f"Loaded MNIST 14x14: train={tuple(x_train.shape)}, test={tuple(x_test.shape)}")

    clf = train_eval_classifier(x_train, y_train, x_test, y_test, device)
    with torch.no_grad():
        real_feats = clf.features(x_test[:2000])
        real_metrics = evaluate_sample_quality(clf, x_test[:2000], real_feats)
    print(f"Real test set reference: IS={real_metrics['mnist_is']:.3f}, FFD={real_metrics['mnist_ffd']:.3f}")

    L, V = 196, 2
    d_model, n_heads, n_layers = 192, 6, 6
    train_steps = 6000
    batch_size = 256
    eval_subset = x_test[:1000]
    use_bf16 = device.type == "cuda"

    def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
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

    results = {
        "dataset": "Binarized MNIST 14x14",
        "seq_len": L,
        "vocab_size": V,
        "real_reference": real_metrics,
        "models": {},
        "infilling": {},
    }

    saved_samples = {}

    # 1) Train SEDD-Absorb & SEDD-Uniform
    sedd_models = {}
    for name, graph in [("SEDD-Absorb", AbsorbingGraph(V)), ("SEDD-Uniform", UniformGraph(V))]:
        print(f"\n--- Training {name} ---")
        set_seed(42)
        noise = LogLinearNoise(eps=1e-3).to(device)
        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, absorb=graph.absorb
        ).to(device)
        ema_model = copy.deepcopy(model)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(200, train_steps))

        loss_curve = []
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
            update_ema(ema_model, model, decay=0.998)
            if step % 600 == 0 or step == 1:
                bpd = loss.detach().item() / (L * math.log(2.0))
                loss_curve.append({"step": step, "train_bpd": bpd})
                print(f"  [{name}] step={step:4d}/{train_steps} | train_bpd={bpd:.4f}", flush=True)
        train_time = time.perf_counter() - t0

        ema_model.eval()
        nelbo_nats = estimate_nelbo(ema_model, graph, noise, eval_subset, num_mc=32).mean().item()
        nelbo_bpd = nelbo_nats / (L * math.log(2.0))
        print(f"  [{name}] Test NELBO = {nelbo_nats:.2f} nats/img ({nelbo_bpd:.4f} BPD), train_time={train_time:.1f}s", flush=True)

        score_fn = lambda xt, sb, m=ema_model: torch.exp(m(xt, sb).clamp(max=20.0))
        nfe_eval = {}
        for sampler_name in ["euler", "analytic"]:
            nfe_eval[sampler_name] = []
            for steps in [8, 16, 32, 64, 128]:
                torch.cuda.synchronize() if device.type == "cuda" else None
                ts = time.perf_counter()
                gen = sample_sedd(score_fn, graph, noise, (512, L), steps=steps, sampler=sampler_name, device=device)
                torch.cuda.synchronize() if device.type == "cuda" else None
                gen_time = time.perf_counter() - ts
                q = evaluate_sample_quality(clf, gen, real_feats)
                nfe_eval[sampler_name].append({
                    "steps": steps,
                    "sample_time_s": gen_time,
                    **q,
                })
                print(
                    f"    [{name} | {sampler_name:8s} | NFE={steps:3d}] "
                    f"IS={q['mnist_is']:.3f}, FFD={q['mnist_ffd']:.2f}, time={gen_time:.3f}s",
                    flush=True,
                )
                if sampler_name == "analytic" and steps == 64:
                    saved_samples[name] = gen[:32].cpu().numpy()

        results["models"][name] = {
            "params": n_params,
            "metric_type": "NELBO",
            "test_nats": nelbo_nats,
            "test_bpd": nelbo_bpd,
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "nfe_eval": nfe_eval,
        }
        sedd_models[name] = (ema_model, graph, noise)

    # 2) Train D3PM-Absorb baseline
    print("\n--- Training D3PM-Absorb ---", flush=True)
    set_seed(42)
    d3pm = D3PMAbsorbing(
        seq_len=L, vocab_size=V, num_timesteps=128, d_model=d_model, n_heads=n_heads, n_layers=n_layers
    ).to(device)
    ema_d3pm = copy.deepcopy(d3pm)
    n_params_d3pm = sum(p.numel() for p in d3pm.parameters())
    opt = torch.optim.AdamW(d3pm.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(200, train_steps))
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
        update_ema(ema_d3pm, d3pm, decay=0.998)
        if step % 1200 == 0:
            print(f"  [D3PM-Absorb] step={step:4d}/{train_steps} | train_bpd={loss.detach().item() / (L * math.log(2.0)):.4f}", flush=True)
    d3pm_train_time = time.perf_counter() - t0
    ema_d3pm.eval()
    d3pm_nats = ema_d3pm.estimate_nelbo(eval_subset, num_mc=32).mean().item()
    d3pm_bpd = d3pm_nats / (L * math.log(2.0))
    print(f"  [D3PM-Absorb] Test NELBO = {d3pm_nats:.2f} nats/img ({d3pm_bpd:.4f} BPD)", flush=True)
    d3pm_nfe = []
    for steps in [8, 16, 32, 64, 128]:
        torch.cuda.synchronize() if device.type == "cuda" else None
        ts = time.perf_counter()
        gen = ema_d3pm.sample(512, steps=steps, device=device)
        torch.cuda.synchronize() if device.type == "cuda" else None
        gen_time = time.perf_counter() - ts
        q = evaluate_sample_quality(clf, gen, real_feats)
        d3pm_nfe.append({"steps": steps, "sample_time_s": gen_time, **q})
        print(f"    [D3PM-Absorb | NFE={steps:3d}] IS={q['mnist_is']:.3f}, FFD={q['mnist_ffd']:.2f}, time={gen_time:.3f}s", flush=True)
        if steps == 64:
            saved_samples["D3PM-Absorb"] = gen[:32].cpu().numpy()

    results["models"]["D3PM-Absorb"] = {
        "params": n_params_d3pm,
        "metric_type": "NELBO",
        "test_nats": d3pm_nats,
        "test_bpd": d3pm_bpd,
        "train_time_s": d3pm_train_time,
        "nfe_eval": {"default": d3pm_nfe},
    }

    # 3) Train Autoregressive Transformer baseline
    print("\n--- Training Autoregressive Transformer (AR) ---", flush=True)
    set_seed(42)
    ar = AutoregressiveTransformer(
        seq_len=L, vocab_size=V, d_model=d_model, n_heads=n_heads, n_layers=n_layers
    ).to(device)
    n_params_ar = sum(p.numel() for p in ar.parameters())
    opt = torch.optim.AdamW(ar.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(200, train_steps))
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
        if step % 1200 == 0:
            print(f"  [AR] step={step:4d}/{train_steps} | train_bpd={loss.detach().item() / (L * math.log(2.0)):.4f}", flush=True)
    ar_train_time = time.perf_counter() - t0
    ar.eval()
    with torch.no_grad():
        ar_nats = ar.compute_nll(eval_subset).mean().item()
    ar_bpd = ar_nats / (L * math.log(2.0))
    torch.cuda.synchronize() if device.type == "cuda" else None
    ts = time.perf_counter()
    ar_gen = ar.sample(512, device=device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ar_gen_time = time.perf_counter() - ts
    ar_q = evaluate_sample_quality(clf, ar_gen, real_feats)
    saved_samples["AR"] = ar_gen[:32].cpu().numpy()
    print(
        f"  [AR] Test Exact NLL = {ar_nats:.2f} nats/img ({ar_bpd:.4f} BPD) | "
        f"196-step IS={ar_q['mnist_is']:.3f}, FFD={ar_q['mnist_ffd']:.2f}, time={ar_gen_time:.3f}s",
        flush=True,
    )
    results["models"]["Autoregressive (AR)"] = {
        "params": n_params_ar,
        "metric_type": "Exact NLL",
        "test_nats": ar_nats,
        "test_bpd": ar_bpd,
        "train_time_s": ar_train_time,
        "nfe_eval": {"ancestral": [{"steps": L, "sample_time_s": ar_gen_time, **ar_q}]},
    }

    # 4) Zero-shot Arbitrary Infilling with SEDD-Absorb
    print("\n--- Zero-shot Arbitrary Infilling (SEDD-Absorb) ---")
    sedd_abs_model, sedd_abs_graph, sedd_abs_noise = sedd_models["SEDD-Absorb"]
    score_fn_abs = lambda xt, sb: torch.exp(sedd_abs_model(xt, sb).clamp(max=20.0))

    infill_gt = x_test[:128]
    infill_labels = y_test[:128]

    masks_2d = {
        "top_half_masked": torch.cat([torch.zeros(7, 14), torch.ones(7, 14)], dim=0).bool(),
        "left_half_masked": torch.cat([torch.zeros(14, 7), torch.ones(14, 7)], dim=1).bool(),
        "center_box_masked": torch.ones(14, 14).bool(),
    }
    masks_2d["center_box_masked"][3:11, 3:11] = False

    infill_vis = {"ground_truth": infill_gt[:10].cpu().numpy()}
    for mask_name, m2d in masks_2d.items():
        cond_mask = m2d.reshape(1, L).expand(128, L).to(device)
        completed = sample_sedd(
            score_fn_abs, sedd_abs_graph, sedd_abs_noise, (128, L),
            steps=64, sampler="analytic", device=device,
            cond_tokens=infill_gt, cond_mask=cond_mask,
        )
        missing = ~cond_mask
        pix_acc = (completed[missing] == infill_gt[missing]).float().mean().item()
        with torch.no_grad():
            clf_acc = (clf(completed).argmax(dim=-1) == infill_labels).float().mean().item()
        results["infilling"][mask_name] = {
            "masked_fraction": float(missing.float().mean().item()),
            "pixel_accuracy": pix_acc,
            "digit_class_preservation": clf_acc,
        }
        infill_vis[mask_name + "_mask"] = m2d.numpy()
        infill_vis[mask_name + "_out"] = completed[:10].cpu().numpy()
        print(
            f"  [Infill: {mask_name:18s}] Masked={missing.float().mean().item()*100:.1f}% | "
            f"PixelAcc={pix_acc*100:.2f}% | DigitPreservation={clf_acc*100:.2f}%"
        )

    # Save metrics JSON and sample arrays for plotting
    out_json = os.path.join("results", "exp2_mnist.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(
        os.path.join("results", "exp2_mnist_samples.npz"),
        real=x_test[:32].cpu().numpy(),
        **saved_samples,
        **infill_vis,
    )
    print(f"\nSaved Experiment 2 results to {out_json} and results/exp2_mnist_samples.npz")


if __name__ == "__main__":
    main()
