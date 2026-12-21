"""Experiment 2: Real-World Benchmark on Binarized MNIST (14x14 = 196 discrete tokens).

Compares 6 models on unified hardware:
    1. SEDD-Absorb (LogLinear)  - Analytic & Euler samplers + denoise ablation
    2. SEDD-Uniform (LogLinear) - Analytic & Euler samplers + denoise ablation
    3. SEDD-Absorb (Geometric)  - Noise schedule sensitivity ablation on real data
    4. D3PM-Absorb              - Discrete-time absorbing diffusion baseline (T=128)
    5. Autoregressive (AR)      - Depth-matched causal Transformer (6L, d=192, ~2.71M)
    6. AR-Matched               - Parameter-matched causal Transformer (6L, d=240, ~4.20M)

Evaluations (run on a single dedicated GPU for apples-to-apples timing):
    - Test NLL / NELBO in bits per dimension (BPD) and nats/image (num_mc=64).
    - Large-sample quality: 2048 images x 3 repeats (mean +/- std MNIST-IS and MNIST-FFD)
      across NFE in {8, 16, 32, 64, 128} vs AR (196 steps).
    - Wall-clock sampling time for a batch of 512 images on the same GPU.
    - Denoise-step ablation: denoise=True vs denoise=False at NFE in {4, 8, 16, 32, 64}.
    - Cross-model Zero-Shot Arbitrary Infilling (SEDD-Absorb, SEDD-Uniform, D3PM-Absorb)
      on 256 test digits across Top-Half, Left-Half, and Center-Box masks.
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
import torchvision
from torchvision import transforms

from sedd.baselines import AutoregressiveTransformer, D3PMAbsorbing
from sedd.graph import AbsorbingGraph, UniformGraph
from sedd.losses import compute_dse_loss, estimate_nelbo
from sedd.models import DiscreteDiffusionTransformer
from sedd.noise import GeometricNoise, LogLinearNoise
from sedd.sampling import sample_sedd


ALL_MNIST_MODELS = [
    "SEDD-Absorb",
    "SEDD-Uniform",
    "SEDD-Absorb-Geom",
    "D3PM-Absorb",
    "Autoregressive (AR)",
    "AR-Matched",
]


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def agg_mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def load_binarized_mnist_14x14(data_dir: str, device: torch.device):
    """Load MNIST (auto-downloading if needed), downsample 28x28 -> 14x14, and binarize."""
    os.makedirs(data_dir, exist_ok=True)
    tf = transforms.ToTensor()
    train_ds = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=tf)
    test_ds = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=tf)

    def _process(ds):
        imgs = ds.data.float().unsqueeze(1) / 255.0
        down = F.avg_pool2d(imgs, kernel_size=2, stride=2).squeeze(1)
        bin_imgs = (down >= 0.35).long()
        labels = ds.targets.long()
        return bin_imgs.reshape(-1, 196).to(device), labels.to(device)

    x_train, y_train = _process(train_ds)
    x_test, y_test = _process(test_ds)
    return x_train, y_train, x_test, y_test


class Mnist14Classifier(nn.Module):
    """CNN classifier on 14x14 binarized MNIST for MNIST-IS and MNIST-FFD metrics."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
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


def get_or_train_classifier(
    x_train, y_train, x_test, y_test, ckpt_dir: str, device: torch.device
) -> tuple[Mnist14Classifier, float]:
    clf_path = os.path.join(ckpt_dir, "mnist14_classifier.pt")
    clf = Mnist14Classifier().to(device)
    if os.path.exists(clf_path):
        clf.load_state_dict(torch.load(clf_path, map_location=device, weights_only=True))
        clf.eval()
        with torch.no_grad():
            acc = (clf(x_test).argmax(dim=-1) == y_test).float().mean().item()
        print(f"Loaded evaluator CNN from {clf_path} (test acc={acc * 100:.2f}%)", flush=True)
        return clf, acc

    set_seed(0)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    bs = 256
    for _ in range(8):
        perm = torch.randperm(x_train.shape[0], device=device)
        clf.train()
        for i in range(0, x_train.shape[0], bs):
            idx = perm[i : i + bs]
            loss = F.cross_entropy(clf(x_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        acc = (clf(x_test).argmax(dim=-1) == y_test).float().mean().item()
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(clf.state_dict(), clf_path)
    print(f"Trained evaluator 14x14 MNIST CNN (test acc={acc * 100:.2f}%)", flush=True)
    return clf, acc


@torch.no_grad()
def evaluate_sample_quality(clf: Mnist14Classifier, samples: torch.Tensor, real_feats: torch.Tensor) -> dict:
    """Compute MNIST-IS, MNIST-FFD, and mean classifier confidence.
    Any unresolved [MASK] token (value == 2) is mapped to 0.5 (neutral gray).
    """
    clf.eval()
    x_float = torch.where(samples == 2, torch.full_like(samples, 0.5, dtype=torch.float32), samples.float())
    feats = clf.features(x_float)
    logits = clf.head(feats)
    probs = F.softmax(logits, dim=-1).clamp_min(1e-12)
    py = probs.mean(dim=0, keepdim=True)
    kl = (probs * (torch.log(probs) - torch.log(py))).sum(dim=-1)
    is_score = float(torch.exp(kl.mean()).item())
    mean_conf = float(probs.max(dim=-1).values.mean().item())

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


def _ckpt_filename(name: str) -> str:
    safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    return f"{safe}.pt"


def build_mnist_model(name: str, device: torch.device):
    """Instantiate model, graph (or None), and noise schedule (or None)."""
    L, V = 196, 2
    if name == "SEDD-Absorb":
        graph = AbsorbingGraph(V)
        noise = LogLinearNoise(eps=1e-3).to(device)
        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=192, n_heads=6, n_layers=6, absorb=True
        ).to(device)
        return model, graph, noise
    if name == "SEDD-Uniform":
        graph = UniformGraph(V)
        noise = LogLinearNoise(eps=1e-3).to(device)
        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=192, n_heads=6, n_layers=6, absorb=False
        ).to(device)
        return model, graph, noise
    if name == "SEDD-Absorb-Geom":
        graph = AbsorbingGraph(V)
        noise = GeometricNoise(sigma_min=1e-4, sigma_max=15.0).to(device)
        model = DiscreteDiffusionTransformer(
            seq_len=L, num_states=graph.dim, d_model=192, n_heads=6, n_layers=6, absorb=True
        ).to(device)
        return model, graph, noise
    if name == "D3PM-Absorb":
        model = D3PMAbsorbing(
            seq_len=L, vocab_size=V, num_timesteps=128, d_model=192, n_heads=6, n_layers=6
        ).to(device)
        return model, None, None
    if name == "Autoregressive (AR)":
        model = AutoregressiveTransformer(
            seq_len=L, vocab_size=V, d_model=192, n_heads=6, n_layers=6
        ).to(device)
        return model, None, None
    if name == "AR-Matched":
        # Parameter-matched to ~4.26M SEDD/D3PM models (d_model=240, 6 layers -> ~4.21M)
        model = AutoregressiveTransformer(
            seq_len=L, vocab_size=V, d_model=240, n_heads=6, n_layers=6
        ).to(device)
        return model, None, None
    raise ValueError(f"Unknown model: {name}")


def train_single_model(
    name: str,
    x_train: torch.Tensor,
    ckpt_dir: str,
    device: torch.device,
    train_steps: int = 8000,
    batch_size: int = 256,
):
    """Train one MNIST model and save EMA checkpoint + training metadata."""
    L = 196
    use_bf16 = device.type == "cuda"
    print(f"\n--- Training {name} ({train_steps} steps, bs={batch_size}) ---", flush=True)
    set_seed(42)

    model, graph, noise = build_mnist_model(name, device)
    ema_model = copy.deepcopy(model)
    n_params = sum(p.numel() for p in model.parameters())
    lr = 5e-4 if name.startswith("AR") or name.startswith("Autoregressive") else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(300, train_steps))

    loss_curve = []
    log_every = max(1, train_steps // 10)
    t0 = time.perf_counter()
    for step in range(1, train_steps + 1):
        model.train()
        idx = torch.randint(0, x_train.shape[0], (batch_size,), device=device)
        xb = x_train[idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if name.startswith("SEDD"):
                loss = compute_dse_loss(model, graph, noise, xb).mean()
            elif name == "D3PM-Absorb":
                loss = model.compute_loss(xb).mean()
            else:
                loss = model.compute_nll(xb).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=0.999)

        if step % log_every == 0 or step == 1:
            bpd = loss.detach().item() / (L * math.log(2.0))
            loss_curve.append({"step": step, "train_bpd": bpd})
            print(f"  [{name}] step={step:4d}/{train_steps} | train_bpd={bpd:.4f} (params={n_params:,})", flush=True)

    train_time = time.perf_counter() - t0
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, _ckpt_filename(name))
    torch.save(
        {
            "name": name,
            "params": n_params,
            "train_steps": train_steps,
            "train_time_s": train_time,
            "loss_curve": loss_curve,
            "state_dict": ema_model.state_dict(),
        },
        ckpt_path,
    )
    print(f"Saved checkpoint {ckpt_path} (train_time={train_time:.1f}s)", flush=True)


def _sample_chunked(sample_fn, total_samples: int, chunk_size: int = 512) -> tuple[torch.Tensor, float]:
    """Generate `total_samples` in chunks of `chunk_size`, returning all samples and
    the wall-clock time for one `chunk_size` batch (after warmup chunk if multiple).
    """
    chunks = []
    batch_times = []
    rem = total_samples
    while rem > 0:
        bs = min(chunk_size, rem)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = time.perf_counter()
        out = sample_fn(bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        chunks.append(out)
        if bs == chunk_size:
            batch_times.append(dt)
        rem -= bs
    # Use median of full-batch timings for clean wall-clock measurement
    time_512 = float(np.median(batch_times)) if batch_times else 0.0
    return torch.cat(chunks, dim=0), time_512


def evaluate_all_models(
    x_train, y_train, x_test, y_test,
    ckpt_dir: str,
    device: torch.device,
    models_to_eval: list[str],
    num_eval_samples: int = 2048,
    eval_repeats: int = 3,
):
    """Run all likelihood, large-sample FFD/IS, wall-clock timing, denoise ablation,
    and cross-model zero-shot infilling evaluations on a single dedicated GPU.
    """
    L = 196
    use_bf16 = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"\n=== Unified Single-GPU Evaluation on {gpu_name} ===", flush=True)

    clf, clf_acc = get_or_train_classifier(x_train, y_train, x_test, y_test, ckpt_dir, device)
    with torch.no_grad():
        real_feats = clf.features(x_test[:5000])
        real_metrics = evaluate_sample_quality(clf, x_test[:5000], real_feats)
    print(
        f"Real test set reference (5k imgs): IS={real_metrics['mnist_is']:.3f}, "
        f"FFD={real_metrics['mnist_ffd']:.3f}, ClfAcc={clf_acc*100:.2f}%",
        flush=True,
    )

    eval_subset = x_test[:2000]
    results = {
        "dataset": "Binarized MNIST 14x14",
        "seq_len": L,
        "vocab_size": 2,
        "eval_gpu": gpu_name,
        "classifier_test_acc": clf_acc,
        "num_eval_samples": num_eval_samples,
        "eval_repeats": eval_repeats,
        "real_reference": real_metrics,
        "models": {},
        "denoise_ablation": {},
        "infilling": {},
    }

    saved_samples = {}
    loaded = {}

    for name in models_to_eval:
        ckpt_path = os.path.join(ckpt_dir, _ckpt_filename(name))
        if not os.path.exists(ckpt_path):
            print(f"WARNING: checkpoint not found for {name}: {ckpt_path}; skipping.", flush=True)
            continue
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        model, graph, noise = build_mnist_model(name, device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        loaded[name] = (model, graph, noise)

        print(f"\n--- Evaluating {name} (params={blob['params']:,}) ---", flush=True)

        if name.startswith("SEDD"):
            # Test NELBO on 2000 test images (chunked 500x4 to keep VRAM tiny)
            nelbo_chunks = []
            for start in range(0, eval_subset.shape[0], 500):
                xb = eval_subset[start : start + 500]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    nelbo_chunks.append(estimate_nelbo(model, graph, noise, xb, num_mc=64).float())
            test_nats = torch.cat(nelbo_chunks).mean().item()
            test_bpd = test_nats / (L * math.log(2.0))
            metric_type = "NELBO"
            print(f"  [{name}] Test NELBO = {test_nats:.2f} nats/img ({test_bpd:.4f} BPD)", flush=True)

            def score_fn(xt, sb, m=model):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    log_s = m(xt, sb)
                return torch.exp(log_s.float().clamp(max=20.0))

            samplers = ["euler", "analytic"] if name != "SEDD-Absorb-Geom" else ["analytic"]
            nfe_list = [8, 16, 32, 64, 128] if name != "SEDD-Absorb-Geom" else [16, 32, 64]
            nfe_eval = {}
            for sampler_name in samplers:
                nfe_eval[sampler_name] = []
                for steps in nfe_list:
                    is_vals, ffd_vals, conf_vals, t512_vals = [], [], [], []
                    last_gen = None
                    for rep in range(eval_repeats):
                        set_seed(1000 + rep * 17 + steps)
                        gen, t512 = _sample_chunked(
                            lambda bs: sample_sedd(
                                score_fn, graph, noise, (bs, L), steps=steps, sampler=sampler_name, device=device
                            ),
                            total_samples=num_eval_samples,
                            chunk_size=512,
                        )
                        q = evaluate_sample_quality(clf, gen, real_feats)
                        is_vals.append(q["mnist_is"])
                        ffd_vals.append(q["mnist_ffd"])
                        conf_vals.append(q["mean_conf"])
                        t512_vals.append(t512)
                        last_gen = gen

                    is_m, is_s = agg_mean_std(is_vals)
                    ffd_m, ffd_s = agg_mean_std(ffd_vals)
                    conf_m, _ = agg_mean_std(conf_vals)
                    t512_m, t512_s = agg_mean_std(t512_vals)
                    nfe_eval[sampler_name].append({
                        "steps": steps,
                        "effective_nfe": steps + 1,
                        "sample_time_s": t512_m,
                        "sample_time_std": t512_s,
                        "mnist_is": is_m,
                        "mnist_is_std": is_s,
                        "mnist_ffd": ffd_m,
                        "mnist_ffd_std": ffd_s,
                        "mean_conf": conf_m,
                    })
                    print(
                        f"    [{name} | {sampler_name:8s} | steps={steps:3d} (NFE={steps+1:3d})] "
                        f"IS={is_m:.3f}±{is_s:.3f}, FFD={ffd_m:.2f}±{ffd_s:.2f}, t512={t512_m:.3f}s",
                        flush=True,
                    )
                    if sampler_name == "analytic" and steps == 64 and name in ("SEDD-Absorb", "SEDD-Uniform"):
                        saved_samples[name] = last_gen[:32].cpu().numpy()

            # Denoise ablation for SEDD-Absorb and SEDD-Uniform
            if name in ("SEDD-Absorb", "SEDD-Uniform"):
                ab_rows = []
                for denoise_flag in [False, True]:
                    for steps in [4, 8, 16, 32, 64]:
                        set_seed(2026 + steps)
                        gen, _ = _sample_chunked(
                            lambda bs: sample_sedd(
                                score_fn, graph, noise, (bs, L), steps=steps,
                                sampler="analytic", denoise=denoise_flag, device=device,
                            ),
                            total_samples=num_eval_samples,
                            chunk_size=512,
                        )
                        mask_rate = float((gen == 2).float().mean().item()) if graph.absorb else 0.0
                        q = evaluate_sample_quality(clf, gen, real_feats)
                        ab_rows.append({
                            "steps": steps,
                            "denoise": denoise_flag,
                            "effective_nfe": steps + (1 if denoise_flag else 0),
                            "remaining_mask_rate": mask_rate,
                            "mnist_is": q["mnist_is"],
                            "mnist_ffd": q["mnist_ffd"],
                        })
                results["denoise_ablation"][name] = ab_rows

        elif name == "D3PM-Absorb":
            nelbo_chunks = []
            for start in range(0, eval_subset.shape[0], 500):
                xb = eval_subset[start : start + 500]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    nelbo_chunks.append(model.estimate_nelbo(xb, num_mc=64).float())
            test_nats = torch.cat(nelbo_chunks).mean().item()
            test_bpd = test_nats / (L * math.log(2.0))
            metric_type = "NELBO"
            print(f"  [{name}] Test NELBO = {test_nats:.2f} nats/img ({test_bpd:.4f} BPD)", flush=True)

            d3pm_nfe = []
            for steps in [8, 16, 32, 64, 128]:
                is_vals, ffd_vals, conf_vals, t512_vals = [], [], [], []
                last_gen = None
                for rep in range(eval_repeats):
                    set_seed(1000 + rep * 17 + steps)

                    def _d3pm_fn(bs):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            return model.sample(bs, steps=steps, device=device)

                    gen, t512 = _sample_chunked(_d3pm_fn, total_samples=num_eval_samples, chunk_size=512)
                    q = evaluate_sample_quality(clf, gen, real_feats)
                    is_vals.append(q["mnist_is"])
                    ffd_vals.append(q["mnist_ffd"])
                    conf_vals.append(q["mean_conf"])
                    t512_vals.append(t512)
                    last_gen = gen

                is_m, is_s = agg_mean_std(is_vals)
                ffd_m, ffd_s = agg_mean_std(ffd_vals)
                conf_m, _ = agg_mean_std(conf_vals)
                t512_m, t512_s = agg_mean_std(t512_vals)
                d3pm_nfe.append({
                    "steps": steps,
                    "effective_nfe": steps,
                    "sample_time_s": t512_m,
                    "sample_time_std": t512_s,
                    "mnist_is": is_m,
                    "mnist_is_std": is_s,
                    "mnist_ffd": ffd_m,
                    "mnist_ffd_std": ffd_s,
                    "mean_conf": conf_m,
                })
                print(
                    f"    [{name} | steps={steps:3d}] IS={is_m:.3f}±{is_s:.3f}, "
                    f"FFD={ffd_m:.2f}±{ffd_s:.2f}, t512={t512_m:.3f}s",
                    flush=True,
                )
                if steps == 64:
                    saved_samples["D3PM-Absorb"] = last_gen[:32].cpu().numpy()
            nfe_eval = {"default": d3pm_nfe}

        else:
            # Autoregressive (AR) or AR-Matched
            with torch.no_grad():
                nll_chunks = []
                for start in range(0, eval_subset.shape[0], 500):
                    xb = eval_subset[start : start + 500]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        nll_chunks.append(model.compute_nll(xb).float())
                test_nats = torch.cat(nll_chunks).mean().item()
            test_bpd = test_nats / (L * math.log(2.0))
            metric_type = "Exact NLL"
            print(f"  [{name}] Test Exact NLL = {test_nats:.2f} nats/img ({test_bpd:.4f} BPD)", flush=True)

            is_vals, ffd_vals, conf_vals, t512_vals = [], [], [], []
            last_gen = None
            for rep in range(eval_repeats):
                set_seed(1000 + rep * 17)

                def _ar_fn(bs):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        return model.sample(bs, device=device)

                gen, t512 = _sample_chunked(_ar_fn, total_samples=num_eval_samples, chunk_size=512)
                q = evaluate_sample_quality(clf, gen, real_feats)
                is_vals.append(q["mnist_is"])
                ffd_vals.append(q["mnist_ffd"])
                conf_vals.append(q["mean_conf"])
                t512_vals.append(t512)
                last_gen = gen

            is_m, is_s = agg_mean_std(is_vals)
            ffd_m, ffd_s = agg_mean_std(ffd_vals)
            conf_m, _ = agg_mean_std(conf_vals)
            t512_m, t512_s = agg_mean_std(t512_vals)
            print(
                f"    [{name} | 196 steps] IS={is_m:.3f}±{is_s:.3f}, "
                f"FFD={ffd_m:.2f}±{ffd_s:.2f}, t512={t512_m:.3f}s",
                flush=True,
            )
            if name == "Autoregressive (AR)":
                saved_samples["AR"] = last_gen[:32].cpu().numpy()
            elif name == "AR-Matched":
                saved_samples["AR-Matched"] = last_gen[:32].cpu().numpy()
            nfe_eval = {
                "ancestral": [{
                    "steps": L,
                    "effective_nfe": L,
                    "sample_time_s": t512_m,
                    "sample_time_std": t512_s,
                    "mnist_is": is_m,
                    "mnist_is_std": is_s,
                    "mnist_ffd": ffd_m,
                    "mnist_ffd_std": ffd_s,
                    "mean_conf": conf_m,
                }]
            }

        results["models"][name] = {
            "params": blob["params"],
            "train_steps": blob["train_steps"],
            "metric_type": metric_type,
            "test_nats": test_nats,
            "test_bpd": test_bpd,
            "train_time_s": blob["train_time_s"],
            "loss_curve": blob["loss_curve"],
            "nfe_eval": nfe_eval,
        }

    # Cross-model Zero-Shot Arbitrary Infilling (256 test digits)
    print("\n--- Cross-Model Zero-Shot Arbitrary Infilling (256 test digits) ---", flush=True)
    n_infill = 256
    infill_gt = x_test[:n_infill]
    infill_labels = y_test[:n_infill]

    masks_2d = {
        "top_half_masked": torch.cat([torch.zeros(7, 14), torch.ones(7, 14)], dim=0).bool(),
        "left_half_masked": torch.cat([torch.zeros(14, 7), torch.ones(14, 7)], dim=1).bool(),
        "center_box_masked": torch.ones(14, 14).bool(),
    }
    masks_2d["center_box_masked"][3:11, 3:11] = False

    infill_vis = {"ground_truth": infill_gt[:10].cpu().numpy()}
    for m_key, m2d in masks_2d.items():
        infill_vis[m_key + "_mask"] = m2d.numpy()

    for m_name in ["SEDD-Absorb", "SEDD-Uniform", "D3PM-Absorb"]:
        if m_name not in loaded:
            continue
        model, graph, noise = loaded[m_name]
        results["infilling"][m_name] = {}
        for mask_name, m2d in masks_2d.items():
            cond_mask = m2d.reshape(1, L).expand(n_infill, L).to(device)
            set_seed(3030)
            if m_name.startswith("SEDD"):
                def sfn(xt, sb, m=model):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        log_s = m(xt, sb)
                    return torch.exp(log_s.float().clamp(max=20.0))

                completed = sample_sedd(
                    sfn, graph, noise, (n_infill, L), steps=64, sampler="analytic",
                    device=device, cond_tokens=infill_gt, cond_mask=cond_mask,
                )
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    completed = model.sample(
                        n_infill, steps=64, device=device, cond_tokens=infill_gt, cond_mask=cond_mask
                    )

            missing = ~cond_mask
            pix_acc = (completed[missing] == infill_gt[missing]).float().mean().item()
            with torch.no_grad():
                clf_acc = (clf(completed).argmax(dim=-1) == infill_labels).float().mean().item()
            results["infilling"][m_name][mask_name] = {
                "masked_fraction": float(missing.float().mean().item()),
                "pixel_accuracy": pix_acc,
                "digit_class_preservation": clf_acc,
            }
            if m_name == "SEDD-Absorb":
                infill_vis[mask_name + "_out"] = completed[:10].cpu().numpy()
            infill_vis[f"{m_name}_{mask_name}_out"] = completed[:10].cpu().numpy()
            print(
                f"  [Infill | {m_name:12s} | {mask_name:17s}] "
                f"PixAcc={pix_acc*100:.2f}% | DigitPres={clf_acc*100:.2f}%",
                flush=True,
            )

    out_json = os.path.join("results", "exp2_mnist.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(
        os.path.join("results", "exp2_mnist_samples.npz"),
        real=x_test[:32].cpu().numpy(),
        **saved_samples,
        **infill_vis,
    )
    print(f"\nSaved Experiment 2 results to {out_json} and results/exp2_mnist_samples.npz", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Experiment 2: Binarized 14x14 MNIST Benchmark")
    p.add_argument("--data-dir", type=str, default=os.environ.get("MNIST_ROOT", "./data/mnist"))
    p.add_argument("--ckpt-dir", type=str, default=os.path.join("results", "checkpoints"))
    p.add_argument("--models", nargs="+", default=ALL_MNIST_MODELS)
    p.add_argument("--train-steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-eval-samples", type=int, default=2048)
    p.add_argument("--eval-repeats", type=int, default=3)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)
    print(f"Running Experiment 2 on device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

    x_train, y_train, x_test, y_test = load_binarized_mnist_14x14(args.data_dir, device)
    print(f"Loaded MNIST 14x14: train={tuple(x_train.shape)}, test={tuple(x_test.shape)}", flush=True)

    if not args.eval_only:
        for name in args.models:
            train_single_model(
                name, x_train, args.ckpt_dir, device,
                train_steps=args.train_steps, batch_size=args.batch_size,
            )

    if not args.train_only:
        evaluate_all_models(
            x_train, y_train, x_test, y_test,
            args.ckpt_dir, device,
            models_to_eval=args.models,
            num_eval_samples=args.num_eval_samples,
            eval_repeats=args.eval_repeats,
        )


if __name__ == "__main__":
    main()
