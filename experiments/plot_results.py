"""Generate publication-quality figures for the IERG5130 SEDD Technical Report."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

FIG_DIR = "report/figures"


def save_fig(fig, stem: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"))
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=220)
    plt.close(fig)
    print(f"Saved {FIG_DIR}/{stem}.pdf and .png")


def plot_fig1_2d_synthetic(exp1: dict):
    t1a = exp1["task_1a"]
    true_grid = np.array(t1a["true_grid"])
    abs_grid = np.array(t1a["learned"]["absorbing"]["learned_grid"])
    uni_grid = np.array(t1a["learned"]["uniform"]["learned_grid"])
    true_h = t1a["true_entropy_nats"]

    fig = plt.figure(figsize=(10.5, 6.4))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.45)

    vmax = max(true_grid.max(), abs_grid.max(), uni_grid.max())
    grids = [
        (true_grid, f"Ground Truth\n$H(p_{{data}})={true_h:.3f}$ nats"),
        (abs_grid, f"SEDD-Absorb (Learned)\nTV={t1a['learned']['absorbing']['final_tv']:.4f}, KL={t1a['learned']['absorbing']['final_kl']:.4f}"),
        (uni_grid, f"SEDD-Uniform (Learned)\nTV={t1a['learned']['uniform']['final_tv']:.4f}, KL={t1a['learned']['uniform']['final_kl']:.4f}"),
    ]
    for i, (g, title) in enumerate(grids):
        ax = fig.add_subplot(gs[0, i * 2 : (i + 1) * 2])
        im = ax.imshow(g, cmap="viridis", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9.8)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        if i == 0:
            ax.set_ylabel("$x_2$")
        ax.set_xlabel("$x_1$")
    cbar = fig.colorbar(im, ax=fig.axes[:3], shrink=0.88, pad=0.02)
    cbar.set_label("Probability mass", fontsize=9)

    # Bottom-left: Oracle NFE vs TV (Analytic vs Euler)
    ax_nfe = fig.add_subplot(gs[1, 0:3])
    styles = [
        ("absorbing", "analytic", "Absorb + Analytic", "#1f77b4", "-o"),
        ("absorbing", "euler", "Absorb + Euler", "#1f77b4", "--s"),
        ("uniform", "analytic", "Uniform + Analytic", "#d62728", "-^"),
        ("uniform", "euler", "Uniform + Euler", "#d62728", "--d"),
    ]
    for g_name, s_name, label, color, fmt in styles:
        pts = t1a["oracle_nfe"][g_name][s_name]
        xs = [p["steps"] for p in pts]
        ys = [p["tv"] for p in pts]
        ax_nfe.plot(xs, ys, fmt, color=color, label=label, linewidth=1.6, markersize=5)
    ax_nfe.set_xscale("log", base=2)
    ax_nfe.set_xticks([4, 8, 16, 32, 64])
    ax_nfe.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_nfe.set_xlabel("Sampling Steps (NFE)")
    ax_nfe.set_ylabel("Total Variation Distance (TV)")
    ax_nfe.set_title("Oracle Score Verification: Analytic vs. Euler")
    ax_nfe.grid(True, alpha=0.3)
    ax_nfe.legend(frameon=True)

    # Bottom-right: Training convergence (NELBO vs True Entropy)
    ax_conv = fig.add_subplot(gs[1, 3:6])
    for g_name, label, color in [("absorbing", "SEDD-Absorb", "#1f77b4"), ("uniform", "SEDD-Uniform", "#d62728")]:
        hist = t1a["learned"][g_name]["history"]
        xs = [h["step"] for h in hist if h["step"] >= 250]
        ys = [h["nelbo"] for h in hist if h["step"] >= 250]
        ax_conv.plot(xs, ys, "-o", color=color, label=label, linewidth=1.6, markersize=4.5)
    ax_conv.axhline(true_h, color="black", linestyle=":", linewidth=1.5, label=f"True Entropy $H={true_h:.3f}$")
    ax_conv.set_xlabel("Training Step")
    ax_conv.set_ylabel("Estimated NELBO (nats)")
    ax_conv.set_title("NELBO Convergence to Ground-Truth Entropy")
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend(frameon=True)

    save_fig(fig, "fig1_2d_synthetic")


def plot_fig2_markov(exp1: dict):
    t1b = exp1["task_1b"]
    true_h = t1b["true_entropy_nats_per_tok"]
    models = t1b["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: Bar chart of NLL/NELBO vs True Entropy
    order = [
        ("Autoregressive (AR)", "AR\n(Exact NLL)", "#2ca02c"),
        ("SEDD-Absorb (LogLinear)", "SEDD-Absorb\n(LogLinear)", "#1f77b4"),
        ("SEDD-Absorb (Geometric)", "SEDD-Absorb\n(Geometric)", "#6baed6"),
        ("D3PM-Absorb", "D3PM\n(Absorb)", "#ff7f0e"),
        ("SEDD-Uniform (LogLinear)", "SEDD-Uniform\n(LogLinear)", "#d62728"),
    ]
    labels = [o[1] for o in order]
    vals = [models[o[0]]["nll_per_tok"] for o in order]
    colors = [o[2] for o in order]

    bars = ax1.bar(range(len(order)), vals, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    ax1.axhline(true_h, color="black", linestyle="--", linewidth=1.4, label=f"Exact True Entropy ({true_h:.3f})")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(1.85, max(vals) + 0.25)
    ax1.set_ylabel("NLL / NELBO (nats/token)")
    ax1.set_title("Likelihood Tightness on Markov Chain ($L=32, V=16$)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", frameon=True)

    # Right: NFE vs Bigram TV
    curves = [
        ("SEDD-Absorb (LogLinear)", "analytic", "SEDD-Absorb (Analytic)", "#1f77b4", "-o"),
        ("SEDD-Absorb (LogLinear)", "euler", "SEDD-Absorb (Euler)", "#1f77b4", "--s"),
        ("D3PM-Absorb", "default", "D3PM-Absorb", "#ff7f0e", "-^"),
        ("SEDD-Uniform (LogLinear)", "analytic", "SEDD-Uniform (Analytic)", "#d62728", "-d"),
    ]
    for m_name, s_name, label, color, fmt in curves:
        pts = models[m_name]["nfe_eval"][s_name]
        xs = [p["steps"] for p in pts]
        ys = [p["bigram_tv"] for p in pts]
        ax2.plot(xs, ys, fmt, color=color, label=label, linewidth=1.6, markersize=5)
    ar_tv = models["Autoregressive (AR)"]["nfe_eval"]["ancestral"][0]["bigram_tv"]
    ax2.axhline(ar_tv, color="#2ca02c", linestyle=":", linewidth=1.6, label=f"AR (32 steps, TV={ar_tv:.3f})")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([8, 16, 32, 64])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Sampling Steps (NFE)")
    ax2.set_ylabel("Empirical Bigram TV Distance ($\\downarrow$)")
    ax2.set_title("Sample Fidelity vs. Sampling Steps (NFE)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig2_markov_comparison")


def plot_fig3_mnist_tradeoff(exp2: dict):
    models = exp2["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    curves = [
        ("SEDD-Absorb", "analytic", "SEDD-Absorb (Analytic)", "#1f77b4", "-o"),
        ("SEDD-Absorb", "euler", "SEDD-Absorb (Euler)", "#1f77b4", "--s"),
        ("SEDD-Uniform", "analytic", "SEDD-Uniform (Analytic)", "#d62728", "-^"),
        ("D3PM-Absorb", "default", "D3PM-Absorb", "#ff7f0e", "-d"),
    ]
    ar_pt = models["Autoregressive (AR)"]["nfe_eval"]["ancestral"][0]

    # Left: NFE vs FFD (lower is better)
    for m_name, s_name, label, color, fmt in curves:
        pts = models[m_name]["nfe_eval"][s_name]
        ax1.plot([p["steps"] for p in pts], [p["mnist_ffd"] for p in pts], fmt, color=color, label=label, linewidth=1.6, markersize=5)
    ax1.axhline(ar_pt["mnist_ffd"], color="#2ca02c", linestyle=":", linewidth=1.6, label=f"AR (196 steps, FFD={ar_pt['mnist_ffd']:.1f})")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([8, 16, 32, 64, 128])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Sampling Steps (NFE)")
    ax1.set_ylabel("MNIST Feature Distance (FFD $\\downarrow$)")
    ax1.set_title("Binarized MNIST Quality vs. NFE")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True)

    # Right: Wall-clock Time vs FFD (Pareto frontier)
    for m_name, s_name, label, color, fmt in curves:
        pts = models[m_name]["nfe_eval"][s_name]
        ax2.plot([p["sample_time_s"] for p in pts], [p["mnist_ffd"] for p in pts], fmt, color=color, label=label, linewidth=1.6, markersize=5)
    ax2.scatter([ar_pt["sample_time_s"]], [ar_pt["mnist_ffd"]], color="#2ca02c", marker="*", s=140, zorder=5, label=f"AR (196 steps, {ar_pt['sample_time_s']:.2f}s)")
    ax2.set_xlabel("Wall-Clock Sampling Time for 512 Images (s)")
    ax2.set_ylabel("MNIST Feature Distance (FFD $\\downarrow$)")
    ax2.set_title("Compute-Quality Tradeoff (Wall-Clock Speed)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig3_mnist_tradeoff")


def plot_fig4_mnist_samples(npz_path: str, exp2: dict):
    data = np.load(npz_path)

    fig = plt.figure(figsize=(10.4, 5.8))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.1, 1.0], hspace=0.35)

    # Top panel: Unconditional samples (Real, SEDD-Absorb, D3PM-Absorb, AR)
    top_gs = gs[0].subgridspec(4, 12, wspace=0.06, hspace=0.08)
    row_specs = [
        ("real", "Real Test"),
        ("SEDD-Absorb", "SEDD-Absorb\n(64 steps)"),
        ("D3PM-Absorb", "D3PM-Absorb\n(64 steps)"),
        ("AR", "AR\n(196 steps)"),
    ]
    for r, (key, title) in enumerate(row_specs):
        imgs = data[key][:12].reshape(-1, 14, 14)
        for c in range(12):
            ax = fig.add_subplot(top_gs[r, c])
            ax.imshow(imgs[c], cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")
            if c == 0:
                ax.set_ylabel(title, rotation=0, labelpad=38, va="center", ha="right", fontsize=8.5)

    # Bottom panel: Zero-shot Infilling (Top-half, Left-half, Center-box)
    bot_gs = gs[1].subgridspec(3, 12, wspace=0.08, hspace=0.14)
    infill_specs = [
        ("top_half_masked", "Top-Half\nMasked"),
        ("left_half_masked", "Left-Half\nMasked"),
        ("center_box_masked", "Center-Box\nMasked"),
    ]
    gt_imgs = data["ground_truth"][:4].reshape(-1, 14, 14)
    for r, (m_key, m_label) in enumerate(infill_specs):
        mask = data[m_key + "_mask"].astype(bool)
        out_imgs = data[m_key + "_out"][:4].reshape(-1, 14, 14)
        for k in range(4):
            # 3 columns per digit: GT, Masked Input (gray = masked), SEDD Infill
            gt = gt_imgs[k]
            masked_vis = np.where(mask, gt, 0.45)
            out = out_imgs[k]
            for j, (img, sub_t) in enumerate([(gt, "GT"), (masked_vis, "Mask"), (out, "Infill")]):
                ax = fig.add_subplot(bot_gs[r, k * 3 + j])
                ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(0.5)
                    spine.set_color("#1f77b4" if j == 2 else "#bbbbbb")
                if r == 0:
                    ax.set_title(sub_t, fontsize=8, pad=2)
                if k == 0 and j == 0:
                    acc = exp2["infilling"][m_key]["pixel_accuracy"] * 100
                    ax.set_ylabel(f"{m_label}\n({acc:.1f}% acc)", rotation=0, labelpad=36, va="center", ha="right", fontsize=8.2)

    save_fig(fig, "fig4_mnist_samples_infill")


def main():
    with open("results/exp1_synthetic.json") as f:
        exp1 = json.load(f)
    plot_fig1_2d_synthetic(exp1)
    plot_fig2_markov(exp1)

    exp2_path = "results/exp2_mnist.json"
    npz_path = "results/exp2_mnist_samples.npz"
    if os.path.exists(exp2_path) and os.path.exists(npz_path):
        with open(exp2_path) as f:
            exp2 = json.load(f)
        plot_fig3_mnist_tradeoff(exp2)
        plot_fig4_mnist_samples(npz_path, exp2)
    else:
        print("Experiment 2 results not found yet; skipped Fig 3 & Fig 4.")


if __name__ == "__main__":
    main()
