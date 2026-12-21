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
    "axes.titlesize": 10.8,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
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

    fig = plt.figure(figsize=(10.8, 6.6))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.0], hspace=0.34)

    # Top row: 3 heatmaps + dedicated colorbar slot (zero overlap)
    top_gs = outer[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.20)
    vmax = max(true_grid.max(), abs_grid.max(), uni_grid.max())
    grids = [
        (true_grid, f"Ground Truth\n$H(p_{{\\mathrm{{data}}}})={true_h:.3f}$ nats"),
        (abs_grid, f"SEDD-Absorb (Learned)\nTV={t1a['learned']['absorbing']['final_tv']:.4f}, KL={t1a['learned']['absorbing']['final_kl']:.4f}"),
        (uni_grid, f"SEDD-Uniform (Learned)\nTV={t1a['learned']['uniform']['final_tv']:.4f}, KL={t1a['learned']['uniform']['final_kl']:.4f}"),
    ]
    im = None
    for i, (g, title) in enumerate(grids):
        ax = fig.add_subplot(top_gs[0, i])
        im = ax.imshow(g, cmap="viridis", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9.8)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        if i == 0:
            ax.set_ylabel("$x_2$")
        ax.set_xlabel("$x_1$")
    cax = fig.add_subplot(top_gs[0, 3])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Probability mass", fontsize=9)

    # Bottom row: generous wspace=0.32 so y-labels never collide
    bot_gs = outer[1].subgridspec(1, 2, wspace=0.30)

    # Bottom-left: Oracle NFE vs TV (Analytic vs Euler)
    ax_nfe = fig.add_subplot(bot_gs[0, 0])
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
    ax_nfe.set_xlabel("Sampling Steps ($T_{\\mathrm{steps}}$)")
    ax_nfe.set_ylabel("Total Variation Distance (TV $\\downarrow$)")
    ax_nfe.set_title("Oracle Score Verification: Analytic vs. Euler")
    ax_nfe.grid(True, alpha=0.3)
    ax_nfe.legend(frameon=True, loc="upper right")

    # Bottom-right: Exact p_data-weighted NELBO convergence
    ax_conv = fig.add_subplot(bot_gs[0, 1])
    for g_name, label, color in [("absorbing", "SEDD-Absorb", "#1f77b4"), ("uniform", "SEDD-Uniform", "#d62728")]:
        hist = t1a["learned"][g_name]["history"]
        xs = [h["step"] for h in hist if h["step"] >= 250]
        ys = [h["nelbo"] for h in hist if h["step"] >= 250]
        ax_conv.plot(xs, ys, "-o", color=color, label=label, linewidth=1.6, markersize=4.5)
    ax_conv.axhline(true_h, color="black", linestyle=":", linewidth=1.6, label=f"True Entropy $H={true_h:.3f}$")
    ax_conv.set_xlabel("Training Step")
    ax_conv.set_ylabel("Exact-Weighted NELBO (nats)")
    ax_conv.set_title("NELBO Convergence to Ground-Truth Entropy")
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend(frameon=True, loc="upper right")

    save_fig(fig, "fig1_2d_synthetic")


def plot_fig2_markov(exp1: dict):
    t1b = exp1["task_1b"]
    true_h = t1b["true_entropy_nats_per_tok"]
    models = t1b["models"]
    has_1c = "task_1c" in exp1 and len(exp1["task_1c"].get("by_vocab", {})) > 0

    if has_1c:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.85))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
        ax3 = None

    # (a) Bar chart of converged NLL/NELBO (3-seed mean +/- std)
    order = [
        ("Autoregressive (AR)", "AR\n(Exact)", "#2ca02c"),
        ("SEDD-Absorb (LogLinear)", "SEDD-Abs\n(LogLin)", "#1f77b4"),
        ("SEDD-Absorb (Geometric)", "SEDD-Abs\n(Geom)", "#6baed6"),
        ("D3PM-Absorb", "D3PM\n(Absorb)", "#ff7f0e"),
        ("SEDD-Uniform (LogLinear)", "SEDD-Uni\n(LogLin)", "#d62728"),
    ]
    labels = [o[1] for o in order]
    vals = [models[o[0]]["nll_per_tok"] for o in order]
    stds = [models[o[0]].get("nll_per_tok_std", 0.0) for o in order]
    colors = [o[2] for o in order]

    bars = ax1.bar(
        range(len(order)), vals, yerr=stds, capsize=3, color=colors,
        width=0.58, edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.1}
    )
    ax1.axhline(true_h, color="black", linestyle="--", linewidth=1.4, label=f"Exact $H_{{\\mathrm{{true}}}}={true_h:.3f}$")
    for b, v, s in zip(bars, vals, stds):
        ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels(labels, fontsize=8.2)
    ymin = min(true_h - 0.15, min(vals) - 0.15)
    ymax = max(v + s for v, s in zip(vals, stds)) + 0.22
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("NLL / NELBO (nats/token)")
    ax1.set_title("(a) Likelihood Tightness ($V=16$, 3 seeds)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", frameon=True)

    # (b) Task 1B NFE vs Bigram TV
    curves = [
        ("SEDD-Absorb (LogLinear)", "analytic", "SEDD-Absorb (Analytic)", "#1f77b4", "-o"),
        ("SEDD-Absorb (LogLinear)", "euler", "SEDD-Absorb (Euler)", "#1f77b4", "--s"),
        ("D3PM-Absorb", "default", "D3PM-Absorb", "#ff7f0e", "-^"),
        ("SEDD-Uniform (LogLinear)", "analytic", "SEDD-Uniform (Analytic)", "#d62728", "-d"),
    ]
    for m_name, s_name, label, color, fmt in curves:
        pts = models[m_name]["nfe_eval"][s_name]
        xs = np.array([p["steps"] for p in pts])
        ys = np.array([p["bigram_tv"] for p in pts])
        es = np.array([p.get("bigram_tv_std", 0.0) for p in pts])
        ax2.plot(xs, ys, fmt, color=color, label=label, linewidth=1.6, markersize=5)
        if np.any(es > 0):
            ax2.fill_between(xs, ys - es, ys + es, color=color, alpha=0.14)
    ar_tv = models["Autoregressive (AR)"]["nfe_eval"]["ancestral"][0]["bigram_tv"]
    ax2.axhline(ar_tv, color="#2ca02c", linestyle=":", linewidth=1.6, label=f"AR (32 steps, TV={ar_tv:.3f})")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([8, 16, 32, 64])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Sampling Steps")
    ax2.set_ylabel("Empirical Bigram TV ($\\downarrow$)")
    ax2.set_title("(b) Sample Fidelity vs. Steps ($V=16$)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=7.6)

    # (c) Task 1C Controlled Vocabulary-Size Scaling (NELBO excess gap)
    if ax3 is not None:
        by_v = exp1["task_1c"]["by_vocab"]
        vs = sorted([int(k) for k in by_v.keys()])
        scale_specs = [
            ("SEDD-Absorb (LogLinear)", "SEDD-Absorb", "#1f77b4", "-o"),
            ("SEDD-Uniform (LogLinear)", "SEDD-Uniform", "#d62728", "-d"),
            ("D3PM-Absorb", "D3PM-Absorb", "#ff7f0e", "-^"),
            ("Autoregressive (AR)", "AR (Exact NLL)", "#2ca02c", ":s"),
        ]
        for m_name, label, color, fmt in scale_specs:
            gaps = np.array([by_v[str(v)]["models"][m_name]["gap_nats"] for v in vs])
            stds_v = np.array([by_v[str(v)]["models"][m_name]["nll_per_tok_std"] for v in vs])
            ax3.plot(vs, gaps, fmt, color=color, label=label, linewidth=1.7, markersize=5.2)
            if np.any(stds_v > 0):
                ax3.fill_between(vs, gaps - stds_v, gaps + stds_v, color=color, alpha=0.14)
        ax3.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax3.set_xscale("log", base=2)
        ax3.set_xticks(vs)
        ax3.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax3.set_xlabel("Vocabulary Size $V$")
        ax3.set_ylabel("Excess Gap $\\mathrm{NELBO} - H_{\\mathrm{true}}$ (nats/tok $\\downarrow$)")
        ax3.set_title("(c) Controlled Vocab-Size Scaling ($L=32$)")
        ax3.grid(True, alpha=0.3)
        ax3.legend(frameon=True, loc="upper left", fontsize=7.8)

    fig.tight_layout()
    save_fig(fig, "fig2_markov_comparison")


def plot_fig3_mnist_tradeoff(exp2: dict):
    models = exp2["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    curves = [
        ("SEDD-Absorb", "analytic", "SEDD-Absorb (Analytic)", "#1f77b4", "-o"),
        ("SEDD-Absorb", "euler", "SEDD-Absorb (Euler)", "#1f77b4", "--s"),
        ("SEDD-Uniform", "analytic", "SEDD-Uniform (Analytic)", "#d62728", "-^"),
        ("SEDD-Uniform", "euler", "SEDD-Uniform (Euler)", "#d62728", "--v"),
        ("D3PM-Absorb", "default", "D3PM-Absorb", "#ff7f0e", "-d"),
    ]
    ar_pt = models["Autoregressive (AR)"]["nfe_eval"]["ancestral"][0]
    arm_pt = models["AR-Matched"]["nfe_eval"]["ancestral"][0] if "AR-Matched" in models else None

    # Left: Steps vs FFD (mean +/- std over 2048 x 3)
    for m_name, s_name, label, color, fmt in curves:
        if m_name not in models or s_name not in models[m_name]["nfe_eval"]:
            continue
        pts = models[m_name]["nfe_eval"][s_name]
        xs = np.array([p["steps"] for p in pts])
        ys = np.array([p["mnist_ffd"] for p in pts])
        es = np.array([p.get("mnist_ffd_std", 0.0) for p in pts])
        ax1.plot(xs, ys, fmt, color=color, label=label, linewidth=1.6, markersize=5)
        if np.any(es > 0):
            ax1.fill_between(xs, ys - es, ys + es, color=color, alpha=0.14)
    ax1.axhline(ar_pt["mnist_ffd"], color="#2ca02c", linestyle=":", linewidth=1.6, label=f"AR-2.7M (196 steps, FFD={ar_pt['mnist_ffd']:.1f})")
    if arm_pt is not None:
        ax1.axhline(arm_pt["mnist_ffd"], color="#9467bd", linestyle="-.", linewidth=1.4, label=f"AR-4.2M (196 steps, FFD={arm_pt['mnist_ffd']:.1f})")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([8, 16, 32, 64, 128])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Sampling Steps")
    ax1.set_ylabel("MNIST Feature Distance (FFD $\\downarrow$)")
    ax1.set_title("(a) Binarized MNIST Quality vs. Steps ($2048\\times 3$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, fontsize=7.6)

    # Right: Wall-clock Time vs FFD (Unified RTX 3090)
    for m_name, s_name, label, color, fmt in curves:
        if m_name not in models or s_name not in models[m_name]["nfe_eval"]:
            continue
        pts = models[m_name]["nfe_eval"][s_name]
        xs = np.array([p["sample_time_s"] for p in pts])
        ys = np.array([p["mnist_ffd"] for p in pts])
        es = np.array([p.get("mnist_ffd_std", 0.0) for p in pts])
        ax2.plot(xs, ys, fmt, color=color, label=label, linewidth=1.6, markersize=5)
        if np.any(es > 0):
            ax2.fill_between(xs, ys - es, ys + es, color=color, alpha=0.14)
    ax2.scatter([ar_pt["sample_time_s"]], [ar_pt["mnist_ffd"]], color="#2ca02c", marker="*", s=150, zorder=5, label=f"AR-2.7M ({ar_pt['sample_time_s']:.2f}s)")
    if arm_pt is not None:
        ax2.scatter([arm_pt["sample_time_s"]], [arm_pt["mnist_ffd"]], color="#9467bd", marker="P", s=95, zorder=5, label=f"AR-4.2M ({arm_pt['sample_time_s']:.2f}s)")
    ax2.set_xlabel("Wall-Clock Time for 512 Images on RTX 3090 (s)")
    ax2.set_ylabel("MNIST Feature Distance (FFD $\\downarrow$)")
    ax2.set_title("(b) Compute-Quality Pareto Frontier")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "fig3_mnist_tradeoff")


def plot_fig4_mnist_samples(npz_path: str, exp2: dict):
    data = np.load(npz_path)

    fig = plt.figure(figsize=(10.8, 6.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.25, 1.0], hspace=0.32)

    # Top panel: Unconditional samples (ALL 5 rows including SEDD-Uniform!)
    row_specs = [
        ("real", "Real Test"),
        ("SEDD-Absorb", "SEDD-Absorb\n(64 steps)"),
        ("SEDD-Uniform", "SEDD-Uniform\n(64 steps)"),
        ("D3PM-Absorb", "D3PM-Absorb\n(64 steps)"),
        ("AR-Matched" if "AR-Matched" in data.files else "AR", "AR-4.2M\n(196 steps)" if "AR-Matched" in data.files else "AR\n(196 steps)"),
    ]
    top_gs = gs[0].subgridspec(len(row_specs), 12, wspace=0.06, hspace=0.08)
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
                ax.set_ylabel(title, rotation=0, labelpad=38, va="center", ha="right", fontsize=8.4)

    # Bottom panel: Cross-Model Zero-Shot Infilling (3 digits x 5 cols: GT, Mask, Abs, Uni, D3PM)
    infill_specs = [
        ("top_half_masked", "Top-Half\nMasked"),
        ("left_half_masked", "Left-Half\nMasked"),
        ("center_box_masked", "Center-Box\nMasked"),
    ]
    gt_imgs = data["ground_truth"][:3].reshape(-1, 14, 14)
    has_cross = "SEDD-Uniform_top_half_masked_out" in data.files and "D3PM-Absorb_top_half_masked_out" in data.files

    if has_cross:
        bot_gs = gs[1].subgridspec(3, 15, wspace=0.08, hspace=0.14)
        for r, (m_key, m_label) in enumerate(infill_specs):
            mask = data[m_key + "_mask"].astype(bool)
            out_abs = data[f"SEDD-Absorb_{m_key}_out"][:3].reshape(-1, 14, 14)
            out_uni = data[f"SEDD-Uniform_{m_key}_out"][:3].reshape(-1, 14, 14)
            out_d3 = data[f"D3PM-Absorb_{m_key}_out"][:3].reshape(-1, 14, 14)
            for k in range(3):
                gt = gt_imgs[k]
                masked_vis = np.where(mask, gt, 0.45)
                panels = [
                    (gt, "GT", "#bbbbbb"),
                    (masked_vis, "Mask", "#bbbbbb"),
                    (out_abs[k], "SEDD-A", "#1f77b4"),
                    (out_uni[k], "SEDD-U", "#d62728"),
                    (out_d3[k], "D3PM", "#ff7f0e"),
                ]
                for j, (img, sub_t, scolor) in enumerate(panels):
                    ax = fig.add_subplot(bot_gs[r, k * 5 + j])
                    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_linewidth(0.75 if j >= 2 else 0.45)
                        spine.set_color(scolor)
                    if r == 0:
                        ax.set_title(sub_t, fontsize=7.6, pad=2)
                    if k == 0 and j == 0:
                        ax.set_ylabel(m_label, rotation=0, labelpad=38, va="center", ha="right", fontsize=8.4)
    else:
        bot_gs = gs[1].subgridspec(3, 12, wspace=0.08, hspace=0.14)
        gt_imgs = data["ground_truth"][:4].reshape(-1, 14, 14)
        for r, (m_key, m_label) in enumerate(infill_specs):
            mask = data[m_key + "_mask"].astype(bool)
            out_imgs = data[m_key + "_out"][:4].reshape(-1, 14, 14)
            for k in range(4):
                gt = gt_imgs[k]
                masked_vis = np.where(mask, gt, 0.45)
                for j, (img, sub_t) in enumerate([(gt, "GT"), (masked_vis, "Mask"), (out_imgs[k], "Infill")]):
                    ax = fig.add_subplot(bot_gs[r, k * 3 + j])
                    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if r == 0:
                        ax.set_title(sub_t, fontsize=8, pad=2)
                    if k == 0 and j == 0:
                        ax.set_ylabel(m_label, rotation=0, labelpad=36, va="center", ha="right", fontsize=8.2)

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
