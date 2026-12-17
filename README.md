# IERG5130 Course Project: Score Entropy Discrete Diffusion (SEDD)

From-scratch PyTorch implementation and empirical study of **Score Entropy Discrete Diffusion Models** (*Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*, Lou, Meng & Ermon, ICML 2024 Best Paper).

## Project Structure

```
ierg5130-sedd/
├── sedd/
│   ├── __init__.py
│   ├── graph.py          # CTMC transition graphs (Uniform & Absorbing)
│   ├── noise.py          # Noise schedules (LogLinear & Geometric)
│   ├── losses.py         # Denoising Score Entropy (DSE) & NELBO likelihood bound
│   ├── sampling.py       # Euler & Analytic (Tweedie tau-leaping) samplers + Infilling
│   ├── models.py         # MLPScoreNet & DiscreteDiffusionTransformer (AdaLN-Zero)
│   └── baselines.py      # Autoregressive Transformer & D3PM baselines
├── experiments/
│   ├── exp1_synthetic.py # Ground-truth 2D discrete distribution & Markov chain verification
│   ├── exp2_mnist.py     # Binarized MNIST benchmark (SEDD vs D3PM vs AR, ablations, infilling)
│   └── plot_results.py   # Publication-quality matplotlib figures
├── tests/
│   └── test_sedd_core.py # Mathematical & numerical unit tests
├── report/
│   ├── main.tex          # 4-6 page technical report (LaTeX)
│   └── figures/          # Generated PDF/PNG figures
└── results/              # Experiment metrics (JSON) & logs
```

## Quick Start

```bash
# Run mathematical correctness tests
python3 -m unittest discover -s tests -v

# Experiment 1: Synthetic Ground Truth (2D Discrete Multimodal + Higher-Order Markov Chain)
python3 experiments/exp1_synthetic.py

# Experiment 2: Real-world Binarized MNIST (SEDD-Absorb, SEDD-Uniform, D3PM, AR + Ablations)
python3 experiments/exp2_mnist.py

# Generate all figures for the technical report
python3 experiments/plot_results.py
```

## Shared Assets

- MNIST dataset is stored in `/用户/mnist` (no duplicate copy in repo).
