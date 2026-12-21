# IERG5130 Course Project: Score Entropy Discrete Diffusion (SEDD)

PyTorch implementation and empirical study of **Score Entropy Discrete Diffusion** (*Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution*, Lou, Meng & Ermon, ICML 2024, [`arXiv:2310.16834`](https://arxiv.org/abs/2310.16834)).

## Repository Layout

```
ierg5130_sedd/
├── requirements.txt
├── sedd/
│   ├── __init__.py
│   ├── graph.py          # Uniform and Absorbing CTMC transition graphs
│   ├── noise.py          # Log-Linear and Geometric noise schedules
│   ├── losses.py         # Denoising Score Entropy (DSE) and NELBO estimator
│   ├── sampling.py       # Euler and Analytic Tweedie tau-leaping samplers + infilling
│   ├── models.py         # Residual MLP and AdaLN-Zero bidirectional Transformer
│   └── baselines.py      # Causal AR Transformer and D3PM-Absorb baselines
├── experiments/
│   ├── exp1_synthetic.py # 2D multimodal grid, structured Markov chain, and vocabulary scaling
│   ├── exp2_mnist.py     # Binarized 14x14 MNIST benchmark, ablations, and zero-shot infilling
│   └── plot_results.py   # Figure generation script
├── tests/
│   └── test_sedd_core.py # Numerical verification tests
├── report/
│   ├── main.tex          # Technical report source (LaTeX)
│   ├── main.pdf          # Compiled 6-page report
│   └── figures/          # Generated PDF/PNG figures
└── results/              # Saved metrics (JSON) and sample grids (NPZ)
```

## Usage

```bash
pip install -r requirements.txt

# Run numerical verification tests
python -m unittest discover -s tests -v

# Synthetic experiments (2D grid, structured Markov chain, vocabulary scaling)
python experiments/exp1_synthetic.py

# Binarized 14x14 MNIST benchmark (downloads MNIST to ./data/mnist if not present)
python experiments/exp2_mnist.py --data-dir ./data/mnist

# Regenerate figures
python experiments/plot_results.py

# Build PDF report
cd report && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```
