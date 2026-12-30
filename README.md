# DiffKnock

Diffusion-based knockoff inference for neural networks, with applications to single-cell
RNA-sequencing data.

DiffKnock selects features associated with an outcome while targeting a chosen false discovery
rate (FDR). It has three steps:

1. **Knockoffs.** A diffusion model is trained on the features. Each observed row is noised to
   level `t_star` and denoised back, which gives a knockoff row tied to that observation.
2. **Statistics.** A neural network is fitted on the features and their knockoffs, and a
   filter-based and a gradient-based statistic compare each feature with its knockoff.
3. **Selection.** A knockoff+ threshold turns the statistics into a set of selected features.

The network follows the pairwise filter design of Zhu et al. (2021), *Proceedings of the National
Academy of Sciences* 118(36), e2104683118.

## Contents

| Path | Purpose |
|---|---|
| `diffknock/diffusion.py` | transformer denoiser and diffusion model with tied sampling |
| `diffknock/generator.py` | `DiffusionKnockoff`, the DiffKnock generator |
| `diffknock/network.py` | `KnockoffNet`, the prediction network, and its training |
| `diffknock/statistics.py` | filter-based and gradient-based statistics |
| `diffknock/selection.py` | knockoff+ selection |
| `diffknock/pipeline.py` | `knockoff_select`, which runs all steps, and `select_with_knockoffs` for existing knockoffs |
| `benchmarks/gaussian.py` | Gaussian model-X knockoffs |
| `benchmarks/gan.py` | KnockoffGAN with random subset swaps |
| `benchmarks/autoencoder.py` | autoencoder knockoffs |
| `murine/run_murine.py` | gene selection on the murine scRNA-seq data |
| `murine/summarize_murine.py` | table of selection frequencies |

## Installation

Python 3.9 or later:

```bash
pip install -r requirements.txt
```

A GPU is used when one is available.

## Usage

Run from the root of this repository. `X` is an `(n, p)` array of standardized features and `y` a
continuous or 0/1 outcome.

```python
from diffknock import DiffusionKnockoff, knockoff_select

result = knockoff_select(X, y, DiffusionKnockoff(t_star=550), q=0.2)
result["selected"]["filter"]    # indices selected with the filter-based statistic
result["selected"]["gradient"]  # indices selected with the gradient-based statistic
```

`t_star` lies between 1 and 1000. Small values keep the knockoffs close to the data, which costs
power; large values make them nearly independent of it. The best value depends on the number of
features. The murine analysis uses 550 for up to 200 genes and 250 for 500 genes.

The threshold is the largest one at which the estimated false discovery proportion is at most `q`,
so any non-empty selection has at least `1/q` features.

The benchmark generators have the same interface, and the network, statistics and selection rule
stay the same:

```python
from benchmarks import AutoencoderKnockoff, GANKnockoff, GaussianKnockoff

result = knockoff_select(X, y, GaussianKnockoff(), q=0.2)
```

## Murine scRNA-seq analysis

The expression data come from Lane et al. (2017), GEO accession
[GSE94383](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94383): 202 unstimulated cells and
368 cells stimulated with LPS for 150 minutes. The data are not included here. The scripts read
three files from one folder:

| File | Content |
|---|---|
| `murine_rna.csv` | 570 cells by 13,777 genes (TPM), with the 0/1 stimulation status in the last column |
| `top500_p50.csv` | 500 screened genes (rows) for each of 100 repetitions (columns), as 1-based gene columns |
| `indmat_dist_p50.csv` | for each repetition (rows), the 285 cells left out of the screening, as 1-based cell rows |

The genes in `top500_p50.csv` are listed in gene order, not in order of screening score. With
`--n-genes` below 500, the analysis uses the first genes in that order.

```bash
for g in 20 50 100 200 500; do
  for b in 0 1 2 3 4; do
    python murine/run_murine.py --data-dir murine/data --n-genes $g --block $b
  done
done
python murine/summarize_murine.py --results results/murine --out results/murine_frequencies.csv
```

Each command in the loop runs 20 of the 100 repetitions and took one to three hours on four CPU
cores. The blocks are independent and can run in parallel.

Settings used for every screening size, at target FDR 0.2:

| Method | Settings |
|---|---|
| DiffKnock | `t_star` 550 (250 for 500 genes), 600 epochs, learning rate 1e-4 |
| Gaussian | ridge 1e-4, `s_cap` 1e-3 |
| GAN | two hidden layers of 256 units, 2 discriminator steps, moment weight 0.5, 600 epochs, learning rate 1e-4 |
| Autoencoder | bottleneck explaining 90% of the variance, ReLU, 600 epochs, learning rate 1e-4 |

`GaussianKnockoff` uses the standard `s_cap=1.0` by default. The murine analysis sets it to 1e-3,
which keeps the Gaussian knockoffs very close to the data and gives that benchmark little power.
