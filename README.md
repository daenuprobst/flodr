# FloDR

**[Website](https://daenuprobst.github.io/flodr/)**, **[Documentation](https://daenuprobst.github.io/flodr/docs/)**

Dimensionality reduction built on one invertible network. The first `n_components` of its outputs are the map and the
rest are a residual, so the fitted map has an exact inverse and a density. FloDR follows the scikit-learn estimator
interface, like UMAP.

![Six mammoths in 3-D, their one map, and blood cells decoded at the cursor](https://raw.githubusercontent.com/daenuprobst/flodr/main/assets/mammoths_cells.gif)

Data: [mammoth](https://3d.si.edu/object/3d/mammuthus-primigenius-blumbach:341c96cd-f967-4540-8ed1-d3fc56d31f12),
Smithsonian Institution, CC0; 17,092 blood cells of [BloodMNIST](https://zenodo.org/records/10519652), Acevedo et al.
2020, CC BY 4.0, turned and some mirrored to one orientation before the fit.

## Installation

Python 3.11 or newer. Training uses a CUDA GPU when PyTorch sees one; on an Apple silicon Mac,
`FloDR(device="mps")` trains on its GPU.

```bash
pip install flodr
```

## Usage

```python
import matplotlib.pyplot as plt
from flodr import FloDR, audit, viz

model = FloDR(random_state=0).fit(X)
Y = model.embedding_                         # the map

Y_new = model.transform(X_new)               # one pass through the network
Y_opt = model.transform_opt(X_new)           # optimised against the training map, as UMAP's transform
Z = model.transform_latent(X_new)            # the map, then the residual
X_same = model.inverse_latent(Z)             # exact up to float precision

X_back = model.decode(Y[:10])                # the most likely input at each position
draws = model.sample(Y[:10], 100)            # inputs that could lie there
ways = model.fibre_axes(Y[:10])              # the directions in which they differ

logp = model.score_samples(X_new)            # log density
cert = model.coverage_certificate(X_new)     # is the density a law of new points?

res = audit(Y, X=X, labels=labels)           # what the map hides about the labels

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
viz.plot_embedding(Y, labels, ax=ax[0])
viz.plot_ranks([cert["fibre"]["ranks"], cert["map"]["ranks"]], ax=ax[1])
viz.plot_audit(res, axes=ax[2], show_labels=False)
viz.landscape(model, X, new=X_new)           # a cut through the map, and new points that do not belong
```

| Parameter | Default | |
|---|---|---|
| `n_components` | `2` | dimension of the map |
| `w` | `2.0` | weight of the distance order: 0 keeps neighbourhoods only, larger keeps more global structure |
| `axes` | `None` | start every clump of the data from the layout that suits it; `"variance"` starts from the leading principal components, `"hinge"` from the plane that best keeps the input's distance order, `"heat"` from the heat geometry of the neighbour graph |
| `density` | `True` | offer the density, needed by `score_samples` and the certificates |
| `max_iter` | `None` | training steps, 1,500 by default and more above 12,800 points |
| `fast` | `False` | 30 % of the steps, with fewer neighbours kept on large data |
| `random_state` | `0` | seed |
| `device` | `None` | a CUDA GPU when there is one, otherwise the CPU; `"mps"` for the GPU of an Apple silicon Mac |

`examples/quickstart.ipynb` runs these calls on Fashion-MNIST.

## Development

```bash
git clone https://github.com/daenuprobst/flodr
cd flodr
uv sync --extra dev
uv run pytest
```

The documentation is a Starlight site built from `docs/docs/*.md` and the signatures in `src/flodr`:
`cd docs && npm install && npm run dev`.

## Contributors

[Wendell Pereira](https://github.com/wendelljpereira): training on the GPU of Apple silicon Macs

## Reproducing the paper

The paper uses version 0.3.0, and some of its scripts set options that later versions no longer have. Run them from
its tag, `git checkout v0.3.0`.

`scripts/` holds one script per figure and table of the paper, named after it (`fig2.py`, `table1.py`,
`ed_table1.py`, `supp_table1.py`, ...), with `scripts/common.py` for the data, the methods and the scores they share
and `scripts/openproblems.py` for the OpenProblems scores, shared in the same way. Each script fits what it needs,
caches it under `scripts/cache`, so scripts that share fits reuse them, and writes its figure or table to
`scripts/out`. The tests against unseen measurements (Fig. 5 and Supplementary Tables 4 and 5) are not among these
scripts.

```bash
uv sync --extra paper
uv pip install git+https://github.com/hyhuang00/ParamRepulsor.git
uv run python scripts/fig2.py
```

Raw data go into `data/` (or the folder named by `DATA`); the data availability statement of the paper lists the
sources, and each script names the files it reads. Two tools need interpreters of their own, named by
`PCUMAP_PYTHON` (Parametric UMAP: TensorFlow 2.15 with umap-learn 0.5.5) and `DREAMS_PYTHON` (DREAMS: the authors'
openTSNE fork). The OpenProblems scripts (`fig1.py`, `table1.py`, `ed_table3.py`, `supp_table3.py`) read the published
scores from `scripts/cache/openproblems` (or the folder named by `OPENPROBLEMS`) and run FloDR through the task
where its scores are missing: version 2 with `viash`, Docker and a checkout of `task_dimensionality_reduction` in
that folder, version 1 with a checkout of `openproblems` there and its Python 3.8 interpreter, named by
`OPENPROBLEMS_PYTHON`.
