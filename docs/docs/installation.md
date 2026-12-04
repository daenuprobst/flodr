---
title: Installation
---

FloDR is on PyPI and needs Python 3.11 or newer. It trains with PyTorch and uses a CUDA GPU when one is available.

```bash
pip install flodr
```

With uv, add it to a project with `uv add flodr` or install it into the current environment with
`uv pip install flodr`.

## GPU

pip installs the PyTorch build of the package index, which may not match your CUDA driver. For a specific CUDA
version install PyTorch first, following [pytorch.org](https://pytorch.org/get-started/locally/), and FloDR
after it.

```python
import flodr

flodr.default_device()  # "cuda" when PyTorch sees a CUDA GPU, otherwise "cpu"
```

FloDR runs on the CPU as well, several times slower.

On an Apple silicon Mac, `FloDR(device="mps")` trains on the Mac's GPU through PyTorch's Metal backend. It is
not picked by default. The nearest-neighbour search stays on the CPU there, and the fit takes the same eager
full-precision step as on the CPU. Two fits at one seed are not bitwise equal: they start alike and drift apart
as training amplifies rounding, so points land in somewhat different places, a few of them far apart, while
recall@15 stays within 0.01 of a CPU fit's.

## From source

For development, clone the repository and install it with its locked dependencies and the test tools.

```bash
git clone https://github.com/daenuprobst/flodr
cd flodr
uv sync --extra dev
uv run pytest
```

The tests run on the CPU, a few also on the GPU when there is one, and take about twenty minutes.
