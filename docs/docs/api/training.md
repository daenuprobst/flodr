---
title: Training internals
---

The estimator covers normal use. These parts are exported for custom training and may change between versions.

## `TrainConfig`

A dataclass with every setting of a training run. `FloDR(advanced=...)` overrides its fields by name.

```python source
flodr.TrainConfig
```

## `raw_recipe`

```python source
flodr.raw_recipe
```

Returns the `TrainConfig` the estimator starts from. `n` is the number of points; above 12,800 the drawing steps grow
with its root. `iters` sets the total of `draw_iters` and `score_iters`, the other phases scale with it, and fewer
steps are longer ones, up to twice.

## `train_flodr`

```python source
flodr.train_flodr
```

Trains a flow on the inputs `Xp` and the graph edges `ei`, `ej` with weights `w`. Returns the layout, the round-trip
error and the reconstruction error, and the flow when `return_model=True`.

## `Flow`

```python source
flodr.Flow
```

The network, a bijection between the principal coordinates of an input, `x = flow.axes.coords(X)`, and its position
with its residual. `flow(x)` maps coordinates to latents and `flow.inverse(z)` maps them back, `flow.axes.raw(x)`
returns to the input. `flow.log_prob(x)` gives the log density once it is fitted.

## Data helpers

```python source
flodr.raw_coords
flodr.fuzzy_knn_graph
flodr.knn_search
flodr.global_pairs
flodr.find_ab
flodr.preprocess
```

| Function | Description |
|---|---|
| `raw_coords` | the PCA whitening, with its forward and inverse maps |
| `fuzzy_knn_graph` | the fuzzy neighbour graph used for training |
| `knn_search` | nearest neighbours of every point, exact on the GPU |
| `global_pairs` | random pairs for the global terms |
| `find_ab` | the parameters of the layout kernel |
| `preprocess` | PCA to at most `n_components` components scaled to unit variance, optionally with its inverse and transform |

## Device helpers

```python source
flodr.default_device
flodr.native_bf16
flodr.perf_cores
```

| Function | Description |
|---|---|
| `default_device` | `"cuda"` when PyTorch sees a GPU, otherwise `"cpu"` |
| `native_bf16` | whether the device computes in bfloat16 natively |
| `perf_cores` | the number of performance cores, which FloDR uses on the CPU |
