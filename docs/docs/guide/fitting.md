---
title: Fitting
---

```python
model = FloDR(n_components=2, w=2.0, density=True, random_state=0).fit(X)
```

`X` is an array or DataFrame, one row per point. FloDR takes its principal coordinates (an exact bijection) and trains
one network that gives every point its place on the map:

1. **Start.** Points that the graph of the 10 nearest neighbours holds together are a clump. Each clump starts from
   its principal plane, unrolled along the paths through its points if it is bent, or opened from its middle outwards
   if it is closed like a ball.
2. **Drawing.** Neighbours in UMAP's graph attract and all points repel each other, and the order of the distances
   between points, weighted by `w`, holds the whole. The attraction reaches across the whole map at first and then
   ever less far.
3. **Scores.** What a map is judged by takes over: how many nearest neighbours it keeps, how far off the false and
   the lost ones are, gaps that the input does not have, and the order of distances. The score that has gained least
   counts most.
4. **The way back.** The network learns where the points ended up and then what lies at each position, which gives
   the [inverse](inverse.md) and the [density](density.md).

![The same paul15 cells fitted with w = 0, the default and axes="heat"](../images/paul15_maps.png)

2,184 bone marrow cells ([paul15](../examples/paul15.md)) fitted with `w=0`, the default and `axes="heat"`. The
distance order lifts CPD, the rank correlation of input and map distances, from 0.57 to 0.88, at a recall@15 of 0.30
instead of 0.32.

## Parameters

| Parameter | Default | |
|---|---|---|
| `n_components` | `2` | dimension of the map |
| `w` | `2.0` | weight of the distance order; 0 keeps neighbourhoods only, larger values keep more global structure |
| `axes` | `None` | what the map starts from: `None` finds a layout for every clump, as above; `"variance"` starts from the leading principal components, `"hinge"` from the plane that best keeps the input's distance order, `"heat"` from the heat geometry of the neighbour graph, which follows branches rather than variance |
| `density` | `True` | offer the density, needed by `score_samples` and the certificates |
| `max_iter` | `None` | training steps of parts 2 and 3, 1,500 by default and more above 12,800 points; the other parts scale with it |
| `fast` | `False` | 30 % of the steps, see [Fast fits](#fast-fits) |
| `random_state` | `0` | seed; `None` draws one |
| `device` | `None` | a CUDA GPU when PyTorch sees one, else the CPU; `"mps"` for the GPU of an Apple silicon Mac |
| `verbose` | `True` | progress bar |
| `advanced` | `None` | dict of [`TrainConfig`](../api/training.md) overrides, e.g. `{"pad": 0}` |

## Inputs

Pass the representation in which distances should be read, as for UMAP: for single-cell data, 50 standardised
principal components or an integrated latent such as scVI, unscaled. Binary inputs (fingerprints) are compared by
plain distances like all others; 0.3.0 took Jaccard distances for them.

The network reads the 256 leading principal components of wider inputs. The others stay in the residual, so the
inverse is exact all the same. Inputs with fewer than 30 columns get one empty coordinate per dimension of the map,
as something has to hold the last digits of a position. A point decoded from a position and mapped again can
therefore land a little beside it; `advanced={"pad": 0}` leaves the empty coordinates out.

## Large data

Of more than 200,000 rows, 100,000 random ones draw the map. It is then cut into tiles of 18,000 to 36,000 points,
each with a network of its own, and these draw the detail with all points on one map. Along a border one tile gives
way to the next, so the map is still one function with an exact inverse.

| 50 columns | time | GPU memory |
|---|---|---|
| 103,228 bone marrow cells | 161 s | 1.0 GB |
| 250,000 zebrafish cells | 206 s | 1.3 GB |
| 1,000,000 zebrafish cells | 534 s | 3.1 GB |

These are for an RTX 4070 Ti. `transform` puts a new point into the right region. How near it comes to its own
neighbours there depends on the data: the map of the million cells keeps 13.5 % of the 10 nearest neighbours of a
fitted cell and 2 % of those of a new one, a map of 571,012 forest plots with 54 columns 58 % and 42 %.

## Fast fits

`fast=True` takes 30 % of the steps and a little over a third of the time. The map then keeps slightly fewer
neighbours, and more is lost in large data. On an RTX 4070 Ti:

| | | time | recall@15 | CPD |
|---|---|---|---|---|
| 5,000 MNIST digits | default | 11.8 s | 0.469 | 0.710 |
| | fast | 3.9 s | 0.462 | 0.699 |
| 20,000 MNIST digits | default | 27.2 s | 0.422 | 0.694 |
| | fast | 10.6 s | 0.407 | 0.679 |
| 103,228 bone marrow cells | default | 161 s | 0.320 | 0.850 |
| | fast | 61 s | 0.270 | 0.838 |

## Density preservation

`advanced={"w_dens": 2.0}` adds the density term of densMAP: each point's mean distance to its neighbours on the map
follows the same quantity in the input, so dense populations stay compact and diffuse ones spread out. It is off by
default because it trades local structure for density: on the 103,228 bone marrow cells the correlation of the two (as
logarithms) rises from 0.52 to 0.91, and recall@15 falls from 0.319 to 0.290.

## Reproducibility

On the CPU a seed reproduces a fit exactly, with the same number of threads. On CUDA it does with
`advanced={"compile_edges": False}`, which takes two and a half times as long on 2,000 points and five times as long on
20,000. On an Apple silicon GPU it does not. If a GPU fit returns non-finite coordinates (it warns), refit.
