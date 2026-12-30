---
title: Visualisation
---

`flodr.viz` draws the plots of the FloDR paper. Every function takes an `ax` (one is created when it is `None`) and
returns it; maps are square boxes at 1:1 data scale.

```python
from flodr import viz

viz.plot_embedding(Y, labels)                              # a map coloured by label
viz.plot_embedding(Y, values=depth, cmap="magma")          # or by a value per point
viz.plot_frontier({"FloDR": (recalls, cpds), "UMAP": (r2, c2)})  # local against global
viz.plot_ranks([cert["fibre"]["ranks"], cert["map"]["ranks"]])   # a certificate
viz.plot_paths(Y, [path], labels=labels)                   # paths over the map
viz.plot_band(bands["lo"][:, g], bands["hi"][:, g], mean)  # a value decoded along a path
viz.plot_audit(res)                                        # hidden information
viz.landscape(model, X, new=X_new)                         # a cut through the map
viz.save(fig, "figure.pdf")
```

`viz.RC` is a matplotlib style for screen figures: `plt.rcParams.update(viz.RC)`.

![recall@15 against CPD for five methods on paul15 and Fashion-MNIST](../images/frontier.png)

`plot_frontier` in the [benchmark](../examples/benchmark.md). The figures in these pages come from the examples,
which use `flodr.viz` throughout.

## The landscape

`landscape` cuts through the map along a path over the middles of all groups. The ground shows how many points live
along the cut and the strip below what they are like, their columns or, for images, the images themselves. New points
that do not belong where they landed stand in the sky, the rarer the higher. Below the strip each group of new points
has a ground of its own, and the line over it is the ground of the kept-out points.

```python
fig = viz.landscape(
    model,
    images,                       # what to show, a row per fitted point: a table or (n, height, width) images
    new={"handwritten digits": X_new},    # one or more groups
    held=X_test,                  # sets the line that 1 in 20 points crosses by chance
    groups=labels,
)
```

![A cut through the Fashion-MNIST map, with handwritten digits in the sky](../images/fashion_landscape.png)

A walk from the bags through the garments to the shoes. Most of the 60 handwritten digits landed between the trousers
and the sneakers, and 42 of them do not belong there. Of the 5,000 kept-out images 269 cross the line, 250 are expected
to by chance.
