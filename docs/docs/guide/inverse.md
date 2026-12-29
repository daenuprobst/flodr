---
title: The inverse
---

```python
Z = model.transform_latent(X)       # (n, d): the map, then the residual
X_same = model.inverse_latent(Z)    # exact up to float precision
X_dec = model.decode(Y)             # positions only, the most likely input at each
X_mean = model.inverse_transform(Y) # positions only, the mean of what lies there
draws = model.sample(Y, 100)        # (100, n, d): inputs that could lie there
ways = model.fibre_axes(Y)          # the directions in which they differ, widest first
```

One network answers two questions: where an input belongs on the map, and what lies at a position. The residual of an
input is what it has beyond the mean at its own position, so position and residual together are the input again. This
holds for any weights of the network, and `inverse_latent` undoes `transform_latent` exactly.

`inverse_transform` returns the mean of what lies at a position. The network may place that mean elsewhere: the mean of
several images is an image of its own. `decode` returns the most likely input that the network does place there, found
in up to `max_steps=50` steps. At the positions of held-out points both are as accurate as the mean of the 15 nearest
fitted points on the map: on 20,000 MNIST digits the error is 0.71 and 0.73 of the distance to the overall mean.

![Two walks across the Fashion-MNIST map, decoded at nine steps](../images/fashion_paths.png)

Two walks across the [Fashion-MNIST](../examples/fashion-mnist.md) map, each the shortest path through the graph of
15 nearest neighbours on the map between the densest points of two classes, decoded at nine steps by `decode`.
Where no training image is near (dashed on the map) the decoded images are faded: there the map has nothing to
decode from.

Many inputs share a position. `sample` draws them from the density of the residual there and moves each draw, as
`decode` does, to where the network places it at the position. `flodr.conformal.sample_fibre(model, Y, n_draws=64)`
leaves the draws where they are, near the position, which is much faster. The certificates and
`flodr.conformal.conformal_bands(model, X_calib, Y)`, split-conformal bands of the inputs at each position (see
[Density](density.md)), use these.
