---
title: Fashion-MNIST
---

```bash
python examples/fashion_mnist.py
```

[`examples/fashion_mnist.py`](https://github.com/daenuprobst/flodr/blob/main/examples/fashion_mnist.py) fits FloDR
to the 60,000 Fashion-MNIST training images, as 50 standardised principal components of the pixels, and treats the
10,000 test images as new points. It needs only FloDR, downloads the images from OpenML on the first run and takes
about three minutes with a GPU.

```
transform: 10000 images in 5 ms, 74.6% agree
transform_opt: 10000 images in 159 ms, 82.2% agree
log density median -53.8, coverage: undecided
```

![60,000 Fashion-MNIST images on a FloDR map, and images decoded on a grid over it](../images/fashion_map.png)

The map, and images decoded on a grid over it by `decode` ([the inverse](../guide/inverse.md)). Each image takes
the colour of the class nearest it.

![10,000 Fashion-MNIST test images placed by transform and by transform_opt](../images/fashion_new_points.png)

The test images placed by `transform` and by `transform_opt` ([new points](../guide/new-points.md)).

![Two walks across the Fashion-MNIST map, decoded at nine steps](../images/fashion_paths.png)

Walks between the densest points of two classes, decoded at nine steps, faded where no training image is near.

![Fashion-MNIST test images coloured by their log density, with the most and the least likely](../images/fashion_density.png)

The test images by their log density, and the most and the least likely ([density](../guide/density.md)).

![A cut through the Fashion-MNIST map, with handwritten digits in the sky](../images/fashion_landscape.png)

A cut through the map from the bags to the shoes, and 60 handwritten digits that were placed on it as new points
([the landscape](../guide/visualisation.md#the-landscape)).

## The script

```python source
examples/fashion_mnist.py
```
