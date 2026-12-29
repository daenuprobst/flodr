---
title: Benchmark
---

```bash
pip install "flodr[paper]"
python examples/benchmark.py
```

[`examples/benchmark.py`](https://github.com/daenuprobst/flodr/blob/main/examples/benchmark.py) fits FloDR,
FloDR without the distance order (`w=0`), UMAP, openTSNE and PCA to two data sets, three seeds each: the 2,730 bone
marrow cells of paul15 and 10,000 Fashion-MNIST images, both as 50 standardised principal components. It scores each
map by the share of the 15 nearest input neighbours of a point that stay among its 15 nearest on the map (recall@15,
local structure) and by the rank correlation of input and map distances over 500,000 random pairs (CPD, global
structure). It takes about fifteen minutes with a GPU.

![recall@15 against CPD for five methods on paul15 and Fashion-MNIST](../images/frontier.png)

FloDR keeps the most global structure on both: CPD 0.83 on paul15, against 0.33 for openTSNE and 0.06 for UMAP, and
0.63 on Fashion-MNIST, against 0.11 and 0.09. It also keeps the most neighbours: recall 0.18 against 0.17 for openTSNE
and 0.10 for UMAP on paul15, and 0.44 against 0.42 and 0.28 on Fashion-MNIST. Without the distance order its CPD falls
to 0.20 and 0.14 and its recall rises by 0.02, so the distances come from the term weighted by `w`. PCA keeps
distances but loses neighbourhoods.

## The script

```python source
examples/benchmark.py
```
