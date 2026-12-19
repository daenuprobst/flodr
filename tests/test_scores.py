# Neighbour searches on a map and sums over the pairs of its points, against exact ones.

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

import flodr.scores as fs
from flodr.scores import PairBlocks

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=GPU)]


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("device", DEVICES)
def test_map_knn_is_exact(dim, device):
    # clusters of very different density, as on a map
    rng = np.random.default_rng(0)
    sds = (0.01, 0.3, 1, 5)
    Y = [rng.normal(9 * c, sd, size=(3000, dim)) for c, sd in enumerate(sds)]
    Y = np.concatenate(Y).astype(np.float32)
    idx = fs.map_knn(torch.as_tensor(Y, device=device), 12).cpu().numpy()
    want = cKDTree(Y).query(Y, k=13)[0][:, 1:]
    dist = np.linalg.norm(Y[idx] - Y[:, None], axis=2)
    np.testing.assert_allclose(dist, want, rtol=1e-3, atol=1e-5)
    assert (idx != np.arange(len(Y))[:, None]).all()


def test_pair_forces_are_the_gradient():
    torch.manual_seed(0)
    kw = dict(dtype=torch.float64)
    y, z, ids = torch.randn(40, 2, **kw), torch.rand(40, **kw), torch.arange(40)
    blocks = PairBlocks(40, y.device)

    def total(v):
        cols = v.unbind(1)
        return (z * blocks.sum(fs.pair_sums, (cols, ids, []), (cols, ids))[0]).sum()

    args = (y.unbind(1), z, [], [])
    got = torch.stack(blocks.sum(fs.pair_forces, args, args), 1)
    torch.testing.assert_close(got, torch.autograd.functional.jacobian(total, y))


@pytest.mark.parametrize("device", DEVICES)
def test_sampled_pairs_are_unbiased(monkeypatch, device):
    # beyond PART points a block meets all near points and a few drawn ones of the others
    torch.manual_seed(0)
    n, kw = 1000, dict(device=device)
    y = torch.randn(n, 2, **kw) * torch.rand(n, 1, **kw)
    z, ids, cols = torch.rand(n, **kw), torch.arange(n, **kw), list(y.unbind(1))
    t2, c = ([torch.rand(n, **kw) for _ in range(2)] for _ in range(2))

    def totals(blocks):
        args = (cols, z, t2, c)
        sums = blocks.sum(fs.pair_sums, (cols, ids, t2), (cols, ids))
        return torch.stack([*sums, *blocks.sum(fs.pair_forces, args, args)])

    want = totals(PairBlocks(n, y.device))
    monkeypatch.setattr(fs, "PART", 100)
    blocks, got = PairBlocks(n, y.device, near=3), 0

    # whatever blocks the points are in
    for v in (y, y.flip(0)):
        blocks.partition(v)

        for _ in range(300):
            blocks.resample()
            got = got + totals(blocks) / 600

    assert blocks.refs.shape[1] < n / 2
    assert ((got - want).norm(dim=1) < 0.03 * want.norm(dim=1)).all()
