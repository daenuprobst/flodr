# What the training compares a map with, against exact values: neighbour searches, sums over pairs,
# geodesics and distance orders.

import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

import flodr.scores as fs
from flodr.data import knn_query
from flodr.scores import PairBlocks, Target

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=GPU)]


def scene():
    # a rolled sheet, a flat one and a small ball, far apart: the data, the position of each point
    # on its sheet, and which it is on
    rng = np.random.default_rng(0)
    t, h = 1.5 * np.pi * (1 + 2 * rng.random(1500)), 21 * rng.random(1500)
    along = (t * np.sqrt(1 + t**2) + np.arcsinh(t)) / 2
    flat = rng.random((600, 2)) * 20
    roll = np.c_[t * np.cos(t), h, t * np.sin(t)]
    sheet = np.c_[flat, np.zeros(600)] + [80, 0, 0]
    ball = rng.normal(size=(100, 3)) + [0, 90, 0]
    pos = np.concatenate([np.c_[along, h], flat, np.zeros((100, 2))])
    which = np.repeat([0, 1, 2], (1500, 600, 100))

    return np.concatenate([roll, sheet, ball]).astype(np.float32), pos, which


def target(X):
    torch.manual_seed(0)
    X = torch.as_tensor(X, dtype=torch.float32)
    dist, idx = knn_query(X, min(30, len(X) - 1))
    return Target(X, dist.float(), idx, X)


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


def test_geodesics():
    X = torch.as_tensor(np.random.default_rng(0).normal(size=(300, 4)))
    dist, idx = knn_query(X.float(), 5)
    src = torch.arange(0, 300, 30)
    rows = np.repeat(np.arange(300), 5)
    G = coo_matrix((dist.numpy().ravel(), (rows, idx.numpy().ravel())), (300, 300))
    G = G.tocsr()
    want = shortest_path(G.maximum(G.T), indices=src.numpy())
    np.testing.assert_allclose(fs.geodesics(idx, dist.float(), src), want, rtol=1e-4)


def test_rank_loss():
    torch.manual_seed(0)
    u = torch.rand(20_000)
    d = (torch.exp(u + 0.3 * torch.randn(20_000)) * 7).requires_grad_()
    loss, err = fs.rank_loss(d, u)
    rho = spearmanr(d.detach(), u).statistic
    assert float(err) == pytest.approx(1 - rho, abs=2e-3)
    # a small step against the gradient raises the correlation
    loss.backward()
    d, g = d.detach(), d.grad
    assert spearmanr(d - 0.05 * d.std() * g / g.abs().max(), u).statistic > rho


def test_rank_loss_of_few_distances():
    # five points have ten distances, fewer than the bins, and still end in order
    for seed in range(4):
        torch.manual_seed(seed)
        X, y = torch.randn(5, 4), torch.randn(5, 2)
        i, j = torch.randint(0, 5, (2, 20_000))
        u = fs.ranks((X[i] - X[j]).norm(dim=1))[0]

        for t in range(300):
            y.requires_grad_()
            g = torch.autograd.grad(fs.rank_loss(fs.pair_dist(y, i, j), u)[0], y)[0]
            g = g / g.norm().clamp_min(1e-12)
            y = (y - 0.1 * (1 - t / 300) * g).detach()

        assert spearmanr(pdist(X), pdist(y)).statistic > 0.95


def test_components():
    X, _, which = scene()
    t = target(X)
    assert len(t.comp_size) == 3
    assert len(set(zip(which, t.comp.tolist()))) == 3


def test_a_point_between_two_groups_joins_nothing():
    rng = np.random.default_rng(0)
    a, b = rng.random((600, 2)) * 20, rng.random((600, 2)) * 20 + [40, 0]
    t = target(np.concatenate([a, b, [[30, 10]]]))
    assert len(set((t.idx[-1, :10] < 600).tolist())) == 2
    assert sorted(t.comp_size.tolist()) == [600, 601]


def test_region_weights():
    # the regions of an even ball lie as its points do. Those of points far out around a dense band
    # are all pieces of the band, so they say nothing about these points
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 100))
    band = 0.1 * X[:300]
    band[:, 0] += 10 * rng.random(300)
    out = 30 * X[300:] / np.linalg.norm(X[300:], axis=1, keepdims=True)
    assert target(X[:, :3]).agree.min() > 0.8
    assert target(np.concatenate([band, out])).agree.max() < 0.2
