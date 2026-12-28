# The terms of the training on small scenes, each by what a step against its gradient does to a map,
# and the density, on data whose law is known.

import pickle

import numpy as np
import pytest
import torch
from scipy.stats import kstest, spearmanr

import flodr.scores as fs
import flodr.train as ft
from flodr import FloDR
from flodr.data import Axes, fuzzy_graph, knn_query
from flodr.model import N_LEAD, Flow
from flodr.scores import Target, map_knn, midpoint_knn, pair_dist, pair_sq, rank_loss
from flodr.train import TrainConfig, Trainer

from test_scores import blobs, recall, scene

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")


def trainer_of(X, **kw):
    # before its first step
    torch.manual_seed(0)
    X = torch.as_tensor(X)
    dist, idx = knn_query(X, 30)
    axes = Axes(X, 2, N_LEAD)
    x, target = axes.coords(X).float(), Target(X, dist.float(), idx, X)
    edges = fuzzy_graph(dist[:, :15], idx[:, :15])
    return Trainer(Flow(axes, 2), x, target, edges, TrainConfig(device="cpu", **kw))


def test_global_loss():
    X, _, which = scene()
    trainer = trainer_of(X)
    trainer.init_layout(20)
    trainer.draw()
    y = (3 * trainer.Y + torch.randn(len(X), 2)).requires_grad_()

    # between components it only moves, rotates and scales them
    z = trainer.rigid(y)
    torch.testing.assert_close(z, y)
    g = torch.autograd.grad((z * torch.randn(len(X), 2)).sum(), y)[0]

    for c in range(3):
        v, b = y.detach()[which == c], g[which == c].reshape(-1, 1)
        v = v - v.mean(0)
        move = torch.eye(2).repeat(len(v), 1)
        turn = torch.stack([-v[:, 1], v[:, 0]], 1)
        A = torch.cat([move, v.reshape(-1, 1), turn.reshape(-1, 1)], 1)
        assert (A @ torch.linalg.lstsq(A, b).solution - b).norm() < 1e-3 * b.norm()

    # a small step against the gradient lowers the error within components and over all pairs
    loss, err = trainer.global_loss(y)
    g = torch.autograd.grad(loss, y)[0]
    y = y.detach()
    better = y - 0.02 * g / g.norm(dim=1).median()
    assert trainer.global_loss(better)[1] < err
    i, j, u = trainer.target.pairs
    before, after = (rank_loss(pair_dist(v, i, j), u)[1] for v in (y, better))
    assert after < before


def test_density_term():
    # up the slope of its correlation a map takes on the widths of four blobs
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 4, 400)
    sd = np.array([0.3, 1.0, 2.0, 4.0])[lab, None]
    X = rng.normal(size=(4, 20))[lab] * 8 + rng.normal(size=(400, 20)) * sd
    trainer = trainer_of(X.astype(np.float32), w_dens=1.0)
    i, j, _ = trainer.edges
    y = torch.randn(400, 2, requires_grad=True)

    for _ in range(200):
        corr = trainer.neighbour_radii(pair_sq(y, i, j)) @ trainer.log_radii
        g = torch.autograd.grad(corr, y)[0]
        y.data += 0.02 * g / g.norm(dim=1).mean()

    def radii(Z):
        d = np.linalg.norm(Z[i] - Z[j], axis=1)
        return np.log(np.bincount(i, d, 400) + np.bincount(j, d, 400))

    count = np.log(np.bincount(i, minlength=400) + np.bincount(j, minlength=400))
    a, b = radii(X) - count, radii(y.detach().numpy()) - count
    assert np.corrcoef(a, b)[0, 1] > 0.9


def test_mixed_rows():
    # the network reads a point with another one's deviation added as it would that row of the input
    X = torch.as_tensor(blobs(300, 12))
    trainer = trainer_of(X)
    of, by = torch.arange(50), torch.arange(100, 150)
    near = trainer.target.idx[by, :10]
    x = trainer.flow.axes.coords(X[of] + X[by] - X[near].mean(1)).float()
    want = trainer.flow.plane(x), trainer.flow.features(x)

    for got, v in zip(trainer.mixed(of, by), want):
        torch.testing.assert_close(got, v, atol=1e-4, rtol=1e-4)


def test_gap_loss():
    # a flat sheet shown as it is has no false gaps, a torn one has some
    X = np.zeros((2000, 3), np.float32)
    X[:, :2] = np.random.default_rng(0).random((2000, 2))
    trainer, loss = trainer_of(X), []

    for tear in (0.0, 0.2):
        y = torch.as_tensor(X[:, :2])
        y = y + tear * (y[:, :1] > 0.5) * torch.tensor([1.0, 0.0])
        torch.randint(0, len(trainer.target.mid[0]), (4096,), out=trainer.mid)
        i, j = (v[trainer.mid] for v in trainer.target.mid[:2])
        trainer.mid_idx.copy_(midpoint_knn(y, map_knn(y, 12), i, j))
        y.requires_grad_()
        loss.append(trainer.gap_loss(y))

    assert loss[0] < 1e-6 and loss[1] > 1e-3
    g = torch.autograd.grad(loss[1], y)[0]
    better = (y - 0.002 * g / g.norm(dim=1).max()).detach()
    assert trainer.gap_loss(better) < loss[1]


def test_tightness():
    # a group counts by itself: moved or scaled as a whole it changes nothing, but shorter edges do
    X, _, which = scene()
    trainer = trainer_of(X)
    trainer.draw()
    (i, j), other = trainer.mutual, trainer.other
    assert (which[i] == which[j]).all() and (which[i] == which[other]).all()
    assert (other != i).all()
    # every edge in both directions, and only between the 15 nearest
    pairs = set(zip(i.tolist(), j.tolist()))
    assert pairs == {(b, a) for a, b in pairs}
    assert (trainer.target.idx[i, :15] == j[:, None]).any(1).all()
    share = len(i) / (15 * len(X))
    assert float(trainer.share.sum()) == pytest.approx(share, abs=1e-5)

    y = torch.randn(len(X), 2)
    scale, shift = torch.tensor([0.1, 1, 7]), torch.tensor([3.0, 0, 50])
    moved = y * scale[which][:, None] + shift[which][:, None]
    loss = trainer.tightness(y)
    torch.testing.assert_close(loss, trainer.tightness(moved), rtol=0, atol=1e-4)
    y.requires_grad_()
    g = torch.autograd.grad(trainer.tightness(y), y)[0]
    better = (y - 0.1 * g / g.norm(dim=1).max()).detach()
    assert trainer.tightness(better) < loss


def test_tightness_does_not_shrink_to_dots():
    # an even disc pulled by nothing else ends with its edges near the second neighbour's distance
    torch.manual_seed(0)
    X = torch.randn(500, 2)
    X = X / X.norm(dim=1, keepdim=True) * torch.rand(500, 1) ** 0.5
    trainer = trainer_of(torch.cat([X, torch.zeros(500, 6)], 1))
    y = X.clone().requires_grad_()
    opt = torch.optim.Adam([y], lr=0.01)

    for _ in range(200):
        trainer.draw()
        y.grad = torch.autograd.grad(trainer.tightness(y), y)[0]
        opt.step()

    y = y.detach()
    edge = pair_dist(y, *trainer.mutual).median() / torch.pdist(y).mean()
    assert 0.9 < edge / (2 / 500) ** 0.5 < 1.2


def test_tightness_opens_no_false_gap():
    # two groups joined by a thin bridge: moving them apart gains only as long as the map has them
    # closer than the data do
    torch.manual_seed(0)
    X = torch.cat([torch.randn(300, 5), torch.randn(300, 5), torch.zeros(60, 5)])
    X[300:600, 0] += 12
    X[600:, 0] = torch.linspace(0, 12, 60)
    trainer, right, pull = trainer_of(X), X[:, 0] > 6, []
    assert len(trainer.share) == 1

    for wider in (-6.0, 6.0, 20.0):
        y = X[:, :2] + right[:, None] * torch.tensor([wider, 0.0])
        y = (y - y.mean(0)).requires_grad_()
        g = 0

        for _ in range(20):
            trainer.draw()
            g = g + torch.autograd.grad(trainer.tightness(y), y)[0]

        pull.append(float(g[right, 0].sum()))

    assert pull[0] < 0 < min(pull[1:])


def test_tiles_add_detail(monkeypatch):
    # the plane of the leading axes keeps few neighbours of blobs in 12 dimensions. A fifth of the
    # points holds it, and four tiles add what all points need
    monkeypatch.setattr(fs, "PART", 100)
    monkeypatch.setattr(ft, "N_REF", 200)
    X, part = torch.as_tensor(blobs(1500, 12)), torch.arange(0, 1500, 5)
    trainer = trainer_of(X[part], hid=64, draw_iters=200)
    trainer.init_layout()
    flow = trainer.flow
    x = flow.axes.coords(X).float()

    def kept():
        with torch.no_grad():
            return recall(X.numpy(), flow.encode(flow.split(x)[0]).numpy())

    before = kept()
    trainer.add_tiles(x, part, *knn_query(X, 15))
    assert len(flow.tiles) == 4 and kept() > 1.5 * before


def test_tiles_of_copies(monkeypatch):
    # more copies of one row than two tiles hold stay together in one, and others are empty
    monkeypatch.setattr(fs, "PART", 100)
    monkeypatch.setattr(ft, "N_REF", 50)
    monkeypatch.setattr(ft, "N_FULL", 500)
    X = blobs(800, 12)
    X[:450] = X[0]
    m = FloDR(verbose=False, max_iter=60, device="cpu").fit(X)
    assert len(m.flow_.tiles) == 8 and m.flow_.cuts.isinf().any()
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-5
    assert np.ptp(m.embedding_[:450], axis=0).max() < 1e-5


def test_fit_of_more_than_n_full_points(monkeypatch):
    # so many points are always more than one block holds
    monkeypatch.setattr(ft, "N_FULL", 250)
    monkeypatch.setattr(ft, "N_REF", 50)
    monkeypatch.setattr(fs, "PART", 100)
    X = blobs(300, 12)
    m = FloDR(verbose=False, max_iter=60, device="cpu").fit(X)
    assert m.embedding_.shape == (300, 2) and m.knn_idx_.shape == (300, 15)
    assert len(m.flow_.tiles) == 4 and m.roundtrip_ < 1e-5
    # a pickle holds the tiles, and new points go through them
    X_new = blobs(20, 12, seed=1)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m2.transform(X_new), m.transform(X_new))


def density_of(X, n):
    # fitted to the first n rows of X; its coordinates of these and of the others
    axes = Axes(X[:n], 2, N_LEAD, pad=0)
    flow, x = Flow(axes, 2), axes.coords(X).float().split(n)

    with torch.no_grad():
        y = flow.encode(flow.split(x[0])[0])
        flow.gap.copy_(knn_query(y, 1)[0].median())

    ft.fit_density(flow, x[0], 300, 0.008, batch=256)
    return flow, *x


@torch.no_grad()
def test_density_does_not_memorise():
    # 18 directions of noise that say nothing about the position: fitted points are hardly more
    # likely than new ones
    torch.manual_seed(0)
    X = torch.randn(1200, 20)
    X[:, :2] *= 5
    with torch.enable_grad():
        flow, old, new = density_of(X, 600)

    lp_old, lp_new = (float(flow.log_prob_parts(x)[1].mean()) for x in (old, new))
    assert lp_new > -21.2 and lp_old - lp_new < 1.7


def test_density_of_noise_of_all_sizes():
    # noise whose size differs from point to point: new points rank evenly among draws, the quiet
    # ones like the loud ones
    torch.manual_seed(0)
    X = torch.randn(2400, 20)
    X[:, :2] *= 5
    X[:, 2:] *= torch.randn(2400, 1).exp()
    flow, _, new = density_of(X, 1800)

    with torch.no_grad():
        y, own, _, _ = flow.log_prob_parts(new)
        law = flow.decode(y)
        below = [
            flow.residual_log_prob(law, flow.sample_residual(y)) < own
            for _ in range(99)
        ]

    ranks = torch.stack(below).double().mean(0)
    assert kstest(ranks, "uniform").statistic < 0.1


@GPU
def test_few_points():
    # the 10th neighbour of 20 points lies across the map, and steps of that length shuffle it
    X = np.random.default_rng(0).normal(size=(20, 6)).astype(np.float32)
    m = FloDR(random_state=0, device="cuda", density=False, verbose=False).fit(X)
    i, j = np.triu_indices(20, 1)
    a, b = (np.linalg.norm(v[i] - v[j], axis=1) for v in (X, m.embedding_))
    assert spearmanr(a, b).statistic > 0.8
