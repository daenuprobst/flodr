# The map scores that the training follows, against exact ones: neighbour searches, sums over pairs,
# errors and their gradients, geodesics, and the layouts a fit starts from.

import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

import flodr.scores as fs
from flodr.data import knn_query
from flodr.scores import Neighbourhoods, PairBlocks, Target

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=GPU)]


def blobs(n, d, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(k, d)) * 4
    return (c[rng.integers(0, k, n)] + rng.normal(size=(n, d))).astype(np.float32)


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


def test_heat_overlap():
    # against its definition with whole matrices
    idx = knn_query(torch.as_tensor(blobs(300, 5)), 15)[1]
    P = torch.eye(300, dtype=torch.float64)
    P[torch.arange(300)[:, None], idx] = 1
    H = P / P.sum(0) @ P.T
    i, j = torch.arange(300).repeat_interleave(15), idx.flatten()
    want = H[i, j] ** 2 / (H[i, i] * H[j, j])
    got = fs.heat_overlap(idx, i, j).double()
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [2, 5])
def test_midpoint_gap(dim):
    # against a search among all others
    V = torch.as_tensor(blobs(400, dim))
    idx = knn_query(V, 20)[1]
    i, j = torch.arange(60), idx[:60, 3]

    def log_d2(q):
        d2 = torch.cdist(q.double(), V.double()) ** 2
        d2.scatter_(1, torch.stack([i, j], 1), torch.inf)
        return d2.topk(10, largest=False).values.mean(1).log()

    want = log_d2((V[i] + V[j]) / 2) - (log_d2(V[i]) + log_d2(V[j])) / 2
    got = fs.midpoint_gap(V, i, j, fs.midpoint_knn(V, idx, i, j))
    torch.testing.assert_close(got.double(), want / 2, rtol=1e-4, atol=1e-4)


def test_gaps_among_blocks(monkeypatch):
    # the search in the blocks of a large map finds what the one among all points does, and the
    # neighbours of both ends are enough in the input
    monkeypatch.setattr(fs, "PART", 100)
    X = torch.as_tensor(blobs(2000, 3))
    Y, idx, blocks = X[:, :2], knn_query(X, 15)[1], PairBlocks(2000, X.device)
    i, j = torch.arange(500), idx[:500, 7]
    blocks.partition(Y)
    got = fs.midpoint_gap(Y, i, j, blocks.midpoint_knn(Y, i, j))
    want = fs.midpoint_gap(Y, i, j, fs.midpoint_knn(Y, fs.map_knn(Y, 12), i, j))
    assert (got - want).abs().mean() < 0.01
    want = fs.midpoint_gap(X, i, j, fs.midpoint_knn(X, idx, i, j)).clamp_min(0)
    assert (fs.neighbour_gap(X, idx, i, j) - want).abs().mean() < 0.02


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


def recall(X, Y, k=10):
    a, b = (cKDTree(v).query(v, k=k + 1)[1][:, 1:] for v in (X, Y))
    return np.mean([len(set(p) & set(q)) for p, q in zip(a, b)]) / k


def doublings(X, Y, k=10):
    # how far down the list of a point's neighbours in X its k nearest in Y stand, in doublings of
    # k, as a share of the most there can be
    a, b = (np.linalg.norm(v[:, None] - v[None], axis=2) for v in (X, Y))
    rank, near = a.argsort(1).argsort(1), b.argsort(1)[:, 1 : k + 1]
    rank = np.take_along_axis(rank, near, 1)
    return np.log(np.maximum(rank / k, 1)).mean() / np.log(len(X) / k)


def evaluated(X, Y):
    # all points of X with their neighbours on the map Y, and the errors there
    view = Neighbourhoods(target(X), 0)
    view.resample()
    return view, view.evaluate(torch.as_tensor(Y))


def test_errors_are_the_scores():
    X = blobs(900, 8, 5)
    noise = np.random.default_rng(0).normal(size=(900, 2)).astype(np.float32)
    Y = X[:, :2] + 0.3 * noise
    view, err = evaluated(X, Y)
    want = 1 - np.mean([recall(X, Y, k) for k in range(1, 16)])
    np.testing.assert_allclose(err, [want, doublings(X, Y), doublings(Y, X)], atol=5e-3)
    assert float(view.lost) == pytest.approx(1 - recall(X, Y), abs=1e-6)
    # few doublings are few false neighbours
    assert trustworthiness(X, Y) > trustworthiness(X, noise)
    assert doublings(X, Y) < doublings(X, noise)


def noisy_view():
    X = blobs(500, 8, 5)
    noise = np.random.default_rng(0).normal(size=(500, 2)).astype(np.float32)
    Y = torch.as_tensor(X[:, :2] + noise)
    return evaluated(X, Y)[0], Y


def is_scale_free(g, Y):
    # the errors are counts, so none of them just shrinks or widens the map
    return abs(float((g * Y).sum())) < 0.02 * float(g.norm() * Y.norm())


@pytest.mark.parametrize("w", [(1.0, 0.0), (0.0, 1.0)], ids=["recall", "false"])
def test_recall_grad(w):
    view, Y = noisy_view()
    sizes, tau, i = (1, 3, 6, 11), 0.15, view.anchor

    def smooth(y):
        # a point counts as inside as far as it lies nearer than the k-th nearest
        log = (y[i, None] - y[view.both]).norm(dim=2).log()
        near, true, total = log[:, :40], log[:, 40:], 0

        for a, k in enumerate(sizes):
            x = [(log[:, k - 1 : k] - v) / tau for v in (near, true[:, :k])]
            near_in, true_in = (v / (1 + v.abs()) for v in x)
            false = w[0] / 2 * (view.rank > k)
            false = false + w[1] * (view.rank / k).clamp_min(1).log() / np.log(500 / k)
            false = false * (near <= log[:, 2 * k - 1 : 2 * k])
            cost = (false * near_in).sum() - w[0] / 2 * true_in.sum()
            total = total + 2**a / 15 * cost / (2 * k * 500)

        return total

    y = Y.clone().requires_grad_()
    want = torch.autograd.grad(smooth(y), y)[0]
    got = view.recall_grad(Y, torch.tensor(sizes).float(), tau, torch.tensor(w))
    torch.testing.assert_close(got, want, atol=1e-7, rtol=1e-3)
    assert is_scale_free(got, Y)


def test_crowding_grad():
    # the points nearer than a true neighbour, as a ramp from 0.9 to 1.1 of its distance. A lost
    # neighbour has 10 or more of them and costs by the log of their number
    view, Y = noisy_view()
    y, i, k = Y.clone().requires_grad_(), view.anchor, view.k
    reach = (y[i] - y[view.true[:, 0]]).norm(dim=1)
    d = torch.cdist(y[i], y, compute_mode="donot_use_mm_for_euclid_dist")
    r0 = reach.detach()
    rank = view.count_inside(Y, r0**2, i) + 1
    ramp = 0.1 + (reach - r0)[:, None] / r0[:, None] + 1 - d / r0[:, None]
    count = (ramp / 0.2).clamp(0, 1).sum(1)
    loss = (count * (rank > k) / rank).sum() / np.log(500 / k) / 500
    want = torch.autograd.grad(loss, y)[0]

    def no_draw(v, Z):
        return 0 * (v.sum() + Z.sum())

    got = fs.map_grad(y, view.target, [view], torch.tensor([1.0]), no_draw)
    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-2)
    assert is_scale_free(got, Y)


@pytest.mark.parametrize("pull", [4, 0.1])
def test_repulsion_holds_the_size_of_the_map(pull):
    X = blobs(500, 8, 5)
    t = target(X)
    i, j = torch.arange(500).repeat_interleave(10), t.idx[:, :10].flatten()

    def draw(y, Z):
        p = 1 / (1 + fs.pair_sq(y, i, j))
        neg = torch.log(p + Z[i]) + torch.log(p + Z[j])
        return -pull * torch.log(p).sum() + 0.5 * neg.sum()

    y = torch.as_tensor(9 * X[:, :2]).requires_grad_()
    g = fs.map_grad(y, t, [], [], draw)
    out = y.detach() - y.detach().mean(0)
    assert abs(float((g * out).sum() / g.norm() / out.norm())) < 1e-5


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


def test_layout():
    # the roll starts unrolled, the flat sheet as it is, and none on top of another
    X, pos, which = scene()
    T = target(X).layout(2).numpy()

    for c in (0, 1):
        a, b = (pdist(v[which == c][:400]) for v in (T, pos))
        assert spearmanr(a, b).statistic > 0.99

    centre = np.array([T[which == c].mean(0) for c in range(3)])
    r = [np.linalg.norm(T[which == c] - centre[c], axis=1).max() for c in range(3)]

    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert np.linalg.norm(centre[a] - centre[b]) > r[a] + r[b]

    # one flat component starts from its plane
    assert target(X[which == 1]).layout(2) is None


def test_layout_opens_a_ball():
    # not pressed flat, so neighbours on the layout are close on the ball
    torch.manual_seed(0)
    X = torch.nn.functional.normalize(torch.randn(1000, 3), dim=1)

    def reach(Y):
        near = torch.cdist(Y, Y).topk(11, largest=False).indices[:, 1:]
        return (X[near] - X[:, None]).norm(dim=2).mean()

    assert reach(target(X).layout(2)) < 0.6 * reach(X[:, :2])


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
