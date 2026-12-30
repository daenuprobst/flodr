# The fast paths: the non-finite guard decided on the device, the training step captured as CUDA
# graphs and the exact neighbour search. A guarded step leaves every value as it was where the
# gradient is not finite; a fit with captured steps is the eager one bit for bit, or falls back to
# it when a capture fails; the graph is the exact one on both devices.

import copy
import os
import warnings

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp

import flodr.device as fdev
import flodr.train as ft
from flodr import FloDR
from flodr.data import fuzzy_knn_graph, knn_query, knn_search

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=GPU)]


def blobs(n, d, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(k, d)) * 4
    return (c[rng.integers(0, k, n)] + rng.normal(size=(n, d))).astype(np.float32)


def short(**kw):
    adv = dict(threads=2, hid=64)
    return FloDR(device="cpu", random_state=0, verbose=False, advanced=adv, **kw)


def params(device, seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = [(32, 12), (32, 12), (12, 32), (32,), (32,), (5,)]
    return [torch.randn(s, generator=g).to(device).requires_grad_() for s in shapes]


def set_grads(ps, seed, poison=False):
    g = torch.Generator().manual_seed(seed)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=g).to(p.device)
    if poison:
        ps[0].grad[0, 0] = float("nan")


@pytest.mark.parametrize("device", DEVICES)
def test_muon_guard_is_bitwise(device):
    # a skipped step is as if it never happened: the next ones match those of an optimiser that
    # never saw it
    torch.set_num_threads(2)
    pa, pb = params(device), params(device)
    a, b = ft.Muon(pa), ft.Muon(pb)
    yes = torch.ones((), dtype=torch.bool, device=device)

    for s in range(4):
        set_grads(pa, s)
        a.step(yes, 0.01)
        set_grads(pb, 9, poison=True)
        b.step(torch.isfinite(sum(p.grad.sum() for p in pb)), 0.01)
        set_grads(pb, s)
        b.step(yes, 0.01)
        assert all(torch.equal(x, y) for x, y in zip(pa, pb))


def exact_knn(X, k):
    d, i = cKDTree(X).query(X, k=k + 1)
    return d[:, 1:], i[:, 1:]


@pytest.mark.parametrize("device", DEVICES)
def test_knn_is_exact(device):
    torch.set_num_threads(2)
    X = blobs(3000, 20)
    # duplicated rows tie at distance 0, in index order
    X[100] = X[7]
    X[2500] = X[7]
    d, i = knn_search(X, 15, device=device)
    dr, ir = exact_knn(X, 15)
    np.testing.assert_allclose(d, dr, rtol=1e-6, atol=1e-6)
    assert (i == ir).mean() > 0.999
    assert list(i[7, :2]) == [100, 2500] and list(i[100, :2]) == [7, 2500]
    # small blocks merge to the same graph
    d2, i2 = knn_query(torch.as_tensor(X, device=device), 15, cells=2**18)
    assert np.array_equal(i2.cpu(), i) and np.array_equal(d2.cpu(), d)


@pytest.mark.parametrize("device", DEVICES)
def test_knn_uncentred(device):
    # an offset of 30 moved half the rows' neighbour sets when the fp32 GEMM ran on the data as given
    torch.set_num_threads(2)
    X = blobs(4000, 50) + 30.0
    d, i = knn_search(X, 15, device=device)
    dr, ir = exact_knn(X, 15)
    np.testing.assert_allclose(d, dr, rtol=1e-6)
    differ = [r for r in range(len(X)) if set(i[r]) != set(ir[r])]
    assert all(np.allclose(d[r], dr[r], rtol=1e-6) for r in differ)
    assert len(differ) < 5


def test_knn_of_new_rows():
    X, Q = blobs(900, 12), blobs(50, 12, seed=1)
    d, i = knn_query(torch.as_tensor(X), 5, torch.as_tensor(Q))
    dr, ir = cKDTree(X).query(Q, k=5)
    np.testing.assert_allclose(d, dr, rtol=1e-6)
    np.testing.assert_array_equal(i, ir)


def test_fuzzy_graph():
    # against UMAP's definition, one row at a time
    X = blobs(300, 5)
    d, idx = knn_search(X, 15, device="cpu")
    W = np.zeros((300, 300))

    for r in range(300):
        rest = d[r] - d[r, 0]
        sigma = brentq(lambda s: np.exp(-rest / s).sum() - np.log2(15), 1e-3, 1e3)
        W[r, idx[r]] = np.exp(-rest / sigma)

    W = W + W.T - W * W.T
    _, i, j, w = fuzzy_knn_graph(X, 15, device="cpu")
    assert (i < j).all() and len(i) == (np.triu(W) > 0).sum()
    np.testing.assert_allclose(w, W[i, j], rtol=1e-4)


def test_backends_recorded():
    m = short(max_iter=20, density=False).fit(blobs(300, 12))
    assert m.knn_backend_ == "cpu_exact" and m.step_mode_ == "eager"
    info = {}
    knn_search(blobs(300, 12), 15, device="cpu", info=info)
    assert info["knn"] == "cpu_exact"


def test_fit_restores_threads_and_determinism(monkeypatch):
    # a CPU fit's thread count and deterministic kernels hold for that fit only
    prev = torch.get_num_threads()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(False)

    try:
        short(max_iter=10, density=False).fit(blobs(200, 12))
        assert torch.get_num_threads() == 3
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_num_threads(prev)

    # the default count stays within OMP_NUM_THREADS and the process's CPU affinity
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert fdev.default_threads() == 1
    monkeypatch.delenv("OMP_NUM_THREADS")

    # macOS has no affinity
    if hasattr(os, "sched_getaffinity"):
        assert fdev.default_threads() <= len(os.sched_getaffinity(0))


def short_gpu(**adv):
    return FloDR(
        device="cuda",
        random_state=0,
        max_iter=60,
        verbose=False,
        density=False,
        advanced=dict(compile_edges=False, **adv),
    )


@GPU
def test_captured_steps_are_the_eager_ones(monkeypatch):
    # without compiled kernels a seeded GPU fit repeats bit for bit, captured or not
    X = blobs(1500, 20)
    m = short_gpu().fit(X)
    assert m.step_mode_ == "graph" and m.roundtrip_ < 1e-3
    np.testing.assert_array_equal(m.embedding_, short_gpu().fit(X).embedding_)

    def broken(*a, **kw):
        raise RuntimeError("capture unsupported")

    monkeypatch.setattr(torch.cuda, "graph", broken)
    with pytest.warns(RuntimeWarning, match="continues without"):
        e = short_gpu().fit(X)
    assert e.step_mode_ == "eager"
    np.testing.assert_array_equal(m.embedding_, e.embedding_)


@GPU
def test_gpu_fit_graph_is_exact_knn():
    X = blobs(3000, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = short_gpu().fit(X)
    _, ir = exact_knn(X, 15)
    assert m.knn_backend_ == "gpu_exact" and (m.knn_idx_ == ir).mean() > 0.999
    assert copy.deepcopy(m).knn_dist_.dtype == np.float64


def test_score_unpadded_is_the_joint():
    m = short(max_iter=20).fit(blobs(300, 40))
    assert m.flow_.axes.n_pad == 0
    X = blobs(50, 40, seed=1)
    with torch.no_grad():
        z = m.flow_.axes.coords(torch.as_tensor(X))
        want = m.flow_.log_prob(z).numpy()
    np.testing.assert_allclose(m.score_samples(X), want, rtol=1e-4)


def test_score_marginalises_the_padding():
    # a padded fit scores every point, training cell or new, through the same marginal over its padding
    # columns: training and held-out cells of one population score alike, and a point's score does not
    # depend on what it is scored with
    X = blobs(1200, 12)
    m = short(max_iter=60).fit(X[:600])
    assert m.flow_.axes.n_pad == 2
    train, held = m.score_samples(X[:600]), m.score_samples(X[600:])
    assert ks_2samp(train, held).pvalue > 0.01
    # the same draws for every point; only BLAS blocking moves the last bits with the batch
    np.testing.assert_allclose(held[:30], m.score_samples(X[600:630]), rtol=1e-5)
