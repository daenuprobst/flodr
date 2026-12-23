# FloDR(axes=...) on the CPU with short fits: a rotated start keeps the latent map exact, transform consistent
# with the layout, pickling and the density intact, and the heat coordinates agree between the CPU and GPU paths
import pickle

import numpy as np
import pytest
import torch
from scipy.spatial.distance import pdist

from flodr import FloDR, knn_search
from flodr.heat import heat_coordinates, heat_rotation, hinge_rotation

N, ITERS = 600, 40


def branches(n, d, seed=0):
    # three branches leaving a common root, plus noise
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 1, n)
    b = rng.integers(0, 3, n)
    dirs = rng.normal(size=(3, d)) * 3
    return (t[:, None] * dirs[b] + rng.normal(size=(n, d)) * 0.3).astype(np.float32), b


def short(**kw):
    kw = dict(axes="heat", max_iter=ITERS, advanced=dict(hid=64)) | kw
    return FloDR(device="cpu", random_state=0, verbose=False, **kw)


@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def fitted(request):
    X, b = branches(N, request.param)
    return short().fit(X), X


def test_fit_and_rotation(fitted):
    m, X = fitted
    assert m.embedding_.shape == (N, 2) and np.isfinite(m.embedding_).all()
    R = m.flow_.axes.R.numpy()
    np.testing.assert_allclose(R.T @ R, np.eye(len(R)), atol=1e-5)
    assert np.abs(R - np.eye(len(R))).max() > 0.1


def test_transform_reproduces_the_layout(fitted):
    m, X = fitted
    Y = m.transform(X[:100])
    assert Y.shape == (100, 2) and np.isfinite(Y).all()
    np.testing.assert_allclose(Y, m.embedding_[:100], atol=1e-3)


def test_latent_round_trip_is_exact(fitted):
    m, X = fitted
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:30])), X[:30], atol=1e-3
    )
    Xi = m.inverse_transform(m.embedding_[:30])
    assert Xi.shape == (30, X.shape[1]) and np.isfinite(Xi).all()


def test_density_runs(fitted):
    m, X = fitted
    s = m.score_samples(X[:50])
    assert s.shape == (50,) and np.isfinite(s).all()


def test_pickle(fitted):
    m, X = fitted
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.transform(X[:20]), m.transform(X[:20]), atol=1e-5)


def test_three_components():
    X, _ = branches(N, 20)
    m = short(n_components=3).fit(X)
    assert m.embedding_.shape == (N, 3) and np.isfinite(m.embedding_).all()


def test_hinge_keeps_the_distance_order():
    # two of eight directions are much wider than the others in the input, but not in Z
    rng = np.random.default_rng(0)
    Z = torch.as_tensor(rng.normal(size=(600, 8)), dtype=torch.float32)
    X = Z.clone()
    X[:, [3, 6]] *= 6
    R = hinge_rotation(Z, X, steps=100)
    np.testing.assert_allclose(R.T @ R, np.eye(8), atol=1e-5)
    assert (R[[3, 6], :2] ** 2).sum() > 1.9
    m = short(axes="hinge").fit(X.numpy())
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-3


def test_start():
    # a bent sheet starts from its leading plane with axes="variance" and unrolled without
    rng = np.random.default_rng(0)
    t, h = rng.uniform(0, 5, 500), rng.uniform(0, 3, 500)
    X = np.stack([np.cos(t), np.sin(t), h], 1).astype(np.float32)
    plane = X @ np.linalg.svd(X - X.mean(0), full_matrices=False)[2][:2].T
    sheet = np.stack([t, h], 1)

    def corr(axes, Z):
        m = short(axes=axes, max_iter=2).fit(X)
        return np.corrcoef(pdist(m.embedding_), pdist(Z))[0, 1]

    assert corr("variance", plane) > 0.98
    assert corr(None, sheet) > 0.98 > corr("variance", sheet) + 0.1


def test_rotation_is_orthogonal_and_aligned():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(500, 12))
    Z -= Z.mean(0)
    T = Z[:, [3, 7]] + 0.01 * rng.normal(size=(500, 2))
    R = heat_rotation(Z, T)
    np.testing.assert_allclose(R.T @ R, np.eye(12), atol=1e-5)
    # the first two rotated directions span the target directions
    W = Z @ R[:, :2]
    c = np.linalg.lstsq(W, T - T.mean(0), rcond=None)[0]
    assert np.abs(W @ c - (T - T.mean(0))).max() < 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_heat_coordinates_cpu_matches_gpu():
    X, _ = branches(2000, 20)
    d, i = knn_search(X, 15)
    a = heat_coordinates(d, i, 2, None)
    b = heat_coordinates(d, i, 2, "cuda")
    s = np.sign((a * b).sum(0))
    np.testing.assert_allclose(a * s, b, atol=1e-6 * np.abs(a).max() + 1e-6)
