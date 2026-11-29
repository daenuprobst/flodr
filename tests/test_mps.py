# Apple's Metal backend (MPS): the fit takes the eager fp32 step it takes on the CPU, with its
# tensors on the Apple GPU. Skipped where PyTorch sees no MPS device, as on the CI runners.

import pickle

import numpy as np
import pytest
import torch
from sklearn.neighbors import NearestNeighbors

import flodr.train as ft
from flodr import FloDR

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device"
)

N, ITERS = 600, 40


def blobs(n, d, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(k, d)) * 4
    return (c[rng.integers(0, k, n)] + rng.normal(size=(n, d))).astype(np.float32)


def short(device="mps", **kw):
    kw.setdefault("max_iter", ITERS)
    return FloDR(device=device, random_state=0, verbose=False, **kw)


# 40 features are used as given, 10 are padded to 30 with per-cell noise columns
@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def fitted(request):
    X = blobs(N, request.param)
    return short().fit(X), X


def recall(X, Y, k=15):
    a = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y)[1][:, 1:]
    return np.mean([len(set(p) & set(q)) for p, q in zip(a, b)]) / k


def test_fit_stays_on_mps(fitted):
    m, X = fitted
    assert next(m.flow_.parameters()).device.type == "mps"
    assert m.step_mode_ == "eager" and m.n_iter_ == ITERS
    assert m.embedding_.shape == (N, 2) and m.embedding_.dtype == np.float32
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-3


def test_map_and_inverse(fitted):
    m, X = fitted
    Y = m.transform(X[:100])
    assert Y.shape == (100, 2) and np.isfinite(Y).all()
    if X.shape[1] >= 30:
        np.testing.assert_allclose(Y, m.embedding_[:100], atol=1e-3)
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:30])), X[:30], atol=1e-3
    )
    assert np.isfinite(m.inverse_transform(m.embedding_[:30])).all()
    assert np.isfinite(m.transform_opt(X[:30], steps=10)).all()
    np.testing.assert_allclose(
        m.decode(m.embedding_[:30], n_neighbors=1), X[:30], atol=1e-3
    )


def test_density(fitted):
    m, X = fitted
    assert np.isfinite(m.score_samples(X[:50])).all()


def test_pickle_returns_to_mps(fitted):
    m, X = fitted
    back = pickle.loads(pickle.dumps(m))
    assert next(back.flow_.parameters()).device.type == "mps"
    np.testing.assert_allclose(back.transform(X[:20]), m.transform(X[:20]), atol=1e-5)


def test_edge_batched_step(monkeypatch):
    # above the cap the step draws its edges, as an atlas-sized fit does
    monkeypatch.setattr(ft, "EDGE_BATCH_CAP", 2048)
    X = blobs(N, 40)
    m = short().fit(X)
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-3


def test_keeps_what_the_cpu_fit_keeps():
    # not the same numbers, as the two backends round differently, but the same map quality
    X = blobs(N, 40, k=6, seed=1)
    on_mps = recall(X, short(max_iter=400).fit(X).embedding_)
    on_cpu = recall(X, short("cpu", max_iter=400).fit(X).embedding_)
    # over six data seeds, two MPS fits each (M3 Ultra), the gap stayed within 0.01
    assert on_mps > on_cpu - 0.02, (on_mps, on_cpu)
