# The public surface of FloDR on the CPU with short fits: shapes, exact latent round trips, the
# density methods, the certificates, the scikit-learn contract and pickling. The paper's figures
# and tables come from scripts/, which the suite does not run.

import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flodr import FloDR, raw_recipe

N, ITERS = 500, 40


def blobs(n, d, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(k, d)) * 4
    lab = rng.integers(0, k, n)
    return (c[lab] + rng.normal(size=(n, d))).astype(np.float32), lab


def short(**kw):
    return FloDR(device="cpu", random_state=0, max_iter=ITERS, verbose=False, **kw)


# 40 features are used as given, 10 are padded to 30 with per-cell noise columns
@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def fitted(request):
    X, lab = blobs(N, request.param)
    return short().fit(X), X, lab


def test_recipe_defaults():
    cfg = raw_recipe()
    assert (
        cfg.iters == 6400
        and cfg.lr == pytest.approx(0.0025)
        and cfg.pad == 30
        and cfg.fine_eps == 0.25
    )
    assert (
        cfg.compile_edges
        and cfg.half_edges == "fp16"
        and cfg.edge_batch == -1
        and cfg.neg == 48
    )


def test_budget_rescales_step_size():
    # lr * iters is held at 16, capped at 0.02 below 800 steps; an explicit lr wins
    assert raw_recipe(iters=3200).lr == pytest.approx(0.005)
    c = raw_recipe(iters=100)
    assert c.lr == pytest.approx(0.02) and c.fine_lr == pytest.approx(0.008)
    assert raw_recipe(iters=800, lr=0.01).lr == 0.01


def test_fast_option():
    # a quarter of the steps on two couplings, at the step size the step budget gives; max_iter and
    # advanced still win, and the flow stays a bijection with a density
    X, _ = blobs(300, 12)
    m = FloDR(fast=True, device="cpu", verbose=False)
    m._seed, m._device = 0, "cpu"
    cfg = m._config(X, None)
    assert cfg.iters == 1600 and cfg.n_layers == 2 and cfg.lr == pytest.approx(0.01)
    assert m._config(X, 800).iters == 800
    m.set_params(advanced={"n_layers": 4, "iters": 100})
    cfg = m._config(X, None)
    assert cfg.n_layers == 4 and cfg.iters == 100
    m = short(fast=True).fit(X)
    assert len(m.flow_.layers) == 2 and m.n_iter_ == ITERS and m.roundtrip_ < 1e-3
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:30])), X[:30], atol=1e-3
    )
    assert np.isfinite(m.transform(X[:30])).all()
    assert np.isfinite(m.score_samples(X[:30])).all()


def test_fit(fitted):
    m, X, _ = fitted
    assert m.embedding_.shape == (N, 2) and np.isfinite(m.embedding_).all()
    assert m.roundtrip_ < 1e-3
    assert m.n_iter_ == ITERS and m.n_features_in_ == X.shape[1]


def test_transform(fitted):
    m, X, _ = fitted
    Y = m.transform(X[:100])
    assert Y.shape == (100, 2) and np.isfinite(Y).all()
    if X.shape[1] >= 30:
        # unpadded inputs reproduce the layout; padded ones get zeros where training cells had noise
        np.testing.assert_allclose(Y, m.embedding_[:100], atol=1e-3)
    Yo = m.transform_opt(X[:30], steps=10)
    assert Yo.shape == (30, 2) and np.isfinite(Yo).all()


def test_latent_round_trip_is_exact(fitted):
    m, X, _ = fitted
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:30])), X[:30], atol=1e-3
    )
    Xi = m.inverse_transform(m.embedding_[:30])
    assert Xi.shape == (30, X.shape[1]) and np.isfinite(Xi).all()


def test_decode(fitted):
    m, X, _ = fitted
    # one neighbour of a layout position is the fitted point itself, which lies on its
    # own fibre, so the layout decodes back to the training rows
    Xd = m.decode(m.embedding_[:30], n_neighbors=1)
    np.testing.assert_allclose(Xd, X[:30], atol=1e-3)
    Xd = m.decode(m.embedding_[:30])
    assert Xd.shape == (30, X.shape[1]) and np.isfinite(Xd).all()
    # the map places what it decoded at the position, and nearer the row than the zero
    # residual does
    if X.shape[1] >= 30:
        np.testing.assert_allclose(m.transform(Xd), m.embedding_[:30], atol=1e-2)
    zero = np.abs(m.inverse_transform(m.embedding_[:30]) - X[:30]).mean()
    assert np.abs(Xd - X[:30]).mean() < zero


def test_density(fitted):
    m, X, _ = fitted
    s = m.score_samples(X[:50])
    assert s.shape == (50,) and np.isfinite(s).all()
    assert m.score(X[:50]) == pytest.approx(s.mean(), abs=1e-3)


# the certificates bin the layout and need a dozen cells in several bins, hence the larger fit
@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def binned(request):
    X, lab = blobs(2000, request.param)
    return short().fit(X), lab


# the density is fitted under input noise by default, and its certificate scores noised held-out cells
def test_density_noise(binned):
    m, _ = binned
    assert m.density_sigma_ > 0 and m.flow_._density_noise.shape[0] == m.flow_.d
    # the density is fitted on first use
    m.score_samples(blobs(20, m.n_features_in_)[0])
    assert m.flow_.cond_choice_["noise"] is True
    assert m.coverage_certificate(n_draws=19)["certifies"] in {
        "certified",
        "refused",
        "undecided",
    }
    X, _ = blobs(N, 40)
    clean = short(advanced={"density_noise": 0.0}).fit(X)
    assert clean.density_sigma_ == 0.0 and clean.flow_._density_noise is None
    assert np.isfinite(clean.score_samples(X[:20])).all()


# the noise is isotropic in the input but never more than half an axis's own spread, so axes in
# which the training cells do not vary get almost none
def test_density_noise_cap():
    from flodr.estimator import _axis_sd

    X, _ = blobs(N, 40)
    X[:, 30:] = 1e-4 * np.random.default_rng(1).normal(size=(N, 10))
    # the variance whitening's own formula; heat pushes the noise through its rotation (test_heat.py)
    m = short(axes="variance").fit(X)
    wh = m._raw_of.__self__
    uncapped = m.density_sigma_ / np.concatenate([wh.head_sd, wh.tail_sd])
    sd_axis = np.asarray(m._coords, np.float64).std(0)
    np.testing.assert_allclose(_axis_sd(m._coords), sd_axis, rtol=1e-6)
    sd = m.flow_._density_noise.cpu().numpy().astype(np.float64)
    np.testing.assert_allclose(sd, np.minimum(uncapped, 0.5 * sd_axis), rtol=1e-5)
    # the ten near-constant input columns are the lowest-variance axes, where the cap binds hardest
    ratio = np.sort(sd / uncapped)
    assert (ratio[:10] < 1e-2).all()


def test_nonfinite_fit_warns(monkeypatch):
    import flodr.estimator as fe

    real = fe.train_flodr

    def diverged(*a, **kw):
        Y, roundtrip, recon, flow = real(*a, **kw)
        Y = np.array(Y)
        Y[3] = np.nan

        return Y, roundtrip, recon, flow

    monkeypatch.setattr(fe, "train_flodr", diverged)
    X, _ = blobs(200, 12)
    with pytest.warns(RuntimeWarning, match="non-finite coordinates for 1 of 200"):
        short(advanced={"pad": 0}).fit(X)


# a NaN gradient born in coupling 0 once the Fourier branch is on reaches only the Muon set; the
# shared clip used to write it into the Fourier set, whose step went ahead, and every row was NaN
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
        ),
    ],
)
def test_nonfinite_gradient_skips_the_step(monkeypatch, device):
    import flodr.train as ft

    calls = []

    class Poisoned(ft.Flow):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)

            def hook(g):
                calls.append(1)
                poison = len(calls) == 3 * ITERS // 4

                return torch.full_like(g, float("nan")) if poison else g

            self.layers[0].net[0].weight.register_hook(hook)

    monkeypatch.setattr(ft, "Flow", Poisoned)
    X, _ = blobs(200, 12)
    m = FloDR(
        device=device,
        random_state=0,
        max_iter=ITERS,
        verbose=False,
        advanced={"edge_batch": 256, "compile_edges": False, "threads": 2},
    ).fit(X)
    assert len(calls) == ITERS
    assert np.isfinite(m.embedding_).all()


def test_params():
    m = FloDR()
    assert set(m.get_params()) == {
        "n_components",
        "w",
        "density",
        "max_iter",
        "fast",
        "random_state",
        "device",
        "verbose",
        "advanced",
        "axes",
    }
    assert m.set_params(w=1.0).w == 1.0
    with pytest.raises(ValueError):
        m.set_params(pad=0)
    c = clone(short(advanced={"pad": 0}))
    assert c.get_params()["advanced"] == {"pad": 0}
    assert repr(short()).startswith("FloDR(")


@pytest.mark.parametrize(
    "kw",
    [
        dict(advanced={"padd": 0}),
        dict(n_components=2.0),
        dict(n_components=1),
        dict(max_iter=0),
        dict(fast="yes"),
        dict(w=-1),
        dict(axes="pca"),
    ],
)
def test_rejects_bad_parameters(kw):
    X, _ = blobs(100, 8)
    with pytest.raises(ValueError):
        FloDR(device="cpu", verbose=False, **kw).fit(X)


def test_input_checks():
    X, _ = blobs(200, 12)
    with pytest.raises(NotFittedError):
        FloDR().transform(X)
    m = short(advanced={"pad": 0}).fit(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :11])
    Xn = X[:5].copy()
    Xn[0, 3] = np.nan
    with pytest.raises(ValueError):
        m.transform(Xn)
    assert list(m.get_feature_names_out()) == ["flodr0", "flodr1"]


# views such as X[:, ::-1] (scanpy's PCA returns one) reached torch.from_numpy and failed
def test_negative_strides():
    X, _ = blobs(200, 12)
    Xr = np.ascontiguousarray(X[:, ::-1])
    m = short().fit(X[:, ::-1])
    np.testing.assert_array_equal(m.transform(X[:20, ::-1]), m.transform(Xr[:20]))
    m.inverse_transform(m.embedding_[::-1])
    Z = m.transform_latent(Xr[:20])
    np.testing.assert_allclose(m.inverse_latent(Z[::-1]), Xr[19::-1], atol=1e-3)
    assert np.isfinite(m.score_samples(X[:20, ::-1])).all()


# each fit on new shapes adds compiled entries; the fifth used to exceed dynamo's recompile limit
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_many_fits_one_process():
    for d in range(12, 30, 3):
        FloDR(random_state=0, max_iter=ITERS, verbose=False).fit(blobs(200, d)[0])


# the density term lifts the correlation of input and map neighbour radii, in the full-batch
# step and in the edge-batched one, which keeps every edge's last length. The contrastive local
# term alone keeps most of the radii (0.81 to 0.88 here); over two torch builds and thread counts
# the lift is 0.09 to 0.12 on the full step and 0.02 to 0.07 on the edge batches
@pytest.mark.parametrize("edge_batch", [0, 512], ids=["full", "batched"])
def test_density_term(edge_batch):
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(0)
    lab = rng.integers(0, 4, 400)
    spread = np.array([0.3, 1.0, 2.0, 4.0])[lab, None]
    X = rng.normal(size=(4, 20))[lab] * 8 + rng.normal(size=(400, 20)) * spread
    X = X.astype(np.float32)

    def radius_corr(w_dens):
        adv = {"w_dens": w_dens, "edge_batch": edge_batch}
        Y = short(advanced=adv).fit_transform(X)
        r = [
            np.log(
                NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z)[0][:, 1:].mean(1)
            )
            for Z in (X, Y)
        ]
        return np.corrcoef(*r)[0, 1]

    assert radius_corr(2.0) > radius_corr(0.0) + 0.01


# dist_chunk only splits the gathers of the input distances, so the fit stays the same
@pytest.mark.parametrize("edge_batch", [0, 512], ids=["full", "batched"])
def test_dist_chunk_keeps_the_fit(edge_batch):
    X, _ = blobs(400, 20)

    def fit(chunk):
        adv = {"edge_batch": edge_batch, "dist_chunk": chunk}
        return short(advanced=adv).fit_transform(X)

    np.testing.assert_array_equal(fit(97), fit(0))


def test_three_components():
    X, _ = blobs(300, 20)
    m = short(n_components=3).fit(X)
    assert m.embedding_.shape == (300, 3)
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:20])), X[:20], atol=1e-3
    )


def test_without_density():
    X, _ = blobs(200, 12)
    m = short(density=False).fit(X)
    assert not hasattr(m, "score") and not hasattr(m, "score_samples")
    with pytest.raises(ValueError):
        m.coverage_certificate()


def test_sklearn_tools():
    X, _ = blobs(300, 16)
    base = short(advanced={"pad": 0})
    assert make_pipeline(StandardScaler(), clone(base)).fit(X).transform(
        X[:10]
    ).shape == (10, 2)
    # score is the held-out mean log density, so model selection needs no labels
    gs = GridSearchCV(clone(base), {"w": [1.0, 2.0]}, cv=2).fit(X)
    assert gs.best_params_["w"] in (1.0, 2.0)
    df = pd.DataFrame(X, columns=[f"g{i}" for i in range(16)])
    m = clone(base).set_output(transform="pandas").fit(df)
    out = m.transform(df.iloc[:5])
    assert isinstance(out, pd.DataFrame) and list(out.columns) == ["flodr0", "flodr1"]
    assert list(m.feature_names_in_) == list(df.columns)


@pytest.mark.parametrize(
    "rs",
    [None, 3, np.random.RandomState(3), np.random.default_rng(3)],
    ids=["none", "int", "RandomState", "Generator"],
)
def test_random_state_forms(rs):
    X, _ = blobs(150, 12)
    assert np.isfinite(
        FloDR(device="cpu", max_iter=10, verbose=False, random_state=rs)
        .fit(X)
        .embedding_
    ).all()


def test_seeded_fits_repeat():
    X, _ = blobs(200, 12)
    np.testing.assert_array_equal(short().fit(X).embedding_, short().fit(X).embedding_)


def test_pickle(fitted):
    m, X, _ = fitted
    back = pickle.loads(pickle.dumps(m))
    # the flow comes back bit for bit, but the whitening's float32 products round by the
    # memory alignment of its arrays (OpenBLAS), which unpickling moves, so the map agrees
    # to float precision (largest difference 2e-6 on Python 3.11)
    np.testing.assert_allclose(back.transform(X[:20]), m.transform(X[:20]), atol=1e-5)
    np.testing.assert_allclose(
        back.score_samples(X[:20]), m.score_samples(X[:20]), rtol=1e-5
    )
    np.testing.assert_array_equal(back.embedding_, m.embedding_)


def test_wrapped_raw_coords_fit(monkeypatch):
    # the paper's rotation control and deterministic padding wrap raw_coords in lambdas; fit used to
    # read the Whitening off the bound method and failed. The pushed noise must match the rotated
    # Whitening's own sd, rotated, to float rounding (the map is linear)
    import flodr.estimator as est_mod

    X, _ = blobs(N, 40)
    orig = est_mod.raw_coords
    store = {}

    def rotated(Xin, n_components=50, seed=0):
        Z, to_raw, to_coords = orig(Xin, n_components, seed)
        Q = np.linalg.qr(np.random.default_rng(7).normal(size=(Z.shape[1],) * 2))[0]
        Q = Q.astype(np.float32)
        wh = to_raw.__self__
        store["Q"], store["sd"], store["Z"] = Q, (wh.head_sd, wh.tail_sd), Z @ Q
        return Z @ Q, lambda z: to_raw(np.asarray(z) @ Q.T), lambda x: to_coords(x) @ Q

    monkeypatch.setattr(est_mod, "raw_coords", rotated)
    m = short().fit(X)
    assert np.isfinite(m.embedding_).all()
    sd = m.flow_._density_noise
    sigma = (
        m._cfg.density_noise * float(np.median(m.knn_dist_[:, 0])) / np.sqrt(X.shape[1])
    )
    want = sigma * np.sqrt(
        (store["Q"] ** 2 * (1 / np.concatenate(store["sd"]) ** 2)[:, None]).sum(0)
    )
    cap = m._FROZEN["density_noise_cap"] * est_mod._axis_sd(store["Z"])
    np.testing.assert_allclose(sd[: len(want)], np.minimum(want, cap), rtol=1e-4)


def test_coverage_tail(fitted):
    # the share of cells less likely than every draw, beside the verdict, which it does not change
    m, X, _ = fitted
    cert = m.coverage_certificate(X[:200], n_draws=19)
    for part, n_draws in (("fibre", 19), ("map", 20000)):
        t = cert["tail"][part]
        assert t["nominal"] == 1 / (n_draws + 1) and t["n"] == 200
        assert 0 <= t["share"] <= t["upper"] <= 1
    assert cert["tail"]["fibre"]["share"] == (cert["fibre"]["ranks"] < 1 / 20).mean()


# a binary input's graph holds each point's true nearest neighbours; asking sklearn for k + 1 and dropping the
# first used to lose the nearest one, because kneighbors(None) already leaves the point itself out
def test_jaccard_self_query_keeps_the_nearest():
    from sklearn.metrics import pairwise_distances

    from flodr.data import knn_query

    X = np.random.default_rng(0).random((300, 64)) < 0.2
    d, i = knn_query(X, None, 15, "jaccard")
    D = pairwise_distances(X, metric="jaccard")
    np.fill_diagonal(D, np.inf)
    assert not (i == np.arange(300)[:, None]).any()
    np.testing.assert_allclose(np.sort(d, 1), np.sort(D, 1)[:, :15])
