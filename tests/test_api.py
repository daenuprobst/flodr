# The public surface of FloDR on the CPU with short fits: shapes, exact latent round trips, the
# density methods, the certificates, the scikit-learn contract and pickling. The paper's figures
# and tables come from scripts/, which the suite does not run.

import os
import pickle
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.collections import PolyCollection
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import flodr.train as ft
from flodr import FloDR, fuzzy_knn_graph, raw_recipe, train_flodr, viz

N, ITERS = 500, 40
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")


def blobs(n, d, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(k, d)) * 4
    lab = rng.integers(0, k, n)
    return (c[lab] + rng.normal(size=(n, d))).astype(np.float32), lab


def short(advanced=None, **kw):
    # a small network, as 512 units take most of the time of a short fit
    kw = dict(device="cpu", random_state=0, max_iter=ITERS, verbose=False) | kw
    return FloDR(advanced=dict(hid=64, **(advanced or {})), **kw)


def run_python(code, *args):
    # in a fresh process that sees no GPU
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(sys.path)
    )
    subprocess.run([sys.executable, "-c", code, *args], env=env, check=True)


# 40 features are used as given, 10 are padded with two empty columns
@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def fitted(request):
    X, lab = blobs(N, request.param)
    return short().fit(X), X, lab


def config(n=500, **kw):
    m = FloDR(device="cpu", **kw)
    m._seed, m._device = 0, "cpu"
    return m._config(n)


def budget(cfg):
    return cfg.draw_iters, cfg.score_iters


def test_step_budget():
    # both phases shrink alike, and up to twice the step size makes up for it
    full, half, few = config(), config(max_iter=750), config(max_iter=30)
    assert budget(full) == (500, 1000) and budget(half) == (250, 500)
    assert half.score_lr == pytest.approx(2 * full.score_lr)
    assert budget(few) == (10, 20) and few.score_lr == half.score_lr
    # with four times the points the network sees at once, twice the steps to draw
    n = 4 * ft.N_REF
    many = config(n)
    assert budget(many) == (1000, 1000) and many.score_lr == full.score_lr
    assert config(ft.N_REF) == full
    assert sum(budget(config(n, max_iter=300))) == 300
    # advanced takes iters and single fields, and max_iter wins
    assert config(advanced={"iters": 750}) == half
    assert raw_recipe(iters=750, device="cpu") == half
    assert config(advanced={"score_iters": 70}).score_iters == 70
    assert budget(config(max_iter=30, advanced={"iters": 750})) == (10, 20)


def test_fast_option():
    # about a third of the steps, which are larger; max_iter and advanced still win, and the flow
    # stays a bijection with a density
    X, _ = blobs(300, 12)
    cfg = config(300, fast=True)
    assert budget(cfg) == (150, 300) and cfg.score_lr == 2 * config().score_lr
    assert sum(budget(config(4 * ft.N_REF, fast=True))) == 600
    assert budget(config(fast=True, advanced={"score_iters": 100}))[1] == 30
    m = short(fast=True).fit(X)
    assert m.n_iter_ == ITERS and m.roundtrip_ < 1e-3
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
    assert m.knn_idx_.shape == m.knn_dist_.shape == (N, 15)


def test_transform(fitted):
    m, X, _ = fitted
    Y = m.transform(X[:100])
    assert Y.shape == (100, 2) and np.isfinite(Y).all()
    np.testing.assert_allclose(Y, m.embedding_[:100], atol=1e-3)
    np.testing.assert_allclose(m.transform_latent(X[:100])[:, :2], Y, atol=1e-3)


def test_transform_opt_moves_towards_the_neighbours(fitted):
    m, X, _ = fitted
    X, _ = blobs(N + 50, X.shape[1])
    X, Y = X[N:], m.transform(X[N:])
    Yo = m.transform_opt(X)
    near = np.linalg.norm(m._X[None] - X[:, None], axis=2).argsort(1)[:, :15]

    def miss(P):
        return np.median(np.linalg.norm(m.embedding_[near] - P[:, None], axis=2))

    assert Yo.shape == (50, 2) and miss(Yo) < miss(Y)


def test_latent_round_trip_is_exact(fitted):
    m, X, _ = fitted
    np.testing.assert_allclose(
        m.inverse_latent(m.transform_latent(X[:30])), X[:30], atol=1e-3
    )
    Xi = m.inverse_transform(m.embedding_[:30])
    assert Xi.shape == (30, X.shape[1]) and np.isfinite(Xi).all()


def test_decode(fitted):
    m, X, _ = fitted
    Xd = m.decode(m.embedding_[:30])
    assert Xd.shape == (30, X.shape[1]) and np.isfinite(Xd).all()
    # the map places what it decoded at the position, and nearer the rows than the zero
    # residual does; for 10 features after so short a fit both are about as near
    wide = X.shape[1] >= 30

    if wide:
        np.testing.assert_allclose(m.transform(Xd), m.embedding_[:30], atol=1e-2)

    zero = np.abs(m.inverse_transform(m.embedding_) - X).mean()
    assert np.abs(m.decode(m.embedding_) - X).mean() < (1 if wide else 1.1) * zero
    # it reads no fitted points
    np.testing.assert_array_equal(Xd, m.decode(m.embedding_[:30], n_neighbors=1))


def test_decode_of_unseen_points():
    # from the position alone, nearer than half way from the mean of the data to the centre of
    # the point's own blob
    X, lab = blobs(500, 12)
    m = short(max_iter=200).fit(X[:400])
    X, X_new, own = X[:400], X[400:], lab[400:]
    centre = np.stack([X[lab[:400] == c].mean(0) for c in range(4)])[own]

    def miss(guess):
        return np.linalg.norm(guess - X_new, axis=1).mean()

    limit = (miss(X.mean(0)) + miss(centre)) / 2
    assert miss(m.decode(m.transform(X_new))) < limit


def test_sample_and_fibre_axes(fitted):
    m, X, _ = fitted
    Y = m.embedding_[:30]
    S, axes = m.sample(Y, 5), m.fibre_axes(Y)
    assert S.shape == (5, 30, X.shape[1]) and np.isfinite(S).all()
    np.testing.assert_array_equal(S, m.sample(Y, 5))

    # orthogonal directions, the widest first
    G = axes @ axes.transpose(0, 2, 1)
    size = np.sqrt(G.diagonal(axis1=1, axis2=2))
    assert axes.shape[::2] == (30, X.shape[1]) and (np.diff(size) <= 1e-6).all()
    np.testing.assert_allclose(G - np.eye(G.shape[1]) * G, 0, atol=1e-4 * G.max())

    if X.shape[1] >= 30:
        # every draw re-embeds at its position
        np.testing.assert_allclose(m.transform(S[0]), Y, atol=1e-4)


def test_density(fitted):
    m, X, _ = fitted
    s = m.score_samples(X[:50])
    assert s.shape == (50,) and np.isfinite(s).all()
    assert m.score(X[:50]) == pytest.approx(s.mean(), abs=1e-3)


def test_density_integrates_to_one():
    X = np.random.default_rng(0).normal(size=(400, 2)).astype(np.float32)
    m = short(max_iter=100).fit(X)
    g = np.linspace(-12, 12, 121, dtype=np.float32)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    p = np.exp(m.score_samples(G)) / float(m.flow_.axes.sd.prod())
    assert p.sum() * (g[1] - g[0]) ** 2 == pytest.approx(1, abs=0.1)


# the share of cells less likely than every draw, beside the verdict, which it does not change
def test_coverage_tail(fitted):
    m, X, _ = fitted
    cert = m.coverage_certificate(X[:200], n_draws=19)
    for part, n_draws in (("fibre", 19), ("map", 20000)):
        t = cert["tail"][part]
        assert t["nominal"] == 1 / (n_draws + 1) and t["n"] == 200
        assert 0 <= t["share"] <= t["upper"] <= 1
    assert cert["tail"]["fibre"]["share"] == (cert["fibre"]["ranks"] < 1 / 20).mean()


def test_nonfinite_fit_warns(monkeypatch):
    real = FloDR.transform_latent

    def diverged(self, X):
        Z = real(self, X)
        Z[3] = np.nan

        return Z

    monkeypatch.setattr(FloDR, "transform_latent", diverged)
    X, _ = blobs(200, 12)
    with pytest.warns(RuntimeWarning, match="non-finite coordinates for 1 of 200"):
        short(advanced={"pad": 0}).fit(X)


# a NaN gradient skips the step for all weights, and the fit says so
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=GPU)])
@pytest.mark.filterwarnings("ignore:.*continues without:RuntimeWarning")
def test_nonfinite_gradient_skips_the_step(monkeypatch, device):
    calls = []

    class Poisoned(ft.Flow):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)

            def hook(g):
                calls.append(1)
                poison = len(calls) % 100 == 3 * ITERS // 4

                return torch.full_like(g, float("nan")) if poison else g

            self.enc_in.weight.register_hook(hook)

    def broken(*a, **kw):
        raise RuntimeError("capture unsupported")

    # a captured step runs no hooks
    monkeypatch.setattr(torch.cuda, "graph", broken)
    monkeypatch.setattr(ft, "Flow", Poisoned)
    X, _ = blobs(200, 12)
    with pytest.warns(RuntimeWarning, match="had no finite gradient"):
        m = FloDR(
            device=device,
            random_state=0,
            max_iter=ITERS,
            verbose=False,
            advanced={"hid": 64, "compile_edges": False, "threads": 2},
        ).fit(X)
    # the start layout of the four blobs, the fit itself, and three rounds that learn the points
    assert len(calls) == 200 + ITERS + 3 * round(ITERS * 8 / 15)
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
    c = clone(FloDR(advanced={"pad": 0}))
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
    with pytest.raises(ValueError, match="nothing to map"):
        short().fit(np.ones((20, 5)))
    with pytest.raises(ValueError, match="smaller than the number of columns"):
        short(n_components=12, advanced={"pad": 0}).fit(X)
    m = short(advanced={"pad": 0}).fit(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :11])
    with pytest.raises(ValueError, match="columns but the layout has"):
        m.decode(X)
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


def few_rows():
    rng = np.random.default_rng(0)
    yield from (rng.normal(size=s) for s in ((2, 4), (12, 5), (60, 1), (40, 300)))
    # copies of a dozen rows, binary columns, a constant one
    yield np.repeat(rng.normal(size=(12, 6)), 30, 0)
    yield (rng.random((300, 5)) < 0.5).astype(float)
    yield np.c_[rng.normal(size=(60, 40)), np.ones(60)]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("X", few_rows(), ids=lambda X: f"{X.shape[0]}x{X.shape[1]}")
def test_odd_inputs(X):
    m = short().fit(X)
    assert np.isfinite(m.embedding_).all() and np.isfinite(m.score_samples(X)).all()
    np.testing.assert_allclose(m.inverse_latent(m.transform_latent(X)), X, atol=1e-5)


# each fit on new shapes adds compiled entries, and small, large and very large data each take
# their own blocks
@GPU
def test_many_fits_one_process():
    for k in (2, 3, 4):
        for n in (200, 10_500, 16_000):
            X, _ = blobs(n, 12 + k)
            FloDR(k, random_state=0, max_iter=ITERS, verbose=False).fit(X)


# dist_chunk and edge_batch split the training step of 0.3.0; code that sets them still runs
def test_options_without_effect():
    X, _ = blobs(200, 20)
    Y = short(advanced={"edge_batch": 512, "dist_chunk": 97}).fit_transform(X)
    np.testing.assert_array_equal(Y, short().fit_transform(X))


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
    assert np.isfinite(short(max_iter=10, random_state=rs).fit(X).embedding_).all()


def test_seeded_fits_repeat():
    X, _ = blobs(200, 12)
    np.testing.assert_array_equal(short().fit(X).embedding_, short().fit(X).embedding_)


def test_train_flodr_is_the_same_fit():
    # training on the graph that the estimator builds itself
    X, _ = blobs(200, 12)
    _, ei, ej, w = fuzzy_knn_graph(X, 15, device="cpu")
    adv = dict(hid=64, draw_iters=20, score_iters=20)
    Y, roundtrip, recon, flow = train_flodr(
        X, ei, ej, raw_recipe(device="cpu", **adv), return_model=True, w=w
    )
    m = FloDR(device="cpu", verbose=False, advanced=adv).fit(X)
    np.testing.assert_allclose(Y, m.embedding_, atol=1e-6)
    assert roundtrip < 1e-4 and 0 < recon[2] < 1.5
    y = flow(flow.axes.coords(torch.as_tensor(X)))[:, :2]
    np.testing.assert_allclose(y.detach(), Y, atol=1e-5)


def test_pickle(fitted):
    m, X, _ = fitted
    back = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(back.transform(X[:20]), m.transform(X[:20]), atol=1e-5)
    np.testing.assert_allclose(
        back.score_samples(X[:20]), m.score_samples(X[:20]), rtol=1e-5
    )
    np.testing.assert_array_equal(back.embedding_, m.embedding_)


# a model fitted on a GPU, unpickled where there is none
OPEN = """
import pickle, sys
import numpy as np
import torch
from flodr.conformal import conformal_bands

m, X, out = pickle.load(open(sys.argv[1], "rb"))
Y = m.embedding_
assert not torch.cuda.is_available() and m._device == "cpu"
back = m.inverse_latent(m.transform_latent(X))

for a, b in zip((Y, m.transform(X), back, m.score_samples(X)), out):
    np.testing.assert_allclose(a, b, atol=1e-3 * b.std())

# where the density has several peaks, rounding decides on which one the search ends
near = np.abs(m.decode(Y[:50]) - out[-1]).max(1) < 0.01 * X.std()
assert near.mean() >= 0.8
m.sample(Y[:5], 2), m.fibre_axes(Y[:5]), m.transform_opt(X[:5], steps=2)
m.faithful_scale(X[:20]), m.coverage_certificate(X, 9), m.energy_certificate(X, 9)
conformal_bands(m, X[:100], Y[:5], n_draws=16)
# pickled here, it still goes back to a GPU
assert pickle.loads(pickle.dumps(m))._cfg.device == "cuda"
"""


def test_gpu_model_without_a_gpu(tmp_path):
    X, _ = blobs(200, 40)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = short(device=dev).fit(X)
    m._cfg.device = "cuda"
    Y, path = m.embedding_, tmp_path / "model"
    out = [Y, m.transform(X), m.inverse_latent(m.transform_latent(X))]
    out += [m.score_samples(X), m.decode(Y[:50])]
    path.write_bytes(pickle.dumps((m, X, out)))
    assert pickle.loads(path.read_bytes())[0]._device == dev
    run_python(OPEN, str(path))


def test_modules_come_with_the_package():
    # the documentation calls flodr.conformal.sample_fibre after a plain import
    names = ("audit", "conformal", "data", "fidelity", "heat", "viz")
    run_python(f"import flodr; [getattr(flodr, m) for m in {names}]")


@pytest.mark.filterwarnings("ignore")
def test_landscape(fitted):
    # rows unlike the fitted ones stand in the sky, and each group of new rows has a ground
    # of its own, whose top is under the name of the blob it was taken from
    m, X, lab = fitted
    matplotlib.use("Agg")
    noise = np.random.default_rng(1).normal(size=(20, X.shape[1]))
    new = {"strangers": (20 * noise).astype(np.float32)}
    new |= {f"more of {c}": X[lab == c] for c in (0, 2)}
    names = np.array(["blob 0", "blob 1", "blob 2", "blob 3"])[lab]
    fig = viz.landscape(m, X, new=new, held=X[::2], groups=names)
    at = {t.get_text(): t.get_position()[0] for t in fig.axes[0].texts}
    assert any("20 of 20 strangers" in t for t in at)
    fills = [c for c in fig.axes[0].collections if isinstance(c, PolyCollection)]

    for c, ground in zip((0, 2), fills[-2:]):
        x, y = np.concatenate([p.vertices for p in ground.get_paths()]).T
        assert abs(x[y.argmax()] - at[f"blob {c}"]) < 5

    plt.close(fig)
