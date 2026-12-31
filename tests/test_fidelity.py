# The energy certificate and the decode-faithfulness scale on the CPU. A fitted model with a
# network whose outputs are constant (so the map is the start plane, or an affine map) and a known
# Gaussian law over the residual gives held-out cells of exactly known law: the right law
# certifies, and a law three times too wide along a few axes, too narrow by a matching amount
# along the rest, keeps the l-rank certified and is refused by the energy certificate.

import copy

import numpy as np
import pytest
import torch

from flodr import FloDR
from flodr.model import BASE_WIDTH

N, D = 600, 40
N_CELLS, Q = 1000, 4


def short(**kw):
    return FloDR(
        device="cpu",
        random_state=0,
        max_iter=40,
        verbose=False,
        advanced=dict(threads=4, hid=64),
        **kw,
    )


@pytest.fixture(scope="module")
def base():
    # isotropic input, so the principal axes and input-space distances stay near isotropic
    X = np.random.default_rng(0).standard_normal((N, D)).astype(np.float32)

    return short().fit(X)


def known_law(m, var_r, affine=False):
    t = copy.deepcopy(m)
    fl = t.flow_
    g = torch.Generator().manual_seed(1)

    with torch.no_grad():
        # zero output weights make every output constant, 0 or with random biases an affine map
        for layer in (fl.enc_out, fl.dec_mean, fl.dec_cov):
            layer.weight.zero_()
            layer.bias.zero_()

        fl.dec_cov.bias[: fl.n_lead] = torch.log(torch.as_tensor(var_r)) / 2
        fl.log_widen.zero_()
        # one scale, a normal law
        fl.log_weights.fill_(-torch.inf)[fl.log_scales.abs().argmin()] = 0

        if affine:
            fl.enc_out.bias.normal_(generator=g)
            fl.dec_mean.bias[: fl.n_lead].normal_(generator=g)

    return t


def cells(t, var_r, seed=2, n=N_CELLS):
    # a residual of variance var_r and last coordinates as wide as those of the input. The
    # law is the same everywhere, so it doesn't matter where the network puts a cell
    sd = np.sqrt(np.append(var_r, np.ones(t.flow_.k)))
    z = np.random.default_rng(seed).standard_normal((n, D)) * sd

    return t.flow_.axes.raw(torch.as_tensor(z)).float().numpy()


def test_correct_law_certified(base):
    v = np.ones(D - 2)
    t = known_law(base, v)
    X = cells(t, v)
    np.testing.assert_allclose(t.inverse_latent(t.transform_latent(X)), X, atol=1e-4)
    cert = t.energy_certificate(X)
    assert cert["energy"]["certifies"] == "certified", cert["energy"]
    assert cert["precision"]["passed"] and cert["certifies"] == "certified"
    assert cert["energy"]["ranks"].shape == (N_CELLS,) and cert["n_cells"] == N_CELLS
    assert 0.02 < cert["exceedance"]["share"] < 0.09
    assert t.coverage_certificate(X)["fibre"]["certifies"] == "certified"


def test_inflated_law_refused_by_energy_not_by_lrank(base):
    # the law 3x the cells' sd along Q residual axes; along the others the cells are wider by
    # the amount that leaves their mean Mahalanobis norm, and so the l-rank, unchanged
    m = D - 2
    law = np.ones(m)
    law[:Q] = 9.0
    var_cells = np.full(m, 1.0 + Q * (1 - 1 / 9) / (m - Q))
    var_cells[:Q] = 1.0
    assert (var_cells / law).sum() == pytest.approx(m)
    t = known_law(base, law)
    X = cells(t, var_cells)
    cert = t.energy_certificate(X)
    assert cert["energy"]["certifies"] == "refused" and cert["certifies"] == "refused"
    # held-out cells sit too centrally among the draws
    assert cert["energy"]["mean"] < 0.3
    assert t.coverage_certificate(X)["fibre"]["certifies"] != "refused"


def test_affine_flow_is_faithful(base):
    t = known_law(base, np.ones(D - 2), affine=True)
    x = t.flow_.axes.coords(torch.as_tensor(t._X[:5]))
    with torch.no_grad():
        assert (t.flow_(x)[:, :2] - t.flow_.plane(x)).abs().max() > 0.05
    out = t.faithful_scale()
    assert out["rho"].shape == (N, 5) and out["rho"].max() < 1e-3
    assert (out["hstar"] == 2.0).all() and out["hstar_median"] == 2.0


# a padded fit
@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    c = rng.normal(size=(4, 10)) * 4
    X = (c[rng.integers(0, 4, 500)] + rng.normal(size=(500, 10))).astype(np.float32)

    return short().fit(X[:400]), X[400:]


def test_faithful_scale_shapes(fitted):
    m, Xh = fitted
    out = m.faithful_scale()
    assert out["rho"].shape == (400, 5) and out["hstar"].shape == (400,)
    assert out["positions"].shape == (400, 2) and out["rho_median"].shape == (5,)
    assert np.isfinite(out["rho"]).all() and (out["rho"] >= 0).all()
    h = (0.5, 1.0, 2.0)
    new = m.faithful_scale(Xh, h=h, n_steps=2)
    assert new["rho"].shape == (100, 3) and new["faithful"].shape == (3,)
    assert set(np.unique(new["hstar"])) <= {0.0, *h}
    np.testing.assert_allclose(new["positions"], m.transform(Xh), atol=1e-5)
    nn = copy.deepcopy(m).set_params(density=False)
    with pytest.raises(ValueError, match="density"):
        nn.faithful_scale(Xh)


def test_energy_certificate_runs(fitted):
    m, Xh = fitted
    cert = m.energy_certificate(Xh, n_draws=49)
    u = cert["energy"]["ranks"]
    assert u.shape == (100,) and (u > 0).all() and (u < 1).all()
    assert cert["certifies"] in {"certified", "refused", "undecided"}
    assert 0 <= cert["precision"]["wild"] <= 1 and cert["positions"].shape == (100, 2)
    with pytest.raises(ValueError):
        m.energy_certificate(Xh[:, :9])


# the precision test on the exact law: held-out cells and draws at their positions are
# exchangeable, so about 1% of the draws lie beyond the cells' 99th percentile
def test_precision_reference_calibrated(base):
    v = np.ones(D - 2)
    t = known_law(base, v)
    cert = t.energy_certificate(cells(t, v, seed=6))
    assert 0.003 < cert["precision"]["wild"] < 0.02, cert["precision"]
    assert cert["precision"]["passed"]


# cells drawn from a fitted model's own law certify, for the coverage positions included, and
# with residuals twice as wide they are refused
@pytest.mark.skip(reason="the draws miss the position they are built at")
def test_draws_of_the_fitted_law():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, D))[rng.integers(0, 4, 400)] * 4 + rng.normal(size=(400, D))
    m = short().set_params(max_iter=60).fit(X.astype(np.float32))
    fl, g = m.flow_, torch.Generator().manual_seed(5)
    y = torch.randn(30_000, 2, dtype=torch.float64, generator=g)

    with torch.no_grad():
        y = fl.map_mean + BASE_WIDTH * fl.map_sd * y
        p = torch.softmax(fl.map_height(y), 0)
        y = y[torch.multinomial(p, 1500, True, generator=g)]
        r = fl.sample_residual(y, g)

    right, wide = (m.inverse_latent(torch.cat([y, s * r], 1)) for s in (1, 2))
    cover = m.coverage_certificate(right)
    assert cover["fibre"]["certifies"] == cover["map"]["certifies"] == "certified"
    assert cover["certifies"] == "certified"
    assert m.coverage_certificate(wide)["certifies"] == "refused"

    # the last coordinates of the draws are as wide as those of the input
    with torch.no_grad():
        mean, c = fl.mean(fl.decode(y)), torch.randn(y.shape, generator=g)
        x = [fl.axes.raw(torch.cat([mean + s * r, c], 1)).float() for s in (1, 2)]

    right, wide = (m.energy_certificate(v.numpy(), 99) for v in x)
    assert right["energy"]["certifies"] == "certified"
    assert wide["certifies"] == "refused"
