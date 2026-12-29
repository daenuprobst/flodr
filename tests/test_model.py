# The network's formula in float64: a bijection for any weights, whose density is the law it claims to
# be.

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal, norm

from flodr.data import Axes
from flodr.model import N_LEAD, RANK, Flow

# log scales of the residual's mixture and their weights
MIX = {-1.0: 0.2, 0.0: 0.5, 1.5: 0.3}


# (columns, map dimensions, pad below, with a rotated start, leading coordinates of the network)
@pytest.fixture(
    params=[
        (40, 2, 30, False, N_LEAD),
        (40, 3, 30, True, N_LEAD),
        (7, 2, 30, True, N_LEAD),
        (7, 2, 0, False, N_LEAD),
        (5, 3, 0, False, N_LEAD),
        (80, 2, 30, True, 60),
    ],
    ids=["wide", "three", "padded", "unpadded", "few", "leading"],
)
def flow(request, monkeypatch):
    torch.manual_seed(0)
    d, k, pad, rotated, n_lead = request.param
    monkeypatch.setattr("flodr.model.N_LEAD", n_lead)
    kw = dict(dtype=torch.float64)
    X = torch.randn(300, d, **kw) @ torch.randn(d, d, **kw)

    def start(Z):
        return torch.linalg.qr(torch.randn(Z.shape[1], Z.shape[1], **kw))[0]

    axes = Axes(X, k, N_LEAD, pad=pad, start=start if rotated else None)
    f = Flow(axes, k, hid=16)
    f.gap.fill_(0.1)

    for layer in (f.enc_out, f.dec_mean, f.dec_cov):
        for p in layer.parameters():
            torch.nn.init.normal_(p, std=0.3)

    f.log_weights.fill_(-torch.inf)

    for s, w in MIX.items():
        f.log_weights[(f.log_scales - s).abs().argmin()] = np.log(w)

    return f.double().requires_grad_(False), X


def test_bijection(flow):
    f, X = flow
    x = f.axes.coords(X)
    z = f(x)
    assert z.shape == x.shape
    torch.testing.assert_close(f.inverse(z), x, atol=1e-9, rtol=1e-9)
    # the residual of another point still gives a point at the same position
    z = torch.cat([z[:, : f.k], z[:, f.k :].flip(0)], 1)
    torch.testing.assert_close(f(f.inverse(z)), z, atol=1e-9, rtol=1e-9)


def test_logdet(flow):
    f, X = flow
    x = f.axes.coords(X)[:5]
    J = torch.autograd.functional.jacobian(lambda v: f(v).sum(0), x)
    logdet = torch.linalg.slogdet(J.transpose(0, 1))[1]
    torch.testing.assert_close(logdet, f.to_map(x)[2])


def covariances(f, law):
    # of the residual's normal, as full matrices
    log_sd, M = f.covariance(law)
    M = torch.nn.functional.pad(M, (0, log_sd.shape[1] - f.n_lead))
    S = torch.diag_embed(torch.exp(log_sd))

    return S @ (torch.eye(log_sd.shape[1]) + M.mT @ M) @ S


def test_residual_law(flow):
    f, _ = flow
    y = torch.randn(3, f.k, dtype=torch.float64)
    r = torch.randn(3, f.d - f.k, dtype=torch.float64)
    law = f.decode(y)
    C = covariances(f, law)
    assert f.covariance(law)[1].shape == (3, RANK, f.n_lead)
    want = [
        sum(
            w * multivariate_normal(np.zeros(len(c)), np.exp(2 * s) * c).pdf(v)
            for s, w in MIX.items()
        )
        for v, c in zip(r.numpy(), C.numpy())
    ]
    np.testing.assert_allclose(f.residual_log_prob(law, r), np.log(want), rtol=1e-5)
    # the norm of the coordinates that are not modelled stands in for them
    tail = r[:, f.n_lead :].norm(dim=1, keepdim=True)
    short = torch.cat([r[:, : f.n_lead], tail], 1)
    torch.testing.assert_close(
        f.residual_log_prob(law, short), f.residual_log_prob(law, r)
    )

    # draws along a random direction have the quantiles of the mixture
    gen = torch.Generator().manual_seed(0)
    draws = f.sample_residual(y[:1].repeat(40_000, 1), gen)
    v = torch.randn(f.d - f.k, dtype=torch.float64)
    inside = (draws @ v).abs() < 0.674 * (v @ C[0] @ v).sqrt()
    want = sum(w * (2 * norm.cdf(0.674 * np.exp(-s)) - 1) for s, w in MIX.items())
    assert float(inside.double().mean()) == pytest.approx(want, abs=0.01)


def test_widened_network_is_the_same_map(flow):
    f, X = flow
    x = f.axes.coords(X).float()
    feats = f.float().features(x)
    wide = f.widened(40, feats, torch.arange(len(X)).roll(1))
    assert wide.enc_in.weight.shape[0] == 40
    torch.testing.assert_close(
        wide.offset(feats), f.offset(feats), atol=1e-5, rtol=1e-5
    )


def test_solve_residual(flow):
    # through a linear encoder the solution is the normal's conditional mean given the position,
    # of which c explains a tenth of a gap
    f, X = flow
    d, noise = f.d - f.k, (0.1 * f.gap) ** 2 * torch.eye(f.k)
    A = torch.randn(f.k, d, dtype=torch.float64)
    f.encode = lambda b: b @ A.T + 0.3
    y = torch.randn(6, f.k, dtype=torch.float64)
    law = f.decode(y)
    m, C = f.mean(law), covariances(f, law)
    zero = torch.zeros(6, d, dtype=torch.float64)

    for r0 in (zero, f.sample_residual(y, torch.Generator().manual_seed(0))):
        r = f.solve_residual(y, r0, tol=1e-12)
        assert r.isfinite().all()

        # with fewer coordinates than map dimensions no residual reaches the position
        if d >= f.k:
            miss = y - f.encode(m + r0)
            want = torch.linalg.solve(A @ C @ A.T + noise, miss) @ A
            want = r0 + (want[:, None] @ C)[:, 0]
            torch.testing.assert_close(r, want, rtol=1e-6, atol=1e-8)

    # through a curved one it is never less likely than the residual 0
    del f.encode

    def cost(r):
        miss = f.unbend(y - f.encode(r + m))

        return (miss**2).sum(1) + f.mahalanobis(law, r)[0]

    assert (cost(f.solve_residual(y, zero)) <= cost(zero)).all()

    # and through a rough one rounding does not decide where the steps end, so single precision
    # ends at the same points
    if d >= f.k:
        f.enc_in.weight *= 20
        y = f.encode(f.split(f.axes.coords(X))[0])
        zero = torch.zeros(len(X), d, dtype=torch.float64)
        r = f.solve_residual(y, zero)
        single = f.float().solve_residual(y.float(), zero.float())
        differ = (single - r).norm(dim=1) > 0.01 * r.norm(dim=1)
        assert differ.double().mean() < 0.05


def test_tiles():
    # four tiles that each add something else: all of it in the middle of one, half of both on a
    # cut, and no jump in between
    torch.manual_seed(0)
    kw = dict(dtype=torch.float64)
    X = torch.randn(400, 40, **kw)
    axes = Axes(X, 2, N_LEAD)
    f, x, add = Flow(axes, 2, hid=16).double(), axes.coords(X), 10.0 ** torch.arange(4)
    b = f.split(x)[0]
    y = f.encode(b)
    f.sides, f.cuts = torch.tensor([0, 1, 1]), torch.tensor([0, 0.5, -0.5], **kw)
    f.strip = torch.tensor(0.4, **kw)

    for v in add:
        tile = Flow(axes, 2, hid=16).double()
        torch.nn.init.constant_(tile.enc_out.bias, v)
        f.tiles.append(tile)

    w = f.shares(y)
    torch.testing.assert_close(w.sum(1), torch.ones(400, **kw))
    torch.testing.assert_close(f.encode(b) - y, (w @ add.to(w))[:, None].expand(-1, 2))
    at = [[-1, 0], [-1, 1], [1, -1], [1, 0], [0, 2], [-1, 0.6]]
    want = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    want += [[0, 0.5, 0, 0.5], [0.25, 0.75, 0, 0]]
    torch.testing.assert_close(
        f.shares(torch.tensor(at, **kw)), torch.tensor(want, **kw)
    )
    # and the network is as exact a bijection as before
    torch.testing.assert_close(f.inverse(f(x)), x)
