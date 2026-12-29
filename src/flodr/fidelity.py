import copy
import math
import warnings

import numpy as np
import torch
from scipy.stats import beta

from .conformal import _draws
from .model import BASE_WIDTH
from .train import fit_density


def _rank(below, ties, n, rng):
    return (below + rng.random(np.shape(below)) * (ties + 1.0)) / (n + 1.0)


def _interval(k, n, alpha):
    # Clopper-Pearson, for the share k / n
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0

    return float(lo), float(hi)


def _verdict(passed):
    return {True: "certified", False: "refused", None: "undecided"}[passed]


def band(u, margin=0.1, alpha=0.05):
    # an equivalence test, not a p-value: the KS distance from uniform and its DKW
    # band at level alpha against margin
    n = len(u)
    srt = np.sort(u)
    ks = float(
        max((np.arange(1, n + 1) / n - srt).max(), (srt - np.arange(n) / n).max())
    )
    eps = math.sqrt(math.log(2.0 / alpha) / (2.0 * n))
    passed = None

    if ks + eps <= margin:
        passed = True
    elif ks - eps > margin:
        passed = False

    return dict(
        ks=ks,
        band=eps,
        mean=float(np.mean(u)),
        passed=passed,
        certifies=_verdict(passed),
    )


def _refitted(est, X):
    # the model with its density fitted to the cells X alone
    est, axes = copy.copy(est), est.flow_.axes
    est.flow_ = flow = copy.deepcopy(est.flow_).float()
    # the axes stay in double precision
    flow.axes = axes
    torch.manual_seed(est._seed)
    x = axes.coords(torch.as_tensor(X, device=est._device)).float()
    fit_density(flow, x, est._cfg.score_iters, est._cfg.inverse_lr)
    flow.double()

    return est


@torch.no_grad()
def _fibre_ranks(est, X, n_draws, chunk=512):
    # y, log p(y) and the rank of log p(r | y) among n_draws draws from the same fibre
    flow, dev, out = est.flow_, est._device, []
    gen = torch.Generator(device=dev)
    gen.manual_seed(est._seed + 31)
    rng = np.random.default_rng(est._seed + 37)

    for i in range(0, len(X), chunk):
        x = torch.as_tensor(X[i : i + chunk], device=dev)
        y, own, lp_y, _ = flow.log_prob_parts(flow.axes.coords(x))
        drawn = _draws(flow, y, n_draws, gen)[1]
        below, ties = (drawn < own).sum(0), (drawn == own).sum(0)
        u = _rank(below.cpu().numpy(), ties.cpu().numpy(), n_draws, rng)
        out.append((y.cpu().numpy(), lp_y.cpu().numpy(), u))

    return tuple(np.concatenate(v) for v in zip(*out))


@torch.no_grad()
def _map_ranks(est, lp_cell, rng, n_draws=2**17):
    # ranks of log p(y) among draws of its normal base, weighted by the height of the map
    flow, dev = est.flow_, est._device
    gen = torch.Generator(device=dev)
    gen.manual_seed(est._seed + 43)
    v = torch.randn(n_draws, flow.k, dtype=torch.float64, device=dev, generator=gen)
    lp, w = [], []

    for y in (flow.map_mean + BASE_WIDTH * flow.map_sd * v).split(2**14):
        w.append(flow.map_height(y))
        lp.append(flow.map_log_prob(y, w[-1]))

    lp = torch.cat(lp).cpu().numpy()
    w = torch.softmax(torch.cat(w), 0).cpu().numpy()
    order = np.argsort(lp)
    cdf = np.concatenate([[0.0], np.cumsum(w[order])])
    lo = cdf[np.searchsorted(lp[order], lp_cell, side="left")]
    hi = cdf[np.searchsorted(lp[order], lp_cell, side="right")]

    return lo + rng.random(len(lp_cell)) * (hi - lo)


def coverage_certificate(est, X, n_draws, margin, alpha, n_bins, min_pts):
    # held-out cells ranked among exact draws of the fitted law: each cell's log p(r | y)
    # among draws from the fibre of its own position, and log p(y) among draws of the map
    # density. Both ranks are uniform when the law is right, so the certificate is an
    # equivalence band around the diagonal, not a p-value
    rng = np.random.default_rng(est._seed + 41)
    held_out = "new cells"

    if X is None:
        # a density refitted on half the cells, certified on the other half
        held_out = "density refitted on half the cells"
        perm = rng.permutation(len(est._X))
        fold_a, fold_b = perm[: len(perm) // 2], perm[len(perm) // 2 :]
        X, est = est._X[fold_b], _refitted(est, est._X[fold_a])

    Y, lp_cell, u = _fibre_ranks(est, X, n_draws)
    v = _map_ranks(est, lp_cell, rng)

    def ranked(r):
        inside = int((r >= 0.1).sum())

        return dict(
            ranks=r,
            cov90=inside / len(r),
            cov90_ci=_interval(inside, len(r), alpha),
            **band(r, margin, alpha),
        )

    # flags the map bins whose 90% fibre regions hold demonstrably fewer than 0.9 - margin
    # of the held-out cells
    lo_y, hi_y = est._layout_bounds()
    bix = np.clip(
        ((Y - lo_y) / (hi_y - lo_y + 1e-9) * n_bins).astype(int), 0, n_bins - 1
    )
    bin_id = bix[:, 0] * n_bins + bix[:, 1]
    regions = []

    for b in np.unique(bin_id):
        r = u[bin_id == b]

        if len(r) < min_pts:
            continue

        inside = int((r >= 0.1).sum())
        hi = _interval(inside, len(r), alpha)[1]
        regions.append(dict(bin=int(b), n=len(r), cov90=inside / len(r), cov90_hi=hi))

    fibre, dmap = ranked(u), ranked(v)
    both = (fibre["passed"], dmap["passed"])
    passed = False if False in both else (None if None in both else True)

    # the share of cells less likely than every draw, with its one-sided Clopper-Pearson
    # bound and the nominal 1 / (M + 1); reported, not part of the verdict
    def tail(r, m):
        n, k_out = len(r), int((r < 1.0 / (m + 1)).sum())
        hi = _interval(k_out, n, 2 * alpha)[1]

        return dict(share=k_out / n, upper=hi, nominal=1.0 / (m + 1), n=n)

    return dict(
        fibre=fibre,
        map=dmap,
        tail=dict(fibre=tail(u, n_draws), map=tail(v, 20_000)),
        regions=regions,
        flagged=[r["bin"] for r in regions if r["cov90_hi"] < 0.9 - margin],
        bin_id=bin_id,
        positions=Y,
        passed=passed,
        certifies=_verdict(passed),
        margin=margin,
        n_cells=len(u),
        n_draws=n_draws,
        held_out=held_out,
    )


def energy_ranks(own, draws, rng, scores=False):
    # the cell's rank among the M + 1 mean distances is uniform when the law is right,
    # near 0 when the draws are too wide, near 1 when too narrow
    M = draws.shape[1]
    rs = torch.cdist(draws, draws).sum(2)
    dpd = torch.cdist(own[:, None], draws)
    rho_own = dpd.sum(2) / M
    rho_draw = (rs[:, None, :] + dpd) / M
    below = (rho_draw < rho_own[..., None]).sum(2).float()
    ties = (rho_draw == rho_own[..., None]).sum(2).float()
    u = _rank(below.cpu().numpy(), ties.cpu().numpy(), M, rng)[:, 0]

    if not scores:
        return u

    # energy score E|X - x| - E|X - X'| / 2, lower is better
    es = rho_own[:, 0] - rs.sum(1) / (2 * M * (M - 1))

    return u, es.cpu().numpy()


@torch.no_grad()
def nearest_distance(Q, ref, chunk=None):
    chunk = chunk or max(64, (1 << 25) // max(len(ref), 1))

    return torch.cat(
        [
            torch.cdist(Q[i : i + chunk], ref).min(1).values
            for i in range(0, len(Q), chunk)
        ]
    )


@torch.no_grad()
def energy_certificate(
    est, X, n_draws=199, margin=0.1, alpha=0.05, precision_margin=0.02
):
    flow, dev = est.flow_, est._device
    gen = torch.Generator(device=dev)
    gen.manual_seed(est._seed + 53)
    rng = np.random.default_rng(est._seed + 59)
    ref = torch.as_tensor(est._X, device=dev)
    chunk = max(8, (1 << 22) // (n_draws * max(flow.d, 64)))
    u, pos, d_draw = [], [], []

    for i in range(0, len(X), chunk):
        x = torch.as_tensor(X[i : i + chunk], device=dev)
        y = flow.log_prob_parts(flow.axes.coords(x))[0]
        D = flow.axes.raw(_draws(flow, y, n_draws, gen)[0]).float()
        u.append(energy_ranks(x, D.view(n_draws, len(x), -1).transpose(0, 1), rng))
        pos.append(y.cpu().numpy())
        d_draw.append(nearest_distance(D, ref).cpu().numpy())

    u, pos, d_draw = (np.concatenate(v) for v in (u, pos, d_draw))

    # rank tests barely see a minority of wild draws, hence the precision test
    d_cell = nearest_distance(torch.as_tensor(X, device=dev), ref).cpu().numpy()
    q99 = float(np.quantile(d_cell, 0.99))
    wild = float((d_draw > q99).mean())
    limit = 0.01 + precision_margin
    prec_ok = wild <= limit

    # one-sided Clopper-Pearson upper bound, reported without a verdict
    n = len(u)
    exc = int((u > 0.95).sum())
    e = band(u, margin, alpha)
    passed = e["passed"] if prec_ok else False

    return dict(
        energy=dict(ranks=u, **e),
        precision=dict(
            wild=wild,
            limit=limit,
            q99=q99,
            draw_median=float(np.median(d_draw)),
            cell_median=float(np.median(d_cell)),
            passed=bool(prec_ok),
        ),
        exceedance=dict(
            share=exc / n, upper=_interval(exc, n, 2 * alpha)[1], alpha=alpha
        ),
        positions=pos,
        passed=passed,
        certifies=_verdict(passed),
        margin=margin,
        n_cells=n,
        n_draws=n_draws,
    )


def _jvp(fn, z, e):
    # jvp works under no_grad; torch loads its jvp decompositions on first use through
    # the deprecated torch.jit.script
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="`torch.jit.script`", category=DeprecationWarning
        )

        return torch.func.jvp(fn, (z,), (e,))[1]


@torch.no_grad()
def faithful_scale(est, X, h, n_steps, threshold, chunk=512):
    # rho(h) = ||F^-1(F(x) + J e) - (x + e)|| / ||e|| in input units, for steps e drawn h
    # times as wide as the residual's law at the cell, median over n_steps, without c, which
    # only carries the last digits of a position; J e by forward-mode AD, so no d x d Jacobian
    flow, dev, k = est.flow_, est._device, est.flow_.k
    hs = np.asarray(h, np.float64)
    gen = torch.Generator(device=dev)
    gen.manual_seed(est._seed + 61)
    rho, pos = np.empty((len(X), len(hs))), np.empty((len(X), k))

    def size(v):
        return flow.axes.units(v[:, : flow.d - k]).norm(dim=1)

    for i in range(0, len(X), chunk):
        x = flow.axes.coords(torch.as_tensor(X[i : i + chunk], device=dev))
        z = flow(x)
        y = z[:, :k]
        pos[i : i + chunk] = y.cpu().numpy()
        r = np.empty((n_steps, len(x), len(hs)))

        for t in range(n_steps):
            for j, hj in enumerate(hs):
                e = torch.nn.functional.pad(flow.sample_residual(y, gen), (0, k))
                e = hj * e
                back = flow.inverse(z + _jvp(flow, x, e))
                r[t, :, j] = (size(back - x - e) / size(e)).cpu().numpy()

        rho[i : i + chunk] = np.median(r, 0)

    ok = rho <= threshold
    hstar = np.where(ok, hs[None], 0.0).max(1)

    return dict(
        h=hs,
        rho=rho,
        hstar=hstar,
        rho_median=np.median(rho, 0),
        hstar_median=float(np.median(hstar)),
        faithful=ok.mean(0),
        positions=pos,
        threshold=threshold,
        n_steps=n_steps,
        n_cells=len(X),
    )
