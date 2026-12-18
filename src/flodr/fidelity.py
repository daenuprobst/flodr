import copy
import math
import warnings

import numpy as np
import torch
from scipy.stats import beta

from .conformal import _sample_r


def _dev(est):
    return next(est.flow_.parameters()).device


def _raw_affine(est):
    # _to_raw is affine, z A + b; padding columns get zero rows, as _to_raw drops them
    d = est.flow_.d
    b = est._to_raw(np.zeros((1, d), np.float32))[0].astype(np.float64)
    A = est._to_raw(np.eye(d, dtype=np.float32)).astype(np.float64) - b

    return A, b


def _raw_map(est, dev):
    A, b = _raw_affine(est)
    A = torch.as_tensor(A, dtype=torch.float32, device=dev)
    b = torch.as_tensor(b, dtype=torch.float32, device=dev)

    return lambda z: z @ A + b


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


def _split_tail(est, rng):
    # a tail refitted on half the cells, and the other half to certify it on
    perm = rng.permutation(len(est._coords))
    fold_a, fold_b = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    flow = copy.deepcopy(est.flow_)
    flow._density_args = None
    flow.tail, flow._cond = torch.nn.ModuleList(), None
    flow.fit_cond_tail_cv(
        est._coords[fold_a],
        seed=est._seed,
        noise_sd=est._density_sd(),
        **getattr(flow, "_tail_kw", {}),
    )

    return flow, est._coords[fold_b]


@torch.no_grad()
def _map_ranks(est, cond, lp_cell, rng, n_draws=20_000):
    # ranks of log p(y) among draws of the map density
    kw = dict(device=cond.ymu.device, generator=torch.Generator(cond.ymu.device))
    kw["generator"].manual_seed(est._seed + 43)
    w = torch.softmax(cond.ylogw, 0)
    comp = torch.multinomial(w, n_draws, replacement=True, generator=kw["generator"])
    y = cond.ymu[comp] + torch.exp(0.5 * cond.ylogvar[comp]) * torch.randn(
        (n_draws, cond.ymu.shape[1]), **kw
    )
    lp = np.sort(cond.y_log_prob(y).cpu().numpy())
    below = np.searchsorted(lp, lp_cell, side="left")
    ties = np.searchsorted(lp, lp_cell, side="right") - below

    return _rank(below, ties, n_draws, rng)


def coverage_certificate(est, X, n_draws, margin, alpha, n_bins, min_pts):
    # held-out cells ranked among exact draws of the fitted law: each cell's log p(r | y)
    # among draws from the fibre of its own position, and log p(y) among draws of the map
    # density. Both ranks are uniform when the law is right, so the certificate is an
    # equivalence band around the diagonal, not a p-value
    rng = np.random.default_rng(est._seed + 41)
    held_out = "new cells"

    if X is None:
        held_out = "tail refitted on half the cells"
        flow, xc = _split_tail(est, rng)
    else:
        flow, xc = est.flow_, est._to_coords(X)

    xc = est._noised(np.asarray(xc, np.float32))

    with torch.no_grad():
        y = flow.forward_main(torch.as_tensor(xc, device=_dev(est)))[:, : flow.k]
        lp_cell = flow.cond.y_log_prob(y).cpu().numpy()

    Y = y.cpu().numpy()
    u = flow.fibre_ranks(xc, n_draws=n_draws, seed=est._seed)
    v = _map_ranks(est, flow.cond, lp_cell, rng)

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
def _draws(flow, y, n_draws, gen, raw):
    n = len(y)
    yb = y.repeat(n_draws, 1)
    z = flow.inverse(torch.cat([yb, _sample_r(flow.cond, yb, gen)], 1))

    return raw(z).view(n_draws, n, -1).transpose(0, 1)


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
    flow, dev, k = est.flow_, _dev(est), est.flow_.k
    raw = _raw_map(est, dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(est._seed + 53)
    rng = np.random.default_rng(est._seed + 59)
    clean = np.ascontiguousarray(est._to_coords(X), np.float32)

    # held-out cells carry one draw of the density's input noise and are ranked among
    # draws at their own noised position
    xc = np.ascontiguousarray(est._noised(clean), np.float32)
    chunk = max(8, (1 << 22) // (n_draws * max(flow.d, 64)))
    u, pos = [], []

    for i in range(0, len(xc), chunk):
        x = torch.as_tensor(xc[i : i + chunk], device=dev)
        y = flow.forward_main(x)[:, :k]
        u.append(energy_ranks(raw(x), _draws(flow, y, n_draws, gen, raw), rng))
        pos.append(y.cpu().numpy())

    u, pos = np.concatenate(u), np.concatenate(pos)

    # rank tests barely see a minority of wild draws, hence the precision test; it
    # uses noised cells, as clean ones sit nearer the data than the law of the draws
    ref = torch.as_tensor(np.asarray(est._X, np.float32), device=dev)
    xt, ct = (torch.as_tensor(a, device=dev) for a in (xc, clean))
    # the noise in input units, exactly 0 without it
    shift = raw(xt) - raw(ct)
    d_cell = nearest_distance(torch.as_tensor(X, device=dev) + shift, ref).cpu().numpy()
    d_draw = []

    for i in range(0, len(xc), 64):
        y = flow.forward_main(torch.as_tensor(xc[i : i + 64], device=dev))[:, :k]
        D = _draws(flow, y, n_draws, gen, raw)
        d_draw.append(nearest_distance(D.reshape(-1, D.shape[-1]), ref).cpu().numpy())

    d_draw = np.concatenate(d_draw)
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
def faithful_scale(est, Z, sd, h, n_steps, threshold, seed, chunk=None):
    # rho(h) = ||F^-1(F(z) + J e) - (z + e)|| / ||e|| for steps e ~ N(0, h^2 S),
    # median over n_steps; J e by forward-mode AD, so no d x d Jacobian
    flow, dev, k = est.flow_, _dev(est), est.flow_.k
    hs = np.asarray(h, np.float64)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    chunk = chunk or max(256, (1 << 21) // flow.d)
    rho = np.empty((len(Z), len(hs)))
    pos = np.empty((len(Z), k), np.float32)

    for i in range(0, len(Z), chunk):
        z = torch.as_tensor(np.asarray(Z[i : i + chunk], np.float32), device=dev)
        T = flow.forward_main(z)
        pos[i : i + chunk] = T[:, :k].cpu().numpy()

        for j, hj in enumerate(hs):
            r = []

            for _ in range(n_steps):
                e = float(hj) * sd * torch.randn(z.shape, device=dev, generator=gen)
                t = _jvp(flow.forward_main, z, e)
                x = flow.inverse_main(T + t)
                r.append(((x - z - e).norm(dim=1) / e.norm(dim=1)).cpu().numpy())

            rho[i : i + chunk, j] = np.median(np.stack(r), 0)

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
        n_cells=len(Z),
    )
