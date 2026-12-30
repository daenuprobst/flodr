from itertools import combinations, cycle, permutations
from textwrap import fill
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.linalg import qr
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist, squareform
from scipy.special import logsumexp
from scipy.stats import chi2

# ground and columns from low to high; new is for new rows, a colour per group
WHITE = dict(
    page="#ffffff",
    ink="#000000",
    point="#7d86e0",
    ground=["#8f97ea", "#2b2f8f"],
    column=["#e2e5f8", "#8f98e8", "#4a4cc0", "#1d1470"],
    new=["#b5005a", "#6a1fb0", "#a86a00"],
)
DARK = dict(
    page="#0c0a1d",
    ink="#ffeaff",
    point="#5157c9",
    ground=["#2a2f9e", "#5b7bff"],
    column=["#191745", "#2f3fc0", "#7482ff", "#d3d8ff"],
    new=["#fb54a5", "#8f7bff", "#c98500"],
)
# rows the cut and the ground are made from, bins along the cut, log10 of 1 in 20, heights
# of the ground, of the ground of new rows and of the sky in mm
MAX_ROWS, BINS, LINE, GROUND, NEW, SKY = 20_000, 400, np.log10(0.05), 13, 8, 16


def _misfit(model, X):
    # where rows land, and the squared length of their residuals under the normal law there
    flow = model.flow_

    def f(x):
        b, y, _ = flow.to_map(flow.axes.coords(x))
        law = flow.decode(y)
        q = flow.mahalanobis(law, b - flow.mean(law))[0]

        return torch.cat([y, q[:, None]], 1)

    out = model._run(f, model._check_rows(X))

    return out[:, : flow.k], out[:, -1]


def _log_rarity(flow, q):
    # log10 of the share of residuals at one position that are longer than the root of q
    log_w, log_s = (
        v.double().cpu().numpy() for v in (flow.log_weights, flow.log_scales)
    )
    tail = chi2.logsf(q[:, None] * np.exp(-2 * log_s), flow.d - flow.k)

    return logsumexp(log_w + tail, axis=1) / np.log(10)


def _hills(model, Y, tree):
    # every row climbs to the densest of its nearest rows until none is denser
    flow = model.flow_

    with torch.no_grad():
        y = torch.as_tensor(Y, device=model._device)
        lp = flow.map_log_prob(y, flow.map_height(y)).cpu().numpy()

    near = tree.query(Y, max(10, len(Y) // 30))[1]
    top = near[np.arange(len(Y)), lp[near].argmax(1)]

    while (top != top[top]).any():
        top = top[top]

    return top


def _walk(Y, groups):
    # the rows of a short walk over the middles of all groups with a hundredth of the rows,
    # from the outskirts of the first to those of the last, where the middles are on it, and
    # their groups. It depends on distances only, so a turned or mirrored map has the same
    tri = Delaunay(Y).simplices
    edges = np.concatenate([tri[:, :2], tri[:, 1:], tri[:, ::2]])
    i, j = np.unique(np.sort(edges, 1), axis=0).T
    # squared, many short steps are cheaper than a long one, so the walk stays where rows are
    # and crosses a gap where it is narrowest
    G = coo_matrix((((Y[i] - Y[j]) ** 2).sum(1), (i, j)), shape=(len(Y),) * 2).tocsr()
    names, count = np.unique(groups, return_counts=True)
    names = names[count >= max(10, len(Y) / 100)]
    m = len(names)

    if m < 2:
        raise ValueError("the cut needs two groups with a hundredth of the rows each")

    rows, rng = [np.flatnonzero(groups == c) for c in names], np.random.default_rng(0)
    mid = [r[cdist(Y[r], Y[rng.permutation(r)[:1000]]).sum(1).argmin()] for r in rows]
    cost, prev = dijkstra(G, directed=False, indices=mid, return_predecessors=True)

    def leg(a, row):
        path = [row]

        while path[-1] != mid[a]:
            path.append(prev[a, path[-1]])

        return path[::-1]

    legs = {(a, b): leg(a, mid[b]) for a, b in permutations(range(m), 2)}
    D = np.zeros((m, m))

    for ab, path in legs.items():
        D[ab] = np.linalg.norm(np.diff(Y[path], axis=0), axis=1).sum()

    D = (D + D.T) / 2
    d = squareform(D, checks=False)
    order = leaves_list(optimal_leaf_ordering(linkage(d, "average"), d))

    def length(o):
        return D[o[:-1], o[1:]].sum()

    # then 2-opt
    for _ in range(9):
        for a, b in combinations(range(m + 1), 2):
            new = np.r_[order[:a], order[a:b][::-1], order[b:]]
            order = new if length(new) < length(order) * (1 - 1e-9) else order

    # A is at the larger of the two end groups
    if len(rows[order[0]]) < len(rows[order[-1]]):
        order = order[::-1]

    def outskirts(a, b):
        # of group a, away from group b
        far = np.linalg.norm(Y[rows[a]] - Y[mid[a]], axis=1)
        r = rows[a][far < 2 * np.median(far)]

        return r[np.argsort(cost[b][r])[int(0.95 * len(r))]]

    walk = leg(order[0], outskirts(order[0], order[1]))[::-1]
    at = [len(walk) - 1]

    for a, b in zip(order[:-1], order[1:]):
        walk += legs[a, b][1:]
        at.append(len(walk) - 1)

    walk += leg(order[-1], outskirts(order[-1], order[-2]))[1:]

    return np.array(walk), np.array(at), names[order]


def _cut(Y, R, groups, tree, gap):
    # the walk as a smooth line in steps of one gap, the position of each step on an axis in
    # the units of the columns R, and whether rows live there
    walk, at, names = _walk(Y, groups)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y[walk], axis=0), axis=1))]
    steps = np.arange(0, d[-1] + gap, gap)
    P = np.stack([np.interp(steps, d, v) for v in Y[walk].T], 1)
    P, at = gaussian_filter1d(P, 3, axis=0, mode="nearest"), np.searchsorted(
        steps, d[at]
    )

    # empty where the third nearest row is three times as far as is usual in the sparser of
    # the two groups on either side; stretches under 5 steps do not count
    third = tree.query(Y, 4)[0][:, -1]
    usual = np.array([np.median(third[groups == c]) for c in names])
    leg = np.searchsorted(at, np.arange(len(P)), side="right")
    before, after = np.maximum(leg - 1, 0), np.minimum(leg, len(at) - 1)
    lived = tree.query(P, 3)[0][:, -1] < 3 * np.maximum(usual[before], usual[after])
    lived = np.pad(lived, 9, mode="edge")
    lived = binary_opening(binary_closing(lived, np.ones(5)), np.ones(5))[9:-9]

    # between middles and shores the axis is as long as the rows there are apart, by the
    # means of 15 of them less what chance adds
    shore = np.flatnonzero(lived[1:] != lived[:-1])
    knots = np.unique(np.r_[0, at, shore + ~lived[shore], len(P) - 1])
    near = R[tree.query(P[knots], 15)[1]]
    mean, noise = near.mean(1), near.var(1, ddof=1).sum(1) / 15
    d2 = ((mean[1:] - mean[:-1]) ** 2).sum(1) - noise[1:] - noise[:-1]
    s = np.r_[0, np.cumsum(np.sqrt(np.maximum(d2, 1e-6)))]

    return P, np.interp(np.arange(len(P)), knots, s), lived, names


def _placed(model, held, new, colours):
    # where the rows of held and of each group of new land, and which are rarer than 1 in 20
    # there. Every second row of held sets the scale of the law, the others are counted
    flow, scale, out = model.flow_, 1.0, []
    grid = np.linspace(-20, 40, 2001)

    def named(X, what):
        return [] if X is None else [*(X if isinstance(X, dict) else {what: X}).items()]

    groups = [(*g, colours["ink"], False) for g in named(held, "kept-out rows")[:1]]
    groups += [
        (*g, c, True) for g, c in zip(named(new, "new rows"), cycle(colours["new"]))
    ]

    for what, X, colour, fresh in groups:
        Y, q = _misfit(model, X)
        land = Y
        X = np.asarray(X)

        if not fresh:
            nominal = np.interp(-LINE, -_log_rarity(flow, np.exp(grid)), grid)
            scale = np.quantile(q[::2], 0.95) / np.exp(nominal)
            Y, q, X = Y[1::2], q[1::2], X[1::2]

        p = _log_rarity(flow, q / scale)
        rare = p < LINE
        out.append(
            SimpleNamespace(
                what=what,
                colour=colour,
                fresh=fresh,
                land=land,
                n=len(p),
                Y=Y[rare],
                p=p[rare],
                X=X[rare],
            )
        )

    return out


class _Page:
    # a canvas in mm on which texts keep clear of each other
    def __init__(self, width, colours):
        self.width, self.colours, self.taken = width, colours, []
        self.big = width >= 120
        size, self.row = (6.5, 3.1) if self.big else (5.5, 2.7)
        family = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
        self.font = {
            w: FontProperties(
                fname=findfont(FontProperties(family=family, weight=w)), size=size
            )
            for w in ("normal", "bold")
        }

    def open(self, height):
        size, self.height = (self.width / 25.4, height / 25.4), height
        self.fig = plt.figure(figsize=size, facecolor=self.colours["page"])
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def extent(self, text, weight="normal"):
        path = TextPath((0, 0), text, prop=self.font[weight])

        return path.get_extents().size / 72 * 25.4

    def length(self, text, weight="normal"):
        return max(self.extent(v, weight)[0] for v in text.split("\n"))

    def write(self, text, x, y, side=0, weight="normal", **kw):
        # text that ends at x (side -1), is centred there (0) or starts there (1), at the
        # first of the given places where it covers no other and stays on the page
        lines, row, wide = text.split("\n"), self.row, self.length(text, weight)
        half = np.array([wide + 0.6, (len(lines) - 0.1) * row]) / 2
        places = np.broadcast_arrays(np.ravel(x) + side * wide / 2, np.ravel(y))
        page = np.array([self.width, self.height])

        for c in np.stack(places, 1):
            covers = any((np.abs(c - q) < half + r).all() for q, r in self.taken)

            if covers or (c < half).any() or (c + half > page).any():
                continue

            self.taken.append((c, half))
            kw.update(color=self.colours["ink"], zorder=9, va="baseline")
            kw.update(ha=("center", "left", "right")[side])

            for i, v in enumerate(lines):
                up = ((len(lines) - 1) / 2 - i) * 0.9 * row - self.extent("1")[1] / 2
                x = c[0] - side * wide / 2
                self.ax.text(x, c[1] + up, v, fontproperties=self.font[weight], **kw)

            return c

    def image(self, img, box, colours, **kw):
        cmap = LinearSegmentedColormap.from_list("", colours)

        return self.ax.imshow(img, extent=box, aspect="auto", cmap=cmap, **kw)

    def odd(self, x, y, g, **kw):
        # filled for new rows, hollow for kept-out ones
        page = self.colours["page"]
        look = dict(s=3.5, fc=page, ec=g.colour, lw=0.5)

        if g.fresh:
            look = dict(s=4.5, fc=g.colour, ec=page, lw=0.3)

        self.ax.scatter(x, y, **look, **kw)


def _tick(top, n):
    return MaxNLocator(n, steps=(1, 2, 5, 10)).tick_values(0, top)[1]


def _draw_map(page, window, Y, P, s, marks, groups):
    # the cut on the map, with its marks where they hide the least
    ax, ink, bg = page.ax, page.colours["ink"], page.colours["page"]
    low, high = np.percentile(Y, (0.5, 99.5), axis=0)
    zoom = ((window[1] - window[0]) / (high - low)).min() * 0.94

    def placed(v):
        return (v - (low + high) / 2) * zoom + window.mean(0)

    def seen(v):
        v = placed(v)

        return v[((v > window[0]) & (v < window[1])).all(1)]

    points, line, odd = seen(Y), placed(P), [seen(g.Y) for g in groups]
    kw = dict(s=np.clip(5000 / len(Y), 0.15, 1.3), lw=0, rasterized=True)
    ax.scatter(*points.T, c=page.colours["point"], **kw)
    ax.plot(*line.T, color=ink, lw=0.8, solid_capstyle="round", zorder=4)

    for v, g in zip(odd, groups):
        page.odd(*v.T, g, zorder=6 + g.fresh)

        if g.fresh:
            ax.scatter(*seen(g.land).T, c=g.colour, **kw)

    layers = [(1 / len(points), points), (0.1, line), *((1, v) for v in odd)]
    angle = np.arange(12) * np.pi / 6
    ring = np.stack([np.cos(angle), np.sin(angle)], 1)

    def beside(c, text, weight="normal"):
        half = np.array([page.length(text, weight) / 2 + 1.2, page.row / 2 + 0.8])
        spots = c + half * np.concatenate([ring, 1.6 * ring])
        hides = np.array(
            [
                sum(w * (np.abs(v - q) < half).all(1).sum() for w, v in layers)
                for q in spots
            ]
        )
        best = np.argsort(hides + np.repeat([0, 1], 12), kind="stable")
        glow = [withStroke(linewidth=1.2, foreground=bg)]
        page.write(text, *spots[best].T, weight=weight, path_effects=glow)

    beside(line[0], "A", "bold")
    beside(line[-1], "A′", "bold")

    for v in marks[1:]:
        c = np.array([np.interp(v, s, q) for q in line.T])
        ax.scatter(*c, s=5, fc=bg, ec=ink, lw=0.6, zorder=8)
        beside(c, f"{v:g}")


def landscape(
    model,
    X,
    new=None,
    held=None,
    names=None,
    groups=None,
    *,
    width=180,
    dark=False,
):
    # a cut through the map over the middles of all groups. X: what to show, a row per fitted
    # row, a table or images as (rows, height, width). new, held: rows as the model takes
    # them, or {"what they are": rows}, for new one or more groups; held set the line that 1
    # in 20 crosses by chance, without them it is the model's own. names: of the columns, or
    # {unit: names}. groups: a label per fitted row, None for the hills of the density
    flow, Y_all = model.flow_, np.asarray(model.embedding_, float)
    page = _Page(width, DARK if dark else WHITE)
    ink, row = page.colours["ink"], page.row
    unit = ""

    if isinstance(names, dict):
        unit, names = next(iter(names.items()))
    elif names is None:
        names = getattr(X, "columns", None)

    X = np.asarray(X)
    pictures, shape = X.ndim == 3, X.shape[1:]
    some = np.sort(np.random.default_rng(0).permutation(len(Y_all))[:MAX_ROWS])
    Y, R = Y_all[some], X[some].reshape(len(some), -1).astype(float)
    tree = cKDTree(Y)

    if groups is None:
        g = _hills(model, Y, tree)
    else:
        g = np.asarray(groups)[some].astype(str)

    P, s, lived, kinds = _cut(Y, R, g, tree, float(flow.gap))
    placed, end = _placed(model, held, new, page.colours), s[-1]
    way, on = cKDTree(P[lived]), np.isin(g, kinds)

    # every row of the groups on the cut stands at the point of it that is nearest
    def stands(Y):
        at = s[lived][way.query(Y)[1]]
        i = np.minimum(at / end * BINS, BINS - 1).astype(int)
        shape = (BINS, len(Y))

        return at, coo_matrix((np.ones(len(Y)), (i, np.arange(len(Y)))), shape).tocsr()

    def blur(v):
        return gaussian_filter1d(v, BINS / 90, axis=0, mode="constant")

    # so does a new row whose nearest fitted row is of one of these groups
    for v in placed:
        near = v.land[on[tree.query(v.land)[1]]]
        v.many = blur(stands(near)[1] @ np.ones(len(near))) / len(v.land)

    Y, R, g = Y[on], R[on], g[on]
    stand, bins = stands(Y)

    def smooth(v):
        return blur(bins @ v)

    x, many = (np.arange(BINS) + 0.5) * end / BINS, smooth(np.ones(len(Y)))
    here = (np.interp(x, s, lived.astype(float)) > 0.5) & (many > 0.05)

    # the columns that change most along the cut for their spread at one place, each for what
    # the ones before it leave unexplained, so of near-twins one is shown
    labels, spans, head, right = [], [], "", 3

    if not pictures:
        A = smooth(R)[here] / many[here][:, None]
        var = (smooth(R**2)[here] / many[here][:, None] - A**2).mean(0)
        spread = np.sqrt(np.maximum(var, 0.04 * R.var(0) + 1e-12))
        keep = qr((A - A.mean(0)) / spread, mode="r", pivoting=True)[1]
        keep = keep[: 12 if page.big else 9]
        keep = keep[np.argsort(A[:, keep].argmax(0))]
        A = A[:, keep]
        lo, hi, head = A.min(0), A.max(0), fill(f"mean {unit}", 10)
        labels = [str(names[c]) if names is not None else f"column {c}" for c in keep]
        digits = 1 - np.floor(np.log10(hi - lo + 1e-12))
        digits = np.clip(digits, 0, 3).astype(int)
        spans = [f"{a:.{e}f}–{b:.{e}f}" for a, b, e in zip(lo, hi, digits)]
        right = max(map(page.length, [*spans, head])) + 2

    # the map stands beside the cut, or above it on a narrow page
    low, high = np.percentile(Y_all, (0.5, 99.5), axis=0)
    ratio = (high - low)[1] / (high - low)[0]
    left, over = (
        (0.36 * width, 0) if page.big else (0, width * np.clip(ratio, 0.45, 0.6))
    )
    fresh = [v for v in placed if v.fresh]
    sides = [f"{fill(v.what, 14)}\n{len(v.land):,} rows" for v in fresh]
    x0 = left + max(map(page.length, [*labels, *sides, "1 in 1000", "as rare as"])) + 2
    wide = width - x0 - right
    tall = wide / round(wide / 5.6) if pictures else row
    rows = 3 if pictures else len(labels)
    soil = 3.2 * row + rows * tall + len(fresh) * (NEW + 1.5)
    sky = soil + GROUND + 3.4 * row
    air = SKY + tall
    H = sky + over

    if placed:
        H += air + 2 + len(placed) * row

    page.open(H)
    ax, marks = page.ax, np.arange(0, end, _tick(end, 8))
    window = [[1, 2], [left - 2, H - 2]]

    if over:
        window = [[1, H - over + 2], [width - 1, H - 1]]

    _draw_map(page, np.array(window), Y_all, P, s, marks, placed)

    def to_page(v):
        return x0 + np.asarray(v) / end * wide

    # the ground, with the names of the groups that fit under the sky, the largest first
    top = np.where(here, many, 0) / many[here].max() * GROUND
    box = (x0, x0 + wide, soil, soil + GROUND)
    ramp = np.linspace(0, 1, 64)[:, None]
    im = page.image(ramp, box, page.colours["ground"], origin="lower")
    area = ax.fill_between(to_page(x), soil, soil + top, where=here, fc="none", lw=0)
    im.set_clip_path(Path.make_compound_path(*area.get_paths()), ax.transData)
    edge = np.where(here, soil + top, np.nan)
    ax.plot(to_page(x), edge, color=page.colours["ground"][1], lw=0.6)

    for c in sorted(kinds, key=lambda c: -(g == c).sum()) if groups is not None else ():
        text = fill(c, 10, break_long_words=False)
        half, lines = page.length(text) / 2, text.count("\n") + 1
        at = to_page(np.median(stand[g == c]))
        at = np.clip(at, x0 + half, x0 + wide - half)
        base = soil + top[np.abs(to_page(x) - at) < half + 0.5].max()
        base += (lines + 0.3) * row / 2
        spot = page.write(
            text, at, np.arange(base, sky - (lines + 0.8) * row / 2, 0.25 * row)
        )

        if spot is not None and spot[1] > base + 0.6 * row:
            foot = soil + np.interp(at, to_page(x), top) + 0.4
            ax.plot([at] * 2, [foot, spot[1] - lines * row / 2], color=ink, lw=0.3)

    most = many[here].max() * BINS / end * len(Y_all) / len(some)
    tick = _tick(most, 3)
    c = soil + GROUND * tick / most
    text = f"{tick:,g} rows\nper unit"

    if (
        page.write(text, x0 - 1.4, c + row * np.array([0, 0.5, -0.5, 1, -1]), -1)
        is not None
    ):
        ax.plot([x0 - 0.9, x0 - 0.2], [c, c], color=ink, lw=0.5)

    if pictures:
        n = round(wide / tall)

        for c in range(n):
            r = np.flatnonzero((stand * n / end).astype(int) == c)

            if len(r) < 3 or here[(x * n / end).astype(int) == c].mean() <= 0.5:
                continue

            # the row most like the mean of its place, and two that are less so
            r = r[((R[r] - R[r].mean(0)) ** 2).sum(1).argsort()]

            for q, i in enumerate(r[[0, len(r) // 3, 2 * len(r) // 3]]):
                y = soil - q * tall - 0.6
                box = (x0 + c * tall, x0 + (c + 1) * tall, y - tall, y)
                kw = dict(vmin=R.min(), vmax=R.max())
                page.image(R[i].reshape(shape), box, [page.colours["page"], ink], **kw)

        page.write("typical", x0 - 1, soil - 0.6 - tall / 2, -1)
        page.write("less so", x0 - 1, soil - 0.6 - tall * 5 / 2, -1)
    else:
        for q in range(rows):
            y, strip = soil - (q + 0.5) * row, np.full((1, BINS), np.nan)
            strip[0, here] = (A[:, q] - lo[q]) / max(hi[q] - lo[q], 1e-12)
            box = (x0, x0 + wide, y - row / 2 + 0.15, y + row / 2 - 0.25)
            kw = dict(interpolation="none", vmin=0, vmax=1)
            page.image(strip, box, page.colours["column"], **kw)
            page.write(labels[q], x0 - 1, y, -1)
            page.write(spans[q], x0 + wide + 1, y, 1)

        page.write(head, x0 + wide + 1, soil + (head.count("\n") + 1) * row / 2, 1)

    for a, b in np.flatnonzero(np.diff(np.r_[1, here, 1])).reshape(-1, 2) / BINS * wide:
        if b - a > page.length("empty") + 2:
            page.write("empty", x0 + (a + b) / 2, soil - rows * tall / 2)

    # the ground of each group of new rows, with the outline of the kept-out ones
    foot = soil - rows * tall - (0.8 if pictures else 0.2)
    kept = [v.many for v in placed if not v.fresh]

    for v, side in zip(fresh, sides):
        foot -= NEW + 1.5
        high = NEW / max(1e-12, *(q[here].max() for q in (v.many, *kept)))
        up = foot + np.where(here, v.many, np.nan) * high
        ax.fill_between(to_page(x), foot, up, fc=v.colour, lw=0)

        for q in kept:
            up = foot + np.where(here, q, np.nan) * high
            ax.plot(to_page(x), up, color=ink, lw=0.5)

        ax.plot([x0, x0 + wide], [foot] * 2, color=ink, lw=0.5)
        page.write(side, x0 - 1, foot + NEW / 2, -1)

    # the axis
    base, text = (
        foot - 0.9 - 1.6 * row,
        f"distance in {unit or 'the data'} along the way",
    )
    page.write("A", x0, base, 1, "bold")
    page.write("A′", x0 + wide, base, -1, "bold")
    more = f"{text}; {(~on).sum():,} rows of small groups left out"

    if on.all() or page.write(more, x0 + wide / 2, base) is None:
        page.write(text, x0 + wide / 2, base)

    for v in marks:
        ax.plot([to_page(v)] * 2, [foot, foot - 0.7], color=ink, lw=0.5)
        page.write(f"{v:g}", to_page(v), foot - 0.9 - row / 2)

    if placed:
        _draw_sky(page, placed, P, to_page(s), x0, wide, sky, tall, shape)

    ax.set(xlim=(0, width), ylim=(0, H))
    ax.set_axis_off()

    return page.fig


def _draw_sky(page, groups, P, at, x0, wide, sky, tall, shape):
    # from the line of 1 in 20 up to the rarest rows, with a triangle for those beyond
    ax, row = page.ax, page.row
    ink, point = page.colours["ink"], page.colours["point"]
    tops = [np.quantile(-g.p, 0.98, method="higher") for g in groups if len(g.p)]
    ceiling = max([2.2, *tops])
    half = 0.45 * tall

    def up(p):
        return sky + (np.minimum(-p, ceiling) + LINE) / (ceiling + LINE) * SKY

    ax.plot([x0, x0 + wide], [sky] * 2, color=ink, lw=0.5, ls=(0, (5, 3)))
    page.write("1 in 20", x0 - 1, sky, -1)
    page.write("as rare as", x0 - 1, sky + SKY + row, -1)
    powers = range(2, int(ceiling) + 1)

    if ceiling >= 5:
        powers = range(3, int(ceiling) + 1, 3 * int(np.ceil(ceiling / 12)))

    for e in powers:
        text = f"1 in {10**e}" if e < 4 else f"1 in $\\mathregular{{10^{{{e}}}}}$"
        ax.plot([x0, x0 + wide], [up(-e)] * 2, color=point, lw=0.25, zorder=0)
        page.write(text, x0 - 1, up(-e), -1)

    for q, g in enumerate(sorted(groups, key=lambda g: not g.fresh)):
        x, y, beyond = at[cKDTree(P).query(g.Y)[1]], up(g.p), g.p < -ceiling
        dots = np.ones(len(g.p), bool)
        pictures = len(shape) == 2 and g.X.size == len(g.p) * np.prod(shape)

        # strange pictures show themselves, the rarest first, where they hide nothing
        for i in np.argsort(g.p) if pictures and g.fresh else ():
            near = (np.abs(x - x[i]) < half + 0.6) & (y > y[i] - 0.6)
            shown = np.flatnonzero(~dots)
            apart = np.maximum(np.abs(x[i] - x[shown]), np.abs(y[i] - y[shown]))

            if near.sum() == 1 and (apart > 2 * half).all():
                if x[i] > x0 + half and not beyond[i]:
                    dots[i] = False
                    box = (x[i] - half, x[i] + half, y[i], y[i] + 2 * half)
                    ramp = [(*to_rgb(g.colour), 0), g.colour]
                    page.image(g.X[i].reshape(shape), box, ramp, zorder=8)

        ax.vlines(x, sky, y, color=g.colour, lw=0.35, zorder=5 + g.fresh)

        for mask, marker in ((~beyond & dots, "o"), (beyond, "^")):
            page.odd(x[mask], y[mask], g, marker=marker, zorder=6 + g.fresh)

        y = sky + SKY + tall + 1.5 + (len(groups) - q - 0.5) * row
        text = "don't belong where they landed"

        if not g.fresh:
            text = f"cross the line, {0.05 * g.n:.0f} expected by chance"

        page.odd(x0 + 0.7, y, g)
        text = f"{len(g.p):,} of {g.n:,} {g.what} {text}"
        page.write(text, x0 + 2, y, 1, "bold" if g.fresh else "normal")
