import math

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .device import compiled

# neighbours in the geodesic graph, and in the lists of true neighbours
K_SCORE, K_LIST = 10, 20
# pairs per step and in the pools they come from, geodesic sources, bins of the rank loss
N_PAIRS, POOL, SOURCES, BINS = 50_000, 2**21, 512, 100
# geodesics run on at most this many points, and sums over the pairs of a larger map sample
# the far ones
PART = 10_000


def _ring(d2, t2):
    return (d2 < 1.21 * t2) & (d2 >= 0.81 * t2)


# Sums over all pairs, compiled on the GPU so that no array of pairs is stored. y and y_ref
# hold the map's columns for rows and references, w the weights of the references, which all
# rows share or each block of rows has its own


def pair_sums(y, rows, t2, y_ref, refs, w):
    # per row the sum of 1 / (1 + d^2) and of its derivative, and for each squared radius in
    # t2 the points inside and in a ring around it; a radius reaches up to a point, which
    # rounding must not count
    d2 = sum((a[..., None] - b[..., None, :]) ** 2 for a, b in zip(y, y_ref))
    w = w[..., None, :] * (rows[..., None] != refs[..., None, :])
    counts = []

    for t in t2:
        counts += [d2 < (1 - 1e-5) * t[..., None], _ring(d2, t[..., None])]

    terms = (1 / (1 + d2), d2 / (1 + d2) ** 2, *counts)

    return tuple((w * v).sum(-1) for v in terms)


def pair_forces(y, z, t2, c, y_ref, z_ref, t2_ref, c_ref, w):
    # the gradient of z times the first sum plus c times the counts, on each point as a row
    # and as a reference; a count moves its ring out and its centre away from the ring
    diff = [a[..., None] - b[..., None, :] for a, b in zip(y, y_ref)]
    d2 = sum(v**2 for v in diff)
    f = -2 * (z[..., None] + z_ref[..., None, :]) / (1 + d2) ** 2

    if c:
        ring = sum(
            a[..., None] * _ring(d2, t[..., None])
            + b[..., None, :] * _ring(d2, s[..., None, :])
            for t, a, s, b in zip(t2, c, t2_ref, c_ref)
        )
        f = f - ring / (d2 + 1e-12).sqrt()

    f = f * w[..., None, :]

    return tuple((f * v).sum(-1) for v in diff)


_COMPILED = {}


def _over_pairs(fn, rows, refs):
    # one compiled kernel on the GPU, chunks that fit the cache on the CPU
    if rows[0][0].is_cuda:
        if fn not in _COMPILED:
            _COMPILED[fn] = compiled(fn)

        return _COMPILED[fn](*rows, *refs)

    blocked = refs[-1].dim() > 1
    width = refs[-1].shape[-1] * (rows[0][0].shape[1] if blocked else 1)
    step = max(1, 2**19 // width)

    def cut(args, s):
        return [
            v[s : s + step] if torch.is_tensor(v) else [a[s : s + step] for a in v]
            for v in args
        ]

    out = [
        fn(*cut(rows, s), *(cut(refs, s) if blocked else refs))
        for s in range(0, len(rows[0][0]), step)
    ]

    return tuple(torch.cat(v) for v in zip(*out))


def _kd_blocks(Y, depth):
    # 2^depth blocks of neighbours of one size, by median cuts across the longer side; the
    # first points fill them up again, as indices from len(Y) on
    n = len(Y)
    g = torch.arange(-(-n // 2**depth) * 2**depth, device=Y.device)[None]

    for _ in range(depth):
        v = Y[g % n]
        side = (v.amax(1) - v.amin(1)).argmax(1)
        order = v[torch.arange(len(g), device=Y.device), :, side].argsort(1)
        g = g.gather(1, order).view(2 * len(g), -1)

    return g


class PairBlocks:
    # the pairs that the sums run over: all of up to PART points. More are cut into blocks,
    # each against all points of its nearest blocks and a few drawn ones of every other,
    # weighted up to stand for the rest
    def __init__(self, n, dev, near=9, drawn=16):
        self.n, self.near, self.drawn = n, near, drawn
        self.rows = self.refs = self.back = slice(None)
        self.w = torch.ones(n, device=dev)

        if n > PART:
            # as many near pairs as drawn ones
            self.depth = round(math.log2(n * near / drawn) / 2)
            b = 2**self.depth
            size = -(-n // b)
            kw = dict(dtype=torch.long, device=dev)
            self.g = torch.zeros((b, size), **kw)
            self.order = torch.zeros((b, b), **kw)
            self.back = torch.zeros(n, **kw)
            self.rows = torch.zeros((b, size), **kw)
            self.refs = torch.zeros((b, near * size + (b - near) * drawn), **kw)
            self.w = torch.zeros(self.refs.shape, device=dev)

    def partition(self, Y):
        if self.n <= PART:
            return

        self.g.copy_(_kd_blocks(Y, self.depth))
        self.rows.copy_(self.g % self.n)
        self.back.copy_(self.g.flatten().argsort()[: self.n])
        lo, hi = Y[self.rows].aminmax(dim=1)
        apart = (lo[:, None] - hi).clamp_min(0) + (lo - hi[:, None]).clamp_min(0)
        self.order.copy_(apart.norm(dim=2).argsort(1))

    def resample(self):
        if self.n <= PART:
            return

        b, size = self.g.shape
        at = torch.randint(0, size, (b, self.drawn), device=self.g.device)
        far = self.g.gather(1, at)[self.order[:, self.near :]].flatten(1)
        near = self.g[self.order[:, : self.near]].flatten(1)
        torch.cat([near, far], 1, out=self.refs)
        # fillers have weight 0
        self.w.copy_(self.refs < self.n)
        self.w[:, self.near * size :] *= size / self.drawn
        self.refs.remainder_(self.n)

    def sum(self, fn, rows, refs):
        # fn of every point over these pairs, from what each point has as a row and as a
        # reference
        def at(args, i):
            return [v[i] if torch.is_tensor(v) else [a[i] for a in v] for v in args]

        out = _over_pairs(fn, at(rows, self.rows), [*at(refs, self.refs), self.w])

        return [v.flatten()[self.back] for v in out]


def map_knn(Y, k, block=256, wide=2048):
    # the k nearest others of every point of a map, exact. On the GPU a block of neighbours
    # searches the points nearest to its bounding box, and rows that this cannot settle
    # search all points
    n, dim, dev = *Y.shape, Y.device

    if dev.type == "cpu":
        threads = torch.get_num_threads()
        idx = cKDTree(Y.numpy()).query(Y.numpy(), k + 1, workers=threads)[1]
        # self comes first, except among exact copies
        own = idx == np.arange(n)[:, None]
        own[~own.any(1), -1] = True

        return torch.from_numpy(idx[~own].reshape(n, k))

    # torch.cdist is too coarse for close points on a wide map with matrix products, and many
    # times slower without
    def sq(a, b):
        return sum((a[..., :, None, c] - b[..., None, :, c]) ** 2 for c in range(dim))

    out = torch.zeros((n, k), dtype=torch.long, device=dev)
    ids = left = torch.arange(n, device=dev)

    if n > 4 * wide:
        g = _kd_blocks(Y, math.ceil(math.log2(n / block))) % n
        lo, hi = Y[g].amin(1)[:, None], Y[g].amax(1)[:, None]
        rows, reach, near = max(1, 2**23 // n), [], []

        for a, b in zip(lo.split(rows), hi.split(rows)):
            box = ((a - Y).clamp_min(0) + (Y - b).clamp_min(0)).norm(dim=2)
            top = box.topk(wide, largest=False)
            reach.append(top.values[:, -1:])
            near.append(top.indices)

        reach, near = torch.cat(reach), torch.cat(near)
        done = torch.zeros(n, dtype=torch.bool, device=dev)

        for a, b, r in zip(g.split(16), near.split(16), reach.split(16)):
            d2 = sq(Y[a], Y[b]).masked_fill_(a[:, :, None] == b[:, None], math.inf)
            top = d2.topk(k, largest=False)
            out[a] = b.gather(1, top.indices.flatten(1)).view(top.indices.shape)
            done[a] = top.values[:, :, -1] <= r**2

        left = (~done).nonzero()[:, 0]

    for a in left.split(max(1, 2**24 // n)):
        d2 = sq(Y[a], Y).masked_fill_(a[:, None] == ids, math.inf)
        out[a] = d2.topk(k, largest=False).indices

    return out


def geodesics(idx, dist, src, cells=2**24):
    # shortest paths over the kNN graph from every source to every point, by Bellman-Ford
    n, k = idx.shape
    a = torch.arange(n, device=idx.device).repeat_interleave(k)
    a, b = torch.cat([a, idx.reshape(-1)]), torch.cat([idx.reshape(-1), a])
    w, out = dist.reshape(-1).repeat(2), []

    for s in src.split(max(1, cells // len(a))):
        g = torch.full((len(s), n), math.inf, device=idx.device)
        g[torch.arange(len(s), device=idx.device), s] = 0.0
        to = b.expand(len(s), -1)

        for sweep in range(2000):
            new = g.scatter_reduce(1, to, g[:, a] + w, "amin")

            # the comparison waits for the device, so not on every sweep
            if sweep % 8 == 7 and torch.equal(new, g):
                break

            g = new

        out.append(g)

    return torch.cat(out)


def components(i, j, n):
    ones = np.ones(len(i), np.float32)
    A = coo_matrix((ones, (i.cpu().numpy(), j.cpu().numpy())), (n, n))
    label = connected_components(A, directed=False)[1]

    return torch.as_tensor(label, device=i.device).long()


def ranks(d):
    # the rank of each entry within its row, in (0, 1), and the sorted rows
    srt, order = d.sort()
    n = d.shape[-1]
    r = (torch.arange(n, device=d.device, dtype=d.dtype) + 0.5) / n

    return torch.empty_like(d).scatter_(-1, order, r.expand_as(d)), srt


def take(y, i):
    # y[i], whose own backward sorts i on the GPU
    return y.index_select(0, i.flatten()).view(*i.shape, *y.shape[1:])


def pair_sq(y, i, j):
    return ((take(y, i) - take(y, j)) ** 2).sum(-1)


def pair_dist(y, i, j):
    return pair_sq(y, i, j).clamp_min(1e-12).sqrt()


def input_dist(X, i, j):
    # in chunks, as X may be wide
    chunk = max(1, 2**22 // X.shape[1])

    return torch.cat(
        [(X[a] - X[b]).norm(dim=1) for a, b in zip(i.split(chunk), j.split(chunk))]
    )


def rank_loss(d, u, weight=1.0):
    # per row of d the mean of 6 weight (rank - u)^2, which is 1 - Spearman's rho at weight
    # 1, and a term that carries its gradient
    n = d.shape[-1]

    with torch.no_grad():
        r, srt = ranks(d)
        at = torch.linspace(0, n - 1, BINS + 1, device=d.device).long()
        edge, b, off = srt[..., at], (r * BINS).long(), r - u
        pull = weight * off
        # a distance that grows by the width of its bin passes the others in it, and they
        # fall back by as much together
        mean = torch.zeros_like(edge[..., 1:]).scatter_add(-1, b, pull) * (BINS / n)
        # bins of few or of equal distances have no width, which must not blow up the step
        width = edge.diff().clamp_min(1e-4 * edge[..., -2:-1]).clamp_min(1e-9)
        c = 12 * (pull - mean.gather(-1, b)) / (BINS * width).gather(-1, b)

    return (c * d).mean(-1), 6 * (pull * off).mean(-1)


class Target:
    # the data as the scores see it; lives during the fit only. comp numbers the connected
    # components of the 10-NN graph, pools hold random pairs with the rank of their distance
    def __init__(self, X, dist, idx, X_lead):
        # X_lead, the leading axes, stands in for wide X except in single distances and in
        # neighbour searches
        dev, n = X.device, len(X)
        self.n, self.idx = n, idx[:, :K_LIST]
        # int32, as the sums over pairs compare them
        self.ids = torch.arange(n, dtype=torch.int32, device=dev)
        self.blocks = PairBlocks(n, dev)
        self.X_full = X - X.mean(0)

        # n points span at most n dimensions
        if X.shape[1] > n:
            self.X_full = torch.linalg.qr(self.X_full.T, mode="r").R.T

        self.X = X_lead if X.shape[1] > 512 else self.X_full
        # a point that is no other's neighbour joins nothing: it keeps its first edge only
        i = torch.arange(n, device=dev)[:, None].expand(-1, K_SCORE)[:, : idx.shape[1]]
        j = idx[:, :K_SCORE]
        keep = (torch.bincount(j.flatten(), minlength=n) > 0)[i] | (j == j[:, :1])
        self.comp = components(i[keep], j[keep], n)
        self.comp_size = torch.bincount(self.comp)
        self._init_geodesics(dist, idx)
        self._init_pools()

    def _init_geodesics(self, dist, idx):
        # from some sources to all points, or to a random part of larger data
        dev, n = self.X.device, self.n
        at = torch.arange(n, device=dev)

        if n > PART:
            at = torch.randperm(n, device=dev)[:PART]
            idx, dist = self.knn_within(at)

        src = torch.randperm(len(at), device=dev)[:SOURCES]
        G = geodesics(idx[:, :K_SCORE], dist[:, :K_SCORE], src)
        E = torch.cdist(self.X[at[src]], self.X[at])
        ok = G.isfinite()
        apart = ok & (E > 0)
        self.detour = torch.ones((), device=dev)

        if apart.any():
            self.detour = (G[apart] / E[apart]).median()

        # between components the straight distance times the usual detour
        self.at, self.src, self.E = at, src, E
        self.G = torch.where(ok, G, E * self.detour)

    def _draw(self, high):
        # the pools stay for the whole fit, so indices are int32
        return torch.randint(0, high, (POOL,), device=self.X.device).int()

    def _mates(self, i, comp):
        # a random point of the same component for each i
        size = torch.bincount(comp, minlength=len(self.comp_size))
        first = size.cumsum(0) - size
        u = torch.rand(POOL, device=comp.device, dtype=torch.float64)

        return comp.argsort().int()[first[comp[i]] + (u * size[comp[i]]).long()]

    def _init_pools(self):
        dev, n, at, src = self.X.device, self.n, self.at, self.src
        # pairs of all points, and of sources and points with their geodesics
        i, j = self._draw(n), self._draw(n)
        a, b = self._draw(len(src)), self._draw(len(at))
        g = self.G[a, b]
        self.geo = (g / self.G.mean().clamp_min(1e-30)).clamp_min(1e-3)
        self.all_pairs = [
            torch.stack([i, at[src[a]].int()]),
            torch.stack([j, at[b].int()]),
            torch.stack([ranks(d)[0] for d in (input_dist(self.X_full, i, j), g)]),
        ]
        self.pairs = [v[0] for v in self.all_pairs]

        # pairs within components, which get as many as they have points: of points, of
        # sources and points, and of regions. Rows of one array each, for one sort a step
        kinds = (torch.int32, torch.int32, torch.float32)
        self.comp_pairs = [torch.empty((3, POOL), dtype=t, device=dev) for t in kinds]

        def keep(row, *cols):
            for pool, v in zip(self.comp_pairs, cols):
                pool[row].copy_(v)

        i, a = self._draw(n), self._draw(len(src))
        j, b = self._mates(i, self.comp), self._mates(src[a], self.comp[at])
        keep(0, i, j, ranks(input_dist(self.X_full, i, j))[0])
        keep(1, at[src[a]], at[b], ranks(self.G[a, b])[0])
        centre = self._init_regions()
        C = torch.cat(
            [
                self.X[v].mean(1)
                for v in self.regions.split(max(1, 2**15 // self.X.shape[1]))
            ]
        )
        comp = self.comp[self.regions[:, 0]]
        m = len(self.comp_size)
        per = torch.bincount(comp, minlength=m).clamp_min(1)
        i = torch.multinomial((self.comp_size / per)[comp], POOL, True)
        j = self._mates(i, comp)
        u = ranks(input_dist(C, i, j))[0]
        # regions are indexed after the points
        keep(2, n + i, n + j, u)
        self.pool_comp = torch.cat([self.comp, comp])

        # a region's distances count as far as those of the points at its centre agree: far
        # out, the nearest tenth of a component can lie in the thick of the others
        v, g = ranks(input_dist(self.X_full, centre[i], centre[j]))[0], comp[i]
        count = torch.bincount(g, minlength=m).clamp_min(1)

        def cov(a, b):
            ab, ma, mb = (
                torch.zeros(m, device=dev).index_add(0, g, w) / count
                for w in (a * b, a, b)
            )

            return ab - ma * mb

        sd = (cov(u, u) * cov(v, v)).clamp_min(1e-12).sqrt()
        self.agree = (cov(u, v) / sd).clamp(0, 1)

    def _init_regions(self):
        # a region is the tenth of a component nearest to one of its points, as up to 256
        # points; a component has 200, one of fewer than 20 points its points themselves
        dev = self.X.device
        single = (self.comp_size < 20)[self.comp].nonzero()
        regions, centre = [single.expand(-1, 256)], [single[:, 0]]

        # one component at a time, which is slow for data that fall into thousands
        for c in (self.comp_size >= 20).nonzero()[:, 0].tolist():
            of = (self.comp == c).nonzero()[:, 0]
            m = len(of) // 10
            some = torch.arange(256, device=dev) % m

            if m > 256:
                some = torch.randperm(m, device=dev)[:256]

            at = of[torch.randperm(len(of), device=dev)[:200]]
            centre.append(at)

            for v in at.split(max(1, 2**23 // self.n)):
                d = torch.cdist(self.X[v], self.X[of])
                regions.append(of[d.topk(m, largest=False).indices[:, some]])

        self.regions = torch.cat(regions)

        return torch.cat(centre)

    def knn_within(self, at):
        # the K_LIST nearest neighbours of the points at among themselves, as positions in at
        V, own = self.X_full[at], torch.arange(len(at), device=at.device)
        sq, idx, dist = (V**2).sum(1), [], []

        for rows in own.split(max(1, 2**23 // len(own))):
            # |row|^2 is the same along a row, so it is added after the ranking
            d2 = torch.addmm(sq.expand(len(rows), -1), V[rows], V.T, alpha=-2)
            d2[rows - rows[0], rows] = math.inf
            top = d2.topk(K_LIST, largest=False)
            idx.append(top.indices)
            dist.append((top.values + sq[rows, None]).clamp_min(0).sqrt())

        return torch.cat(idx), torch.cat(dist)
