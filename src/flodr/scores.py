import math

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .device import compiled, host, random_below

# neighbours in trustworthiness, continuity and the geodesic graph, and in the lists of true
# neighbours
K_SCORE, K_LIST = 10, 20
# recall is averaged over neighbourhoods of 1 to K_MAX points; a step takes one size from
# each octave: 1, 2-3, 4-7, 8-15
OCTAVES = 4
K_MAX = 2**OCTAVES - 1
# pairs per step and in the pools they come from, geodesic sources, bins of the rank loss
N_PAIRS, POOL, SOURCES, BINS = 50_000, 2**21, 512, 100
# a component starts unrolled if its own plane loses this many times more neighbours
UNROLL = 1.5
# edges whose midpoints are checked for false gaps
N_MID = 2**15
# geodesics run on at most this many points and larger data is also scored in random parts of
# this size; sums over the pairs of a larger map sample the far ones
PART = 10_000
# neighbour lists of random parts kept for reuse
N_DRAWS = 8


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
    # one compiled kernel on a CUDA GPU, chunks that fit the cache on the CPU, larger ones on
    # the GPU of a Mac
    if rows[0][0].is_cuda:
        if fn not in _COMPILED:
            _COMPILED[fn] = compiled(fn)

        return _COMPILED[fn](*rows, *refs)

    blocked = refs[-1].dim() > 1
    width = refs[-1].shape[-1] * (rows[0][0].shape[1] if blocked else 1)
    step = max(1, 2 ** (19 if rows[0][0].is_cpu else 24) // width)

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

    def midpoint_knn(self, Y, i, j):
        # like the function of this name, but among the points of the blocks nearest to each
        # position; Y is the map that was partitioned
        refs = self.g[self.order[:, : self.near]].flatten(1) % self.n
        lo, hi = Y[self.rows].aminmax(dim=1)
        at, out = torch.cat([(Y[i] + Y[j]) / 2, Y[i], Y[j]]), []

        for q, a, b in zip(*(v.split(2**12) for v in (at, i.repeat(3), j.repeat(3)))):
            apart = (lo - q[:, None]).clamp_min(0) + (q[:, None] - hi).clamp_min(0)
            near = refs[apart.norm(dim=2).argmin(1)]
            d2 = sum((q[:, None, c] - Y[:, c][near]) ** 2 for c in range(Y.shape[1]))
            d2.masked_fill_((near == a[:, None]) | (near == b[:, None]), math.inf)
            out.append(near.gather(1, d2.topk(K_SCORE, largest=False).indices))

        return torch.cat(out)


def map_knn(Y, k, block=256, wide=2048):
    # the k nearest others of every point of a map, exact. On a CUDA GPU a block of
    # neighbours searches the points nearest to its bounding box, and rows that this cannot
    # settle search all points
    n, dim, dev = *Y.shape, Y.device

    if not Y.is_cuda:
        y, threads = Y.cpu().numpy(), torch.get_num_threads()
        idx = cKDTree(y).query(y, k + 1, workers=threads)[1]
        # self comes first, except among exact copies
        own = idx == np.arange(n)[:, None]
        own[~own.any(1), -1] = True

        return torch.from_numpy(idx[~own].reshape(n, k)).to(dev)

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


def heat_overlap(idx, i, j, chunk=2**16):
    # the overlap of one diffusion step from i and one from j, squared and relative to each
    # one's own: a step stays or moves to a neighbour, all as likely. 1 when both have the
    # same neighbours, little when they share a hub only
    own = torch.cat([torch.arange(len(idx), device=idx.device)[:, None], idx], 1)
    inv = 1 / torch.bincount(own.flatten(), minlength=len(idx)).float()
    norm, out = inv[own].sum(1), []

    for a, b in zip(i.split(chunk), j.split(chunk)):
        shared = (own[a][:, :, None] == own[b][:, None]).any(2)
        out.append((shared * inv[own[a]]).sum(1) ** 2 / (norm[a] * norm[b]))

    return torch.cat(out)


def midpoint_knn(V, idx, i, j):
    # the K_SCORE nearest others of the midpoints of the edges (i, j), then of i and of j
    k, chunk = max(1, min(K_SCORE, len(V) - 2)), max(1, 2**22 // len(V))
    mid, out = (V[i] + V[j]) / 2, []

    for q, a, b in zip(mid.split(chunk), i.split(chunk), j.split(chunk)):
        if V.shape[1] < 4:
            # by column: exact, as map positions need it
            d2 = sum((q[:, None, c] - V[None, :, c]) ** 2 for c in range(V.shape[1]))
        else:
            d2 = (q**2).sum(1)[:, None] + (V**2).sum(1) - 2 * q @ V.T

        d2.scatter_(1, torch.stack([a, b], 1), math.inf)
        out.append(d2.topk(k, largest=False).indices)

    # each end's own list without the other end
    for a, b in ((i, j), (j, i)):
        near = idx[a, : k + 1]
        order = (near == b[:, None]).byte().argsort(dim=1, stable=True)
        out.append(near.gather(1, order)[:, :k])

    return torch.cat(out)


def midpoint_gap(V, i, j, idx):
    # log distance from the midpoint of an edge to its nearest others, minus the same at the
    # two ends
    a, b = take(V, i), take(V, j)
    q = torch.cat([(a + b) / 2, a, b])
    d2 = torch.cat(
        [
            ((p[:, None] - take(V, near)) ** 2).sum(2).mean(1)
            for p, near in zip(q.split(4096), idx.split(4096))
        ]
    )
    # exact copies are at distance 0; the floor is relative, so it fits any unit
    d2 = d2.clamp_min(1e-12 * d2.detach().mean() + 1e-30)
    mid, a, b = d2.log().chunk(3)

    return (mid - (a + b) / 2) / 2


def neighbour_gap(X, idx, i, j):
    # the midpoint_gap of the input at the edges (i, j), its nearest others taken from the
    # neighbours of both ends
    near = torch.cat([idx[i], idx[j]], 1)
    twice = (idx[j][:, :, None] == idx[i][:, None]).any(2)
    skip = torch.cat([torch.zeros_like(twice), twice], 1)
    skip = skip | (near == i[:, None]) | (near == j[:, None])
    out = []

    for q in ((X[i] + X[j]) / 2, X[i], X[j]):
        d2 = ((q[:, None] - X[near]) ** 2).sum(2).masked_fill_(skip, math.inf)
        out.append(near.gather(1, d2.topk(K_SCORE, largest=False).indices))

    return midpoint_gap(X, i, j, torch.cat(out)).clamp_min(0)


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


def procrustes(U, V):
    # U centred and rotated onto the centred V
    U, V = U - U.mean(0), V - V.mean(0)
    A, _, B = (v.to(U) for v in torch.linalg.svd(host(U.T @ V)))

    return U @ A @ B


def leading_pcs(X, k):
    Xc = X - X.mean(0)
    # float64, as eigh fails in float32 on some small components
    V = torch.linalg.eigh(host(Xc.T @ Xc).double())[1][:, -k:].flip(1)
    P = Xc @ V.to(Xc)

    return torch.nn.functional.pad(P, (0, k - P.shape[1]))


def landmark_mds(G, src, k):
    # classical scaling of the sources src from their distances G to all points, the others
    # placed by their distances to them
    D, src = host(G).double() ** 2, host(src)
    L = (D[:, src] + D[:, src].T) / 2
    mean = L.mean(0)
    ev, V = torch.linalg.eigh(-0.5 * (L - mean - mean[:, None] + mean.mean()))
    V = V[:, -k:] / ev[-k:].clamp_min(1e-30).sqrt()

    return (-0.5 * (D - mean[:, None]).T @ V).to(G)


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
            self.X_full = torch.linalg.qr(host(self.X_full.T), mode="r").R.T.to(X)

        self.X = X_lead if X.shape[1] > 512 else self.X_full
        # a point that is no other's neighbour joins nothing: it keeps its first edge only
        i = torch.arange(n, device=dev)[:, None].expand(-1, K_SCORE)[:, : idx.shape[1]]
        j = idx[:, :K_SCORE]
        keep = (torch.bincount(j.flatten(), minlength=n) > 0)[i] | (j == j[:, :1])
        self.comp = components(i[keep], j[keep], n)
        self.comp_size = torch.bincount(self.comp)
        self._init_geodesics(dist, idx)
        self._init_pools()
        self._init_midpoints(idx)
        self._init_rank_table()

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

        return comp.argsort().int()[first[comp[i]] + random_below(size[comp[i]])]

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

    def _init_midpoints(self, idx):
        # edges of the graph and how much emptier the data are at their midpoints
        dev = self.X.device
        i = torch.randint(0, self.n, (N_MID,), device=dev)
        j = idx[i, torch.randint(0, min(15, idx.shape[1]), (N_MID,), device=dev)]
        gap = [
            midpoint_gap(self.X, a, b, midpoint_knn(self.X, idx, a, b))
            for a, b in zip(i.split(4096), j.split(4096))
        ]
        self.mid = i, j, torch.cat(gap).clamp_min(0)

    def _init_rank_table(self):
        # the rank of any point among i's input neighbours, read from i's distances to
        # reference points: every reference point that is a tenth further down the list
        dev = self.X.device
        ref = torch.randperm(self.n, device=dev)[:4096]
        at = (1.1 ** torch.arange(100, device=dev)).round().long()
        at = torch.unique(at.clamp_max(len(ref)))
        self.ref_dist = torch.cat(
            [
                torch.cdist(x, self.X[ref]).sort(1).values[:, at - 1]
                for x in self.X.split(1024)
            ]
        )
        # a point between two of them ranks halfway
        mid = (at + torch.cat([at[1:], at[-1:] + 1]) - 1) / 2
        self.ref_rank = torch.cat([at[:1] - 1, mid]) / len(ref)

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

    def input_ranks(self, a, cand, true, pop):
        # the rank of each candidate among the input neighbours of a, of pop points: exact
        # within the list true, beyond it from the distances to the reference points
        chunk = max(1, 2**23 // cand.shape[1] // self.X.shape[1])
        out, sq = [], (self.X**2).sum(1)

        for i, c, t in zip(a.split(chunk), cand.split(chunk), true.split(chunk)):
            dot = (self.X[c] @ self.X[i][:, :, None])[:, :, 0]
            d = (sq[i][:, None] + sq[c] - 2 * dot).clamp_min(0).sqrt()
            far = self.ref_rank[torch.searchsorted(self.ref_dist[i], d)] * pop
            hit = c[:, :, None] == t[:, None]
            k = hit.shape[2]
            rank = (hit * torch.arange(1, k + 1, device=a.device)).sum(2)
            out.append(torch.where(rank > 0, rank.float(), far.clamp_min(k + 1)))

        return torch.cat(out)

    def layout(self, k):
        # the layout to start from, for the points at, or None for the leading plane. Each
        # component comes in the one of three views that loses the fewest neighbours: its
        # own plane, unrolled along its geodesics, or opened from its middle outwards, as a
        # ball is peeled. The plane distorts nothing, so another view has to lose far less.
        # Components sit where the leading plane has them, further apart by the detour
        X, comp = self.X[self.at], self.comp[self.at]
        plane, flat = leading_pcs(X, k), True
        T = plane * self.detour

        for c in range(len(self.comp_size)):
            of, s = (comp == c).nonzero()[:, 0], (comp[self.src] == c).nonzero()[:, 0]

            # too few sources for its geodesics, so it stays as in the plane
            if len(s) < max(10, k + 1):
                continue

            G, E = self.G[s][:, of], self.E[s][:, of]
            src = torch.searchsorted(of, self.src[s])
            # opened by the tenth of the sources around the middle alone, so that what lies
            # behind it is not folded over
            central = G[G[:, src].amax(1).argmin(), src]
            central = central.argsort()[: max(10, len(s) // 10)]
            views = (
                leading_pcs(X[of], k),
                landmark_mds(G, src, k),
                landmark_mds(G[central], src[central], k),
            )
            m = min(K_SCORE + 1, len(of))
            true = E.topk(m, largest=False).indices[:, 1:]
            lost = []

            for U in views:
                near = torch.cdist(U[src], U).topk(m, largest=False).indices[:, 1:]
                miss = (near[:, :, None] != true[:, None]).all(2)
                lost.append(miss.float().mean())

            lost = torch.stack(lost)
            lost[0] /= UNROLL
            best = int(lost.argmin())
            flat &= best == 0
            shift = plane[of].mean(0) * self.detour
            T[of] = procrustes(views[best], plane[of]) + shift

        return None if flat and len(self.comp_size) == 1 else T


class Neighbourhoods:
    # the points that are scored, with their nearest in the input and on the map: all
    # points, or with parts > 0 those of that many random parts, each among its own part
    def __init__(self, target, parts):
        dev, n = target.idx.device, target.n
        self.target, self.parts, self.pop = target, parts, n // max(parts, 1)
        size, k_true = self.pop * max(parts, 1), target.idx.shape[1]
        k_map, kw = min(2 * K_LIST, self.pop - 1), dict(dtype=torch.int32, device=dev)
        self.anchor = torch.zeros(size, **kw)
        # candidates on the map, then the true neighbours
        self.both = torch.zeros((size, k_map + k_true), **kw)
        self.cand, self.true = self.both.split([k_map, k_true], 1)
        self.rank = torch.zeros((size, k_map), device=dev)
        # which of its K_SCORE true neighbours each point is judged by in a step
        self.k = min(K_SCORE, k_true)
        self.pick = torch.zeros(size, dtype=torch.long, device=dev)
        self.draws = []

    def resample(self):
        if len(self.draws) == N_DRAWS:
            # the search within parts is slow, so its lists take turns
            self.draws.append(self.draws.pop(0))
            self.anchor.copy_(self.draws[-1][0])
            self.true.copy_(self.draws[-1][1])
            return

        order = torch.randperm(self.target.n, device=self.anchor.device)
        self.anchor.copy_(order[: len(self.anchor)])

        if not self.parts:
            self.true.copy_(self.target.idx[self.anchor])
            return

        for at, true in zip(self.anchor.split(self.pop), self.true.split(self.pop)):
            true.copy_(at[self.target.knn_within(at)[0]])

        self.draws.append((self.anchor.clone(), self.true.clone()))

    def count_inside(self, Y, t2, a):
        # how many of the pop points lie nearer to the points a than the root of t2
        cols = [c.contiguous() for c in Y.unbind(1)]
        rows = [c.contiguous() for c in Y[a].unbind(1)]
        w = torch.ones(len(Y), device=Y.device)
        refs = (cols, self.target.ids, w)

        return _over_pairs(pair_sums, (rows, a.int(), [t2]), refs)[2] * (
            self.pop / len(Y)
        )

    def evaluate(self, Y):
        # searches the map and returns three errors: 1 - recall averaged over the sizes of
        # the neighbourhoods, and how far false neighbours rank in the input and lost ones
        # on the map, in doublings of the K_SCORE nearest
        k = self.k

        if self.parts:
            for at, cand in zip(self.anchor.split(self.pop), self.cand.split(self.pop)):
                cand.copy_(at[map_knn(Y[at], cand.shape[1])])
        else:
            self.found = map_knn(Y, self.cand.shape[1])
            self.cand.copy_(self.found[self.anchor])

        self.rank.copy_(
            self.target.input_ranks(self.anchor, self.cand, self.true, self.pop)
        )
        # counting around some points is enough
        some = slice(0, 10_000 if Y.is_cuda else 1_000)
        i = self.anchor[some].repeat_interleave(k)
        j = self.true[some, :k].flatten()
        false = self.rank[:, :k]
        lost = self.count_inside(Y, pair_sq(Y, i, j), i) + 1

        def doublings(rank):
            return (rank / k).clamp_min(1).log().mean() / math.log(self.pop / k)

        self.lost = (false > k).float().mean()
        # a pair counts in every neighbourhood from the larger of its two ranks on, by
        # 1 / size
        c = torch.arange(1, min(K_MAX, self.true.shape[1]) + 1, device=Y.device)
        worth = (1 / c).flip(0).cumsum(0).flip(0) / len(c)
        later = torch.maximum(self.rank[:, : len(c)], c)
        kept = worth[later.clamp_max(len(c)).long() - 1] * (later <= len(c))

        return torch.stack([1 - kept.sum(1).mean(), doublings(false), doublings(lost)])

    def recall_grad(self, Y, sizes, tau, w):
        # the gradient of the first two errors in smooth form, at weights w. sizes: one
        # neighbourhood size per octave, which stands for all of it; tau: softness of
        # "nearer than the k-th neighbour" in log distance
        n, m, G = *self.cand.shape, torch.zeros_like(Y)

        # in chunks, as the vectors to all these points take the most memory of a step
        for i, j, rank in zip(
            *(v.split(2**14) for v in (self.anchor, self.both, self.rank))
        ):
            diff = take(Y, i)[:, None] - take(Y, j)
            d2 = (diff**2).sum(2).clamp_min(1e-12)
            log, pull = d2.log() / 2, torch.zeros_like(d2)
            true = torch.arange(self.true.shape[1], device=Y.device)
            order = log[:, :m].argsort(1)

            for a, k in enumerate(sizes.unbind()):
                kth, outer = (
                    order.gather(1, (q - 1).long().clamp_max(m - 1).expand(len(i), 1))
                    for q in (k, 2 * k)
                )
                x = (log.gather(1, kth) - log) / tau
                # a false point inside costs half a place and by its rank in the input, a
                # true one inside gains half a place
                false = w[0] / 2 * (rank > k)
                false = false + w[1] * (rank / k).clamp_min(1).log() / torch.log(
                    self.pop / k
                )
                near = log[:, :m] <= log.gather(1, outer)
                gain = (-w[0] / 2 * (true < k)).expand(len(i), -1)
                cost = torch.cat([false * near, gain], 1)
                # 1 / (1 + |x|)^2 has a heavy tail, so a neighbour far outside still feels it
                f = 2**a / K_MAX * cost / (1 + x.abs()) ** 2 / (2 * k * n * tau)
                # the k-th neighbour sets the radius and takes the opposite pull, so the
                # error depends on ratios of distances and cannot shrink the map
                pull.sub_(f).scatter_add_(1, kth, f.sum(1, True))

            diff *= (pull / d2)[:, :, None]
            G.index_add_(0, i, diff.sum(1))
            G.index_add_(0, j.flatten(), diff.flatten(0, 1), alpha=-1)

        return G

    def reach(self, Y):
        # the distance of each point to one of its true neighbours, 0 outside the sample
        j = self.true.gather(1, self.pick[:, None])[:, 0]

        return Y.new_zeros(len(Y)).scatter(0, self.anchor, pair_dist(Y, self.anchor, j))

    def crowding(self, reach, inside, w):
        # what a point between another and its true neighbour costs, at weight w: the
        # neighbour moves in, as strongly as points lie per unit of distance out there, and
        # those in between move out
        part = self.pop / self.target.n
        inside = part * inside + 1
        cost = w * part * (inside > self.k) / inside / math.log(self.pop / self.k)

        return cost / len(self.anchor) / (0.2 * reach).clamp_min(1e-9)


def map_grad(Y, target, views, w, draw):
    # the gradient of draw(Y, Z), with Z each point's sum of 1 / (1 + d^2) over the others,
    # and of the crowding errors of the views at weights w: one pass over the pairs for the
    # sums, a second one for the forces
    y = [v.contiguous() for v in Y.detach().unbind(1)]
    reach = [v.reach(Y) for v in views]
    t2 = [r.detach() ** 2 for r in reach]
    rows, refs = (y, target.ids, t2), (y, target.ids)
    Z, dZ, *counts = target.blocks.sum(pair_sums, rows, refs)
    Z.requires_grad_()
    c = [
        v.crowding(r.detach(), inside, u)
        for v, r, inside, u in zip(views, reach, counts[::2], w)
    ]
    gY, gZ = torch.autograd.grad(draw(Y, Z), [Y, Z])
    # the repulsion is scaled to hold the size of the map against the attraction; a force
    # from outside would do so too, but throw out the points at the edge
    out = (gY * (Y.detach() - Y.detach().mean(0))).sum()
    gZ = gZ * (out / (2 * (gZ * dZ).sum()).clamp_min(1e-30)).clamp_min(0)

    if c:
        crowd = sum((v * ring * r).sum() for v, ring, r in zip(c, counts[1::2], reach))
        gY = gY + torch.autograd.grad(crowd, Y)[0]

    args = (y, gZ, t2, c)

    return gY + torch.stack(target.blocks.sum(pair_forces, args, args), 1)
