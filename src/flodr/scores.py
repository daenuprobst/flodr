import math

import numpy as np
import torch
from scipy.spatial import cKDTree

from .device import compiled

# sums over the pairs of a map of more points sample the far ones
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
