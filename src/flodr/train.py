import copy
import math
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from .data import Axes, fuzzy_graph, knn_query
from .device import (
    StepGraphs,
    default_device,
    exact_device,
    random_below,
    reproducible,
)
from .heat import heat_coordinates, heat_rotation, hinge_rotation
from .model import BASE_WIDTH, CHUNK, N_LEAD, Flow
from .scores import (
    K_SCORE,
    N_MID,
    N_PAIRS,
    OCTAVES,
    PART,
    Neighbourhoods,
    PairBlocks,
    Target,
    components,
    heat_overlap,
    input_dist,
    leading_pcs,
    map_grad,
    map_knn,
    midpoint_gap,
    midpoint_knn,
    neighbour_gap,
    pair_dist,
    pair_sq,
    procrustes,
    rank_loss,
    ranks,
    take,
)

# the step counts hold up to N_REF points, which is also the most a regression step takes;
# of more than N_FULL points a random part draws the map, half as many
N_REF, N_FULL = 12_800, 200_000


def _ns5(G):
    # for a stack of matrices
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm(dim=(1, 2), keepdim=True) + 1e-7)
    transposed = X.shape[1] > X.shape[2]
    X = X.mT if transposed else X

    for _ in range(5):
        A = X @ X.mT
        X = torch.baddbmm(X, torch.baddbmm(A, A, A, beta=b, alpha=c), X, beta=a)

    return X.mT if transposed else X


class Muon:
    # parameters of one shape step as one stack, vectors by RMS-normalised momentum. ok, a
    # device bool, skips the step where False without a host sync
    def __init__(self, params, momentum=0.95, vector_ratio=0.05):
        self.momentum, self.vector_ratio = momentum, vector_ratio
        self.skipped = torch.zeros((), device=params[0].device)
        self.stacks, by_shape = [], {}

        for p in params:
            by_shape.setdefault(p.shape, []).append(p)

        for shape, ps in by_shape.items():
            M = torch.zeros((len(ps), *shape), device=ps[0].device)
            self.stacks.append((ps, M, torch.zeros_like(M)))

    @torch.no_grad()
    def step(self, ok, lr):
        self.skipped.add_(~ok)

        for ps, M, V in self.stacks:
            G = torch.where(ok, torch.stack([p.grad for p in ps]), 0.0)
            M.mul_(torch.where(ok, self.momentum, 1.0)).add_(G)

            if M.dim() == 3:
                U = _ns5(M) * max(1.0, M.shape[1] / M.shape[2]) ** 0.5 * lr
            else:
                V.mul_(torch.where(ok, 0.99, 1.0)).addcmul_(G, G, value=0.01)
                U = M / (V.sqrt() + 1e-8) * lr * self.vector_ratio

            torch._foreach_add_(ps, list((U * -ok.float()).unbind(0)))


@dataclass
class TrainConfig:
    hid: int = 512
    # hidden layers
    depth: int = 3
    # steps that draw the map by attraction and repulsion, for up to N_REF points, more with
    # the root of their number
    draw_iters: int = 500
    draw_lr: float = 0.048
    # distance of the 10th neighbours on the map in units of the kernel; an edge pulls most
    # at length 1, so at 10^(1/4) the 1st and the 10th neighbour are felt alike
    knn_scale: float = 10**0.25
    # fraction of draw_iters over which the kernel shrinks to that from the size of the map
    anneal_frac: float = 0.75
    # steps in which the map scores take over
    score_iters: int = 1000
    score_lr: float = 0.005
    # steps between two searches on the map
    eval_every: int = 20
    # steps of the points' own offsets, in distances to their 10th neighbour
    offset_lr: float = 0.1
    # steps in which the network learns where the points ended up, scaled like draw_iters
    fit_iters: int = 800
    fit_lr: float = 0.03
    # Muon step size of the way back, which takes score_iters steps
    inverse_lr: float = 0.008
    # share of geodesics in the global score; regions get up to as much, distances between
    # points the rest
    w_geo: float = 0.25
    # softness of "nearer than the k-th neighbour", in log distance
    tau: float = 0.1
    # weight of the neighbourhoods within random parts, which are wider, against 1 in total
    w_part: float = 0.35
    # while drawing, a point with another one's deviation from its neighbours added has to
    # stay in place: the weight, and the points per step
    w_mix: float = 0.1
    n_mix: int = 1024
    # least gain that counts in the weights of the scores
    min_gain: float = 0.003
    # densMAP's density term; trades neighbours for density preservation, so off by default
    w_dens: float = 0.0
    # inputs with fewer columns get k empty ones, so that none of their own has to fill the
    # last digits of the map
    pad: int = 30
    # torch CPU threads, None for the performance cores
    threads: int | None = None
    # False makes a CUDA fit repeat bit for bit, at a third more time
    compile_edges: bool = True
    # set by the estimator
    w: float = 2.0
    k: int = 2
    axes: str | None = None
    seed: int = 0
    device: str = field(default_factory=default_device)


def raw_recipe(seed=0, threads=None, iters=None, n=0, **overrides):
    # n: number of points. iters: total of draw_iters and score_iters; all phases scale with
    # it, and fewer steps are longer ones, up to twice
    cfg = TrainConfig(seed=seed, threads=threads, **overrides)
    n = n if n <= N_FULL else N_FULL // 2
    grow = max(1.0, n / N_REF) ** 0.5
    cfg.draw_iters = round(cfg.draw_iters * grow)

    if iters:
        share = iters / (cfg.draw_iters + cfg.score_iters)

        for name in ("draw_iters", "score_iters", "fit_iters"):
            setattr(cfg, name, max(1, round(share * getattr(cfg, name))))

        cfg.draw_lr *= min(2.0, max(1.0, 1 / share))
        cfg.score_lr *= min(2.0, max(1.0, 1 / share))

    return cfg


def _schedule(q):
    # a short warm-up, then a cosine down to 0
    return min(1.0, 0.1 + 10 * q) * (1 + math.cos(math.pi * q)) / 2


def _median(r):
    # of the distances r, without the zeros of exact copies
    return r.where(r > 0, torch.nan).nanmedian().nan_to_num(1)


def attraction(d2, w, overlap):
    # the share of an edge whose ends diffuse to the same points pulls at any length, the
    # rest lets go with its length: gaps open where the data have some, not between points
    # with the same neighbours
    a = w * overlap
    held = 2 * a.sum() * torch.log((a * (1 + d2).sqrt()).sum() / a.sum())

    return held + ((w - a) * torch.log1p(d2)).sum()


def _step(opt, params, lr):
    norm = torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step(torch.isfinite(norm), lr)


def _warn_skipped(opt, steps):
    skipped = int(opt.skipped)

    if skipped:
        warnings.warn(
            f"{skipped} of {steps} training steps had no finite gradient and were left "
            "out, so the map may be poor",
            RuntimeWarning,
            stacklevel=3,
        )


def _loop(steps, before, body, params, name, verbose=False):
    # before(t) sets what changes from step to step and returns the arguments of body, which
    # runs as a CUDA graph on a CUDA GPU
    graphs = StepGraphs(body, params) if params[0].is_cuda else None

    for t in tqdm(range(steps), name, leave=False, disable=None if verbose else True):
        phase = before(t)

        if graphs:
            graphs(phase)
            continue

        for p in params:
            p.grad = None

        body(*phase)

    for p in params:
        p.grad = None

    return "graph" if graphs and graphs.graphs else "eager"


class Trainer:
    # trains the encoder of flow on the coordinates x; edges is the neighbour graph (i, j, w)
    def __init__(self, flow, x, target, edges, cfg):
        dev, n = x.device, len(x)
        self.flow, self.target, self.edges, self.cfg = flow, target, edges, cfg
        self.dev, self.n = dev, n
        b = flow.split(x)[0]
        self.plane, self.feats = flow.plane(b), flow.features(b)
        self.Y = self.plane.clone()
        # the neighbour that sets the unit of the map, the 10th; of 20 points that one lies
        # across the map, so fewer than 200 take a nearer one
        self.k_unit = max(1, min(K_SCORE, round(n / 20)))
        # each point's own offset from the network's answer with its first and second moment,
        # its distance to the k_unit-th neighbour and the length of a step
        self.offset, self.m = torch.zeros_like(self.Y), torch.zeros_like(self.Y)
        self.v = torch.zeros((n, 1), device=dev)
        self.radius = torch.zeros(n, device=dev)
        self.pace = torch.zeros((), device=dev)
        flow.init_scales(self.feats, self.feats[target.idx[:, -1]])

        # large data are scored as a whole and in random parts
        parts = round(n / PART)
        self.views = [Neighbourhoods(target, 0)]

        if parts > 1:
            self.views.append(Neighbourhoods(target, parts))

        # what changes from step to step, as tensors, so that a CUDA graph reads it; blend is
        # how far the scores have taken over
        self.lr = torch.zeros((), device=dev)
        self.blend = torch.zeros((), device=dev)
        self.zoom = torch.ones((), device=dev)
        self.sizes = torch.zeros(OCTAVES, device=dev)
        self.pool_at = torch.zeros(1, dtype=torch.long, device=dev)
        self.window = torch.arange(N_PAIRS, device=dev)

        # errors: recall, false and lost neighbours per view, false gaps, the global one; now
        # and when the scores came in, and the weights that follow. Recall counts twice, the
        # global score by w
        shares = [1 - cfg.w_part, cfg.w_part] if parts > 1 else [1.0]
        prior = [share * v for share in shares for v in (2.0, 1.0, 1.0)]
        self.prior = torch.tensor(prior + [1.0, cfg.w / 2], device=dev)
        self.err = torch.zeros_like(self.prior)
        self.ref = torch.ones_like(self.prior)
        self.weight = torch.zeros_like(self.prior)

        # the attraction ranges over the log of n against a neighbourhood, and so does what
        # holds the map while it is drawn. recall says by what: the more the map keeps, the
        # more by the distance orders, the rest by the tightness
        self.log_range = max(1.0, math.log(n / 15))
        self.recall = torch.ones((), device=dev)
        self.mix = torch.zeros(min(n, cfg.n_mix), dtype=torch.long, device=dev)
        self.overlap = heat_overlap(target.idx[:, :15], *edges[:2])
        self._init_groups()

        # edges whose midpoints are checked in a step, and the neighbours there on the map
        self.mid = torch.zeros(4096, dtype=torch.long, device=dev)
        near = max(1, min(K_SCORE, n - 2))
        self.mid_idx = torch.zeros((3 * 4096, near), dtype=torch.long, device=dev)
        self.log_radii = None

        if cfg.w_dens:
            d2 = input_dist(target.X_full, *edges[:2]) ** 2
            self.log_radii = self.neighbour_radii(d2)

    def _init_groups(self):
        # mutual edges, between points among each other's 15 nearest, sorted by the group
        # that they connect: where a group's edges begin and how many it has
        n, dev, idx = self.n, self.dev, self.target.idx[:, :15]
        mutual = torch.cat(
            [
                (idx[v] == i[:, None, None]).any(2)
                for i, v in zip(self.target.ids.split(20_000), idx.split(20_000))
            ]
        )
        i, j = self.target.ids[:, None].expand_as(idx)[mutual], idx[mutual]
        label = components(i, j, n)
        group, order = label[i].sort(stable=True)
        name, size = torch.unique_consecutive(group, return_counts=True)
        self.mutual = i[order], j[order]
        self.group = torch.arange(len(size), device=dev).repeat_interleave(size)
        self.first = (size.cumsum(0) - size)[self.group]
        self.count = size[self.group]
        self.other = self.mutual[1].clone()
        # an edge that is not mutual counts as no shorter than chance
        self.share = size / idx.numel()
        # the second neighbour's distance in an even ball of the group's points, against its
        # radius, for the mean over its edges
        self.even = (2 / torch.bincount(label)[name]) ** (1 / self.cfg.k) / size
        self.X_lead = leading_pcs(self.target.X, 16)

    @property
    def params(self):
        layers = (self.flow.enc_in, self.flow.trunk, self.flow.enc_out)

        return [p for layer in layers for p in layer.parameters()]

    def neighbour_radii(self, d2):
        # log mean squared length of each point's edges, centred and scaled so that the
        # product of two is their correlation
        i, j, w = self.edges

        def total(v):
            out = torch.zeros(self.n, device=self.dev)

            return out.index_add(0, i, v).index_add(0, j, v)

        r = torch.log(total(w * d2) / total(w).clamp_min(1e-12) + 1e-8)

        return torch.nn.functional.normalize(r - r.mean(), dim=0)

    def mixed(self, of, by):
        # the points of, each with the deviation of one of by from its neighbours added: such
        # a row does not exist and belongs where its point is. Its plane and features
        near = self.target.idx[by, :K_SCORE]

        return [v[of] + v[by] - v[near].mean(1) for v in (self.plane, self.feats)]

    def regress(self, at, T, weight, steps, lr0, mix=False):
        # fits the network to the positions T of the points at. mix: also to mixed rows, so
        # that it generalises to new points
        goal, feats, opt = T - self.plane[at], self.feats[at], Muon(self.params)
        lr = torch.zeros((), device=self.dev)
        w_mix = torch.ones((), device=self.dev)
        unit = torch.ones((), device=self.dev)

        if mix:
            unit.copy_(_median(self.radius) ** 2)

        # the more real rows, the fewer mixed ones
        n_mix = 0

        if mix:
            n_mix = round(N_REF / 2 * min(1.0, N_REF / len(goal)) ** 0.5)
            n_mix = min(len(goal), n_mix)

        rows = torch.arange(min(len(goal), N_REF - n_mix), device=self.dev)
        of, by = (torch.arange(n_mix, device=self.dev) for _ in range(2))

        def before(t):
            lr.fill_(lr0 * _schedule(t / steps))
            w_mix.fill_((1 - t / steps) ** 2 * n_mix / len(rows))
            of.random_(len(goal))
            by.random_(len(goal))

            if len(rows) < len(goal):
                rows.random_(len(goal))

            return ()

        def body():
            miss = ((self.flow.offset(feats[rows]) - goal[rows]) ** 2).sum(1)
            loss = (weight[rows] * miss).mean() / unit

            if mix:
                plane, f = self.mixed(of, by)
                miss = ((plane + self.flow.offset(f) - T[of]) ** 2).sum(1)
                # a mixed row far off may have nothing to do with any point
                loss = loss + w_mix * torch.log1p(miss / unit).mean()

            loss.backward()
            _step(opt, self.params, lr)

        _loop(steps, before, body, self.params, "flodr, positions")
        _warn_skipped(opt, steps)

    def init_layout(self, steps=200):
        # fits the network to the start layout, rotated and scaled onto its own plane, and
        # weighs the three distance orders for each component by how far that layout is from
        # keeping them
        target, cfg, at = self.target, self.cfg, self.target.at
        T = None if cfg.axes else target.layout(cfg.k)

        if T is not None:
            P = self.plane[at]
            scale = (P - P.mean(0)).norm() / (T - T.mean(0)).norm()
            T = procrustes(T, P) * scale + P.mean(0)
            ones = torch.ones(len(T), device=self.dev)
            self.regress(at, T, ones, steps, cfg.fit_lr)

        # nothing reads the geodesics after this
        target.G = target.E = None

        with torch.no_grad():
            self.Y.copy_(self.plane + self.flow.offset(self.feats))
            self.comp_weight = self._order_weights(self.with_regions(self.Y))

    def _order_weights(self, V):
        target, w_geo, err = self.target, self.cfg.w_geo, []
        m = len(target.comp_size)

        for i, j, u in zip(*target.comp_pairs):
            g = target.pool_comp[i]
            n = torch.bincount(g, minlength=m)

            def mean(v):
                total = torch.zeros(m, device=self.dev).index_add(0, g, v)

                return total / n.clamp_min(1)

            # 1 - rho of each component, whose ranks spread as far as they do in the input
            var = mean(u**2) - mean(u) ** 2
            v = mean((ranks(pair_dist(V, i, j))[0] - u) ** 2)
            v = v / (2 * var.clamp_min(1e-4))
            v = torch.where(n > 0, v, err[0] if err else v)
            err.append(v.clamp(1e-4, 2))

        w_reg = w_geo * target.agree
        w_dist = 1 - w_geo - w_reg
        straight = (w_dist * err[0] + w_reg * err[2]) / (w_dist + w_reg)
        both = straight ** (1 - w_geo) * err[1] ** w_geo

        return torch.stack(
            [w_dist * both / straight, w_geo * both / err[1], w_reg * both / straight]
        )

    def with_regions(self, Y):
        # the points and after them the means of the regions, as the pools index them
        return torch.cat([Y, take(Y, self.target.regions).mean(1)])

    def rigid(self, Y):
        # Y, but a gradient on it only moves, rotates or scales whole components
        g, size = self.target.comp, self.target.comp_size

        def mean(v):
            total = torch.zeros((len(size), *v.shape[1:]), device=self.dev)
            total = total.index_add(0, g, v)

            return take(total / size.view(-1, *[1] * (v.dim() - 1)), g)

        c = mean(Y)
        z = Y - c
        z0 = z.detach()
        norm = mean((z0**2).sum(1)).clamp_min(1e-12)
        # the trace of M is 1 and carries the scale, its skew part is 0 and the rotation
        M = mean(z[:, :, None] * z0[:, None]) / norm[:, None, None]
        scale = M.diagonal(dim1=1, dim2=2).sum(1, True)

        return c + scale * z0 + ((M - M.mT) @ z0[:, :, None])[:, :, 0]

    def global_loss(self, Y):
        # the global score, as a term with its gradient and as what the map misses. Pairs
        # within components share one order, which holds shapes and sizes. Where components
        # go follows from the order of all distances and geodesics and from how evenly the
        # map stretches the geodesics, and moves them as rigid bodies
        target, w_geo, at = self.target, self.cfg.w_geo, self.window + self.pool_at
        i, j, u = (v[:, at] for v in target.comp_pairs)
        weight = self.comp_weight.gather(1, target.pool_comp[i])
        loss, err = rank_loss(pair_dist(self.with_regions(Y), i, j), u, weight)
        loss, err = loss.sum(), err.sum()

        if len(target.comp_size) > 1:
            i, j, u = (v[:, at] for v in target.all_pairs)
            d = pair_dist(self.rigid(Y), i, j)
            (l_dist, l_geo), stretch = rank_loss(d, u)[0], d[1] / target.geo[at]
            loss = loss + (1 - w_geo) * l_dist + w_geo * l_geo
            loss = loss + 1 - stretch.mean() / (stretch**2).mean().sqrt()

        return loss, err

    def draw(self, t=0):
        torch.randint(0, len(self.target.pairs[0]) - N_PAIRS, (1,), out=self.pool_at)
        torch.randint(0, self.n, (len(self.mix),), out=self.mix)

        # each mutual edge is held against a random end of its group, or its own where that
        # is its beginning
        i, j = self.mutual
        other = j[self.first + random_below(self.count)]
        self.other.copy_(torch.where(other == i, j, other))

        if t % 10 == 0:
            self.target.blocks.partition(self.Y)

        self.target.blocks.resample()

    def infonce(self, Y, Z):
        # over the graph, each end against all other points; Z sums 1 / (1 + d^2) over them
        i, j, w = self.edges
        d2 = pair_sq(Y, i, j)
        p = 1 / (1 + d2)
        neg = torch.log(p + take(Z, i)) + torch.log(p + take(Z, j))

        return attraction(d2, w, self.overlap) + (w * 0.5 * neg).sum()

    def tightness(self, Y):
        # log mean length of a group's mutual edges against random pairs of the group. Both
        # are bounded, so that groups neither shrink to dots nor fly apart: an edge is short
        # enough at the second neighbour's distance in an even ball, and only pairs that the
        # map has closer than the input count
        i, j = self.mutual

        def total(v):
            return torch.zeros_like(self.share).index_add(0, self.group, v)

        near, apart = pair_dist(Y, i, j), pair_dist(Y, i, self.other)

        with torch.no_grad():
            d_in, whole = pair_dist(self.X_lead, i, self.other), total(apart)
            # a map just like the input counts all of them
            limit = 1.001 * d_in * whole[self.group]
            close = apart * total(d_in)[self.group] <= limit
            even = (self.even * whole)[self.group]

        ratio = total(torch.maximum(near, even)) / total(apart * close)

        return self.share @ ratio.log()

    def gap_loss(self, Y):
        # how much emptier the map is than the input at the midpoints of edges
        i, j, gap = (v[self.mid] for v in self.target.mid)
        v = (midpoint_gap(Y, i, j, self.mid_idx) - gap).clamp_min(0)

        return ((1 + v**2).sqrt() - 1).mean()

    def forward(self):
        # the network's map, and in the same pass where it puts the mixed rows
        rows = zip((self.plane, self.feats), self.mixed(self.mix, self.mix.roll(1)))
        plane, feats = (torch.cat(v) for v in rows)

        return (plane + self.flow.offset(feats)).split([self.n, len(self.mix)])

    def mix_loss(self, Y, Y_mix):
        # against the distances to the points' neighbours, so that shrinking does not help
        i = self.mix
        near = pair_sq(Y, i[:, None], self.target.idx[i, :K_SCORE])
        unit = torch.log(near + 1e-12).mean().exp()

        return torch.log1p(((Y_mix - take(Y, i)) ** 2).sum(1) / unit).mean()

    def step(self, scoring):
        cfg = self.cfg
        Y, Y_mix = self.forward()
        self.Y.copy_(Y.detach() + self.offset)
        # the losses act on the map with the offsets, in units of the kernel
        at, fade = (self.zoom * self.Y).requires_grad_(), 1 - self.blend
        l_glob, err = self.global_loss(at)
        # a step gone wrong must not stay in the running mean
        self.err[-1] += 0.05 * (err - self.err[-1]).nan_to_num()
        hold = cfg.w * l_glob + 0.55 * (1 - self.recall) * self.tightness(at)
        views, w = self.views if scoring else (), self.blend * self.weight
        loss = fade * self.log_range * self.recall * hold + w[-1] * l_glob

        if scoring:
            loss = loss + w[-2] * self.gap_loss(at)

        if self.log_radii is not None:
            corr = self.neighbour_radii(pair_sq(at, *self.edges[:2])) @ self.log_radii
            loss = loss - 2 * cfg.w_dens * (fade + w[0] * len(self.views)) * corr

        def draw(y, Z):
            return fade * self.infonce(y, Z)

        G = map_grad(at, self.target, views, w[2:-2:3], draw)
        G = G + torch.autograd.grad(loss, at)[0]
        G = self.zoom * (
            G
            + sum(
                v.recall_grad(at.detach(), self.sizes, cfg.tau, u)
                for v, u in zip(views, w.split(3))
            )
        )

        l_mix = cfg.w_mix * fade * self.mix_loss(Y, Y_mix)
        torch.autograd.backward([Y, l_mix], [G, None])
        _step(self.opt, self.params, self.lr)
        self.move(G)

    @torch.no_grad()
    def move(self, G):
        # all offsets take steps of about one length, as points under a weak pull are as far
        # from their places as the others
        G = G.nan_to_num()
        self.m.lerp_(G, 0.1)
        self.v.lerp_((G**2).sum(1, True), 0.05)
        self.offset.sub_(self.pace * self.m / (self.v.sqrt() + 1e-30))

    @torch.no_grad()
    def evaluate(self, which):
        # new points for some views, their neighbours on the current map and the errors there
        self.Y.copy_(self.flow.place(self.plane, self.feats) + self.offset)

        for c in which:
            self.views[c].resample()
            self.err[3 * c : 3 * c + 3] = self.views[c].evaluate(self.Y)

        if 0 in which:
            kth = self.views[0].found[:, self.k_unit - 1]
            self.radius.copy_((self.Y - self.Y[kth]).norm(dim=1))

        torch.randint(0, len(self.target.mid[0]), (len(self.mid),), out=self.mid)
        i, j = (v[self.mid] for v in self.target.mid[:2])
        self.mid_idx.copy_(midpoint_knn(self.Y, self.views[0].found, i, j))
        self.err[-2] = self.gap_loss(self.Y)

    @torch.no_grad()
    def rescale(self, q):
        # the unit of the kernel: over q from 0 to 1 it shrinks from the size of the map to
        # the k_unit-th neighbour's distance over knn_scale, so the attraction arranges the
        # whole first and then ever smaller neighbourhoods
        n, r = self.n, []
        some = self.Y[torch.randint(0, n, (1000,), device=self.dev)]

        for v in some.split(max(1, 2**22 // n)):
            d2 = sum(
                (a[:, None] - b) ** 2 for a, b in zip(v.unbind(1), self.Y.unbind(1))
            )
            top = d2.topk(min(self.k_unit + 1, n), largest=False)
            r.append(top.values[:, -1])

        size = (self.k_unit / n) ** (0.5 * (1 - q)) * self.cfg.knn_scale**q
        self.zoom.copy_(size / _median(torch.cat(r).sqrt()))

    def before_draw(self, t):
        cfg, q = self.cfg, t / self.cfg.draw_iters
        rise = 0.04 + 0.48 * (1 - math.cos(math.pi * q / 0.3))
        fall = (1 + math.cos(math.pi * (q - 0.3) / 0.7)) / 2
        self.lr.fill_(cfg.draw_lr * (rise if q < 0.3 else fall))
        self.draw(t)

        if t % 10 == 0:
            self.rescale(min(1, q / cfg.anneal_frac))

        if t and t % max(1, cfg.draw_iters // 10) == 0:
            self.evaluate([0])
            self.recall.lerp_(1 - self.views[0].lost, 0.3)

        # the network arranges the whole before the points get offsets of their own
        self.pace.copy_(cfg.offset_lr * fall * (q >= 0.5) * _median(self.radius))

        return (False,)

    def before_score(self, t, rng):
        cfg, q, views = self.cfg, t / self.cfg.score_iters, self.views
        self.blend.fill_((t + 1) / cfg.score_iters)
        self.draw(t)

        if t % 10 == 0:
            self.rescale(1)

        self.lr.copy_(cfg.score_lr * _schedule(q) / self.zoom)

        if t % cfg.eval_every == 0:
            # the views take turns
            self.evaluate(
                [t // cfg.eval_every % len(views)] if t else range(len(views))
            )

            if t == 0:
                self.ref.copy_(self.err)

            # Nash bargaining: the largest product of the gains needs neither units nor
            # targets. Its log continues below 0 with the same slope and curvature, so a
            # score that falls behind its start is pulled back
            gain = self.ref - self.err
            w = self.prior * (1 + (-gain).clamp_min(0) / cfg.min_gain)
            w = w / (gain.clamp_min(0) + cfg.min_gain)
            self.weight.copy_(w * 20 / (w * self.ref).sum())

        self.pace.copy_(cfg.offset_lr * _schedule(q) * _median(self.radius))
        low = 2 ** np.arange(OCTAVES)
        sizes = np.minimum(rng.integers(low, 2 * low), self.target.idx.shape[1])
        self.sizes.copy_(torch.as_tensor(sizes))

        for v in views:
            torch.randint(0, v.k, (len(v.pick),), out=v.pick)

        return (True,)

    def run(self, verbose):
        cfg, rng = self.cfg, np.random.default_rng(self.cfg.seed)
        steps = cfg.draw_iters + cfg.score_iters
        self.init_layout()
        self.opt = Muon(self.params)

        def before(t):
            if t < cfg.draw_iters:
                return self.before_draw(t)

            return self.before_score(t - cfg.draw_iters, rng)

        name = f"flodr n={self.n}"
        mode = _loop(steps, before, self.step, self.params, name, verbose)
        _warn_skipped(self.opt, steps)

        with torch.no_grad():
            self.Y.copy_(self.plane + self.flow.offset(self.feats) + self.offset)

        return mode

    def add_tiles(self, x, part, dist, idx, verbose=False):
        # adds the detail of all points x to the network, of which this trainer has drawn the
        # random part. One network cannot hold it, its weights would have to grow with the
        # number of points. So the map is cut into tiles of about as many points as the usual
        # width holds, with a network each, and these go through the second half of a drawing
        # with all points on one map
        cfg, flow, dev, n = self.cfg, self.flow.requires_grad_(False), self.dev, len(x)
        n_tiles = 2 ** round(math.log2(n / (2 * N_REF)))
        i, j, w = fuzzy_graph(dist, idx)
        x, part, idx, i, j, w = (v.to(dev) for v in (x, part, idx, i, j, w))
        full = copy.copy(self)
        full.n, full.zoom = n, self.zoom.clone()
        full.edges, full.overlap = (i, j, w / w.sum()), heat_overlap(idx, i, j)
        ids, blocks = torch.arange(n, device=dev), PairBlocks(n, dev, drawn=4)
        full.target = SimpleNamespace(idx=idx, ids=ids, blocks=blocks)
        batches = []

        with torch.no_grad():
            b = flow.split(x)[0]
            full.plane, full.feats = flow.plane(b), flow.features(b)
            full.Y = start = flow.place(full.plane, full.feats)
            full.rescale(1)
            flow.cut(start, n_tiles, K_SCORE * cfg.knn_scale / full.zoom)
            hid = round(cfg.hid * max(1.0, n / n_tiles / (2 * N_REF)) ** 0.5)

            for share in flow.shares(start).unbind(1):
                at = share.nonzero()[:, 0]
                tile = Flow(flow.axes, cfg.k, hid, cfg.depth).to(dev)
                # the network of the whole map says what lies at a position
                del tile.dec_in, tile.dec_mean, tile.dec_cov
                flow.tiles.append(tile)
                batches += [(tile, v, share[v, None]) for v in at.split(CHUNK)]

                if len(at) > 1:
                    tile.init_scales(full.feats[at], full.feats[idx[at, -1]])

        rows, share = (torch.cat([v[c] for v in batches]) for c in (1, 2))
        params = list(flow.tiles.parameters())
        opt, kw = Muon(params), dict(use_reentrant=False, preserve_rng_state=False)
        # as many as a whole drawing of one tile's points takes, whose first half the part
        # has done
        steps = max(1, round(cfg.draw_iters * (n / n_tiles / self.n) ** 0.5))

        def answer(tile, at):
            return tile.offset(full.feats[at])

        for t in tqdm(
            range(steps),
            f"flodr n={n}",
            leave=False,
            disable=None if verbose else True,
        ):
            q = (1 + t / steps) / 2

            # half precision does for the detail. The gradient has to be that of the map as
            # it is now: with one that is a step old the networks learn far less
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                detail = torch.cat(
                    [checkpoint(answer, tile, at, **kw) for tile, at, _ in batches]
                )
                Y = start.index_add(0, rows, share * detail.float())

            full.Y = Y.detach()

            if t % 10 == 0:
                full.rescale(min(1, q / cfg.anneal_frac))
                blocks.partition(full.Y)
                i = torch.randint(0, n, (2 * N_MID,), device=dev)
                j = idx[i, torch.randint(0, idx.shape[1], (2 * N_MID,), device=dev)]
                gap = [
                    neighbour_gap(full.feats, idx, a, b)
                    for a, b in zip(i.split(2**14), j.split(2**14))
                ]
                full.target.mid = i, j, torch.cat(gap)
                full.mid, full.mid_idx = slice(None), blocks.midpoint_knn(full.Y, i, j)

            blocks.resample()
            self.draw(t)
            full.mix = part[self.mix]
            Y_mix = flow.place(*full.mixed(full.mix, full.mix.roll(1)))
            at = (full.zoom * full.Y).requires_grad_()
            drawn = at[part]
            hold = cfg.w * self.global_loss(drawn)[0]
            hold = hold + 0.55 * (1 - self.recall) * self.tightness(drawn)
            loss = math.log(n / 15) * self.recall * hold + full.gap_loss(at)
            G = map_grad(at, full.target, (), (), full.infonce)
            G = full.zoom * (G + torch.autograd.grad(loss, at)[0])
            l_mix = cfg.w_mix * full.mix_loss(Y, Y_mix)
            torch.autograd.backward([Y, l_mix], [G, None])
            fall = (1 + math.cos(math.pi * (q - 0.3) / 0.7)) / 2
            self.lr.fill_(cfg.draw_lr * fall)
            _step(opt, params, self.lr)

            for p in params:
                p.grad = None

        _warn_skipped(opt, steps)

    def fit_positions(self):
        # the network learns where the points ended up, and where new ones belong. More
        # points take more steps, and more units to hold their positions
        cfg, T = self.cfg, self.Y.clone()
        hid = round(cfg.hid * max(1.0, min(self.n, N_FULL) / (2 * N_REF)) ** 0.5)
        steps = round(cfg.fit_iters * max(1.0, self.n / N_REF) ** 0.5)

        if hid > cfg.hid:
            self.flow = self.flow.widened(hid, self.feats, self.target.idx[:, -1])

        # misses count against the distance to the neighbours
        unit, params = _median(self.radius), self.params
        weight = 1 / (self.radius / unit).clamp_min(0.02)

        @torch.no_grad()
        def missed():
            d = (self.plane + self.flow.offset(self.feats) - T).norm(dim=1)

            return float((weight * d).median() / unit)

        miss = missed()

        # rounds of ever smaller steps until the median miss is a fiftieth of that distance;
        # a round whose steps are too long for what the network already holds is undone
        for r in range(3):
            if miss <= 0.02:
                break

            held = [p.detach().clone() for p in params]
            n_steps = cfg.fit_iters if r else steps
            self.regress(slice(None), T, weight, n_steps, cfg.fit_lr / 4**r, mix=True)
            now = missed()

            if now < miss:
                miss = now
                continue

            with torch.no_grad():
                torch._foreach_copy_(params, held)

        return self.flow

    def scores(self):
        self.offset.zero_()
        self.evaluate(range(len(self.views)))
        i, j, u = self.target.pairs
        err = rank_loss(pair_dist(self.Y, i, j), u)[1]
        names = ("neighbours", "trustworthiness", "continuity", "distances")
        errors = (self.views[0].lost, self.err[1], self.err[2], err)

        return {name: 1 - float(e) for name, e in zip(names, errors)}


def fit_density(flow, x, steps, lr0, batch=1024, near=1.3, wide=10.0, verbose=False):
    # the likelihood of the points x given their positions, and of the positions. The trunk
    # stays fixed, so the map does not change. near, wide: widths in gaps of the noise on the
    # positions, for the mean and for the covariance, which has many more outputs and would
    # memorise a few points
    k, n, dev = flow.k, len(x), x.device

    with torch.no_grad():
        b, y, _ = flow.to_map(x)
        # only the norm of the coordinates that are not modelled counts
        tail = b[:, flow.n_lead :].norm(dim=1, keepdim=True)
        b = torch.cat([b[:, : flow.n_lead], tail], 1)
        flow.map_mean.copy_(y.mean(0))
        flow.map_sd.copy_(y.std(0).mean())
        flow.log_widen.zero_()
        flow.log_weights.copy_((-(flow.log_scales**2) / 2).log_softmax(0))

        # units of the first layer are waves of all lengths down to the gap, each centred on
        # a point
        W = torch.randn_like(flow.dec_in.weight)
        top = math.log(max(1.0, float(flow.map_sd / flow.gap)))
        freq = torch.empty(len(W), 1, device=dev).uniform_(math.log(0.5), top)
        flow.dec_in.weight.copy_(W / W.norm(dim=1, keepdim=True) * freq.exp())
        at = y[torch.randint(0, n, (len(W),), device=dev)]
        phase = flow.dec_in.weight * (at - flow.map_mean) / flow.map_sd
        flow.dec_in.bias.copy_(-phase.sum(1))

        # the same normal law at every position to start with
        for p in (*flow.dec_mean.parameters(), *flow.dec_cov.parameters()):
            p.zero_()

        flow.dec_cov.weight[flow.n_lead : -1].normal_(std=1e-3)

    flow.requires_grad_(False)
    layers = (flow.dec_in, flow.dec_mean, flow.dec_cov)
    params = [p.requires_grad_(True) for layer in layers for p in layer.parameters()]
    opt, lr = Muon(params), torch.zeros((), device=dev)
    # a tenth of the points stays out
    out, used = torch.randperm(n, device=dev).tensor_split(
        [min(10_000, max(1, n // 10))]
    )
    rows = torch.zeros(batch, dtype=torch.long, device=dev)
    noise, chi = torch.zeros(batch, k, device=dev), torch.zeros(batch, 1, device=dev)
    base = torch.zeros(4096, k, device=dev)

    def height(v):
        return flow.map_height(flow.map_mean + BASE_WIDTH * flow.map_sd * v)

    def residual(at, mean):
        return b[at] - torch.nn.functional.pad(mean, (0, 1))

    def before(t):
        lr.fill_(lr0 * _schedule(t / steps))
        rows.copy_(used[torch.randint(0, len(used), (batch,), device=dev)])
        noise.normal_()
        chi.exponential_()
        base.normal_()

        return ()

    def body():
        # heavy-tailed noise, now and then much wider than its scale
        at = (y[rows] + v * flow.gap * noise / chi.sqrt() for v in (near, wide))
        law = flow.decode(*at)
        r = residual(rows, law[0])
        # plus the error of the mean as a share of the variance
        miss = (flow.axes.units(r[:, : flow.n_lead]) ** 2).sum(1).mean() / flow.var
        lp = (flow.residual_log_prob(law, r) + law[-1][:, 0]).mean()
        ((torch.logsumexp(height(base), 0) - lp) / flow.d + miss).backward()
        _step(opt, params, lr)

    _loop(steps, before, body, params, "flodr, density", verbose)
    _warn_skipped(opt, steps)
    flow.requires_grad_(False)

    with torch.no_grad():
        h = [height(torch.randn(2**14, k, device=dev)) for _ in range(16)]
        h = torch.cat(h)
        flow.log_z.copy_(torch.logsumexp(h, 0) - math.log(len(h)))

        # new points are less likely than fitted ones: on those left out, the width that
        # suits them best whatever their scales, then the scales. All scales together count
        # as one more point, so none is impossible
        law, each = flow.decode(y[out]), 1 / len(flow.log_scales)
        r, best = residual(out, law[0]), (-math.inf, 0.0)
        flow.log_weights.fill_(math.log(each))

        for v in torch.linspace(-2, 2, 41).tolist():
            flow.log_widen.fill_(v)
            best = max(best, (float(flow.residual_log_prob(law, r).mean()), v))

        flow.log_widen.fill_(best[1])
        q = flow.mahalanobis(law, r)[0]

        # EM; more rounds would memorise the points
        for _ in range(3):
            p = flow.scale_terms(q).softmax(1).sum(0)
            flow.log_weights.copy_(((p + each) / (len(q) + 1)).log())


def train(X, cfg, verbose=False, edges=None):
    # X best lies on the CPU, the device then holds only what a phase needs. edges replaces
    # UMAP's graph. Returns the flow, the scores, how the steps ran and the 15 nearest
    # neighbours, distances first
    torch.manual_seed(cfg.seed)
    # above N_FULL points a random part draws the map, then all others join it
    X_all, part = X, None

    if len(X) > N_FULL and not edges:
        part = torch.randperm(len(X), device=X.device)[: N_FULL // 2]

    # fewer rows at a time where they are wide
    chunks = X.split(max(1, min(2**12, 2**25 // X.shape[1])))
    # the network trains on cfg.device, in single precision. The rest needs double precision
    # or decompositions, so without them there the CPU takes it
    home = exact_device(cfg.device)
    X = (X if part is None else X[part]).to(home)
    n, tf32 = len(X), torch.backends.cuda.matmul.allow_tf32
    dist, idx = knn_query(X, min(30, n - 1))
    knn = dist[:, :15], idx[:, :15]
    # median nearest-neighbour distance without exact copies
    gap = input_dist(X, torch.arange(n, device=X.device), idx[:, 0])
    gap = gap[gap > 0]
    floor = 0.01 * float(gap.median()) if len(gap) else 1e-12

    def heat(Z):
        args = (v.cpu() for v in knn)
        P = heat_coordinates(*args, cfg.k, X.device, cfg.seed, "farthest", X.cpu())

        return heat_rotation(Z.cpu(), P)

    def hinge(Z):
        return hinge_rotation(Z, X, cfg.k)

    start = {"heat": heat, "hinge": hinge}.get(cfg.axes)
    axes = Axes(X, cfg.k, N_LEAD, floor, cfg.pad, start)
    flow = Flow(axes, cfg.k, cfg.hid, cfg.depth)
    flow.axes = copy.deepcopy(axes).float()
    flow.to(cfg.device)
    n_lead = max(N_LEAD, cfg.k)

    def coords(m=None):
        return torch.cat([axes.coords(v.to(home))[:, :m].float() for v in chunks])

    # the map needs no more of a point than the encoder reads
    x = coords(n_lead) if part is None else coords(n_lead)[part]
    lead = axes.units(x[:, : min(N_LEAD, X.shape[1])])
    i, j, w = edges or fuzzy_graph(*knn)
    X, dist, idx, lead, x, i, j, w = (
        v.to(cfg.device) for v in (X, dist.float(), idx, lead, x, i, j, w / w.sum())
    )
    target = Target(X, dist, idx, lead)
    # full fp32 precision gains nothing here
    torch.backends.cuda.matmul.allow_tf32 = True

    try:
        trainer = Trainer(flow, x, target, (i, j, w), cfg)
        # the trainer keeps what it needs of them
        X = x = lead = target = None
        mode = trainer.run(verbose)

        if part is None:
            flow = trainer.flow = trainer.fit_positions()
        else:
            knn = knn_query(X_all.to(home), 15)
            trainer.add_tiles(coords(n_lead), part, *knn, verbose)

        scores = trainer.scores()
        del trainer
        x = coords().to(cfg.device)

        with torch.no_grad():
            y = flow.encode(flow.split(x)[0])
            gap = (y - y[map_knn(y, 1)[:, 0]]).norm(dim=1)

            # exact copies only leave the gap as it is
            if gap.any():
                flow.gap.copy_(gap[gap > 0].median())

        fit_density(flow, x, cfg.score_iters, cfg.inverse_lr, verbose=verbose)
        flow.to(home).axes.double().load_state_dict(axes.state_dict())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        # or PyTorch keeps the memory of the fit from other programs
        torch.cuda.empty_cache()

        if home != str(cfg.device):
            torch.mps.empty_cache()

    return flow, scores, mode, *knn


def train_flodr(
    Xp,
    ei,
    ej,
    cfg,
    rng=None,
    return_model=False,
    w=None,
    stress_X=None,
    progress=False,
    noise_sd=None,
):
    # fits stress_X, or Xp without it, on the given graph. rng and noise_sd are accepted for
    # older code: the seed is cfg.seed, and the density needs no noise
    dev = exact_device(cfg.device)
    X = np.ascontiguousarray(Xp if stress_X is None else stress_X, np.float32)
    X = torch.as_tensor(X, device=dev)
    i, j = (
        torch.as_tensor(np.asarray(v), dtype=torch.long, device=dev) for v in (ei, ej)
    )
    w = np.ones(len(i)) if w is None else np.asarray(w)
    w = torch.as_tensor(w, dtype=torch.float32, device=dev)

    with reproducible(cfg.device, cfg.threads, not cfg.compile_edges):
        flow = train(X, cfg, progress, (i, j, w))[0].double()

        with torch.no_grad():
            Z = flow(flow.axes.coords(X))
            Y = Z[:, : cfg.k]
            both = flow.inverse(Z), flow.centre(Y)
            back, mean = (flow.axes.raw(v) - X for v in both)
            size = (X - X.mean(0)).norm(dim=1).mean()
            recon = {cfg.k: float(mean.norm(dim=1).mean() / size)}
            out = (Y.float().cpu().numpy(), float(back.abs().max()), recon)

    return (*out, flow) if return_model else out
