import math

import torch
from torch.utils.checkpoint import checkpoint

from .device import host

# leading coordinates the network reads and models, and the rank of the residual's
# covariance beside its diagonal
N_LEAD, RANK = 256, 8
# sd of the map density's normal base in map sds, and of the marginal's proposal in gaps
BASE_WIDTH = PROPOSAL_WIDTH = 1.5
# rows the encoder takes at once, larger batches are checkpointed in chunks
CHUNK = 2**15


class Flow(torch.nn.Module):
    # x <-> (y, r), one network for both directions. In the coordinates of axes x = (b, c),
    # c the k least informative ones, which only fill the last digits of the map:
    #   y = encode(b) + gap * bend(c),  r = b - mean(y)
    # and back b = r + mean(y), then c from y - encode(b): a bijection for any weights, and
    # every (y, r) decodes to a point at y
    def __init__(self, axes, k, hid=512, depth=3):
        super().__init__()
        self.axes, self.d, self.k = axes, len(axes.sd) + axes.n_pad, k
        self.n_lead = min(N_LEAD, self.d - k)
        # the variance of the data
        self.var = float((axes.sd**2).sum())
        # a fresh unit of the first layer sees unit variance
        var = float((axes.sd[: self.n_lead] ** 2).sum())
        self.register_buffer("in_scale", torch.tensor((3 * self.n_lead / var) ** 0.5))
        # median nearest-neighbour distance on the map, and the map's mean and sd
        self.register_buffer("gap", torch.tensor(1.0))
        self.register_buffer("map_mean", torch.zeros(k))
        self.register_buffer("map_sd", torch.tensor(1.0))
        self.register_buffer("log_z", torch.tensor(0.0))
        # the residual's law is a scale mixture of one normal; log_widen adds the spread
        # that new points have beyond the fitted ones
        self.register_buffer("log_widen", torch.tensor(0.0))
        self.register_buffer("log_scales", torch.linspace(-3, 4, 141))
        self.register_buffer("log_weights", torch.zeros(141))

        self.enc_in = torch.nn.Linear(self.n_lead, hid)
        self.dec_in = torch.nn.Linear(k, hid)
        self.trunk = torch.nn.ModuleList(
            torch.nn.Linear(hid, hid) for _ in range(depth - 1)
        )
        self.enc_out = torch.nn.Linear(hid, k)
        # the mean and the height of the map carry the finest detail, so they read every
        # layer
        self.dec_mean = torch.nn.Linear(depth * hid, self.n_lead + 1)
        # log sds and covariance factor of the leading coordinates, one log sd for the rest
        self.cov_parts = [self.n_lead, RANK * self.n_lead, 1]
        self.dec_cov = torch.nn.Linear(hid, sum(self.cov_parts))
        # very large data have a tile for each part of the map, a network that adds the
        # detail there. The map is cut in two, each half in two and so on: across which
        # axis, where, and how wide the strip along a cut is that the tiles share
        self.tiles = torch.nn.ModuleList()
        self.register_buffer("sides", torch.zeros(0, dtype=torch.long))
        self.register_buffer("cuts", torch.zeros(0))
        self.register_buffer("strip", torch.tensor(1.0))

        # zero head: the map starts as the plane of the first k coordinates
        for p in self.enc_out.parameters():
            torch.nn.init.zeros_(p)

    @torch.no_grad()
    def init_scales(self, feats, far):
        # the first layer spans the scales from the spread of the data down to the distance
        # to far, a point at the edge of each neighbourhood, and every unit is centred on a
        # point
        w, b = self.enc_in.weight, self.enc_in.bias
        near = (feats - far).norm(dim=1)
        ratio = torch.ones((), device=feats.device)

        if near.any():
            ratio = (2 * feats.var(0).sum()).sqrt() / near[near > 0].median()

        w *= (ratio ** torch.linspace(0, 1, len(b), device=feats.device))[:, None]
        at = torch.randint(0, len(feats), (len(b),), device=feats.device)
        b.copy_(-(w * feats[at]).sum(1))

    @torch.no_grad()
    def widened(self, hid, feats, far_nn):
        # the same function with more hidden units, which nothing reads at first
        flow = Flow(self.axes, self.k, hid, len(self.trunk) + 1).to(feats.device)
        # axes may have been cut to single precision by now
        flow.in_scale.copy_(self.in_scale)
        flow.var = self.var
        flow.init_scales(feats, feats[far_nn])
        layers = (self.enc_in, *self.trunk, self.enc_out)

        for new, old in zip((flow.enc_in, *flow.trunk, flow.enc_out), layers):
            n_out, n_in = old.weight.shape
            new.weight[:n_out, n_in:] = 0
            new.weight[:n_out, :n_in] = old.weight
            new.bias[:n_out] = old.bias

        return flow

    def cut(self, y, n_tiles, strip):
        # median cuts of the map y across its longer side into n_tiles of as many points
        parts, sides, cuts = [y], [], []

        while len(parts) < 2 * n_tiles - 1:
            v = parts[len(cuts)]
            side = (v.amax(0) - v.amin(0)).argmax()
            cut = v[:, side].median()
            over = v[:, side] > cut
            # exact copies stay together, and nothing lies beyond a cut through them
            some = bool(over.any())
            sides.append(side)
            cuts.append(cut if some else cut + math.inf)
            parts += [v[~over], v[over] if some else v]

        self.sides, self.cuts, self.strip = torch.stack(sides), torch.stack(cuts), strip

    def shares(self, y):
        # the share of each tile at the positions y: all in its middle, and across the strip
        # along a cut one gives way to the other. They add up to 1, so nothing jumps there
        w = torch.ones_like(y[:, :1])

        while w.shape[1] <= len(self.cuts):
            at = slice(w.shape[1] - 1, 2 * w.shape[1] - 1)
            over = (y[:, self.sides[at]] - self.cuts[at]) / self.strip + 0.5
            over = over.clamp(0, 1)
            w = torch.stack([w * (1 - over), w * over], 2).flatten(1)

        return w

    def _hidden(self, h):
        out = [torch.tanh_(h)]

        for layer in self.trunk:
            out.append(torch.tanh_(layer(out[-1])))

        return out

    def plane(self, b):
        pad = (0, max(0, self.k - b.shape[1]))

        return torch.nn.functional.pad(b[:, : self.k], pad)

    def features(self, b):
        # leading coordinates along the principal axes, in the units of the data
        return self.in_scale * self.axes.units(b[:, : self.n_lead])

    def _offset(self, feats):
        return self.enc_out(self._hidden(self.enc_in(feats))[-1])

    def offset(self, feats):
        # the network's part of the map, on top of the start plane
        if len(feats) <= CHUNK:
            return self._offset(feats)

        kw = dict(use_reentrant=False, preserve_rng_state=False)

        return torch.cat(
            [checkpoint(self._offset, v, **kw) for v in feats.split(CHUNK)]
        )

    def place(self, plane, feats):
        # the network says where, and the tiles there add the detail
        y = plane + self.offset(feats)

        for tile, share in zip(self.tiles, self.shares(y).unbind(1)):
            at = share.nonzero()[:, 0]
            y = y.index_add(0, at, share[at, None] * tile.offset(feats[at]))

        return y

    def encode(self, b):
        return self.place(self.plane(b), self.features(b))

    def _dec_hidden(self, y):
        return self._hidden(self.dec_in((y - self.map_mean) / self.map_sd))

    def decode(self, y, y_cov=None):
        # the law of the residual at y: mean, log sds, covariance factor and the log sd of
        # the coordinates that are not modelled, then the unnormalised log density of the
        # map. y_cov reads the covariance at other positions
        h = self._dec_hidden(y)
        mean, height = self.dec_mean(torch.cat(h, 1)).split([self.n_lead, 1], 1)
        h_cov = h if y_cov is None else self._dec_hidden(y_cov)

        return mean, *self.dec_cov(h_cov[-1]).split(self.cov_parts, 1), height

    def map_height(self, y):
        # the last output of decode alone
        h = torch.cat(self._dec_hidden(y), 1)
        w, b = self.dec_mean.weight[-1:], self.dec_mean.bias[-1:]

        return torch.nn.functional.linear(h, w, b)[:, 0]

    def mean(self, law):
        # zero for the coordinates that are not modelled
        return torch.nn.functional.pad(law[0], (0, self.d - self.k - self.n_lead))

    def split(self, x):
        return x.to(self.gap.dtype).tensor_split([self.d - self.k], 1)

    def to_map(self, x):
        # b, y and the log-det of the bend: a tenth of a gap per sd up to 5 sds and a gap
        # beyond, so that the residual of another point, which misses y by several gaps,
        # still gives c of a normal size
        b, c = self.split(x)
        y = self.encode(b) + self.gap * (c - 0.9 * c.clamp(-5, 5))
        slope = torch.where(c.abs() < 5, 0.1 * self.gap, self.gap)

        return b, y, slope.log().sum(1)

    def unbend(self, miss):
        o = miss / self.gap

        return o + 9 * o.clamp(-0.5, 0.5)

    def forward(self, x):
        b, y, _ = self.to_map(x)

        return torch.cat([y, b - self.mean(self.decode(y))], 1)

    def inverse(self, z):
        y, r = z.to(self.gap.dtype).tensor_split([self.k], 1)
        b = r + self.mean(self.decode(y))

        return torch.cat([b, self.unbend(y - self.encode(b))], 1)

    def centre(self, y):
        # the mean of what lies at y, which the encoder itself may put elsewhere. c is 0, as it
        # would only make up for that, far from what the input has there
        b = self.mean(self.decode(y.to(self.gap.dtype)))

        return torch.nn.functional.pad(b, (0, self.k))

    def covariance(self, law, n=None):
        # S (I + M'M) S up to the point's own scale: the log sds in S, of the first n
        # coordinates or all, and the low-rank factor M
        _, log_sd, factor, log_rest, _ = law
        n_rest = (n or self.d - self.k) - self.n_lead
        log_sd = torch.cat([log_sd, log_rest.expand(-1, n_rest)], 1).clamp(-4, 4)
        M = factor.view(-1, RANK, self.n_lead) * torch.exp(-self.log_widen)

        return log_sd + self.log_widen, M

    def mahalanobis(self, law, r):
        # squared lengths of the residuals, and the log normaliser of their normal. The
        # coordinates that are not modelled share one sd, so a single column with their
        # norm can stand in for them
        log_sd, M = self.covariance(law, r.shape[1])
        s = r * torch.exp(-log_sd)
        eye = torch.eye(RANK, dtype=M.dtype, device=M.device)
        # on the host, as Metal solves small systems one at a time
        L = torch.linalg.cholesky_ex(host(eye + M @ M.mT)).L
        v = host(M @ s[:, : self.n_lead, None])
        u = torch.linalg.solve_triangular(L, v, upper=False)
        q = (s**2).sum(1) - (u**2).sum((1, 2)).to(s)
        n = self.d - self.k
        logdet = log_sd.sum(1) + (n - r.shape[1]) * log_sd[:, -1]
        logdet = logdet + L.diagonal(dim1=1, dim2=2).log().sum(1).to(s)

        return q, -logdet - n / 2 * math.log(2 * math.pi)

    def scale_terms(self, q):
        # per scale of the mixture its log weight times the density at squared length q
        n, inv = self.d - self.k, torch.exp(-2 * self.log_scales)

        return self.log_weights - n * self.log_scales - q[:, None] / 2 * inv

    def residual_log_prob(self, law, r):
        q, log_norm = self.mahalanobis(law, r)

        return log_norm + self.scale_terms(q).logsumexp(1)

    def map_log_prob(self, y, height):
        sd = BASE_WIDTH * self.map_sd
        v = (y - self.map_mean) / sd
        base = 0.5 * (v**2 + math.log(2 * math.pi)).sum(1)

        return height - self.log_z - base - self.k * torch.log(sd)

    def sample_residual(self, y, gen=None):
        log_sd, M = self.covariance(self.decode(y.to(self.gap.dtype)))
        n, kw = len(y), dict(dtype=M.dtype, device=y.device, generator=gen)
        r = torch.randn(n, log_sd.shape[1], **kw)
        r[:, : self.n_lead] += (torch.randn(n, 1, RANK, **kw) @ M)[:, 0]
        i = torch.multinomial(self.log_weights.exp(), n, True, generator=gen)

        return r * torch.exp(log_sd + self.log_scales[i][:, None])

    def solve_residual(self, y, r0, steps=50, tol=1e-3):
        # the most likely points at y: r close to r0, in the metric of the law, and c small,
        # which takes up what the encoder misses y by. The encoder is rough where no points
        # lie, so each Levenberg-Marquardt step tries several dampings and takes the best. A
        # row rests once a step lowers its cost by less than the share tol
        law, best = self.decode(y), r0.clone()
        at = torch.arange(len(y), device=y.device)
        eye = torch.eye(self.k, dtype=y.dtype, device=y.device)
        pad = (0, self.d - self.k - self.n_lead)

        for _ in range(steps):
            goal, start, r, rows = y[at], r0[at], best[at], [v[at] for v in law]
            mean, (log_sd, M) = self.mean(rows), self.covariance(rows)
            sd = torch.exp(log_sd)[:, None]

            def cost(miss, r):
                q = self.mahalanobis(rows, r - start)[0]

                return (self.unbend(miss) ** 2).sum(1) + q

            with torch.enable_grad():
                b = (mean + r).requires_grad_()
                out = self.encode(b)
                J = [
                    torch.autograd.grad(v.sum(), b, retain_graph=True)[0]
                    for v in out.unbind(1)
                ]

            # the slope of c, times the covariance of the law, and the way down
            miss = goal - out.detach()
            slope = torch.where(miss.abs() < self.gap / 2, 10, 1) / self.gap
            J = torch.stack(J, 1) * slope[..., None]
            C = J * sd
            low = C[..., : self.n_lead] @ M.mT @ M
            C = (C + torch.nn.functional.pad(low, pad)) * sd
            down = start - r + (self.unbend(miss)[:, None] @ C)[:, 0]
            first = least = cost(miss, r)
            S, Jd, to = C @ J.mT, J @ down[..., None], r

            for damp in (10.0**e for e in range(7)):
                v = torch.linalg.solve_ex(S + damp * eye, Jd)[0]
                new = r + (down - (v.mT @ C)[:, 0]) / damp
                q = cost(goal - self.encode(mean + new), new)
                to = torch.where((q < least)[:, None], new, to)
                least = torch.where(q < least, q, least)

            best[at] = to
            at = at[least < (1 - tol) * first]

            if not len(at):
                break

        return best

    def log_prob_parts(self, x):
        # y, then the terms of log p(x): log p(r | y), log p(y) and the log-det
        b, y, logdet = self.to_map(x)
        law = self.decode(y)
        lp_r = self.residual_log_prob(law, b - self.mean(law))

        return y, lp_r, self.map_log_prob(y, law[-1][:, 0]), logdet

    def log_prob(self, x, n_draws=256):
        if not self.axes.n_pad:
            return sum(self.log_prob_parts(x)[1:])

        # a padded input has no c of its own, so its density is the marginal over y, by
        # importance sampling around encode(b) from a t law with 2 degrees of freedom on
        # Sobol points
        b, k, out = self.split(x)[0], self.k, []
        centre, sd = self.encode(b), PROPOSAL_WIDTH * self.gap
        u = torch.quasirandom.SobolEngine(k + 1, scramble=True, seed=0).draw(n_draws)
        u = u.clamp(1e-6, 1 - 1e-6).to(b)
        const = math.lgamma(1 + k / 2) - k / 2 * math.log(2 * math.pi)

        for v in torch.special.ndtri(u[:, :k]) / (-u[:, k:].log()).sqrt():
            log_q = const - (1 + k / 2) * torch.log1p((v**2).sum() / 2)
            log_q = log_q - k * torch.log(sd)
            y = centre + sd * v
            law = self.decode(y)
            lp = self.map_log_prob(y, law[-1][:, 0])
            lp = lp + self.residual_log_prob(law, b - self.mean(law))
            out.append(lp - log_q)

        return torch.logsumexp(torch.stack(out), 0) - math.log(n_draws)
