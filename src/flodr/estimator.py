import copy
import dataclasses
import numbers
import warnings

import numpy as np
import torch
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
)
from sklearn.utils import check_array, check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

from . import fidelity
from .data import find_ab, knn_query
from .device import default_device, exact_device, reproducible
from .train import TrainConfig, raw_recipe, train

# fast=True: the share of the steps
FAST = 0.3
# options that cut up and compiled the training step of 0.3.0, accepted without effect
IGNORED = {"edge_batch", "dist_chunk", "half_edges"}


def _has_density(est):
    # hides score and score_samples from hasattr without a density, as sklearn expects
    if not est.density:
        raise AttributeError(
            "score and score_samples need the density; refit with FloDR(density=True)"
        )

    return True


class FloDR(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    def __init__(
        self,
        n_components=2,
        *,
        w=2.0,
        density=True,
        max_iter=None,
        fast=False,
        random_state=0,
        device=None,
        verbose=True,
        advanced=None,
        axes=None,
    ):
        self.n_components = n_components
        self.w = w
        self.density = density
        self.max_iter = max_iter
        self.fast = fast
        self.random_state = random_state
        self.device = device
        self.verbose = verbose
        self.advanced = advanced
        self.axes = axes

    def __sklearn_tags__(self):
        tags, dev = super().__sklearn_tags__(), self.device or default_device()
        tags.transformer_tags.preserves_dtype = ["float32"]
        # neither the compiled CUDA step nor one on MPS is bitwise reproducible
        tags.non_deterministic = torch.device(dev).type != "cpu"

        return tags

    # a GPU fit pickles with its tensors on the CPU, so it loads on a machine without one
    def __getstate__(self):
        state = super().__getstate__()

        if "flow_" in state:
            state = dict(state, flow_=copy.deepcopy(self.flow_).cpu())

        return state

    # a model fitted on CUDA moves to the GPU while it is unpickled, when there is one
    def __setstate__(self, state):
        super().__setstate__(state)

        if "flow_" in state:
            dev = torch.device(exact_device(self._cfg.device))
            gone = dev.type == "cuda" and (dev.index or 0) >= torch.cuda.device_count()
            self._device = "cpu" if gone else str(dev)
            self.flow_.to(self._device)

    def _check_params(self):
        n, max_iter = self.n_components, self.max_iter

        if not (isinstance(n, numbers.Integral) and not isinstance(n, bool) and n >= 2):
            raise ValueError(
                f"n_components must be an int >= 2 (the embedding is the flow's first "
                f"n_components output dims), got {n!r}"
            )

        if not (isinstance(self.w, numbers.Real) and self.w >= 0):
            raise ValueError(f"w must be a number >= 0, got {self.w!r}")

        if self.axes not in (None, "hinge", "variance", "heat"):
            raise ValueError(
                f"axes must be None, 'hinge', 'variance' or 'heat', got {self.axes!r}"
            )

        if max_iter is not None and not (
            isinstance(max_iter, numbers.Integral) and max_iter >= 2
        ):
            raise ValueError(f"max_iter must be None or an int >= 2, got {max_iter!r}")

        if not isinstance(self.fast, (bool, np.bool_)):
            raise ValueError(f"fast must be True or False, got {self.fast!r}")

        if self.advanced is not None and not isinstance(self.advanced, dict):
            raise ValueError(f"advanced must be None or a dict, got {self.advanced!r}")

        fields = {f.name for f in dataclasses.fields(TrainConfig)} | {"iters"}
        bad = sorted(set(self.advanced or {}) - fields - IGNORED)

        if bad:
            raise ValueError(f"advanced keys {bad} are not TrainConfig fields")

    def _seed_from(self):
        rs = self.random_state

        if isinstance(rs, numbers.Integral):
            return int(rs)

        if isinstance(rs, np.random.Generator):
            return int(rs.integers(2**31 - 1))

        # None draws a fresh seed, as in sklearn
        return int(check_random_state(rs).randint(2**31 - 1))

    def _config(self, n):
        kw = dict(w=float(self.w), k=self.n_components, axes=self.axes)
        kw.update(seed=self._seed, device=self._device, **(self.advanced or {}))
        kw = {k: v for k, v in kw.items() if k not in IGNORED}
        iters = kw.pop("iters", None)

        if self.fast and not iters:
            # max_iter and advanced still win
            cfg = raw_recipe(n=n, **kw)
            iters = FAST * (cfg.draw_iters + cfg.score_iters)

        return raw_recipe(iters=self.max_iter or iters, n=n, **kw)

    def fit(self, X, y=None):
        self._check_params()
        X = validate_data(self, X, dtype=np.float32, order="C", ensure_min_samples=2)

        if (X == X[0]).all():
            raise ValueError("all rows are the same, there is nothing to map")

        self._seed = self._seed_from()
        self._device = default_device() if self.device is None else str(self.device)
        self._cfg = cfg = self._config(len(X))

        # narrower inputs are padded
        if cfg.pad <= X.shape[1] <= cfg.k:
            raise ValueError(
                f"n_components ({cfg.k}) must be smaller than the number of columns "
                f"({X.shape[1]})"
            )

        with reproducible(self._device, cfg.threads, not cfg.compile_edges):
            self.flow_, self.scores_, self.step_mode_, dist, idx = train(
                torch.from_numpy(X), cfg, self.verbose
            )

        self.knn_dist_, self.knn_idx_ = dist.cpu().numpy(), idx.cpu().numpy()
        cuda = self._device.startswith("cuda")
        self.knn_backend_ = "gpu_exact" if cuda else "cpu_exact"
        # double precision from here on: a cell and its latent then agree to 12 digits, in
        # any batch. A model fitted on MPS stays on the CPU for it
        self._device = exact_device(self._device)
        self.flow_.double()
        z = self.transform_latent(X)
        self.embedding_ = z[:, : cfg.k].astype(np.float32)
        self._X = X
        self.roundtrip_ = np.inf

        if np.isfinite(z).all():
            err = np.abs(self.inverse_latent(z) - X).max()
            self.roundtrip_ = float(err / max(float(X.std()), 1e-30))

        # the density is fitted without input noise
        self.density_sigma_ = 0.0
        self.n_iter_ = cfg.draw_iters + cfg.score_iters
        self._n_features_out = cfg.k
        bad = int((~np.isfinite(self.embedding_)).any(1).sum())

        # GPU fits vary between runs, so a refit at the same seed can succeed
        if bad:
            warnings.warn(
                f"the fit returned non-finite coordinates for {bad} of {len(X)} points; "
                "refit, at the same or another random_state",
                RuntimeWarning,
                stacklevel=2,
            )

        return self

    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_

    def _run(self, fn, X, chunk=2**12):
        # fn over the rows of X on the device of the model
        chunk, out = max(1, min(chunk, 2**25 // X.shape[1])), []

        with torch.no_grad():
            for i in range(0, len(X), chunk):
                x = torch.as_tensor(X[i : i + chunk], device=self._device)
                out.append(fn(x).cpu())

        return torch.cat(out).numpy()

    def _single(self):
        # several times as fast on a GPU, and only the round trip needs double precision
        return copy.deepcopy(self.flow_).float()

    def _check_rows(self, X):
        check_is_fitted(self)

        return validate_data(self, X, dtype=np.float32, order="C", reset=False)

    def _check_map(self, Y, name="Y", what="layout", width=None):
        check_is_fitted(self)
        width = width or self.n_components

        if isinstance(Y, torch.Tensor):
            Y = Y.detach().cpu().numpy()

        Y = check_array(Y, dtype=np.float64, order="C")

        if Y.shape[1] != width:
            raise ValueError(
                f"{name} has {Y.shape[1]} columns but the {what} has {width}"
            )

        return Y

    def transform(self, X):
        X, coords, flow = self._check_rows(X), self.flow_.axes.coords, self._single()

        return self._run(lambda x: flow.to_map(coords(x).float())[1], X)

    # maps differ in scale, so the placement runs on the map shrunk until its median
    # nearest-neighbour distance is 0.07, near that of the maps its kernel and step were set on
    def transform_opt(self, X, steps=200, lr=0.05):
        X, dev = self._check_rows(X), self._device
        X_fit, Xt = (torch.as_tensor(v, device=dev) for v in (self._X, X))
        c = 0.07 / float(self.flow_.gap)
        nn = knn_query(X_fit, min(15, len(X_fit)), Xt)[1]
        Y_nn = c * torch.as_tensor(self.embedding_, device=dev)[nn]
        a, b = find_ab(0.01)
        y = (c * torch.as_tensor(self.transform(X), device=dev)).requires_grad_(True)
        opt = torch.optim.Adam([y], lr=lr)

        for _ in range(steps):
            d2 = ((y[:, None] - Y_nn) ** 2).sum(-1)
            q = 1.0 / (1.0 + a * (d2 + 1e-6) ** b)
            opt.zero_grad()
            (-torch.log(q + 1e-6).mean()).backward()
            opt.step()

        return (y.detach() / c).cpu().numpy()

    # the full latent, layout first and then the residual; inverse_latent undoes it exactly
    def transform_latent(self, X):
        X, flow = self._check_rows(X), self.flow_

        return self._run(lambda x: flow(flow.axes.coords(x)), X)

    def inverse_latent(self, Z):
        check_is_fitted(self)
        flow = self.flow_
        Z = self._check_map(Z, "Z", "latent", flow.d)

        return self._run(lambda z: flow.axes.raw(flow.inverse(z)).float(), Z)

    # the mean of what lies at each position, which the network itself may place elsewhere
    def inverse_transform(self, Y):
        Y, flow = self._check_map(Y), self.flow_

        return self._run(lambda y: flow.axes.raw(flow.centre(y)).float(), Y)

    # the most likely input that the network places at each position. A row rests once a step
    # gains it less than the share tol; n_neighbors is accepted for older code
    def decode(self, Y, n_neighbors=15, tol=1e-3, max_steps=50):
        def zero(flow, y):
            return y.new_zeros(len(y), flow.d - flow.k)

        return self._decode_from(zero, Y, max_steps, tol)

    def _decode_from(self, start, Y, *args):
        # from the residuals start(flow, y)
        Y, flow = self._check_map(Y), self._single()

        def solve(y):
            y = y.float()

            return torch.cat([y, flow.solve_residual(y, start(flow, y), *args)], 1)

        return self.inverse_latent(self._run(solve, Y))

    # n_draws inputs per position, (n_draws, positions, columns): draws from the density of
    # its fibre, moved onto it like decode
    def sample(self, Y, n_draws=1, seed=0):
        Y, gen = self._check_map(Y), torch.Generator(device=self._device)
        gen.manual_seed(seed)

        def draw(flow, y):
            return flow.sample_residual(y, gen)

        X = self._decode_from(draw, np.tile(Y, (n_draws, 1)))

        return X.reshape(n_draws, len(Y), -1)

    # the directions in which the inputs at a position differ, as steps of one standard
    # deviation, widest first: (positions, directions, columns)
    def fibre_axes(self, Y):
        Y, flow = self._check_map(Y), self.flow_

        def directions(y):
            log_sd, M = flow.covariance(flow.decode(y))
            steps = M * torch.exp(log_sd[:, None, : flow.n_lead])
            steps = torch.nn.functional.pad(steps, (0, flow.d - flow.n_lead))
            steps = flow.axes.raw(steps.flatten(0, 1)) - flow.axes.mean
            steps = steps.view(len(y), M.shape[1], -1)
            _, S, Vh = torch.linalg.svd(steps, full_matrices=False)

            return (S[..., None] * Vh).float()

        return self._run(directions, Y, 1024)

    # log p(x) in whitened coordinates
    @available_if(_has_density)
    def score_samples(self, X):
        X, coords, flow = self._check_rows(X), self.flow_.axes.coords, self._single()

        return self._run(lambda x: flow.log_prob(coords(x).float()), X)

    # mean log density per sample, so GridSearchCV can select on held-out likelihood
    @available_if(_has_density)
    def score(self, X, y=None):
        return float(np.mean(self.score_samples(X)))

    def _need_density(self):
        check_is_fitted(self)

        if not self.density:
            raise ValueError("this needs the density; refit with FloDR(density=True)")

    def _layout_bounds(self):
        return self.embedding_.min(0), self.embedding_.max(0)

    def coverage_certificate(
        self, X=None, n_draws=199, margin=0.1, alpha=0.05, n_bins=14, min_pts=20
    ):
        self._need_density()

        if X is not None:
            X = self._check_rows(X)

        return fidelity.coverage_certificate(
            self, X, n_draws, margin, alpha, n_bins, min_pts
        )

    # ranks held-out cells by input distance to the draws, which also catches draws that are too
    # wide in input space
    def energy_certificate(
        self, X, n_draws=199, margin=0.1, alpha=0.05, precision_margin=0.02
    ):
        self._need_density()

        return fidelity.energy_certificate(
            self, self._check_rows(X), n_draws, margin, alpha, precision_margin
        )

    # where the decode is near-linear at the density's own spread
    def faithful_scale(
        self, X=None, h=(0.125, 0.25, 0.5, 1.0, 2.0), n_steps=4, threshold=0.25
    ):
        self._need_density()
        X = self._X if X is None else self._check_rows(X)

        return fidelity.faithful_scale(self, X, h, int(n_steps), threshold)
