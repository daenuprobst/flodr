import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.linalg import null_space
from scipy.optimize import curve_fit
from scipy.sparse import coo_matrix
from sklearn.decomposition import PCA

from .device import default_device, default_threads


def preprocess(
    X, n_components=50, seed=0, return_inverse=False, return_transform=False, whiten=1.0
):
    n_pcs = min(n_components, X.shape[1])
    pca = PCA(n_components=n_pcs, random_state=seed).fit(X.astype(np.float64))
    proj = pca.transform(X.astype(np.float64))
    mu, scale = proj.mean(0), (proj.std(0) + 1e-9) ** whiten
    X_std = ((proj - mu) / scale).astype(np.float32)
    out = [X_std]

    if return_inverse:
        out.append(lambda Z: pca.inverse_transform(np.asarray(Z) * scale + mu))

    if return_transform:
        out.append(
            lambda Xnew: (
                (pca.transform(np.asarray(Xnew).astype(np.float64)) - mu) / scale
            ).astype(np.float32)
        )

    return out[0] if len(out) == 1 else tuple(out)


# a class rather than closures, so a fitted model pickles
class Whitening:
    def __init__(self, pca, n_head, head_mu, head_sd, tail_v, tail_sd):
        self.pca, self.n_head = pca, n_head
        self.head_mu, self.head_sd = head_mu, head_sd
        self.tail_v, self.tail_sd = tail_v, tail_sd

    def to_raw(self, Zn):
        Zn = np.asarray(Zn, dtype=np.float32)
        head = Zn[:, : self.n_head] * self.head_sd + self.head_mu
        tail = Zn[:, self.n_head :] * self.tail_sd

        return (
            self.pca.mean_ + head @ self.pca.components_ + tail @ self.tail_v.T
        ).astype(np.float32)

    def to_coords(self, Xn):
        Xn = np.asarray(Xn, dtype=np.float32)
        head = (self.pca.transform(Xn) - self.head_mu) / self.head_sd
        tail = ((Xn - self.pca.mean_) @ self.tail_v) / self.tail_sd

        return np.hstack([head, tail]).astype(np.float32)


# R is orthogonal, so to_raw undoes the rotation and the inverse stays exact
class RotatedWhitening:
    def __init__(self, whitening, R):
        self.whitening, self.R = whitening, np.asarray(R, dtype=np.float32)
        self.n_head = self.R.shape[0]

    def to_raw(self, Zn):
        Zn = np.asarray(Zn, dtype=np.float32)
        h = self.n_head

        return self.whitening.to_raw(np.hstack([Zn[:, :h] @ self.R.T, Zn[:, h:]]))

    def to_coords(self, Xn):
        Z = self.whitening.to_coords(Xn)
        h = self.n_head

        return np.hstack([Z[:, :h] @ self.R, Z[:, h:]]).astype(np.float32)


def raw_coords(X, n_components=50, seed=0):
    X = np.asarray(X, dtype=np.float32)

    # PCA cannot return more components than it has samples
    n_head = min(n_components, X.shape[1] - 1, X.shape[0] - 1)

    pca = PCA(n_components=n_head, svd_solver="randomized", random_state=seed).fit(X)

    tail_v = null_space(pca.components_).astype(np.float32)
    proj = pca.transform(X)

    tail = (X - pca.mean_) @ tail_v

    head_mu, head_sd = proj.mean(0), proj.std(0) + 1e-9
    tail_sd = np.maximum(tail.std(0), 1e-2 * tail.std(0).max() + 1e-12)

    Z = np.hstack([(proj - head_mu) / head_sd, tail / tail_sd]).astype(np.float32)
    wh = Whitening(pca, n_head, head_mu, head_sd, tail_v, tail_sd)

    return Z, wh.to_raw, wh.to_coords


def knn_query(X, k, Q=None, extra=16, cells=2**25):
    # the k nearest rows of X for each row of Q, or for X itself without self. fp32 GEMM on
    # centred data picks k + extra candidates, re-ranked in float64; ties in index order
    n, dev, mean = len(X), X.device, X.mean(0)
    own = Q is None
    Xc = X - mean
    Qc = Xc if own else Q - mean
    Q = X if own else Q
    sq, m, out = (Xc**2).sum(1), min(k + extra, n - own), []

    for rows in torch.arange(len(Q), device=dev).split(max(1, cells // n)):
        d2 = torch.addmm(sq.expand(len(rows), n), Qc[rows], Xc.T, alpha=-2)

        if own:
            d2[torch.arange(len(rows), device=dev), rows] = math.inf

        cand = d2.topk(m, largest=False).indices.sort(1).values
        chunk = max(1, 2**22 // m // X.shape[1])

        for i, j in zip(rows.split(chunk), cand.split(chunk)):
            exact = ((Q[i, None].double() - X[j].double()) ** 2).sum(2)
            exact, order = exact.sort(dim=1, stable=True)
            out.append((exact[:, :k].sqrt(), j.gather(1, order)[:, :k]))

    return tuple(torch.cat(v) for v in zip(*out))


def _tensor(X, device=None):
    return torch.as_tensor(np.ascontiguousarray(X, np.float32), device=device)


def knn_search(Xp, k, exact=None, device=None, info=None):
    # always exact, exact=False is accepted for older code
    dev = torch.device(device or default_device())
    dist, idx = knn_query(_tensor(Xp, dev), k)

    if info is not None:
        info["knn"] = "gpu_exact" if dev.type == "cuda" else "cpu_exact"

    return dist.cpu().numpy(), idx.cpu().numpy()


def _smooth(d_clip, target, n_iter):
    # UMAP's bisection for each cell's kernel width, in blocks that fit the cache and
    # across the fit's threads; a cell's arithmetic does not depend on its block
    def block(d):
        m = len(d)
        lo, hi, sigma = np.zeros(m), np.full(m, np.inf), np.ones(m)

        for _ in range(n_iter):
            over = np.exp(-d / sigma[:, None]).sum(1) > target
            hi[over], lo[~over] = sigma[over], sigma[~over]
            sigma = np.where(over | np.isfinite(hi), (lo + hi) / 2, sigma * 2)

        return sigma

    blocks = [d_clip[s : s + 8192] for s in range(0, len(d_clip), 8192)]

    with ThreadPoolExecutor(default_threads()) as pool:
        return np.concatenate(list(pool.map(block, blocks)))


def fuzzy_knn_graph(
    Xp, k, n_iter=64, precomputed=None, return_dist=False, device=None, info=None
):
    n = len(Xp)

    if precomputed is not None:
        dist, idx = precomputed
        if dist.shape != (n, k) or idx.shape != (n, k):
            raise ValueError(
                f"precomputed must be two ({n},{k}) arrays, got "
                f"{dist.shape} and {idx.shape}"
            )
    else:
        dist, idx = knn_search(Xp, k, device=device, info=info)

    rho = dist[:, 0]
    d_clip = np.clip(dist - rho[:, None], 0, None)
    sigma = _smooth(d_clip, np.log2(k), n_iter)
    w_attr = np.exp(-d_clip / sigma[:, None])
    rows = np.repeat(np.arange(n), k)
    A = coo_matrix((w_attr.ravel(), (rows, idx.ravel())), shape=(n, n)).tocsr()
    B = (A + A.T - A.multiply(A.T)).tocoo()

    mask = B.row < B.col
    out = (
        idx,
        B.row[mask].astype(np.int64),
        B.col[mask].astype(np.int64),
        B.data[mask].astype(np.float32),
    )

    return out + (dist,) if return_dist else out


def find_ab(min_dist=0.1, spread=1.0):
    x_grid = np.linspace(0, spread * 3, 300)
    y_prof = np.where(x_grid < min_dist, 1.0, np.exp(-(x_grid - min_dist) / spread))
    (a, b), _ = curve_fit(
        lambda x, a, b: 1.0 / (1.0 + a * x ** (2 * b)),
        x_grid,
        y_prof,
        p0=[1.0, 1.0],
        maxfev=10000,
    )

    return float(a), float(b)


def global_pairs(Xp, count, rng):
    n = len(Xp)
    pair_i = rng.integers(0, n, count)
    pair_j = rng.integers(0, n, count)

    mask = pair_i != pair_j
    pair_i, pair_j = pair_i[mask], pair_j[mask]
    dist_hd = np.sqrt(((Xp[pair_i] - Xp[pair_j]) ** 2).sum(1))

    return pair_i, pair_j, dist_hd
