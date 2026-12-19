# The coordinates that the network reads: a PCA that inverts exactly, for new points too.

import pytest
import torch

from flodr.data import Axes


def start(Z):
    # any rotation of the leading axes
    m = Z.shape[1]
    return torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))[0]


# columns, map dimensions, pad below, rotated start
@pytest.mark.parametrize(
    "d, k, pad, start",
    [(40, 2, 30, None), (40, 3, 30, start), (7, 2, 30, start), (7, 2, 0, None)],
    ids=["wide", "three", "padded", "unpadded"],
)
def test_axes(d, k, pad, start):
    torch.manual_seed(0)
    kw = dict(dtype=torch.float64)
    X = torch.randn(300, d, **kw) @ torch.randn(d, d, **kw)
    axes = Axes(X, k, 256, pad=pad, start=start)
    x = axes.coords(X)
    assert x.shape[1] == d + axes.n_pad and axes.n_pad == (k if d < pad else 0)
    torch.testing.assert_close(axes.raw(x), X)
    # white, largest variance first
    cov = x[:, :d].T @ x[:, :d] / len(X)
    torch.testing.assert_close(cov, torch.eye(d, **kw))
    assert (axes.sd.diff() <= 0).all()


def test_axes_of_flat_data():
    # a constant column and copied ones leave directions without spread, which still invert
    X = torch.randn(50, 4, dtype=torch.float64)
    X = torch.cat([X, X[:, :2], torch.ones(50, 1)], 1)
    axes = Axes(X, 2, 256)
    torch.testing.assert_close(axes.raw(axes.coords(X)), X)
    new = torch.randn(9, 7, dtype=torch.float64)
    back = axes.raw(axes.coords(new))
    torch.testing.assert_close(back, new, atol=1e-9, rtol=1e-9)
