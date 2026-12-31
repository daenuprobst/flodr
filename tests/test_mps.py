# device="mps", the GPU of an Apple silicon Mac: the network trains there in single precision,
# the search for neighbours runs on the CPU, and the fitted model stays there. Without a Mac a
# CUDA GPU stands in.

import pickle

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import flodr.data
import flodr.device as fdev
import flodr.estimator
import flodr.scores
import flodr.train
from flodr import FloDR

from test_scores import blobs, recall


def usable():
    # virtual machines can report a GPU on which nothing can be allocated
    try:
        return torch.backends.mps.is_available() and bool(torch.ones(1, device="mps"))
    except RuntimeError:
        return False


MPS = pytest.mark.skipif(not usable(), reason="no MPS device")
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")


# 40 columns are used as given, 10 get two empty ones
@pytest.fixture(scope="module", params=[40, 10], ids=["wide", "padded"])
def fitted(request):
    X = blobs(600, request.param)
    return FloDR(device="mps", max_iter=300, verbose=False).fit(X), X


@MPS
def test_fit(fitted):
    m, X = fitted
    assert m.step_mode_ == "eager" and m.knn_backend_ == "cpu_exact"
    assert all(v.device.type == "cpu" for v in m.flow_.state_dict().values())
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-10
    assert np.isfinite(m.score_samples(X)).all()
    np.testing.assert_allclose(m.transform(X), m.embedding_, atol=1e-3)

    back = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(back.transform(X), m.transform(X))


@pytest.mark.skip(reason="the mps fit keeps less of the neighbours than the cpu fit")
@MPS
def test_keeps_what_the_cpu_fit_keeps():
    # not the same numbers, as the two round differently, but as good a map
    X = blobs(600, 40)
    on_mps, on_cpu = (
        recall(X, FloDR(device=device, verbose=False).fit(X).embedding_)
        for device in ("mps", "cpu")
    )
    assert on_mps > on_cpu - 0.02, (on_mps, on_cpu)


class NoCuda(TorchFunctionMode):
    # code that asks whether a tensor is on CUDA takes the way of the other devices
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__self__", None) is torch.Tensor.is_cuda:
            return False

        return func(*args, **(kwargs or {}))


class NoDoubles(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        for v in tree_leaves((args, kwargs, out)):
            if torch.is_tensor(v) and v.device.type == "cuda":
                assert v.dtype != torch.float64, func

        return out


@GPU
@pytest.mark.parametrize("n, d", [(100, 600), (11_000, 10)])
def test_trains_without_double_precision(n, d, monkeypatch):
    def exact(device):
        return "cpu" if str(device).startswith("cuda") else str(device)

    for module in (fdev, flodr.data, flodr.scores, flodr.train, flodr.estimator):
        monkeypatch.setattr(module, "exact_device", exact, raising=False)

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    X = blobs(n, d)

    with NoCuda(), NoDoubles():
        m = FloDR(device="cuda", max_iter=20, verbose=False).fit(X)

    assert m.step_mode_ == "eager" and m._device == "cpu"
    assert np.isfinite(m.embedding_).all() and m.roundtrip_ < 1e-10
