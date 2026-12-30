import contextlib
import functools
import math
import os
import re
import warnings

import torch

# deterministic GEMM workspace, needed before the first cuBLAS handle exists
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def _cpu_list(text):
    cpus = set()
    for part in filter(None, text.split(",")):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.update(range(int(lo), int(hi) + 1))
        elif part.isdigit():
            cpus.add(int(part))
    return cpus


@functools.lru_cache(maxsize=1)
def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def exact_device(device):
    # where double precision runs: Metal, the GPU of Apple silicon, has none
    return "cpu" if str(device).startswith("mps") else str(device)


def host(v):
    # Metal lacks most matrix decompositions as well
    return v.to(exact_device(v.device))


def random_below(size):
    # a random whole number below each size; in single precision u * size can round up to it
    dev = size.device
    kind = torch.float64 if exact_device(dev) == str(dev) else torch.float32
    u = torch.rand(size.shape, dtype=kind, device=dev)

    return torch.minimum((u * size).long(), size - 1)


@functools.lru_cache(maxsize=8)
def native_bf16(device=None) -> bool:
    if str(device or default_device()).startswith("cuda"):
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    return bool(re.search(r"\b(avx512_bf16|amx_bf16)\b", _read("/proc/cpuinfo")))


@functools.lru_cache(maxsize=1)
def perf_cores() -> int:
    # P-cores only on Intel hybrid CPUs
    cpus = _cpu_list(_read("/sys/devices/cpu_core/cpus"))

    if not cpus:
        cpus = _cpu_list(_read("/sys/devices/system/cpu/online")) or set(
            range(os.cpu_count() or 1)
        )
    # collapse SMT siblings
    groups = {
        frozenset(
            _cpu_list(
                _read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
            )
            or {c}
        )
        for c in cpus
    }

    return max(1, len(groups) if groups else (os.cpu_count() or 2) // 2)


def _cgroup_cpus():
    # cgroup v2 cpu.max holds "quota period", or "max period" without a limit
    try:
        quota, period = _read("/sys/fs/cgroup/cpu.max").split()[:2]
        return max(1, math.ceil(int(quota) / int(period)))
    except ValueError:
        return None


def default_threads():
    counts = [perf_cores(), torch.get_num_threads(), _cgroup_cpus() or perf_cores()]

    if hasattr(os, "sched_getaffinity"):
        counts.append(len(os.sched_getaffinity(0)))

    omp = os.environ.get("OMP_NUM_THREADS", "").strip()

    if omp.isdigit() and int(omp) > 0:
        counts.append(int(omp))

    return max(1, min(counts))


@contextlib.contextmanager
def reproducible(device, threads=None, exact=False):
    # a CPU fit repeats bit for bit, a CUDA fit only when exact, as its compiled kernels sum
    # in a varying order, and an MPS fit never
    gpu = torch.device(device).type != "cpu"

    if gpu and not exact:
        yield
        return

    # both settings are process-wide, so they are put back afterwards
    prev_threads = torch.get_num_threads()
    prev = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True, warn_only=True)

    if not gpu:
        torch.set_num_threads(threads or default_threads())

    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])


def compiled(fn):
    from torch._inductor import config

    # a split reduction suits few rows only, and the compiler caches the choice on disk for
    # the next data set
    whole = {k: False for k in ("split_reductions",) if hasattr(config, k)}
    # sizes are symbolic, so the kernels of one input width serve every data set, where
    # static sizes compile anew for each; Python numbers stay the constants they are,
    # as tracing them as symbols first costs a second trace
    fast = torch.compile(fn, dynamic=True, fullgraph=True, options=whole)
    # map dimensions, data sizes and phases need more kernels than the default limit of 8
    want = dict(specialize_int=True, specialize_float=True, recompile_limit=64)
    held = {k: v for k, v in want.items() if hasattr(torch._dynamo.config, k)}

    def step(*args):
        with torch._dynamo.config.patch(**held):
            return fast(*args)

    return step


class StepGraphs:
    # the training step as one CUDA graph per phase; the first steps of a phase run eagerly
    # and count as its own
    def __init__(self, body, params, warmup=3):
        self.body, self.params, self.warmup = body, params, warmup
        self.graphs, self.done = {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()

    def __call__(self, phase):
        if phase in self.graphs:
            self.graphs[phase].replay()
            return

        for p in self.params:
            p.grad = None

        if self.done.get(phase, 0) < self.warmup:
            self.stream.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(self.stream):
                self.body(*phase)

            torch.cuda.current_stream().wait_stream(self.stream)
            self.done[phase] = self.done.get(phase, 0) + 1
            return

        graph = torch.cuda.CUDAGraph()

        try:
            with torch.cuda.graph(graph, pool=self.pool):
                self.body(*phase)
        except RuntimeError as err:
            warnings.warn(
                f"the step could not be captured as a CUDA graph ({err}); the fit "
                "continues without",
                RuntimeWarning,
                stacklevel=2,
            )
            self.warmup = math.inf

            return self(phase)

        # the capture records without executing
        self.graphs[phase] = graph
        graph.replay()
