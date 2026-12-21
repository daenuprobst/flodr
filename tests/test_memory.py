# A seeded CPU fit does not depend on where its arrays lie. malloc promises 16-byte alignment and
# no more, and MKL's svd rounds differently at 0 and at 16 past a multiple of 32. Two processes
# fit the same rows here, one with every block at 0 and one with every block at 16.

import os
import shutil
import subprocess
import sys

import pytest

import flodr

SHIFT = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
extern void *__libc_memalign(size_t, size_t);
extern void __libc_free(void *);
static int moved(void *p) { return OFF && ((uintptr_t)p & 63) == OFF; }
static void *base(void *p) { return moved(p) ? (char *)p - OFF : p; }
void *malloc(size_t n) {
    char *p = __libc_memalign(64, n + 64);
    return p ? p + OFF : NULL;
}
void free(void *p) { if (p) __libc_free(base(p)); }
void *calloc(size_t a, size_t b) {
    size_t n;
    if (__builtin_mul_overflow(a, b, &n)) { errno = ENOMEM; return NULL; }
    void *p = malloc(n);
    return p ? memset(p, 0, n) : NULL;
}
void *memalign(size_t a, size_t n) { return __libc_memalign(a < 64 ? 64 : a, n); }
void *aligned_alloc(size_t a, size_t n) { return memalign(a, n); }
int posix_memalign(void **q, size_t a, size_t n) {
    void *p = memalign(a, n);
    if (!p) return ENOMEM;
    *q = p;
    return 0;
}
size_t malloc_usable_size(void *p) {
    static size_t (*real)(void *);
    if (!real) real = dlsym(RTLD_NEXT, "malloc_usable_size");
    return p ? real(base(p)) - (moved(p) ? OFF : 0) : 0;
}
void *realloc(void *p, size_t n) {
    if (!p) return malloc(n);
    size_t old = malloc_usable_size(p);
    void *q = malloc(n);
    if (!q) return NULL;
    memcpy(q, p, old < n ? old : n);
    free(p);
    return q;
}
"""

# the coordinates of the digits' columns without spread are nothing but rounding, so a difference
# in the last bit shows there
FIT = """
import hashlib
import numpy as np
import torch
from sklearn.datasets import load_digits
from flodr import FloDR
from flodr.data import Axes

D = load_digits().data.astype("float32")

def digest(*parts):
    data = b"".join(np.ascontiguousarray(p).tobytes() for p in parts)
    print(hashlib.md5(data).hexdigest())

for seed in range(20):
    rows = np.random.default_rng(seed).choice(len(D), 100 + 40 * seed, replace=False)
    X = torch.from_numpy(D[rows])
    torch.manual_seed(0)
    digest(Axes(X, 2, 62).coords(X).float().numpy())

m = FloDR(device="cpu", max_iter=10, verbose=False, advanced=dict(hid=64)).fit(D[:200])
Y = m.embedding_
digest(Y, m.transform(D[:20] + 0.01), m.inverse_transform(Y[:20]))
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("cc"),
    reason="needs glibc and a C compiler",
)
def test_fit_does_not_depend_on_alignment(tmp_path):
    source, runs = tmp_path / "shift.c", []
    source.write_text(SHIFT)
    env = dict(os.environ, OMP_NUM_THREADS="2")
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(flodr.__file__))

    for off in (0, 16):
        lib = tmp_path / f"shift{off}.so"
        # without -fno-builtin the compiler makes calloc call itself
        cc = ["cc", "-O2", "-fno-builtin", "-shared", "-fPIC", f"-DOFF={off}"]
        subprocess.run([*cc, source, "-o", lib, "-ldl"], check=True)
        runs.append(
            subprocess.Popen(
                [sys.executable, "-c", FIT],
                env=dict(env, LD_PRELOAD=str(lib)),
                stdout=subprocess.PIPE,
                text=True,
            )
        )

    a, b = (run.communicate(timeout=120)[0] for run in runs)
    assert all(run.returncode == 0 for run in runs)
    assert len(a.split()) == 21 and a == b
