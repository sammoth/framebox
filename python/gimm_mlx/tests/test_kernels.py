"""Metal kernels vs the reference MLX ops (themselves checked against PyTorch in test_ops.py)."""
import os
import sys
import time

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402,F401  (puts python/ on sys.path)
from gimm_mlx import kernels, ops  # noqa: E402

rng = np.random.default_rng(0)
fails = []


def check(name, a, b, tol=1e-5):
    err = mx.abs(a - b).max().item() / max(mx.abs(b).max().item(), 1.0)
    ok = a.shape == b.shape and err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: rel err {err:.1e}")
    if not ok:
        fails.append(name)


def bench(fn, n=10):
    mx.eval(fn())
    mx.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t) / n * 1e3


for shape in [(1, 37, 53, 3), (2, 20, 31, 64), (1, 2176, 2240, 3)]:
    img = mx.array(rng.standard_normal(shape).astype(np.float32))
    flow = mx.array((rng.standard_normal((*shape[:3], 2)) * 6).astype(np.float32))
    check(f"warp {shape}", kernels.warp(img, flow), ops.warp_ref(img, flow))
    if shape[1] > 1000:
        print(f"     full-res warp: ops {bench(lambda: ops.warp_ref(img, flow)):.2f} ms -> kernel {bench(lambda: kernels.warp(img, flow)):.2f} ms")

for P, H, W in [(7, 9, 12), (9520, 68, 70)]:
    maps = mx.array(rng.standard_normal((P, H, W)).astype(np.float32))
    cen = mx.array((rng.random((P, 2)) * np.array([W + 8, H + 8]) - 4).astype(np.float32))
    check(f"lookup_window P={P} {H}x{W}", kernels.lookup_window(maps, cen), ops.lookup_window_ref(maps, cen))
    if P > 1000:
        print(f"     decoder lookup: ops {bench(lambda: ops.lookup_window_ref(maps, cen)):.2f} ms -> kernel {bench(lambda: kernels.lookup_window(maps, cen)):.2f} ms")

print("\nALL MATCH" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
