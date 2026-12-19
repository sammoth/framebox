"""Speed benchmark + equivalence check on a real 2210x2158 pair (ds_factor 0.25).

Reference: the straight port (fast=False, unbatched, uncompiled decoder).
Optimised: load_model() defaults (channel padding, fused GRU gates, batched flows,
compiled decoder iterations).
"""
import os
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FRAMES, WEIGHTS  # noqa: E402
from gimm_mlx import ops  # noqa: E402
from gimm_mlx.gimm import load_model  # noqa: E402

DS = float(os.environ.get("DS", 0.25))
W = WEIGHTS

ref_m = load_model(W, fast=False)
ref_m.batched = False
ref_m.compile = False
ref_m.flow_estimator.memory_decoder.compile = False
ref_m.flow_estimator.memory_decoder.eval_every = 1
fast_m = load_model(W)


def load(n):
    a = np.array(Image.open(os.path.join(FRAMES, f"{n}.png")).convert("RGB"))[None].astype(np.float32) / 255
    H, W_ = a.shape[1:3]
    ph, pw = (-H) % 32, (-W_) % 32
    return mx.pad(mx.array(a), ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="edge")


f0, f1 = load("f01"), load("f03")


def prepared(m):
    ops.USE_KERNELS = m is not ref_m  # reference = pure-MLX ops
    p = m.prepare(f0, f1, DS)
    mx.eval(p["f01"], p["f10"], *p["feats0"], *p["feats1"], *p["corr"].pyr, *p["corr"].pyr_T)
    return p


# ---- equivalence
p_ref, p_new = prepared(ref_m), prepared(fast_m)
for k in ("f01", "f10"):
    print(f"{k}: max |fast - ref| = {mx.abs(p_new[k] - p_ref[k]).max().item():.2e} px")
ops.USE_KERNELS = False
a = np.array(ref_m.interpolate(p_ref, 0.5))
ops.USE_KERNELS = True
b = np.array(fast_m.interpolate(p_new, 0.5))
d = b - a
print(f"frame: max |fast - ref| = {np.abs(d).max():.2e} ({np.abs(d).max() * 255:.3f}/255), "
      f"PSNR {10 * np.log10(1 / max(np.mean(d ** 2), 1e-20)):.1f} dB")


# ---- timing
def timed(fn, n=4):
    ts = []
    for _ in range(n):
        mx.synchronize()
        t = time.perf_counter()
        r = fn()
        mx.eval(r)
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    return min(ts)


for name, m in (("reference", ref_m), ("optimised", fast_m)):
    ops.USE_KERNELS = m is not ref_m
    t_prep = timed(lambda: (lambda q: [q["f01"], q["f10"]])(m.prepare(f0, f1, DS)))
    p = prepared(m)
    t_interp = timed(lambda: m.interpolate(p, 0.5))
    t_total = timed(lambda: m(f0, f1, 0.5, DS))
    print(f"{name}: flows {t_prep:.3f}s | motion+synthesis {t_interp:.3f}s | total {t_total:.3f}s")
