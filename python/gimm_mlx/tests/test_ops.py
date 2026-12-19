"""Parity tests: gimm_mlx.ops vs the PyTorch functions GIMM-VFI uses."""
import importlib.util
import os
import sys

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import GIMM  # noqa: E402
from gimm_mlx import ops  # noqa: E402

ops.USE_KERNELS = False  # this file checks the pure-MLX reference ops

GIMM_SRC = os.path.join(GIMM, "src")
rng = np.random.default_rng(0)
fails = []


def to_t(a):  # NHWC numpy -> NCHW torch
    return torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)


def check(name, mine, ref, tol=1e-4):
    mine = np.array(mine)
    ref = ref.detach().permute(0, 2, 3, 1).numpy() if isinstance(ref, torch.Tensor) and ref.ndim == 4 else np.asarray(ref)
    err = np.abs(mine - ref).max()
    ok = mine.shape == ref.shape and err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: shape {mine.shape} max err {err:.2e}")
    if not ok:
        fails.append(name)


# resize: scale factors and sizes, including fractional ones
for shape, kw in [((1, 23, 37, 3), dict(scale_factor=0.25)), ((1, 23, 37, 3), dict(scale_factor=0.5)),
                  ((2, 9, 14, 4), dict(scale_factor=2.0)), ((1, 9, 14, 2), dict(scale_factor=4.0)),
                  ((1, 40, 52, 3), dict(scale_factor=552 / 2210)), ((1, 11, 13, 5), dict(size=(29, 31))),
                  ((1, 30, 26, 2), dict(scale_factor=2210 / 552))]:
    a = rng.standard_normal(shape).astype(np.float32)
    ref = F.interpolate(to_t(a), mode="bilinear", align_corners=False, **kw)
    check(f"resize {shape} {kw}", ops.resize(mx.array(a), **kw), ref)

# grid_sample with pixel coords, zeros and border padding, points outside the image
img = rng.standard_normal((2, 11, 17, 3)).astype(np.float32)
pts = (rng.random((2, 7, 9, 2)) * np.array([17 + 6, 11 + 6]) - 3).astype(np.float32)
for pad in ("zeros", "border"):
    g = pts.copy()
    g[..., 0] = 2 * g[..., 0] / (17 - 1) - 1
    g[..., 1] = 2 * g[..., 1] / (11 - 1) - 1
    ref = F.grid_sample(to_t(img), torch.from_numpy(g), mode="bilinear", padding_mode=pad, align_corners=True)
    check(f"grid_sample {pad}", ops.grid_sample(mx.array(img), mx.array(pts), padding=pad), ref)

# warp (GIMM fi_utils) vs ops.warp
spec = importlib.util.spec_from_file_location("fi_utils", os.path.join(GIMM_SRC, "models/generalizable_INR/modules/fi_utils.py"))
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)
fi.device = torch.device("cpu")
flow = (rng.standard_normal((2, 11, 17, 2)) * 4).astype(np.float32)
check("warp", ops.warp(mx.array(img), mx.array(flow)), fi.warp(to_t(img), to_t(flow)))

# pixel shuffle, avg pool
a = rng.standard_normal((1, 5, 6, 32)).astype(np.float32)
check("pixel_shuffle 2", ops.pixel_shuffle(mx.array(a), 2), F.pixel_shuffle(to_t(a), 2))
check("pixel_shuffle 4", ops.pixel_shuffle(mx.array(a), 4), F.pixel_shuffle(to_t(a), 4))
a = rng.standard_normal((2, 9, 11, 3)).astype(np.float32)
check("avg_pool2", ops.avg_pool2(mx.array(a)), F.avg_pool2d(to_t(a), 2, stride=2))
check("reflect_pad", ops.reflect_pad(mx.array(a), 1), F.pad(to_t(a), (1, 1, 1, 1), mode="reflect"))

# convex upsample (FlowFormer MemoryDecoder.upsample_flow)
fl = rng.standard_normal((1, 6, 7, 2)).astype(np.float32)
mk = rng.standard_normal((1, 6, 7, 576)).astype(np.float32)
N, H, W = 1, 6, 7
m = to_t(mk).view(N, 1, 9, 8, 8, H, W).softmax(dim=2)
u = F.unfold(8 * to_t(fl), [3, 3], padding=1).view(N, 2, 9, 1, 1, H, W)
ref = (m * u).sum(dim=2).permute(0, 1, 4, 2, 5, 3).reshape(N, 2, 8 * H, 8 * W)
check("convex_upsample8", ops.convex_upsample8(mx.array(fl), mx.array(mk)), ref)

# window lookup (decoder encode_flow_token / corr pyramid)
maps = rng.standard_normal((5, 9, 12)).astype(np.float32)
cent = (rng.random((5, 2)) * np.array([12, 9])).astype(np.float32)
r = 4
d = torch.linspace(-r, r, 2 * r + 1)
delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), axis=-1).view(1, 9, 9, 2)
coords = torch.from_numpy(cent).view(5, 1, 1, 2) + delta
xg = 2 * coords[..., :1] / (12 - 1) - 1
yg = 2 * coords[..., 1:] / (9 - 1) - 1
ref = F.grid_sample(torch.from_numpy(maps)[:, None], torch.cat([xg, yg], -1), align_corners=True).view(5, -1)
check("lookup_window", ops.lookup_window(mx.array(maps), mx.array(cent)), ref.numpy())

# position embedding
xy = (rng.random((3, 4, 2)) * 300).astype(np.float32)
x = torch.from_numpy(xy)
fb = torch.linspace(0, 64 // 4 - 1, 64 // 4)
ref = torch.cat([torch.sin(3.14 * x[..., -2:-1] * fb / 200), torch.cos(3.14 * x[..., -2:-1] * fb / 200),
                 torch.sin(3.14 * x[..., -1:] * fb / 200), torch.cos(3.14 * x[..., -1:] * fb / 200)], -1)
check("linear_pos_embed", ops.linear_pos_embed(mx.array(xy), 64), ref.numpy())

# softsplat linear-zeroeps vs the (patched, pure-torch) GIMM softsplat
spec = importlib.util.spec_from_file_location("ss", os.path.join(GIMM_SRC, "models/generalizable_INR/modules/softsplat.py"))
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)
x = rng.standard_normal((2, 13, 15, 4)).astype(np.float32)
fl = (rng.standard_normal((2, 13, 15, 2)) * 3).astype(np.float32)
met = rng.random((2, 13, 15, 1)).astype(np.float32) + 0.1
ref = ss.softsplat(to_t(x), to_t(fl), to_t(met), "linear-zeroeps")
check("softsplat linear-zeroeps", ops.softsplat_linear_zeroeps(mx.array(x), mx.array(fl), mx.array(met)), ref)

print("\nALL OPS MATCH" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
