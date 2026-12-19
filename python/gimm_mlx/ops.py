"""Low-level ops for the GIMM-VFI MLX port, matching PyTorch semantics exactly.

All image-like tensors are NHWC (MLX's native conv layout). Pixel coordinates are
(x, y) in the last axis, like RAFT/FlowFormer's coords_grid.
"""
import math

import mlx.core as mx
import numpy as np


# --------------------------------------------------------------------------- resize

def _src_index(out_size: int, in_size: int, scale: float):
    """PyTorch bilinear (align_corners=False) source positions for each output index.

    `scale` is input/output as PyTorch computes it: 1/scale_factor when a scale
    factor was given, in_size/out_size when a size was given.
    """
    dst = np.arange(out_size, dtype=np.float64)
    src = (dst + 0.5) * scale - 0.5
    src = np.maximum(src, 0.0)
    i0 = np.floor(src).astype(np.int64)
    i0 = np.minimum(i0, in_size - 1)
    i1 = np.minimum(i0 + 1, in_size - 1)
    lam = (src - i0).astype(np.float32)
    return mx.array(i0.astype(np.int32)), mx.array(i1.astype(np.int32)), mx.array(lam)


def resize(x, scale_factor=None, size=None):
    """F.interpolate(x, mode='bilinear', align_corners=False) on NHWC input."""
    N, H, W, C = x.shape
    if size is not None:
        oh, ow = size
        sh, sw = H / oh, W / ow
    else:
        oh, ow = int(math.floor(H * scale_factor)), int(math.floor(W * scale_factor))
        sh = sw = 1.0 / scale_factor
    if (oh, ow) == (H, W) and sh == 1.0 and sw == 1.0:
        return x
    y0, y1, ly = _src_index(oh, H, sh)
    x0, x1, lx = _src_index(ow, W, sw)
    ly = ly[None, :, None, None]
    lx = lx[None, None, :, None]
    rows = mx.take(x, y0, axis=1) * (1 - ly) + mx.take(x, y1, axis=1) * ly
    return mx.take(rows, x0, axis=2) * (1 - lx) + mx.take(rows, x1, axis=2) * lx


# ------------------------------------------------------------------- sampling / warp

def _gather(flat, idx):
    """flat: (N, P, C); idx: (N, Q) int32 -> (N, Q, C)."""
    return mx.take_along_axis(flat, idx[..., None], axis=1)


def grid_sample(img, coords, padding="zeros"):
    """Bilinear F.grid_sample(align_corners=True) with *pixel* coordinates.

    img: (N, H, W, C); coords: (N, *S, 2) as (x, y) pixels -> (N, *S, C).
    padding: 'zeros' (corners outside contribute 0) or 'border' (coords clamped).
    """
    N, H, W, C = img.shape
    out_shape = coords.shape[:-1]
    coords = coords.reshape(N, -1, 2)
    x, y = coords[..., 0], coords[..., 1]
    if padding == "border":
        x = mx.clip(x, 0, W - 1)
        y = mx.clip(y, 0, H - 1)
    x0f, y0f = mx.floor(x), mx.floor(y)
    wx1, wy1 = x - x0f, y - y0f
    wx0, wy0 = 1 - wx1, 1 - wy1
    x0, y0 = x0f.astype(mx.int32), y0f.astype(mx.int32)
    x1, y1 = x0 + 1, y0 + 1
    flat = img.reshape(N, H * W, C)
    out = None
    for xi, yi, w in ((x0, y0, wx0 * wy0), (x1, y0, wx1 * wy0), (x0, y1, wx0 * wy1), (x1, y1, wx1 * wy1)):
        valid = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        idx = mx.clip(yi, 0, H - 1) * W + mx.clip(xi, 0, W - 1)
        w = mx.where(valid, w, 0.0)
        v = _gather(flat, idx) * w[..., None]
        out = v if out is None else out + v
    return out.reshape(*out_shape, C)


def coords_grid(N, H, W):
    """(N, H, W, 2) pixel grid with (x, y) channels."""
    ys, xs = mx.meshgrid(mx.arange(H, dtype=mx.float32), mx.arange(W, dtype=mx.float32), indexing="ij")
    return mx.broadcast_to(mx.stack([xs, ys], axis=-1)[None], (N, H, W, 2))


# Custom Metal kernels (kernels.py) for the two hot sampling patterns; set False to use
# the pure-MLX reference implementations below.
USE_KERNELS = True


def warp(img, flow):
    """Backward warp (GIMM fi_utils.warp): sample img at grid + flow, border padding."""
    if USE_KERNELS:
        from . import kernels
        return kernels.warp(img, flow)
    return warp_ref(img, flow)


def warp_ref(img, flow):
    N, H, W, _ = flow.shape
    return grid_sample(img, coords_grid(N, H, W) + flow, padding="border")


def lookup_window(maps, centers, r=4):
    """See lookup_window_ref."""
    if USE_KERNELS:
        from . import kernels
        return kernels.lookup_window(maps, centers, r)
    return lookup_window_ref(maps, centers, r)


def lookup_window_ref(maps, centers, r=4):
    """Sample a (2r+1)^2 window from each map around its own centre (RAFT-style lookup).

    maps: (P, H, W) one map per query; centers: (P, 2) (x, y) -> (P, (2r+1)^2) with
    the window flattened in (dy, dx) row-major order like torch.meshgrid(dy, dx).
    Zero padding outside the map.

    Matches RAFT's quirk: delta = stack(meshgrid(dy, dx)) is added to (x, y) coords,
    so the *x* offset varies along the window's first axis. The weights expect this.
    """
    P, H, W = maps.shape
    d = mx.arange(-r, r + 1, dtype=mx.float32)
    a, b = mx.meshgrid(d, d, indexing="ij")  # a varies along axis 0, b along axis 1
    delta = mx.stack([a.reshape(-1), b.reshape(-1)], axis=-1)  # (K, 2) added to (x, y)
    pts = centers[:, None, :] + delta[None]                        # (P, K, 2)
    return grid_sample(maps[..., None], pts, padding="zeros")[..., 0]


# -------------------------------------------------------------------- misc tensor ops

def pixel_shuffle(x, r):
    """nn.PixelShuffle(r) on NHWC, same channel order as PyTorch."""
    N, H, W, C = x.shape
    c = C // (r * r)
    x = x.reshape(N, H, W, c, r, r).transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(N, H * r, W * r, c)


def reflect_pad(x, p):
    return mx.pad(x, ((0, 0), (p, p), (p, p), (0, 0)), mode="reflect")


def avg_pool2(x):
    """F.avg_pool2d(x, 2, stride=2) on NHWC (floors odd sizes)."""
    N, H, W, C = x.shape
    H2, W2 = H // 2, W // 2
    x = x[:, : H2 * 2, : W2 * 2].reshape(N, H2, 2, W2, 2, C)
    return x.mean(axis=(2, 4))


def convex_upsample8(flow, mask):
    """FlowFormer/RAFT 8x convex upsampling. flow (N,H,W,2), mask (N,H,W,576) -> (N,8H,8W,2)."""
    N, H, W, _ = flow.shape
    mask = mx.softmax(mask.reshape(N, H, W, 9, 8, 8), axis=3)
    f = mx.pad(8 * flow, ((0, 0), (1, 1), (1, 1), (0, 0)))
    nb = mx.stack([f[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=3)  # (N,H,W,9,2)
    up = (mask[..., None] * nb[:, :, :, :, None, None, :]).sum(axis=3)                 # (N,H,W,8,8,2)
    return up.transpose(0, 1, 3, 2, 4, 5).reshape(N, 8 * H, 8 * W, 2)


def linear_pos_embed(xy, dim):
    """FlowFormer LinearPositionEmbeddingSine (note: uses 3.14, not pi). xy (..., 2) as (x, y)."""
    freq = mx.arange(dim // 4, dtype=mx.float32) * (3.14 / 200.0)
    x = xy[..., 0:1] * freq
    y = xy[..., 1:2] * freq
    return mx.concatenate([mx.sin(x), mx.cos(x), mx.sin(y), mx.cos(y)], axis=-1)


# ------------------------------------------------------------------------- splatting

def splat(x, flow):
    """Forward bilinear splatting (sum mode). x (N,H,W,C), flow (N,H,W,2) -> (N,H,W,C)."""
    N, H, W, C = x.shape
    g = coords_grid(N, H, W) + flow
    fx, fy = g[..., 0].reshape(-1), g[..., 1].reshape(-1)
    finite = mx.isfinite(fx) & mx.isfinite(fy)
    fx, fy = mx.where(finite, fx, 0.0), mx.where(finite, fy, 0.0)
    x0f, y0f = mx.floor(fx), mx.floor(fy)
    batch = mx.repeat(mx.arange(N, dtype=mx.int32), H * W)
    src = x.reshape(-1, C)
    out = mx.zeros((N * H * W, C), dtype=x.dtype)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xi, yi = x0f + dx, y0f + dy
        w = (1 - mx.abs(fx - xi)) * (1 - mx.abs(fy - yi))
        valid = finite & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        w = mx.where(valid, w, 0.0)
        idx = batch * (H * W) + mx.clip(yi, 0, H - 1).astype(mx.int32) * W + mx.clip(xi, 0, W - 1).astype(mx.int32)
        out = out.at[idx].add(src * w[:, None])
    return out.reshape(N, H, W, C)


def softsplat_linear_zeroeps(x, flow, metric):
    """GIMM softsplat(strMode='linear-zeroeps')."""
    out = splat(mx.concatenate([x * metric, metric], axis=-1), flow)
    norm = out[..., -1:]
    norm = mx.where(norm == 0.0, 1.0, norm)
    return out[..., :-1] / norm
