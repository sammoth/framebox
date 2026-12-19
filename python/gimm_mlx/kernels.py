"""Custom Metal kernels (mx.fast.metal_kernel) for bilinear sampling.

Single-pass replacements for the gather-based ops.warp and ops.lookup_window; same
results up to float rounding (checked in tests/test_kernels.py). float32 only.
"""
import mlx.core as mx

_WARP_SRC = """
    uint gid = thread_position_in_grid.x;
    int H = img_shape[1], W = img_shape[2], C = img_shape[3];
    int total = img_shape[0] * H * W * C;
    if ((int)gid >= total) return;
    int c = gid % C;
    int pix = gid / C;
    int x = pix % W;
    int y = (pix / W) % H;
    int base = (pix / (W * H)) * H * W;
    float fx = clamp((float)x + flow[pix * 2], 0.0f, (float)(W - 1));
    float fy = clamp((float)y + flow[pix * 2 + 1], 0.0f, (float)(H - 1));
    int x0 = (int)floor(fx), y0 = (int)floor(fy);
    float ax = fx - x0, ay = fy - y0;
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    out[gid] = (1 - ax) * (1 - ay) * img[(base + y0 * W + x0) * C + c]
             + ax * (1 - ay) * img[(base + y0 * W + x1) * C + c]
             + (1 - ax) * ay * img[(base + y1 * W + x0) * C + c]
             + ax * ay * img[(base + y1 * W + x1) * C + c];
"""

_LOOKUP_SRC = """
    uint gid = thread_position_in_grid.x;
    int P = maps_shape[0], H = maps_shape[1], W = maps_shape[2];
    int K = (2 * R + 1) * (2 * R + 1);
    if ((int)gid >= P * K) return;
    int p = gid / K, k = gid % K;
    // RAFT quirk: the x offset varies along the window's first axis
    float fx = centers[p * 2] + (float)(k / (2 * R + 1) - R);
    float fy = centers[p * 2 + 1] + (float)(k % (2 * R + 1) - R);
    int x0 = (int)floor(fx), y0 = (int)floor(fy);
    float ax = fx - x0, ay = fy - y0;
    const device float* m = maps + p * H * W;
    float v = 0.0f;
    if (y0 >= 0 && y0 < H) {
        if (x0 >= 0 && x0 < W) v += (1 - ax) * (1 - ay) * m[y0 * W + x0];
        if (x0 + 1 >= 0 && x0 + 1 < W) v += ax * (1 - ay) * m[y0 * W + x0 + 1];
    }
    if (y0 + 1 >= 0 && y0 + 1 < H) {
        if (x0 >= 0 && x0 < W) v += (1 - ax) * ay * m[(y0 + 1) * W + x0];
        if (x0 + 1 >= 0 && x0 + 1 < W) v += ax * ay * m[(y0 + 1) * W + x0 + 1];
    }
    out[gid] = v;
"""

_warp_k = mx.fast.metal_kernel(name="gimm_warp_border", input_names=["img", "flow"],
                               output_names=["out"], source=_WARP_SRC)
_lookup_k = mx.fast.metal_kernel(name="gimm_lookup_window", input_names=["maps", "centers"],
                                 output_names=["out"], source=_LOOKUP_SRC)


def warp(img, flow):
    """Backward warp with border padding. img (N,H,W,C), flow (N,H,W,2) (same N,H,W)."""
    img, flow = img.astype(mx.float32), flow.astype(mx.float32)
    n = img.size
    return _warp_k(inputs=[img, flow], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[img.shape], output_dtypes=[mx.float32])[0]


def lookup_window(maps, centers, r=4):
    """(P,H,W) maps sampled in a (2r+1)^2 window around per-map centres (P,2) -> (P, (2r+1)^2)."""
    maps, centers = maps.astype(mx.float32), centers.astype(mx.float32)
    P, K = maps.shape[0], (2 * r + 1) ** 2
    return _lookup_k(inputs=[maps, centers], template=[("R", r)], grid=(P * K, 1, 1),
                     threadgroup=(256, 1, 1), output_shapes=[(P, K)], output_dtypes=[mx.float32])[0]
