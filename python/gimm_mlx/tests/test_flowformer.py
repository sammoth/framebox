"""Parity: MLX FlowFormer vs PyTorch flow_estimator on two real (downscaled) frames."""
import os

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import ref
from gimm_mlx.flowformer import FlowFormer

tm = ref.load_torch_gimm()
ff = ref.load_sub(FlowFormer(), ref.mlx_weights(), "flow_estimator.")
fe = tm.flow_estimator


def load(p, size):
    a = np.array(Image.open(p).convert("RGB").resize(size, Image.BICUBIC)).astype(np.float32) / 255
    return a[None]  # NHWC in [0, 1]


test = ref.FRAMES
for size in [(160, 152), (224, 216)]:  # W, H: 1/8 grids of 20x19 and 28x27 (odd sizes on purpose)
    a, b = load(f"{test}/f01.png", size), load(f"{test}/f03.png", size)
    ta, tb = (torch.from_numpy(x).permute(0, 3, 1, 2) for x in (a, b))
    with torch.no_grad():
        (t_flow, _), t_cfeat, t_ffeat = fe(255 * ta, 255 * tb, return_feat=True)
        # intermediate: cost memory
        data = {}
        t_ctx = fe.context_encoder(2 * ta - 1)
        t_mem = fe.memory_encoder(2 * ta - 1, 2 * tb - 1, data, t_ctx)

    ea, eb = ff.encode_image(mx.array(2 * a - 1)), ff.encode_image(mx.array(2 * b - 1))
    tag = f"{size[0]}x{size[1]}"
    ref.check(f"context {tag}", ea[0], ref.nhwc(t_ctx))
    for i in range(2):
        ref.check(f"cfeat{i} {tag}", ea[1][i], ref.nhwc(t_cfeat[i]))
    ref.check(f"ffeat {tag}", ea[2], ref.nhwc(t_ffeat))

    B, H1, W1, C = ea[2].shape
    corr = ea[2].reshape(B, H1 * W1, C) @ eb[2].reshape(B, H1 * W1, C).transpose(0, 2, 1)
    mem = ff.memory_encoder.cost_perceiver_encoder(corr.reshape(-1, H1, W1, 1), (H1, W1), ea[0])
    ref.check(f"cost memory {tag}", mem, t_mem.numpy())

    flow = ff.flow(ea, eb)
    ref.check(f"flow (32 iters) {tag}", flow, ref.nhwc(t_flow))
    print(f"   flow magnitude: mean {np.abs(np.array(flow)).mean():.2f}px")
ref.finish()
