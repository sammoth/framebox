# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""RAFT (GIMM-VFI's R variant flow estimator) in MLX.

Mirrors GIMM-VFI/src/models/generalizable_INR/raft with parameter names matching the
PyTorch state dict under `flow_estimator.` (the GIMM-VFI checkpoint carries its own
fine-tuned RAFT weights). Maps are NHWC; coordinates are (x, y). Inference path only.

The checkpoint stores each strided residual block's shortcut norm twice (`norm3` and
`downsample.1` are one module in PyTorch); convert.py keeps `norm3` only.
"""
import math

import mlx.core as mx
import mlx.nn as nn

from . import ops
from .flowformer import BasicMotionEncoder, FlowHead, SepConvGRU, run

ITERS = 20  # GIMMVFI_R.raft_iter
RADIUS, LEVELS = 4, 4


class InstanceNorm(nn.Module):
    """nn.InstanceNorm2d defaults: per sample and channel over H, W; no affine, eps 1e-5."""

    def __call__(self, x):
        mean = x.mean(axis=(1, 2), keepdims=True)
        var = ((x - mean) ** 2).mean(axis=(1, 2), keepdims=True)
        return (x - mean) * mx.rsqrt(var + 1e-5)


def _norm(kind, c):
    return nn.BatchNorm(c) if kind == "batch" else InstanceNorm()


class ResidualBlock(nn.Module):
    def __init__(self, cin, c, norm, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, c, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.norm1, self.norm2 = _norm(norm, c), _norm(norm, c)
        if stride != 1:
            self.norm3 = _norm(norm, c)
            self.downsample = [nn.Conv2d(cin, c, 1, stride=stride)]  # + norm3 (see module doc)

    def __call__(self, x):
        y = nn.relu(self.norm1(self.conv1(x)))
        y = nn.relu(self.norm2(self.conv2(y)))
        if "downsample" in self:
            x = self.norm3(self.downsample[0](x))
        return nn.relu(x + y)


class BasicEncoder(nn.Module):
    def __init__(self, out_dim, norm):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.norm1 = _norm(norm, 64)
        self.layer1 = [ResidualBlock(64, 64, norm), ResidualBlock(64, 64, norm)]
        self.layer2 = [ResidualBlock(64, 96, norm, 2), ResidualBlock(96, 96, norm)]
        self.layer3 = [ResidualBlock(96, 128, norm, 2), ResidualBlock(128, 128, norm)]
        self.conv2 = nn.Conv2d(128, out_dim, 1)

    def __call__(self, x):
        """-> (output, [1/2, 1/4, 1/8 features])."""
        x = run(self.layer1, nn.relu(self.norm1(self.conv1(x))))
        f2 = run(self.layer2, x)
        f3 = run(self.layer3, f2)
        return self.conv2(f3), [x, f2, f3]


class BasicUpdateBlock(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = BasicMotionEncoder(cor_planes=LEVELS * (2 * RADIUS + 1) ** 2)
        self.gru = SepConvGRU(hidden, 128 + hidden)
        self.flow_head = FlowHead(hidden, 256)
        self.mask = [nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 64 * 9, 1)]

    def __call__(self, net, inp, corr, flow):
        motion = self.encoder(flow, corr)
        net = self.gru(net, mx.concatenate([inp, motion], axis=-1))
        return net, self.flow_head(net)


def corr_pyramid(f1, f2, levels=LEVELS):
    """All-pairs correlation f1 -> f2 (B,H,W,C each), pooled: list of (B*H*W, h, w) maps."""
    B, H, W, C = f1.shape
    corr = (f1.reshape(B, H * W, C) @ f2.reshape(B, H * W, C).transpose(0, 2, 1)) / math.sqrt(C)
    c = corr.reshape(B * H * W, H, W, 1)
    pyr = [c[..., 0]]
    for _ in range(levels - 1):
        c = ops.avg_pool2(c)
        pyr.append(c[..., 0])
    return pyr


def lookup(pyr, coords, r=RADIUS):
    """raft.corr.CorrBlock.__call__: coords (B,H,W,2) -> (B,H,W,levels*(2r+1)^2)."""
    B, H, W, _ = coords.shape
    c = coords.reshape(-1, 2)
    out = [ops.lookup_window(m, c / (2 ** i), r) for i, m in enumerate(pyr)]
    return mx.concatenate(out, axis=-1).reshape(B, H, W, -1)


class RAFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.fnet = BasicEncoder(256, "instance")
        self.cnet = BasicEncoder(256, "batch")
        self.update_block = BasicUpdateBlock(128)

    def encode_image(self, img):
        """Per-image work shared by both flow directions. img: NHWC in [-1, 1].

        Returns (cnet output, cnet features [1/4, 1/8], fnet feature map).
        """
        fmap, _ = self.fnet(img)
        cnet, feats = self.cnet(img)
        return cnet, feats[1:], fmap

    def flow(self, enc1, enc2, iters=ITERS):
        """Flow image1 -> image2 from encode_image() outputs. Returns (B, 8H, 8W, 2)."""
        cnet, _, f1 = enc1
        _, _, f2 = enc2
        pyr = corr_pyramid(f1, f2)
        net, inp = mx.tanh(cnet[..., :128]), nn.relu(cnet[..., 128:])
        B, H, W, _ = f1.shape
        coords0 = ops.coords_grid(B, H, W)
        coords1 = coords0
        step = self._compiled_step() if self.compile else self._step
        for _ in range(iters):
            coords1, net = step(pyr, inp, coords0, coords1, net)
        mask = 0.25 * run(self.update_block.mask, net)  # only the last iteration's mask is used
        return ops.convex_upsample8(coords1 - coords0, mask)

    compile = True  # mx.compile one refinement iteration

    def _step(self, pyr, inp, coords0, coords1, net):
        corr = lookup(pyr, coords1)
        net, delta = self.update_block(net, inp, corr, coords1 - coords0)
        return coords1 + delta, net

    def _compiled_step(self):
        if getattr(self, "_step_c", None) is None:
            self._step_c = mx.compile(self._step)
        return self._step_c
