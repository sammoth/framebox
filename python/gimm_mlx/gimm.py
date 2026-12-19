# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""GIMM-VFI (FlowFormer variant, 'gimmvfi_f_arb') in MLX.

Mirrors GIMM-VFI/src/models/generalizable_INR/gimmvfi_f.py and modules/fi_components.py
with parameter names matching the PyTorch state dict (see convert.py). NHWC maps,
(x, y) flow channels. Batch size 1 (FlowFormer's context broadcast assumes it).
"""
import math

import mlx.core as mx
import mlx.nn as nn

from . import ops
from .flowformer import FlowFormer, run


# ------------------------------------------------------------------- building blocks

class ReflectConv(nn.Module):
    """Conv2d(k=3, padding=1, padding_mode='reflect')."""

    def __init__(self, cin, cout):
        super().__init__()
        self.weight = mx.zeros((cout, 3, 3, cin))
        self.bias = mx.zeros((cout,))

    def __call__(self, x):
        return mx.conv2d(ops.reflect_pad(x, 1), self.weight) + self.bias


class PixelShuffle(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.r = r

    def __call__(self, x):
        return ops.pixel_shuffle(x, self.r)


def lrelu(x):
    return nn.leaky_relu(x, 0.1)


class LeakyReLU(nn.Module):
    def __call__(self, x):
        return lrelu(x)


class LateralBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = [nn.Conv2d(dim, dim, 3, padding=1), LeakyReLU(), nn.Conv2d(dim, dim, 3, padding=1)]

    def __call__(self, x):
        return x + run(self.layers, x)


def convrelu(cin, cout, k=3, s=1, p=1):
    return [nn.Conv2d(cin, cout, k, stride=s, padding=p), nn.PReLU(cout)]


class ResBlock(nn.Module):
    def __init__(self, cin, side):
        super().__init__()
        self.side = side
        self.conv1 = convrelu(cin, cin)
        self.conv2 = convrelu(side, side)
        self.conv3 = convrelu(cin, cin)
        self.conv4 = convrelu(side, side)
        self.conv5 = nn.Conv2d(cin, cin, 3, padding=1)
        self.prelu = nn.PReLU(cin)

    def __call__(self, x):
        s = self.side
        out = run(self.conv1, x)
        out = run(self.conv3, mx.concatenate([out[..., :-s], run(self.conv2, out[..., -s:])], axis=-1))
        out = self.conv5(mx.concatenate([out[..., :-s], run(self.conv4, out[..., -s:])], axis=-1))
        return self.prelu(x + out)


class AMTUpdateBlock(nn.Module):
    """fi_components.BasicUpdateBlock."""

    def __init__(self, cdim, hidden=192, flow_dim=64, corr_dim=256, corr_dim2=192, fc_dim=188,
                 corr_levels=4, radius=4, scale_factor=None):
        super().__init__()
        cor_planes = corr_levels * (2 * radius + 1) ** 2
        self.scale_factor = scale_factor
        self.convc1 = nn.Conv2d(2 * cor_planes, corr_dim, 1)
        self.convc2 = nn.Conv2d(corr_dim, corr_dim2, 3, padding=1)
        self.convf1 = nn.Conv2d(4, flow_dim * 2, 7, padding=3)
        self.convf2 = nn.Conv2d(flow_dim * 2, flow_dim, 3, padding=1)
        self.conv = nn.Conv2d(flow_dim + corr_dim2, fc_dim, 3, padding=1)
        self.gru = [nn.Conv2d(fc_dim + 4 + cdim, hidden, 3, padding=1), LeakyReLU(),
                    nn.Conv2d(hidden, hidden, 3, padding=1)]
        self.feat_head = [nn.Conv2d(hidden, hidden, 3, padding=1), LeakyReLU(), nn.Conv2d(hidden, cdim, 3, padding=1)]
        self.flow_head = [nn.Conv2d(hidden, hidden, 3, padding=1), LeakyReLU(), nn.Conv2d(hidden, 4, 3, padding=1)]

    def __call__(self, net, flow, corr):
        sf = self.scale_factor
        if sf is not None:
            net = ops.resize(net, 1 / sf)
        cor = lrelu(self.convc2(lrelu(self.convc1(corr))))
        flo = lrelu(self.convf2(lrelu(self.convf1(flow))))
        inp = lrelu(self.conv(mx.concatenate([cor, flo], axis=-1)))
        out = run(self.gru, mx.concatenate([inp, flow, net], axis=-1))
        delta_net, delta_flow = run(self.feat_head, out), run(self.flow_head, out)
        if sf is not None:
            delta_net = ops.resize(delta_net, sf)
            delta_flow = sf * ops.resize(delta_flow, sf)
        return delta_net, delta_flow


def _upsampler(in_ch, shuffles):
    c0 = in_ch // (4 ** shuffles)
    return [PixelShuffle(2) for _ in range(shuffles)] + \
        [convrelu(c0, in_ch // 4, 5, 1, 2)] + [convrelu(in_ch // 4, in_ch // 4) for _ in range(3)] + \
        [convrelu(in_ch // 4, in_ch // 2), nn.Conv2d(in_ch // 2, in_ch // 2, 1), nn.BatchNorm(in_ch // 2), nn.ReLU()]


class NewInitDecoder(nn.Module):
    def __init__(self, in_ch=256, skip_ch=64):
        super().__init__()
        self.upsample = _upsampler(in_ch, 1)
        c = in_ch // 2
        self.convblock = [convrelu(c * 2 + 16, c, 1, 1, 0), ResBlock(c, skip_ch), ResBlock(c, skip_ch),
                          ResBlock(c, skip_ch), nn.Conv2d(c, c + 5, 3, padding=1)]

    def __call__(self, f0, f1, flow0_in, flow1_in, img0, img1):
        f0, f1 = run(self.upsample, f0), run(self.upsample, f1)
        f_in = [ops.warp(f0, flow0_in), ops.warp(f1, flow1_in), flow0_in, flow1_in]
        sf = f0.shape[1] / img0.shape[1]
        img0, img1 = ops.resize(img0, sf), ops.resize(img1, sf)
        f_in += [img0, img1, ops.warp(img0, flow0_in), ops.warp(img1, flow1_in)]
        out = run(self.convblock, mx.concatenate(f_in, axis=-1))
        return flow0_in + out[..., 0:2], flow1_in + out[..., 2:4], out[..., 4:]


class NewMultiFlowDecoder(nn.Module):
    def __init__(self, in_ch=128, skip_ch=64, num_flows=3):
        super().__init__()
        self.n = num_flows
        self.upsample = _upsampler(in_ch, 2)
        c = in_ch * 2
        self.convblock = [convrelu(c + 17, c), ResBlock(c, skip_ch), ResBlock(c, skip_ch),
                          ResBlock(c, skip_ch), nn.Conv2d(c, 8 * num_flows, 3, padding=1)]

    def __call__(self, ft_, f0, f1, flow0, flow1, mask, img0, img1):
        n = self.n
        f0, f1 = run(self.upsample, f0), run(self.upsample, f1)
        flow0, flow1 = 4.0 * ops.resize(flow0, 4.0), 4.0 * ops.resize(flow1, 4.0)
        ft_, mask = ops.resize(ft_, 4.0), ops.resize(mask, 4.0)
        f_in = [ft_, ops.warp(f0, flow0), ops.warp(f1, flow1), flow0, flow1, mask,
                img0, img1, ops.warp(img0, flow0), ops.warp(img1, flow1)]
        out = run(self.convblock, mx.concatenate(f_in, axis=-1))
        d0, d1 = out[..., :2 * n], out[..., 2 * n:4 * n]
        dmask, img_res = out[..., 4 * n:5 * n], out[..., 5 * n:]
        mask = mx.sigmoid(dmask + mx.tile(mask, (1, 1, 1, n)))
        return d0 + mx.tile(flow0, (1, 1, 1, n)), d1 + mx.tile(flow1, (1, 1, 1, n)), mask, img_res


class HypoNet(nn.Module):
    """Coordinate MLP (5 layers, sine activation) with the per-pixel latent concatenated.

    Weight normalisation is folded into the weights by convert.py.
    """

    def __init__(self, dims=(35, 128, 128, 128, 128, 2), w0=1.0, output_bias=0.5):
        super().__init__()
        self.layers = [nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.w0, self.output_bias = w0, output_bias

    def __call__(self, coord, pixel_latent):
        """coord (B, H, W, 3) as (t, y, x); pixel_latent (B, h, w, 32) -> (B, H, W, 2)."""
        B, H, W, _ = coord.shape
        lat = ops.resize(pixel_latent, size=(H, W))
        h = mx.concatenate([lat, coord], axis=-1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = mx.sin(self.w0 * h)
        return h + self.output_bias


# ------------------------------------------------------------------- correlation

class BidirCorr:
    """raft.corr.BidirCorrBlock: 4-level correlation pyramids in both directions."""

    def __init__(self, fmap1, fmap2, levels=4, radius=4):
        B, H, W, C = fmap1.shape
        self.levels, self.radius = levels, radius
        corr = (fmap1.reshape(B, H * W, C) @ fmap2.reshape(B, H * W, C).transpose(0, 2, 1)) / math.sqrt(C)
        c = corr.reshape(B * H * W, H, W, 1)
        cT = corr.transpose(0, 2, 1).reshape(B * H * W, H, W, 1)
        self.pyr, self.pyr_T = [c], [cT]
        for _ in range(levels - 1):
            c, cT = ops.avg_pool2(c), ops.avg_pool2(cT)
            self.pyr.append(c)
            self.pyr_T.append(cT)

    @classmethod
    def from_pyramids(cls, pyr, pyr_T, radius=4):
        obj = cls.__new__(cls)
        obj.pyr, obj.pyr_T, obj.levels, obj.radius = list(pyr), list(pyr_T), len(pyr), radius
        return obj

    def __call__(self, coords0, coords1):
        B, H, W, _ = coords0.shape
        c0, c1 = coords0.reshape(-1, 2), coords1.reshape(-1, 2)
        out, out_T = [], []
        for i in range(self.levels):
            s = 2 ** i
            out.append(ops.lookup_window(self.pyr[i][..., 0], c0 / s, self.radius))
            out_T.append(ops.lookup_window(self.pyr_T[i][..., 0], c1 / s, self.radius))
        return (mx.concatenate(out, axis=-1).reshape(B, H, W, -1),
                mx.concatenate(out_T, axis=-1).reshape(B, H, W, -1))


# ------------------------------------------------------------------------ GIMM-VFI

def _blur3x3(x):
    """Reflect-padded 3x3 binomial blur per channel (GIMM g_filter via conv3d)."""
    k = mx.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=mx.float32) / 16.0
    C = x.shape[-1]
    w = mx.broadcast_to(k[None, :, :, None], (C, 3, 3, 1))
    return mx.conv2d(ops.reflect_pad(x, 1), w, groups=C)


class GIMMVFI_F(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow_estimator = FlowFormer()
        self.amt_init_decoder = NewInitDecoder(256, 64)
        self.amt_final_decoder = NewMultiFlowDecoder(128, 64)
        self.amt_update4_low = AMTUpdateBlock(128, scale_factor=2.0)
        self.amt_update4_high = AMTUpdateBlock(128, scale_factor=None)
        self.amt_comb_block = [nn.Conv2d(9, 18, 7, padding=3), nn.PReLU(18), nn.Conv2d(18, 3, 7, padding=3)]
        self.alpha_v = mx.ones((1,))
        self.alpha_fe = mx.ones((1,))
        self.cnn_encoder = [nn.Conv2d(2, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1), LeakyReLU(),
                            LateralBlock(32), LateralBlock(32), LateralBlock(32), LeakyReLU(), ReflectConv(32, 16)]
        self.res_conv = [nn.Conv2d(64, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1), LeakyReLU(),
                         LateralBlock(64), LeakyReLU(), ReflectConv(64, 32)]
        self.hyponet = HypoNet()
        self.batched = True  # set False for the one-at-a-time reference path

    # -- motion field

    def splatting_weights(self, f01, f10):
        f = mx.concatenate([f01, f10], axis=0)
        blurred = _blur3x3(mx.concatenate([f ** 2, f], axis=-1))
        var = mx.sqrt(mx.maximum(blurred[..., :2] - blurred[..., 2:] ** 2, 1e-9)).mean(axis=-1, keepdims=True)
        B = f01.shape[0]
        var01, var10 = var[:B], var[B:]
        err01 = mx.abs(-ops.warp(f10, f01) - f01).mean(axis=-1, keepdims=True)
        err10 = mx.abs(-ops.warp(f01, f10) - f10).mean(axis=-1, keepdims=True)
        w1 = 1 / (1 + err01 * self.alpha_fe) + 1 / (1 + var01 * self.alpha_v)
        w2 = 1 / (1 + err10 * self.alpha_fe) + 1 / (1 + var10 * self.alpha_v)
        return w1, w2

    def motion(self, f01, f10, t, out_hw):
        """Continuous flow F_{t->?} from GIMM (unnormalised), at out_hw. f01/f10: (B,h,w,2)."""
        both = mx.concatenate([f01, -f10], axis=-1)
        B = f01.shape[0]
        scaler = mx.abs(both.reshape(B, -1)).max(axis=-1).reshape(B, 1, 1, 1)
        nf01 = (f01 / scaler + 1) / 2
        nf10 = (-f10 / scaler + 1) / 2
        w1, w2 = self.splatting_weights(f01, f10)
        pl0, pl1 = run(self.cnn_encoder, nf01), run(self.cnn_encoder, nf10)
        s0 = ops.softsplat_linear_zeroeps(pl0, f01 * t, w1)
        s1 = ops.softsplat_linear_zeroeps(pl1, f10 * (1 - t), w2)
        lat = mx.concatenate([s0, s1], axis=-1)
        lat = lat + run(self.res_conv, mx.concatenate([pl0, pl1, lat], axis=-1))
        H, W = out_hw
        ys = -1 + 2 * (0.5 + mx.arange(H, dtype=mx.float32)) / H
        xs = -1 + 2 * (0.5 + mx.arange(W, dtype=mx.float32)) / W
        yy, xx = mx.meshgrid(ys, xs, indexing="ij")
        coord = mx.stack([mx.full((H, W), float(t)), yy, xx], axis=-1)[None]
        coord = mx.broadcast_to(coord, (B, H, W, 3))
        out = self.hyponet(coord, lat)
        return (out * 2 - 1) * scaler

    # -- frame synthesis

    def synthesize(self, img0, img1, flow_t, feats0, feats1, corr_fn, t, full=None):
        """img0/img1: (B,H,W,3) in [0,1] at flow resolution; full: optional full-res pair."""
        B, H, W, _ = img0.shape
        i0, i1 = 2 * img0 - 1, 2 * img1 - 1
        lookup = ops.coords_grid(B, H // 8, W // 8)
        ft0_full, ft1_full = flow_t * (-t), flow_t * (1.0 - t)
        ft0_4 = 0.25 * ops.resize(ft0_full, 0.25)
        ft1_4 = 0.25 * ops.resize(ft1_full, 0.25)

        flowt0_4, flowt1_4, ft_ = self.amt_init_decoder(feats0[-1], feats1[-1], ft0_4, ft1_4, i0, i1)
        mask_4, ft_4 = ft_[..., :1], ft_[..., 1:]

        # corr lookup at 1/8 (_amt_corr_scale_lookup, downsample=2)
        f0_8 = 0.5 * ops.resize(flowt0_4, 0.5)
        f1_8 = 0.5 * ops.resize(flowt1_4, 0.5)
        c0, c1 = corr_fn(lookup + f1_8 * (1.0 / (1.0 - t)), lookup + f0_8 * (1.0 / t))
        corr_4 = mx.concatenate([c0, c1], axis=-1)
        dft, dflow = self.amt_update4_low(ft_4, mx.concatenate([f0_8, f1_8], axis=-1), corr_4)
        flowt0_4, flowt1_4, ft_4 = flowt0_4 + dflow[..., :2], flowt1_4 + dflow[..., 2:4], ft_4 + dft

        corr_4 = ops.resize(corr_4, 2.0)
        dft, dflow = self.amt_update4_high(ft_4, mx.concatenate([flowt0_4, flowt1_4], axis=-1), corr_4)
        flowt0_4, flowt1_4, ft_4 = flowt0_4 + dflow[..., :2], flowt1_4 + dflow[..., 2:4], ft_4 + dft

        flowt0_1, flowt1_1, mask, img_res = self.amt_final_decoder(
            ft_4, feats0[0], feats1[0], flowt0_4, flowt1_4, mask_4, i0, i1)

        if full is not None:
            i0, i1 = 2 * full[0] - 1, 2 * full[1] - 1
            inv = i1.shape[1] / flowt0_1.shape[1]
            flowt0_1 = inv * ops.resize(flowt0_1, inv)
            flowt1_1 = inv * ops.resize(flowt1_1, inv)
            mask, img_res = ops.resize(mask, inv), ops.resize(img_res, inv)
        return self.combine(i0, i1, flowt0_1, flowt1_1, mask, img_res)

    def combine(self, i0, i1, flow0, flow1, mask, img_res, n=3):
        warps = []
        for k in range(n):
            m = mask[..., k:k + 1]
            w = m * ops.warp(i0, flow0[..., 2 * k:2 * k + 2]) + (1 - m) * ops.warp(i1, flow1[..., 2 * k:2 * k + 2])
            warps.append(w + img_res[..., 3 * k:3 * k + 3])
        stack = mx.concatenate(warps, axis=-1)
        res = run(self.amt_comb_block, stack)
        out = (sum(warps) / n + res + 1.0) / 2
        return mx.clip(out, 0, 1)

    # -- public API

    def prepare(self, img0, img1, ds_factor=1.0):
        """Everything that depends only on the frame pair (reused for every t).

        img0/img1: (1, H, W, 3) in [0, 1], H and W multiples of 32 (pad first).
        """
        full = (img0, img1) if ds_factor != 1.0 else None
        if full is not None:
            img0, img1 = ops.resize(img0, ds_factor), ops.resize(img1, ds_factor)
        ff = self.flow_estimator
        if not self.batched:  # reference path: one image / one direction at a time
            e0, e1 = ff.encode_image(2 * img0 - 1), ff.encode_image(2 * img1 - 1)
            f01, f10 = ff.flow(e0, e1), ff.flow(e1, e0)
            return dict(img0=img0, img1=img1, full=full, ds=ds_factor, f01=f01, f10=f10,
                        feats0=self.project_feats(e0[1]), feats1=self.project_feats(e1[1]),
                        corr=BidirCorr(self.project_fmap(e0[2]), self.project_fmap(e1[2])))
        # both frames encoded as one batch, both flow directions decoded as one batch
        enc = self._compiled("encode", self._encode_pair) if self.compile else self._encode_pair
        f01, f10, feats0, feats1, feat0, feat1 = enc(img0, img1)
        return dict(img0=img0, img1=img1, full=full, ds=ds_factor, f01=f01, f10=f10,
                    feats0=feats0, feats1=feats1, corr=BidirCorr(feat0, feat1))

    def _encode_pair(self, img0, img1):
        ff = self.flow_estimator
        ctx, cfeat, feat = ff.encode_image(2 * mx.concatenate([img0, img1], axis=0) - 1)
        flows = ff.flow((ctx, None, feat), (None, None, feat[::-1]))  # [0->1, 1->0]
        cfeat, feat = self.project_feats(cfeat), self.project_fmap(feat)
        return (flows[0:1], flows[1:2], [c[0:1] for c in cfeat], [c[1:2] for c in cfeat],
                feat[0:1], feat[1:2])

    # flow-estimator features -> what the synthesis decoders expect (identity for FlowFormer)
    def project_feats(self, feats):
        return feats

    def project_fmap(self, fmap):
        return fmap

    def interpolate(self, p, t):
        """Frame at time t in (0, 1) from prepare()'s output -> (1, H, W, 3) in [0, 1]."""
        full = p["full"]
        args = (p["img0"], p["img1"], p["f01"], p["f10"], p["feats0"], p["feats1"],
                p["corr"].pyr, p["corr"].pyr_T, list(full) if full is not None else [])
        if self.compile:  # t and ds are compile-time constants: one compiled graph per value
            fn = self._compiled(("interp", float(t), p["ds"]),
                                lambda *a: self._interpolate(*a, t=float(t), ds=p["ds"]))
            return fn(*args)
        return self._interpolate(*args, t=t, ds=p["ds"])

    def _interpolate(self, img0, img1, f01, f10, feats0, feats1, pyr, pyr_T, full, t, ds):
        full = tuple(full) if full else None
        H, W = (full[0].shape[1:3] if full is not None else img0.shape[1:3])
        flow_t = self.motion(f01, f10, t, (int(H * ds), int(W * ds)))
        corr = BidirCorr.from_pyramids(pyr, pyr_T)
        return self.synthesize(img0, img1, flow_t, feats0, feats1, corr, t, full)

    compile = True  # mx.compile the per-pair encode and per-frame interpolate paths

    def _compiled(self, key, fn):
        cache = self.__dict__.setdefault("_compile_cache", {})
        if key not in cache:
            cache[key] = mx.compile(fn)
        return cache[key]

    def __call__(self, img0, img1, t=0.5, ds_factor=1.0):
        return self.interpolate(self.prepare(img0, img1, ds_factor), t)


class GIMMVFI_R(GIMMVFI_F):
    """R variant: RAFT flow estimator; its features are projected to FlowFormer's widths."""

    def __init__(self):
        super().__init__()
        from .raft import RAFT
        self.flow_estimator = RAFT()
        self.amt_last_cproj = nn.Conv2d(128, 256, 1)
        self.amt_second_last_cproj = nn.Conv2d(96, 128, 1)
        self.amt_fproj = nn.Conv2d(256, 256, 1)

    def project_feats(self, feats):
        return [self.amt_second_last_cproj(feats[0]), self.amt_last_cproj(feats[1])]

    def project_fmap(self, fmap):
        return self.amt_fproj(fmap)


def variant_of(weights_path):
    """'r' if the weights hold a RAFT flow estimator, else 'f'."""
    return "r" if any(k.startswith("flow_estimator.fnet.") for k in mx.load(weights_path)) else "f"


def load_model(weights_path, fast=True):
    """fast=True applies gimm_mlx.fast (channel padding, fused GRU gates): same maths, faster.
    The variant (F = FlowFormer, R = RAFT) is detected from the weights."""
    model = GIMMVFI_R() if variant_of(weights_path) == "r" else GIMMVFI_F()
    model.load_weights(weights_path, strict=True)
    model.eval()
    if fast:
        from .fast import optimize
        optimize(model)
    return model
