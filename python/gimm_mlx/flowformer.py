# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""FlowFormer (latentcostformer, GIMM-VFI's 'submission' config) in MLX.

Batched inputs are supported (each sample uses its own context).

Mirrors GIMM-VFI/src/models/generalizable_INR/flowformer with parameter names
matching the PyTorch state dict under `flow_estimator.`. Maps are NHWC; coordinates
are (x, y). Only the inference path GIMM-VFI uses is implemented.
"""
import mlx.core as mx
import mlx.nn as nn

from . import ops
from .twins import Mlp, TwinsWrapper, sdpa

CFG = dict(cost_latent_input_dim=64, cost_latent_token_num=8, cost_latent_dim=128,
           query_latent_dim=64, encoder_depth=3, patch_size=8, vert_c_dim=64, decoder_depth=32)


def run(layers, x):
    """Apply a (possibly nested) list of layers, like nested nn.Sequential."""
    for layer in layers:
        x = run(layer, x) if isinstance(layer, list) else layer(x)
    return x


def mha(q, k, v, heads, scale):
    """FlowFormer MultiHeadAttention on (B, N, C) tensors (scale = (dim/heads)^-0.5)."""
    B, N, C = q.shape
    M = k.shape[1]
    hd = C // heads
    q = q.reshape(B, N, heads, hd).transpose(0, 2, 1, 3)
    k = k.reshape(B, M, heads, hd).transpose(0, 2, 1, 3)
    v = v.reshape(B, M, heads, v.shape[-1] // heads).transpose(0, 2, 1, 3)
    return sdpa(q, k, v, scale).transpose(0, 2, 1, 3).reshape(B, N, -1)


# ------------------------------------------------------------------ cost encoder

class CostPatchEmbed(nn.Module):
    """encoder.PatchEmbed (patch 8): cost map -> tokens with linear position encoding."""

    def __init__(self, dim=64, patch=8):
        super().__init__()
        self.patch, self.dim = patch, dim
        self.proj = [nn.Conv2d(1, dim // 4, 6, stride=2, padding=2), nn.ReLU(),
                     nn.Conv2d(dim // 4, dim // 2, 6, stride=2, padding=2), nn.ReLU(),
                     nn.Conv2d(dim // 2, dim, 6, stride=2, padding=2)]
        self.ffn_with_coord = [nn.Conv2d(dim * 2, dim * 2, 1), nn.ReLU(), nn.Conv2d(dim * 2, dim * 2, 1)]
        self.norm = nn.LayerNorm(dim * 2)

    def __call__(self, x):  # x: (P, H, W, 1)
        P, H, W, _ = x.shape
        p = self.patch
        pad_r, pad_b = (p - W % p) % p, (p - H % p) % p
        if pad_r or pad_b:
            x = mx.pad(x, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))
        x = run(self.proj, x)
        _, h3, w3, _ = x.shape
        coord = ops.coords_grid(1, h3, w3)[0] * p + p / 2
        pe = ops.linear_pos_embed(coord, self.dim)                      # (h3, w3, dim)
        x = mx.concatenate([x, mx.broadcast_to(pe[None], (P, h3, w3, self.dim))], axis=-1)
        x = run(self.ffn_with_coord, x)
        return self.norm(x.reshape(P, h3 * w3, -1)), (h3, w3)


class CrossAttentionLayer(nn.Module):
    """encoder.CrossAttentionLayer: shared latent queries attend to each pixel's cost tokens."""

    def __init__(self, dim=128, tgt_dim=128, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (dim / heads) ** -0.5
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(tgt_dim, dim), nn.Linear(tgt_dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn = [nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(dim, dim)]

    def __call__(self, query, tgt):  # query (1, T, C), tgt (P, M, C)
        # The T queries are shared by all P cost maps, so score every key against all
        # queries of all heads with one matmul against a block-diagonal query matrix
        # (MLX's fused attention is very slow for these tiny shapes: 72 ms -> 10 ms).
        P, M, _ = tgt.shape
        T, C = query.shape[1], query.shape[2]
        nh = self.heads
        hd = C // nh
        q = (self.q(self.norm1(query))[0] * self.scale).reshape(T, nh, hd)          # (T, h, d)
        eye = mx.eye(nh, dtype=q.dtype)
        qbd = (eye[:, None, :, None] * q.transpose(1, 2, 0)[:, :, None, :])          # (h, d, h', T)
        qbd = qbd.reshape(C, nh * T)                                                 # rows h*hd+d, cols h'*T+i
        s = (self.k(tgt).reshape(P * M, C) @ qbd).reshape(P, M, nh, T).transpose(0, 2, 3, 1)  # (P,h,i,j)
        v = self.v(tgt).reshape(P, M, nh, hd).transpose(0, 2, 1, 3)                  # (P,h,j,d)
        o = (mx.softmax(s, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(P, T, C)
        x = query + self.proj(o)
        return x + run(self.ffn, self.norm2(x))


class SelfAttentionLayer(nn.Module):
    def __init__(self, dim=128, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = (dim / heads) ** -0.5
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn = [nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(dim, dim)]

    def __call__(self, x):
        h = self.norm1(x)
        x = x + self.proj(mha(self.q(h), self.k(h), self.v(h), self.heads, self.scale))
        return x + run(self.ffn, self.norm2(x))


class LocallyGroupedAttnRPEContext(nn.Module):
    def __init__(self, dim=128, heads=8, ws=7, vert_c_dim=64):
        super().__init__()
        self.heads, self.ws, self.vc = heads, ws, vert_c_dim
        self.context_proj = nn.Linear(256, vert_c_dim)
        self.q = nn.Linear(dim + vert_c_dim, dim)
        self.k = nn.Linear(dim + vert_c_dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x, size, context):  # x (B, N, C); context (1, H, W, 256)
        B, N, C = x.shape
        H, W = size
        ws, nh = self.ws, self.heads
        hd = C // nh
        # one context per sample, repeated for each of its latent tokens (x is (sample, token)-major);
        # the PyTorch original tiles instead, which is only correct for a single sample
        ctx = self.context_proj(context)
        ctx = mx.repeat(ctx, B // ctx.shape[0], axis=0)
        x = x.reshape(B, H, W, C)
        x_qk = mx.concatenate([x, ctx], axis=-1)
        pad_r, pad_b = (ws - W % ws) % ws, (ws - H % ws) % ws
        if pad_r or pad_b:
            pw = ((0, 0), (0, pad_b), (0, pad_r), (0, 0))
            x, x_qk = mx.pad(x, pw), mx.pad(x_qk, pw)
        Hp, Wp = H + pad_b, W + pad_r
        _h, _w = Hp // ws, Wp // ws

        def windows(t):
            return t.reshape(B, _h, ws, _w, ws, -1).transpose(0, 1, 3, 2, 4, 5).reshape(B * _h * _w, ws * ws, -1)

        x, x_qk = windows(x), windows(x_qk)
        pe = ops.linear_pos_embed(ops.coords_grid(1, ws, ws)[0].reshape(-1, 2), C + self.vc)
        x_qk = x_qk + pe

        def heads_(t):
            return t.reshape(B * _h * _w, ws * ws, nh, hd).transpose(0, 2, 1, 3)

        o = sdpa(heads_(self.q(x_qk)), heads_(self.k(x_qk)), heads_(self.v(x)), hd ** -0.5)
        o = o.transpose(0, 2, 1, 3).reshape(B, _h, _w, ws, ws, C).transpose(0, 1, 3, 2, 4, 5)
        o = o.reshape(B, Hp, Wp, C)[:, :H, :W].reshape(B, N, C)
        return self.proj(o)


class GlobalSubSampleAttnRPEContext(nn.Module):
    def __init__(self, dim=128, heads=8, sr=4, vert_c_dim=64):
        super().__init__()
        self.heads, self.sr_ratio, self.vc = heads, sr, vert_c_dim
        self.context_proj = nn.Linear(256, vert_c_dim)
        self.q = nn.Linear(dim + vert_c_dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.sr_key = nn.Conv2d(dim + vert_c_dim, dim, sr, stride=sr)
        self.sr_value = nn.Conv2d(dim, dim, sr, stride=sr)
        self.norm = nn.LayerNorm(dim)

    def __call__(self, x, size, context):
        B, N, C = x.shape
        H, W = size
        sr, nh = self.sr_ratio, self.heads
        hd = C // nh
        # one context per sample, repeated for each of its latent tokens (x is (sample, token)-major);
        # the PyTorch original tiles instead, which is only correct for a single sample
        ctx = self.context_proj(context)
        ctx = mx.repeat(ctx, B // ctx.shape[0], axis=0)
        x = x.reshape(B, H, W, C)
        x_qk = mx.concatenate([x, ctx], axis=-1)
        pad_r, pad_b = (sr - W % sr) % sr, (sr - H % sr) % sr
        if pad_r or pad_b:
            pw = ((0, 0), (0, pad_b), (0, pad_r), (0, 0))
            x, x_qk = mx.pad(x, pw), mx.pad(x_qk, pw)
        Hp, Wp = H + pad_b, W + pad_r
        pe_q = ops.linear_pos_embed(ops.coords_grid(1, Hp, Wp)[0], C + self.vc)
        q = self.q(x_qk + pe_q).reshape(B, Hp * Wp, nh, hd).transpose(0, 2, 1, 3)
        v_in = self.norm(self.sr_value(x).reshape(B, -1, C))
        k_in = self.norm(self.sr_key(x_qk).reshape(B, -1, C))
        pe_k = ops.linear_pos_embed(ops.coords_grid(1, Hp // sr, Wp // sr)[0].reshape(-1, 2) * sr, C)
        k = self.k(k_in + pe_k).reshape(B, -1, nh, hd).transpose(0, 2, 1, 3)
        v = self.v(v_in).reshape(B, -1, nh, hd).transpose(0, 2, 1, 3)
        o = sdpa(q, k, v, hd ** -0.5).transpose(0, 2, 1, 3).reshape(B, Hp, Wp, C)
        return self.proj(o[:, :H, :W].reshape(B, N, C))


class RPEBlock(nn.Module):
    """GIMM's LatentCostFormer/twins.py Block (with_rpe, vert_c_dim) - LayerNorm eps 1e-5."""

    def __init__(self, attn, dim=128):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = attn
        self.mlp = Mlp(dim, dim * 4)

    def __call__(self, x, size, context):
        x = x + self.attn(self.norm1(x), size, context)
        return x + self.mlp(self.norm2(x))


class VerticalSelfAttentionLayer(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.local_block = RPEBlock(LocallyGroupedAttnRPEContext(dim))
        self.global_block = RPEBlock(GlobalSubSampleAttnRPEContext(dim))

    def __call__(self, x, size, context):
        return self.global_block(self.local_block(x, size, context), size, context)


class CostPerceiverEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        c = CFG
        self.patch_embed = CostPatchEmbed(c["cost_latent_input_dim"], c["patch_size"])
        self.latent_tokens = mx.zeros((1, c["cost_latent_token_num"], c["cost_latent_dim"]))
        self.input_layer = CrossAttentionLayer(c["cost_latent_dim"], c["cost_latent_input_dim"] * 2)
        self.encoder_layers = [SelfAttentionLayer(c["cost_latent_dim"]) for _ in range(c["encoder_depth"])]
        self.vertical_encoder_layers = [VerticalSelfAttentionLayer(c["cost_latent_dim"])
                                        for _ in range(c["encoder_depth"])]

    def __call__(self, cost_maps, size1, context):
        """cost_maps (B*H1*W1, H2, W2, 1) -> cost memory (B*H1*W1, T, C)."""
        H1, W1 = size1
        T = CFG["cost_latent_token_num"]
        x, _ = self.patch_embed(cost_maps)
        x = self.input_layer(self.latent_tokens, x)
        short_cut = x
        P, _, C = x.shape
        B = P // (H1 * W1)
        for layer, vert in zip(self.encoder_layers, self.vertical_encoder_layers):
            x = layer(x)
            x = x.reshape(B, H1 * W1, T, C).transpose(0, 2, 1, 3).reshape(B * T, H1 * W1, C)
            x = vert(x, (H1, W1), context)
            x = x.reshape(B, T, H1 * W1, C).transpose(0, 2, 1, 3).reshape(P, T, C)
        return x + short_cut


class MemoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat_encoder = TwinsWrapper()
        self.channel_convertor = nn.Conv2d(256, 256, 1, bias=False)
        self.cost_perceiver_encoder = CostPerceiverEncoder()


# ------------------------------------------------------------------------ decoder

class DecoderCrossAttention(nn.Module):
    """decoder.CrossAttentionLayer (add_flow_token, linear pe)."""

    def __init__(self, qk_dim=64, tgt_dim=128, heads=8):
        super().__init__()
        self.heads, self.dim = heads, qk_dim
        self.scale = (qk_dim / heads) ** -0.5
        self.norm1, self.norm2 = nn.LayerNorm(qk_dim), nn.LayerNorm(qk_dim)
        self.q, self.k, self.v = nn.Linear(qk_dim, qk_dim), nn.Linear(tgt_dim, qk_dim), nn.Linear(tgt_dim, qk_dim)
        self.proj = nn.Linear(qk_dim * 2, qk_dim)
        self.ffn = [nn.Linear(qk_dim, qk_dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(qk_dim, qk_dim)]

    def __call__(self, query, key, value, coords):  # query (P,1,C); coords (P,2)
        pe = ops.linear_pos_embed(coords[:, None, :], self.dim)
        q = self.q(self.norm1(query) + pe)
        # single query per pixel over a handful of keys: element-wise is ~3x faster than SDPA
        P, M, C = key.shape
        nh = self.heads
        s = (q.reshape(P, 1, nh, -1) * key.reshape(P, M, nh, -1)).sum(-1) * self.scale  # (P, M, h)
        a = mx.softmax(s, axis=1)
        x = (a[..., None] * value.reshape(P, M, nh, -1)).sum(1).reshape(P, 1, -1)
        x = query + self.proj(mx.concatenate([x, query], axis=-1))
        return x + run(self.ffn, self.norm2(x))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attend = DecoderCrossAttention()


class BasicMotionEncoder(nn.Module):
    def __init__(self, cor_planes=81 + 64):
        super().__init__()
        self.convc1 = nn.Conv2d(cor_planes, 256, 1)
        self.convc2 = nn.Conv2d(256, 192, 3, padding=1)
        self.convf1 = nn.Conv2d(2, 128, 7, padding=3)
        self.convf2 = nn.Conv2d(128, 64, 3, padding=1)
        self.conv = nn.Conv2d(64 + 192, 128 - 2, 3, padding=1)

    def __call__(self, flow, corr):
        cor = nn.relu(self.convc2(nn.relu(self.convc1(corr))))
        flo = nn.relu(self.convf2(nn.relu(self.convf1(flow))))
        out = nn.relu(self.conv(mx.concatenate([cor, flo], axis=-1)))
        return mx.concatenate([out, flow], axis=-1)


class SepConvGRU(nn.Module):
    def __init__(self, hidden=128, inp=384):
        super().__init__()
        c = hidden + inp
        for n in ("z", "r", "q"):
            setattr(self, f"conv{n}1", nn.Conv2d(c, hidden, (1, 5), padding=(0, 2)))
            setattr(self, f"conv{n}2", nn.Conv2d(c, hidden, (5, 1), padding=(2, 0)))

    def __call__(self, h, x):
        C = h.shape[-1]
        for s in ("1", "2"):
            hx = mx.concatenate([h, x], axis=-1)
            if getattr(self, "fused", False):  # see fast.fuse_gru
                zr = mx.sigmoid(getattr(self, "convzr" + s)(hx))
                z, r = zr[..., :C], zr[..., C:]
            else:
                z = mx.sigmoid(getattr(self, "convz" + s)(hx))
                r = mx.sigmoid(getattr(self, "convr" + s)(hx))
            q = mx.tanh(getattr(self, "convq" + s)(mx.concatenate([r * h, x], axis=-1)))
            h = (1 - z) * h + z * q
        return h


class FlowHead(nn.Module):
    def __init__(self, cin=128, hidden=256):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, 2, 3, padding=1)

    def __call__(self, x):
        return self.conv2(nn.relu(self.conv1(x)))


class Aggregate(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.to_v = nn.Conv2d(dim, dim, 1, bias=False)
        self.gamma = mx.zeros((1,))

    def __call__(self, attn, fmap):  # attn (B, HW, HW)
        B, H, W, C = fmap.shape
        v = self.to_v(fmap).reshape(B, H * W, C)
        return fmap + self.gamma * (attn @ v).reshape(B, H, W, C)


class GMAUpdateBlock(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.encoder = BasicMotionEncoder()
        self.gru = SepConvGRU(hidden, 128 + hidden + hidden)
        self.flow_head = FlowHead(hidden, 256)
        self.mask = [nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 64 * 9, 1)]
        self.aggregator = Aggregate(128)

    def __call__(self, net, inp, corr, flow, attention, need_mask):
        motion = self.encoder(flow, corr)
        motion_global = self.aggregator(attention, motion)
        net = self.gru(net, mx.concatenate([inp, motion, motion_global], axis=-1))
        delta_flow = self.flow_head(net)
        mask = 0.25 * run(self.mask, net) if need_mask else None
        return net, mask, delta_flow


class GMAAttention(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.to_qk = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.scale = dim ** -0.5

    def __call__(self, fmap):
        B, H, W, C = fmap.shape
        qk = self.to_qk(fmap).reshape(B, H * W, 2 * C)
        q, k = qk[..., :C] * self.scale, qk[..., C:]
        return mx.softmax(q @ k.transpose(0, 2, 1), axis=-1)


class MemoryDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        dim = CFG["query_latent_dim"]
        self.flow_token_encoder = [nn.Conv2d(81, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1)]
        self.proj = nn.Conv2d(256, 256, 1)
        self.decoder_layer = DecoderLayer()
        self.update_block = GMAUpdateBlock(128)
        self.att = GMAAttention(128)

    def __call__(self, cost_memory, context, cost_maps, iters=None):
        """cost_maps (B*H1*W1, H2, W2); context (B, H1, W1, 256) -> flow at 8x (B, 8H1, 8W1, 2)."""
        B, H1, W1, _ = context.shape
        P = B * H1 * W1
        coords0 = ops.coords_grid(B, H1, W1)
        coords1 = coords0
        ctx = self.proj(context)
        net, inp = mx.tanh(ctx[..., :128]), nn.relu(ctx[..., 128:])
        attention = self.att(inp)
        ca = self.decoder_layer.cross_attend
        key, value = ca.k(cost_memory), ca.v(cost_memory)  # constant across iterations
        iters = iters or CFG["decoder_depth"]
        step = self._compiled_step() if self.compile else self._step
        for i in range(iters):
            coords1, net = step(cost_maps, key, value, inp, attention, coords0, coords1, net)
            if self.eval_every and (i + 1) % self.eval_every == 0:
                mx.eval(coords1, net)
        mask = 0.25 * run(self.update_block.mask, net)  # depends only on the final GRU state
        return ops.convex_upsample8(coords1 - coords0, mask)

    compile = True       # mx.compile one refinement iteration (fuses its many small kernels)
    eval_every = 0       # >0: materialise every N iterations (not allowed inside an outer mx.compile)

    def _step(self, cost_maps, key, value, inp, attention, coords0, coords1, net):
        """One refinement iteration. All per-call arrays are explicit inputs (compile-safe)."""
        B, H1, W1, _ = coords1.shape
        P = B * H1 * W1
        ca = self.decoder_layer.cross_attend
        c = coords1.reshape(P, 2)
        cost_forward = ops.lookup_window(cost_maps, c).reshape(B, H1, W1, 81)
        query = run(self.flow_token_encoder, cost_forward).reshape(P, 1, -1)
        cost_global = ca(query, key, value, c).reshape(B, H1, W1, -1)
        corr = mx.concatenate([cost_global, cost_forward], axis=-1)
        net, _, delta = self.update_block(net, inp, corr, coords1 - coords0, attention, need_mask=False)
        return coords1 + delta, net

    def _compiled_step(self):
        if getattr(self, "_step_c", None) is None:
            self._step_c = mx.compile(self._step)
        return self._step_c


# ------------------------------------------------------------------------ FlowFormer

class FlowFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_encoder = MemoryEncoder()
        self.memory_decoder = MemoryDecoder()
        self.context_encoder = TwinsWrapper()

    def encode_image(self, img):
        """Per-image work shared by both flow directions. img: NHWC in [-1, 1].

        Returns (context, context feats [1/4, 1/8], channel-converted feature map).
        """
        context, cfeat = self.context_encoder(img)
        feat, _ = self.memory_encoder.feat_encoder(img)
        return context, cfeat, self.memory_encoder.channel_convertor(feat)

    def flow(self, enc1, enc2, iters=None):
        """Flow image1 -> image2 from encode_image() outputs. Returns (B, 8H1, 8W1, 2)."""
        context, _, f1 = enc1
        _, _, f2 = enc2
        B, H1, W1, C = f1.shape
        corr = f1.reshape(B, H1 * W1, C) @ f2.reshape(B, H1 * W1, C).transpose(0, 2, 1)
        cost_maps = corr.reshape(B * H1 * W1, H1, W1)
        memory = self.memory_encoder.cost_perceiver_encoder(cost_maps[..., None], (H1, W1), context)
        return self.memory_decoder(memory, context, cost_maps, iters)
