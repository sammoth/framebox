# Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
# See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)
"""timm Twins-SVT-Large, first two stages only (as used by FlowFormer), in MLX.

Mirrors timm/models/twins.py (LocallyGroupedAttn, GlobalSubSampleAttn, Block,
PosConv, PatchEmbed) with parameter names matching the PyTorch state dict under
`...svt.`. Tensors are token sequences (B, N, C) or NHWC maps.
"""
import mlx.core as mx
import mlx.nn as nn


def sdpa(q, k, v, scale):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))


class LocallyGroupedAttn(nn.Module):
    """Window attention; zero-padded tokens take part, exactly like timm."""

    def __init__(self, dim, num_heads, ws):
        super().__init__()
        self.num_heads, self.ws = num_heads, ws
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x, size):
        B, N, C = x.shape
        H, W = size
        ws, nh = self.ws, self.num_heads
        hd = C // nh
        x = x.reshape(B, H, W, C)
        pad_r, pad_b = (ws - W % ws) % ws, (ws - H % ws) % ws
        if pad_r or pad_b:
            x = mx.pad(x, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))
        Hp, Wp = H + pad_b, W + pad_r
        _h, _w = Hp // ws, Wp // ws
        x = x.reshape(B, _h, ws, _w, ws, C).transpose(0, 1, 3, 2, 4, 5)       # B,_h,_w,ws,ws,C
        qkv = self.qkv(x).reshape(B * _h * _w, ws * ws, 3, nh, hd).transpose(2, 0, 3, 1, 4)
        o = sdpa(qkv[0], qkv[1], qkv[2], hd ** -0.5)                         # (BG, nh, L, hd)
        o = o.transpose(0, 2, 1, 3).reshape(B, _h, _w, ws, ws, C).transpose(0, 1, 3, 2, 4, 5)
        o = o.reshape(B, Hp, Wp, C)[:, :H, :W].reshape(B, N, C)
        return self.proj(o)


class GlobalSubSampleAttn(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio):
        super().__init__()
        self.num_heads, self.sr_ratio = num_heads, sr_ratio
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)  # eps 1e-5 (plain nn.LayerNorm in timm)

    def __call__(self, x, size):
        B, N, C = x.shape
        nh = self.num_heads
        hd = C // nh
        q = self.q(x).reshape(B, N, nh, hd).transpose(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x = self.sr(x.reshape(B, *size, C)).reshape(B, -1, C)
            x = self.norm(x)
        kv = self.kv(x).reshape(B, -1, 2, nh, hd).transpose(2, 0, 3, 1, 4)
        o = sdpa(q, kv[0], kv[1], hd ** -0.5).transpose(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(o)


class Block(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio, ws):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = GlobalSubSampleAttn(dim, num_heads, sr_ratio) if ws == 1 else \
            LocallyGroupedAttn(dim, num_heads, ws)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)

    def __call__(self, x, size):
        x = x + self.attn(self.norm1(x), size)
        return x + self.mlp(self.norm2(x))


class PosConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = [nn.Conv2d(dim, dim, 3, padding=1, groups=dim)]

    def __call__(self, x, size):
        B, N, C = x.shape
        m = x.reshape(B, *size, C)
        return (self.proj[0](m) + m).reshape(B, N, C)


class PatchEmbed(nn.Module):
    def __init__(self, patch, cin, dim):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, patch, stride=patch)
        self.norm = nn.LayerNorm(dim)  # eps 1e-5

    def __call__(self, x):
        x = self.proj(x)
        B, H, W, C = x.shape
        return self.norm(x.reshape(B, H * W, C)), (H, W)


class TwinsSVTLarge2(nn.Module):
    """Stages 0-1 of twins_svt_large. __call__(NHWC image) -> (stage-1 map, [stage maps])."""

    def __init__(self):
        super().__init__()
        dims, heads, srs = (128, 256), (4, 8), (8, 4)
        self.patch_embeds = [PatchEmbed(4, 3, 128), PatchEmbed(2, 128, 256)]
        self.blocks = [[Block(dims[k], heads[k], srs[k], ws=7 if i % 2 == 0 else 1) for i in range(2)]
                       for k in range(2)]
        self.pos_block = [PosConv(d) for d in dims]

    def __call__(self, x):
        feats = []
        for embed, blocks, pos in zip(self.patch_embeds, self.blocks, self.pos_block):
            x, size = embed(x)
            for j, blk in enumerate(blocks):
                x = blk(x, size)
                if j == 0:
                    x = pos(x, size)
            x = x.reshape(x.shape[0], *size, -1)
            feats.append(x)
        return x, feats


class TwinsWrapper(nn.Module):
    """Matches FlowFormer's `twins_svt_large` module (weights under `.svt.`)."""

    def __init__(self):
        super().__init__()
        self.svt = TwinsSVTLarge2()

    def __call__(self, x):
        return self.svt(x)
