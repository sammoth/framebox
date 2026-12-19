// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// timm Twins-SVT-Large, first two stages (as used by FlowFormer). Mirrors gimm_mlx/twins.py;
// parameter keys match the PyTorch state dict under "...svt.".

import MLX
import MLXNN

func sdpa(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float) -> MLXArray {
    MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
}

final class Mlp: Module {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear
    init(_ dim: Int, _ hidden: Int) {
        _fc1.wrappedValue = Linear(dim, hidden)
        _fc2.wrappedValue = Linear(hidden, dim)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(x))) }
}

protocol SizedAttention {
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray
}

final class LocallyGroupedAttn: Module, SizedAttention {
    let numHeads: Int, ws: Int
    @ModuleInfo var qkv: Linear
    @ModuleInfo var proj: Linear
    init(_ dim: Int, heads: Int, ws: Int) {
        numHeads = heads; self.ws = ws
        _qkv.wrappedValue = Linear(dim, dim * 3)
        _proj.wrappedValue = Linear(dim, dim)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), C = x.dim(2), (H, W) = size
        let hd = C / numHeads
        var h = x.reshaped([B, H, W, C])
        let padR = (ws - W % ws) % ws, padB = (ws - H % ws) % ws
        if padR > 0 || padB > 0 { h = padded(h, widths: [0, [0, padB], [0, padR], 0]) }
        let Hp = H + padB, Wp = W + padR, gh = Hp / ws, gw = Wp / ws
        h = h.reshaped([B, gh, ws, gw, ws, C]).transposed(0, 1, 3, 2, 4, 5)
        let qkv = self.qkv(h).reshaped([B * gh * gw, ws * ws, 3, numHeads, hd]).transposed(2, 0, 3, 1, 4)
        var o = sdpa(qkv[0], qkv[1], qkv[2], scale: (1 / Float(hd).squareRoot()))
        o = o.transposed(0, 2, 1, 3).reshaped([B, gh, gw, ws, ws, C]).transposed(0, 1, 3, 2, 4, 5)
        o = o.reshaped([B, Hp, Wp, C])[0..., 0 ..< H, 0 ..< W].reshaped([B, N, C])
        return proj(o)
    }
}

final class GlobalSubSampleAttn: Module, SizedAttention {
    let numHeads: Int
    @ModuleInfo var q: Linear
    @ModuleInfo var kv: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo var sr: Conv
    @ModuleInfo var norm: LayerNorm
    init(_ dim: Int, heads: Int, sr: Int) {
        numHeads = heads
        _q.wrappedValue = Linear(dim, dim)
        _kv.wrappedValue = Linear(dim, dim * 2)
        _proj.wrappedValue = Linear(dim, dim)
        _sr.wrappedValue = Conv(dim, dim, IntOrPair(sr), stride: IntOrPair(sr))
        _norm.wrappedValue = LayerNorm(dimensions: dim)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), C = x.dim(2)
        let hd = C / numHeads
        let qh = q(x).reshaped([B, N, numHeads, hd]).transposed(0, 2, 1, 3)
        let s = norm(sr(x.reshaped([B, size.0, size.1, C])).reshaped([B, -1, C]))
        let kvh = kv(s).reshaped([B, -1, 2, numHeads, hd]).transposed(2, 0, 3, 1, 4)
        let o = sdpa(qh, kvh[0], kvh[1], scale: (1 / Float(hd).squareRoot())).transposed(0, 2, 1, 3).reshaped([B, N, C])
        return proj(o)
    }
}

final class TwinsBlock: Module {
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var attn: Module
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var mlp: Mlp
    init(_ dim: Int, heads: Int, sr: Int, ws: Int) {
        _norm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _attn.wrappedValue = ws == 1 ? GlobalSubSampleAttn(dim, heads: heads, sr: sr)
                                     : LocallyGroupedAttn(dim, heads: heads, ws: ws)
        _norm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _mlp.wrappedValue = Mlp(dim, dim * 4)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray {
        let h = x + (attn as! SizedAttention)(norm1(x), size)
        return h + mlp(norm2(h))
    }
}

final class PosConv: Module {
    let proj: [Conv]
    init(_ dim: Int) { proj = [Conv(dim, dim, 3, padding: 1, groups: dim)] }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), C = x.dim(2)
        let m = x.reshaped([B, size.0, size.1, C])
        return (proj[0](m) + m).reshaped([B, N, C])
    }
}

final class TwinsPatchEmbed: Module {
    @ModuleInfo var proj: Conv
    @ModuleInfo var norm: LayerNorm
    init(patch: Int, cin: Int, dim: Int) {
        _proj.wrappedValue = Conv(cin, dim, IntOrPair(patch), stride: IntOrPair(patch))
        _norm.wrappedValue = LayerNorm(dimensions: dim)
    }
    func callAsFunction(_ x: MLXArray) -> (MLXArray, (Int, Int)) {
        let y = proj(x)
        let B = y.dim(0), H = y.dim(1), W = y.dim(2), C = y.dim(3)
        return (norm(y.reshaped([B, H * W, C])), (H, W))
    }
}

final class TwinsSVTLarge2: Module {
    @ModuleInfo(key: "patch_embeds") var patchEmbeds: [TwinsPatchEmbed]
    @ModuleInfo var blocks: [[TwinsBlock]]
    @ModuleInfo(key: "pos_block") var posBlock: [PosConv]

    override init() {
        let dims = [128, 256], heads = [4, 8], srs = [8, 4]
        _patchEmbeds.wrappedValue = [TwinsPatchEmbed(patch: 4, cin: 3, dim: 128),
                                     TwinsPatchEmbed(patch: 2, cin: 128, dim: 256)]
        _blocks.wrappedValue = (0 ..< 2).map { k in
            (0 ..< 2).map { i in TwinsBlock(dims[k], heads: heads[k], sr: srs[k], ws: i % 2 == 0 ? 7 : 1) }
        }
        _posBlock.wrappedValue = dims.map { PosConv($0) }
    }

    /// NHWC image -> (stage-1 map, [stage-0 map, stage-1 map]).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, [MLXArray]) {
        var h = x
        var feats = [MLXArray]()
        for s in 0 ..< 2 {
            let (tokens, size) = patchEmbeds[s](h)
            var t = tokens
            for (j, blk) in blocks[s].enumerated() {
                t = blk(t, size)
                if j == 0 { t = posBlock[s](t, size) }
            }
            h = t.reshaped([t.dim(0), size.0, size.1, -1])
            feats.append(h)
        }
        return (h, feats)
    }
}

/// FlowFormer's `twins_svt_large` wrapper (weights under ".svt.").
final class TwinsWrapper: Module {
    @ModuleInfo var svt: TwinsSVTLarge2
    override init() { _svt.wrappedValue = TwinsSVTLarge2() }
    func callAsFunction(_ x: MLXArray) -> (MLXArray, [MLXArray]) { svt(x) }
}
