// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// FlowFormer (latentcostformer, GIMM-VFI's "submission" config). Mirrors gimm_mlx/flowformer.py
// (including its speed rewrites); keys match the PyTorch state dict under "flow_estimator.".

import Foundation
import MLX
import MLXNN

enum FFConfig {
    static let costLatentInputDim = 64, costLatentTokenNum = 8, costLatentDim = 128
    static let queryLatentDim = 64, encoderDepth = 3, patchSize = 8, vertCDim = 64, decoderDepth = 32
}

/// FlowFormer MultiHeadAttention via fused SDPA, (B, N, C) tensors.
func mha(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, heads: Int, scale: Float) -> MLXArray {
    let B = q.dim(0), N = q.dim(1), C = q.dim(2), M = k.dim(1), hd = C / heads
    let qh = q.reshaped([B, N, heads, hd]).transposed(0, 2, 1, 3)
    let kh = k.reshaped([B, M, heads, hd]).transposed(0, 2, 1, 3)
    let vh = v.reshaped([B, M, heads, v.dim(2) / heads]).transposed(0, 2, 1, 3)
    return sdpa(qh, kh, vh, scale: scale).transposed(0, 2, 1, 3).reshaped([B, N, -1])
}

private func ffnLayers(_ d: Int) -> [Module] { [Linear(d, d), Fn(gelu), Fn({ $0 }), Linear(d, d)] }

// MARK: - cost encoder

final class CostPatchEmbed: Module {
    let dim: Int, patch: Int
    let proj: [Module]
    @ModuleInfo(key: "ffn_with_coord") var ffnWithCoord: [Module]
    @ModuleInfo var norm: LayerNorm
    init(dim: Int = 64, patch: Int = 8) {
        self.dim = dim; self.patch = patch
        proj = [Conv(1, dim / 4, 6, stride: 2, padding: 2), Fn(relu),
                Conv(dim / 4, dim / 2, 6, stride: 2, padding: 2), Fn(relu),
                Conv(dim / 2, dim, 6, stride: 2, padding: 2)]
        _ffnWithCoord.wrappedValue = [Conv(dim * 2, dim * 2, 1), Fn(relu), Conv(dim * 2, dim * 2, 1)]
        _norm.wrappedValue = LayerNorm(dimensions: dim * 2)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {  // x: (P, H, W, 1)
        let P = x.dim(0), H = x.dim(1), W = x.dim(2)
        let padR = (patch - W % patch) % patch, padB = (patch - H % patch) % patch
        var h = (padR > 0 || padB > 0) ? padded(x, widths: [0, [0, padB], [0, padR], 0]) : x
        h = runSeq(proj, h)
        let h3 = h.dim(1), w3 = h.dim(2)
        let coord = Ops.coordsGrid(1, h3, w3)[0] * Float(patch) + Float(patch) / 2
        let pe = Ops.linearPosEmbed(coord, dim: dim).expandedDimensions(axis: 0)
        h = concatenated([h, broadcast(pe, to: [P, h3, w3, dim])], axis: -1)
        h = runSeq(ffnWithCoord, h)
        return norm(h.reshaped([P, h3 * w3, -1]))
    }
}

/// Shared latent queries attend to each pixel's cost tokens; one matmul against a
/// block-diagonal query matrix (fused SDPA is very slow for these tiny shapes).
final class CostCrossAttention: Module {
    let heads: Int, scale: Float
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo var ffn: [Module]
    init(dim: Int = 128, tgtDim: Int = 128, heads: Int = 8) {
        self.heads = heads; scale = (1 / (Float(dim) / Float(heads)).squareRoot())
        _norm1.wrappedValue = LayerNorm(dimensions: dim); _norm2.wrappedValue = LayerNorm(dimensions: dim)
        _q.wrappedValue = Linear(dim, dim); _k.wrappedValue = Linear(tgtDim, dim); _v.wrappedValue = Linear(tgtDim, dim)
        _proj.wrappedValue = Linear(dim, dim)
        _ffn.wrappedValue = ffnLayers(dim)
    }
    func callAsFunction(_ query: MLXArray, _ tgt: MLXArray) -> MLXArray {  // query (1,T,C), tgt (P,M,C)
        let P = tgt.dim(0), M = tgt.dim(1), T = query.dim(1), C = query.dim(2), hd = C / heads
        let qh = (q(norm1(query))[0] * scale).reshaped([T, heads, hd])                  // (T,h,d)
        let eye = MLX.eye(heads, dtype: qh.dtype)
        let qbd = (eye.reshaped([heads, 1, heads, 1]) * qh.transposed(1, 2, 0).reshaped([heads, hd, 1, T]))
            .reshaped([C, heads * T])
        let s = matmul(k(tgt).reshaped([P * M, C]), qbd).reshaped([P, M, heads, T]).transposed(0, 2, 3, 1)
        let vh = v(tgt).reshaped([P, M, heads, hd]).transposed(0, 2, 1, 3)
        let o = matmul(softmax(s, axis: -1), vh).transposed(0, 2, 1, 3).reshaped([P, T, C])
        let x = query + proj(o)
        return x + runSeq(ffn, norm2(x))
    }
}

final class CostSelfAttention: Module {
    let heads: Int, scale: Float
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo var ffn: [Module]
    init(dim: Int = 128, heads: Int = 8) {
        self.heads = heads; scale = (1 / (Float(dim) / Float(heads)).squareRoot())
        _norm1.wrappedValue = LayerNorm(dimensions: dim); _norm2.wrappedValue = LayerNorm(dimensions: dim)
        _q.wrappedValue = Linear(dim, dim); _k.wrappedValue = Linear(dim, dim); _v.wrappedValue = Linear(dim, dim)
        _proj.wrappedValue = Linear(dim, dim)
        _ffn.wrappedValue = ffnLayers(dim)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = norm1(x)
        let y = x + proj(mha(q(h), k(h), v(h), heads: heads, scale: scale))
        return y + runSeq(ffn, norm2(y))
    }
}

protocol ContextAttention {
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int), _ context: MLXArray) -> MLXArray
}

/// Per-sample context, repeated for each of its latent tokens (x is (sample, token)-major).
private func projectedContext(_ proj: Linear, _ context: MLXArray, batch: Int) -> MLXArray {
    let c = proj(context)
    return repeated(c, count: batch / c.dim(0), axis: 0)
}

final class LocallyGroupedAttnRPEContext: Module, ContextAttention {
    let heads: Int, ws: Int, vc: Int
    @ModuleInfo(key: "context_proj") var contextProj: Linear
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var proj: Linear
    init(dim: Int = 128, heads: Int = 8, ws: Int = 7, vertCDim: Int = 64) {
        self.heads = heads; self.ws = ws; vc = vertCDim
        _contextProj.wrappedValue = Linear(256, vertCDim)
        _q.wrappedValue = Linear(dim + vertCDim, dim); _k.wrappedValue = Linear(dim + vertCDim, dim)
        _v.wrappedValue = Linear(dim, dim); _proj.wrappedValue = Linear(dim, dim)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int), _ context: MLXArray) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), C = x.dim(2), (H, W) = size, hd = C / heads
        let ctx = projectedContext(contextProj, context, batch: B)
        var xs = x.reshaped([B, H, W, C])
        var xqk = concatenated([xs, ctx], axis: -1)
        let padR = (ws - W % ws) % ws, padB = (ws - H % ws) % ws
        if padR > 0 || padB > 0 {
            xs = padded(xs, widths: [0, [0, padB], [0, padR], 0])
            xqk = padded(xqk, widths: [0, [0, padB], [0, padR], 0])
        }
        let Hp = H + padB, Wp = W + padR, gh = Hp / ws, gw = Wp / ws, G = B * gh * gw
        func windows(_ t: MLXArray) -> MLXArray {
            t.reshaped([B, gh, ws, gw, ws, -1]).transposed(0, 1, 3, 2, 4, 5).reshaped([G, ws * ws, -1])
        }
        let xw = windows(xs)
        let pe = Ops.linearPosEmbed(Ops.coordsGrid(1, ws, ws)[0].reshaped([-1, 2]), dim: C + vc)
        let xqkw = windows(xqk) + pe
        func heads_(_ t: MLXArray) -> MLXArray { t.reshaped([G, ws * ws, heads, hd]).transposed(0, 2, 1, 3) }
        var o = sdpa(heads_(q(xqkw)), heads_(k(xqkw)), heads_(v(xw)), scale: (1 / Float(hd).squareRoot()))
        o = o.transposed(0, 2, 1, 3).reshaped([B, gh, gw, ws, ws, C]).transposed(0, 1, 3, 2, 4, 5)
        o = o.reshaped([B, Hp, Wp, C])[0..., 0 ..< H, 0 ..< W].reshaped([B, N, C])
        return proj(o)
    }
}

final class GlobalSubSampleAttnRPEContext: Module, ContextAttention {
    let heads: Int, sr: Int, vc: Int
    @ModuleInfo(key: "context_proj") var contextProj: Linear
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo(key: "sr_key") var srKey: Conv
    @ModuleInfo(key: "sr_value") var srValue: Conv
    @ModuleInfo var norm: LayerNorm
    init(dim: Int = 128, heads: Int = 8, sr: Int = 4, vertCDim: Int = 64) {
        self.heads = heads; self.sr = sr; vc = vertCDim
        _contextProj.wrappedValue = Linear(256, vertCDim)
        _q.wrappedValue = Linear(dim + vertCDim, dim)
        _k.wrappedValue = Linear(dim, dim); _v.wrappedValue = Linear(dim, dim); _proj.wrappedValue = Linear(dim, dim)
        _srKey.wrappedValue = Conv(dim + vertCDim, dim, IntOrPair(sr), stride: IntOrPair(sr))
        _srValue.wrappedValue = Conv(dim, dim, IntOrPair(sr), stride: IntOrPair(sr))
        _norm.wrappedValue = LayerNorm(dimensions: dim)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int), _ context: MLXArray) -> MLXArray {
        let B = x.dim(0), N = x.dim(1), C = x.dim(2), (H, W) = size, hd = C / heads
        let ctx = projectedContext(contextProj, context, batch: B)
        var xs = x.reshaped([B, H, W, C])
        var xqk = concatenated([xs, ctx], axis: -1)
        let padR = (sr - W % sr) % sr, padB = (sr - H % sr) % sr
        if padR > 0 || padB > 0 {
            xs = padded(xs, widths: [0, [0, padB], [0, padR], 0])
            xqk = padded(xqk, widths: [0, [0, padB], [0, padR], 0])
        }
        let Hp = H + padB, Wp = W + padR
        let peQ = Ops.linearPosEmbed(Ops.coordsGrid(1, Hp, Wp)[0], dim: C + vc)
        let qh = q(xqk + peQ).reshaped([B, Hp * Wp, heads, hd]).transposed(0, 2, 1, 3)
        let vIn = norm(srValue(xs).reshaped([B, -1, C]))
        let kIn = norm(srKey(xqk).reshaped([B, -1, C]))
        let peK = Ops.linearPosEmbed(Ops.coordsGrid(1, Hp / sr, Wp / sr)[0].reshaped([-1, 2]) * Float(sr), dim: C)
        let kh = k(kIn + peK).reshaped([B, -1, heads, hd]).transposed(0, 2, 1, 3)
        let vh = v(vIn).reshaped([B, -1, heads, hd]).transposed(0, 2, 1, 3)
        let o = sdpa(qh, kh, vh, scale: (1 / Float(hd).squareRoot())).transposed(0, 2, 1, 3).reshaped([B, Hp, Wp, C])
        return proj(o[0..., 0 ..< H, 0 ..< W].reshaped([B, N, C]))
    }
}

/// GIMM's LatentCostFormer/twins.py Block (with_rpe, vert_c_dim); LayerNorm eps 1e-5.
final class RPEBlock: Module {
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var attn: Module
    @ModuleInfo var mlp: Mlp
    init(_ attn: Module, dim: Int = 128) {
        _norm1.wrappedValue = LayerNorm(dimensions: dim); _norm2.wrappedValue = LayerNorm(dimensions: dim)
        _attn.wrappedValue = attn
        _mlp.wrappedValue = Mlp(dim, dim * 4)
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int), _ context: MLXArray) -> MLXArray {
        let h = x + (attn as! ContextAttention)(norm1(x), size, context)
        return h + mlp(norm2(h))
    }
}

final class VerticalSelfAttentionLayer: Module {
    @ModuleInfo(key: "local_block") var localBlock: RPEBlock
    @ModuleInfo(key: "global_block") var globalBlock: RPEBlock
    init(dim: Int = 128) {
        _localBlock.wrappedValue = RPEBlock(LocallyGroupedAttnRPEContext(dim: dim))
        _globalBlock.wrappedValue = RPEBlock(GlobalSubSampleAttnRPEContext(dim: dim))
    }
    func callAsFunction(_ x: MLXArray, _ size: (Int, Int), _ context: MLXArray) -> MLXArray {
        globalBlock(localBlock(x, size, context), size, context)
    }
}

final class CostPerceiverEncoder: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: CostPatchEmbed
    @ParameterInfo(key: "latent_tokens") var latentTokens: MLXArray
    @ModuleInfo(key: "input_layer") var inputLayer: CostCrossAttention
    @ModuleInfo(key: "encoder_layers") var encoderLayers: [CostSelfAttention]
    @ModuleInfo(key: "vertical_encoder_layers") var verticalLayers: [VerticalSelfAttentionLayer]
    override init() {
        _patchEmbed.wrappedValue = CostPatchEmbed(dim: FFConfig.costLatentInputDim, patch: FFConfig.patchSize)
        _latentTokens.wrappedValue = MLXArray.zeros([1, FFConfig.costLatentTokenNum, FFConfig.costLatentDim])
        _inputLayer.wrappedValue = CostCrossAttention(dim: FFConfig.costLatentDim, tgtDim: FFConfig.costLatentInputDim * 2)
        _encoderLayers.wrappedValue = (0 ..< FFConfig.encoderDepth).map { _ in CostSelfAttention(dim: FFConfig.costLatentDim) }
        _verticalLayers.wrappedValue = (0 ..< FFConfig.encoderDepth).map { _ in VerticalSelfAttentionLayer(dim: FFConfig.costLatentDim) }
    }
    /// costMaps (B*H1*W1, H2, W2, 1) -> cost memory (B*H1*W1, T, C).
    func callAsFunction(_ costMaps: MLXArray, size1: (Int, Int), context: MLXArray) -> MLXArray {
        let (H1, W1) = size1, T = FFConfig.costLatentTokenNum
        var x = inputLayer(latentTokens, patchEmbed(costMaps))
        let shortCut = x
        let P = x.dim(0), C = x.dim(2), B = P / (H1 * W1)
        for (layer, vert) in zip(encoderLayers, verticalLayers) {
            x = layer(x)
            x = x.reshaped([B, H1 * W1, T, C]).transposed(0, 2, 1, 3).reshaped([B * T, H1 * W1, C])
            x = vert(x, size1, context)
            x = x.reshaped([B, T, H1 * W1, C]).transposed(0, 2, 1, 3).reshaped([P, T, C])
        }
        return x + shortCut
    }
}

final class MemoryEncoder: Module {
    @ModuleInfo(key: "feat_encoder") var featEncoder: TwinsWrapper
    @ModuleInfo(key: "channel_convertor") var channelConvertor: Conv
    @ModuleInfo(key: "cost_perceiver_encoder") var costPerceiverEncoder: CostPerceiverEncoder
    override init() {
        _featEncoder.wrappedValue = TwinsWrapper()
        _channelConvertor.wrappedValue = Conv(256, 256, 1, bias: false)
        _costPerceiverEncoder.wrappedValue = CostPerceiverEncoder()
    }
}

// MARK: - decoder

final class DecoderCrossAttention: Module {
    let heads: Int, dim: Int, scale: Float
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var proj: Linear
    @ModuleInfo var ffn: [Module]
    init(qkDim: Int = 64, tgtDim: Int = 128, heads: Int = 8) {
        self.heads = heads; dim = qkDim; scale = (1 / (Float(qkDim) / Float(heads)).squareRoot())
        _norm1.wrappedValue = LayerNorm(dimensions: qkDim); _norm2.wrappedValue = LayerNorm(dimensions: qkDim)
        _q.wrappedValue = Linear(qkDim, qkDim); _k.wrappedValue = Linear(tgtDim, qkDim); _v.wrappedValue = Linear(tgtDim, qkDim)
        _proj.wrappedValue = Linear(qkDim * 2, qkDim)
        _ffn.wrappedValue = ffnLayers(qkDim)
    }
    /// query (P,1,C), key/value (P,M,C), coords (P,2). Single query per pixel: element-wise.
    func callAsFunction(_ query: MLXArray, _ key: MLXArray, _ value: MLXArray, _ coords: MLXArray) -> MLXArray {
        let pe = Ops.linearPosEmbed(coords.expandedDimensions(axis: 1), dim: dim)
        let qv = q(norm1(query) + pe)
        let P = key.dim(0), M = key.dim(1)
        let s = (qv.reshaped([P, 1, heads, -1]) * key.reshaped([P, M, heads, -1])).sum(axis: -1) * scale  // (P,M,h)
        let a = softmax(s, axis: 1)
        let o = (a.expandedDimensions(axis: -1) * value.reshaped([P, M, heads, -1])).sum(axis: 1).reshaped([P, 1, -1])
        let x = query + proj(concatenated([o, query], axis: -1))
        return x + runSeq(ffn, norm2(x))
    }
}

final class DecoderLayer: Module {
    @ModuleInfo(key: "cross_attend") var crossAttend: DecoderCrossAttention
    override init() { _crossAttend.wrappedValue = DecoderCrossAttention() }
}

final class BasicMotionEncoder: Module {
    @ModuleInfo var convc1: Conv
    @ModuleInfo var convc2: Conv
    @ModuleInfo var convf1: Conv
    @ModuleInfo var convf2: Conv
    @ModuleInfo var conv: Conv
    /// corPad: channel-padded input width (WeightPrep.padTable), nil for none.
    init(corPlanes: Int = 81 + 64, corPad: Int? = 160) {
        _convc1.wrappedValue = Conv(corPlanes, 256, 1, cinTo: corPad)      // channel-padded (WeightPrep)
        _convc2.wrappedValue = Conv(256, 192, 3, padding: 1)
        _convf1.wrappedValue = Conv(2, 128, 7, padding: 3)
        _convf2.wrappedValue = Conv(128, 64, 3, padding: 1)
        _conv.wrappedValue = Conv(64 + 192, 128 - 2, 3, padding: 1, coutTo: 128)
    }
    func callAsFunction(_ flow: MLXArray, _ corr: MLXArray) -> MLXArray {
        let cor = relu(convc2(relu(convc1(corr))))
        let flo = relu(convf2(relu(convf1(flow))))
        let out = relu(conv(concatenated([cor, flo], axis: -1)))
        return concatenated([out, flow], axis: -1)
    }
}

/// SepConvGRU with the z and r gate convolutions fused (WeightPrep builds convzr*).
final class SepConvGRU: Module {
    @ModuleInfo var convzr1: Conv
    @ModuleInfo var convq1: Conv
    @ModuleInfo var convzr2: Conv
    @ModuleInfo var convq2: Conv
    init(hidden: Int = 128, input: Int = 384) {
        let c = hidden + input
        _convzr1.wrappedValue = Conv(c, 2 * hidden, [1, 5], padding: [0, 2])
        _convq1.wrappedValue = Conv(c, hidden, [1, 5], padding: [0, 2])
        _convzr2.wrappedValue = Conv(c, 2 * hidden, [5, 1], padding: [2, 0])
        _convq2.wrappedValue = Conv(c, hidden, [5, 1], padding: [2, 0])
    }
    func callAsFunction(_ h0: MLXArray, _ x: MLXArray) -> MLXArray {
        var h = h0
        let C = h.dim(3)
        for (zr, q) in [(convzr1, convq1), (convzr2, convq2)] {
            let g = sigmoid(zr(concatenated([h, x], axis: -1)))
            let z = g[.ellipsis, 0 ..< C], r = g[.ellipsis, C ..< (2 * C)]
            let qv = tanh(q(concatenated([r * h, x], axis: -1)))
            h = (1 - z) * h + z * qv
        }
        return h
    }
}

final class FlowHead: Module {
    @ModuleInfo var conv1: Conv
    @ModuleInfo var conv2: Conv
    init(_ cin: Int = 128, _ hidden: Int = 256) {
        _conv1.wrappedValue = Conv(cin, hidden, 3, padding: 1)
        _conv2.wrappedValue = Conv(hidden, 2, 3, padding: 1)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv2(relu(conv1(x))) }
}

final class Aggregate: Module {
    @ModuleInfo(key: "to_v") var toV: Conv
    @ParameterInfo var gamma: MLXArray
    init(dim: Int = 128) {
        _toV.wrappedValue = Conv(dim, dim, 1, bias: false)
        _gamma.wrappedValue = MLXArray.zeros([1])
    }
    func callAsFunction(_ attn: MLXArray, _ fmap: MLXArray) -> MLXArray {
        let B = fmap.dim(0), H = fmap.dim(1), W = fmap.dim(2), C = fmap.dim(3)
        let v = toV(fmap).reshaped([B, H * W, C])
        return fmap + gamma * matmul(attn, v).reshaped([B, H, W, C])
    }
}

final class GMAUpdateBlock: Module {
    @ModuleInfo var encoder: BasicMotionEncoder
    @ModuleInfo var gru: SepConvGRU
    @ModuleInfo(key: "flow_head") var flowHead: FlowHead
    @ModuleInfo var mask: [Module]
    @ModuleInfo var aggregator: Aggregate
    override init() {
        _encoder.wrappedValue = BasicMotionEncoder()
        _gru.wrappedValue = SepConvGRU(hidden: 128, input: 128 + 128 + 128)
        _flowHead.wrappedValue = FlowHead(128, 256)
        _mask.wrappedValue = [Conv(128, 256, 3, padding: 1), Fn(relu), Conv(256, 64 * 9, 1)]
        _aggregator.wrappedValue = Aggregate(dim: 128)
    }
    func callAsFunction(_ net: MLXArray, _ inp: MLXArray, _ corr: MLXArray, _ flow: MLXArray,
                        _ attention: MLXArray) -> (MLXArray, MLXArray) {
        let motion = encoder(flow, corr)
        let global = aggregator(attention, motion)
        let n = gru(net, concatenated([inp, motion, global], axis: -1))
        return (n, flowHead(n))
    }
}

final class GMAAttention: Module {
    @ModuleInfo(key: "to_qk") var toQK: Conv
    let scale: Float
    init(dim: Int = 128) {
        _toQK.wrappedValue = Conv(dim, dim * 2, 1, bias: false)
        scale = (1 / Float(dim).squareRoot())
    }
    func callAsFunction(_ fmap: MLXArray) -> MLXArray {
        let B = fmap.dim(0), H = fmap.dim(1), W = fmap.dim(2), C = fmap.dim(3)
        let qk = toQK(fmap).reshaped([B, H * W, 2 * C])
        let q = qk[.ellipsis, 0 ..< C] * scale, k = qk[.ellipsis, C ..< (2 * C)]
        return softmax(matmul(q, k.transposed(0, 2, 1)), axis: -1)
    }
}

final class MemoryDecoder: Module {
    @ModuleInfo(key: "flow_token_encoder") var flowTokenEncoder: [Module]
    @ModuleInfo var proj: Conv
    @ModuleInfo(key: "decoder_layer") var decoderLayer: DecoderLayer
    @ModuleInfo(key: "update_block") var updateBlock: GMAUpdateBlock
    @ModuleInfo var att: GMAAttention
    var compiledStep: (([MLXArray]) -> [MLXArray])?
    var useCompile = true

    override init() {
        let d = FFConfig.queryLatentDim
        _flowTokenEncoder.wrappedValue = [Conv(81, d, 1), Fn(gelu), Conv(d, d, 1)]
        _proj.wrappedValue = Conv(256, 256, 1)
        _decoderLayer.wrappedValue = DecoderLayer()
        _updateBlock.wrappedValue = GMAUpdateBlock()
        _att.wrappedValue = GMAAttention(dim: 128)
    }

    /// One refinement iteration. Inputs: [costMaps, key, value, inp, attention, coords0, coords1, net].
    func step(_ a: [MLXArray]) -> [MLXArray] {
        let (costMaps, key, value, inp, attention, coords0, coords1, net) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
        let B = coords1.dim(0), H1 = coords1.dim(1), W1 = coords1.dim(2), P = B * H1 * W1
        let c = coords1.reshaped([P, 2])
        let costForward = Kernels.lookupWindow(costMaps, c).reshaped([B, H1, W1, 81])
        let query = runSeq(flowTokenEncoder, costForward).reshaped([P, 1, -1])
        let costGlobal = decoderLayer.crossAttend(query, key, value, c).reshaped([B, H1, W1, -1])
        let corr = concatenated([costGlobal, costForward], axis: -1)
        let (n, delta) = updateBlock(net, inp, corr, coords1 - coords0, attention)
        return [coords1 + delta, n]
    }

    /// costMaps (B*H1*W1, H2, W2); context (B, H1, W1, 256) -> flow at 8x (B, 8H1, 8W1, 2).
    func callAsFunction(_ costMemory: MLXArray, _ context: MLXArray, _ costMaps: MLXArray) -> MLXArray {
        let B = context.dim(0), H1 = context.dim(1), W1 = context.dim(2)
        let coords0 = Ops.coordsGrid(B, H1, W1)
        var coords1 = coords0
        let ctx = proj(context)
        var net = tanh(ctx[.ellipsis, 0 ..< 128])
        let inp = relu(ctx[.ellipsis, 128 ..< 256])
        let attention = att(inp)
        let ca = decoderLayer.crossAttend
        let key = ca.k(costMemory), value = ca.v(costMemory)   // constant across iterations
        if useCompile && compiledStep == nil { compiledStep = compile(inputs: [], outputs: []) { [unowned self] in self.step($0) } }
        let stepFn = useCompile ? compiledStep! : step
        for _ in 0 ..< FFConfig.decoderDepth {
            let r = stepFn([costMaps, key, value, inp, attention, coords0, coords1, net])
            coords1 = r[0]; net = r[1]
        }
        let mask = 0.25 * runSeq(updateBlock.mask, net)     // only the final GRU state matters
        return Ops.convexUpsample8(coords1 - coords0, mask)
    }
}

// MARK: - FlowFormer

/// What the GIMM model needs from its flow network (FlowFormer for F, RAFT for R).
protocol FlowEstimator: AnyObject {
    /// imgs (2, H, W, 3) in [-1, 1] -> flows (2, H, W, 2) [0->1, 1->0], per-image features
    /// [1/4, 1/8] and feature map (before GIMMVFI.projectFeats/projectFmap).
    func encodeAndFlow(_ imgs: MLXArray) -> (flows: MLXArray, feats: [MLXArray], fmap: MLXArray)
    var compileLoop: Bool { get set }
}

final class FlowFormer: Module, FlowEstimator {
    @ModuleInfo(key: "memory_encoder") var memoryEncoder: MemoryEncoder
    @ModuleInfo(key: "memory_decoder") var memoryDecoder: MemoryDecoder
    @ModuleInfo(key: "context_encoder") var contextEncoder: TwinsWrapper
    override init() {
        _memoryEncoder.wrappedValue = MemoryEncoder()
        _memoryDecoder.wrappedValue = MemoryDecoder()
        _contextEncoder.wrappedValue = TwinsWrapper()
    }

    /// Per-image encodings. img NHWC in [-1, 1] -> (context, [ctx feats 1/4, 1/8], converted feature map).
    func encodeImages(_ img: MLXArray) -> (MLXArray, [MLXArray], MLXArray) {
        let (context, cfeat) = contextEncoder(img)
        let (feat, _) = memoryEncoder.featEncoder(img)
        return (context, cfeat, memoryEncoder.channelConvertor(feat))
    }

    /// Flow from each image in `f1` to the matching one in `f2` (batched). Returns (B, 8H1, 8W1, 2).
    func flow(context: MLXArray, f1: MLXArray, f2: MLXArray) -> MLXArray {
        let B = f1.dim(0), H1 = f1.dim(1), W1 = f1.dim(2), C = f1.dim(3)
        let corr = matmul(f1.reshaped([B, H1 * W1, C]), f2.reshaped([B, H1 * W1, C]).transposed(0, 2, 1))
        let costMaps = corr.reshaped([B * H1 * W1, H1, W1])
        let memory = memoryEncoder.costPerceiverEncoder(costMaps.expandedDimensions(axis: -1), size1: (H1, W1), context: context)
        return memoryDecoder(memory, context, costMaps)
    }

    func encodeAndFlow(_ imgs: MLXArray) -> (flows: MLXArray, feats: [MLXArray], fmap: MLXArray) {
        let (ctx, cfeat, feat) = encodeImages(imgs)
        let rev = concatenated([feat[1 ..< 2], feat[0 ..< 1]], axis: 0)
        return (flow(context: ctx, f1: feat, f2: rev), cfeat, feat)
    }

    var compileLoop: Bool {
        get { memoryDecoder.useCompile }
        set { memoryDecoder.useCompile = newValue }
    }
}
