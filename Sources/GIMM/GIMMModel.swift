// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// GIMM-VFI core (F = FlowFormer and R = RAFT variants). Mirrors gimm_mlx/gimm.py; NHWC,
// batch size 1 per pair.

import Foundation
import MLX
import MLXNN

// MARK: - building blocks

final class LateralBlock: Module, UnaryLayer {
    let layers: [Module]
    init(_ dim: Int) { layers = [Conv(dim, dim, 3, padding: 1), Fn(lrelu), Conv(dim, dim, 3, padding: 1)] }
    func callAsFunction(_ x: MLXArray) -> MLXArray { x + runSeq(layers, x) }
}

final class PixelShuffleLayer: Module, UnaryLayer {
    let r: Int
    init(_ r: Int) { self.r = r }
    func callAsFunction(_ x: MLXArray) -> MLXArray { Ops.pixelShuffle(x, r) }
}

final class ResBlock: Module, UnaryLayer {
    let side: Int
    let conv1: [Module], conv2: [Module], conv3: [Module], conv4: [Module]
    @ModuleInfo var conv5: Conv
    @ModuleInfo var prelu: PReLU
    init(_ cin: Int, _ side: Int) {
        self.side = side
        conv1 = convrelu(cin, cin); conv2 = convrelu(side, side)
        conv3 = convrelu(cin, cin); conv4 = convrelu(side, side)
        _conv5.wrappedValue = Conv(cin, cin, 3, padding: 1)
        _prelu.wrappedValue = PReLU(count: cin)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let C = x.dim(3), s = side
        var out = runSeq(conv1, x)
        out = runSeq(conv3, concatenated([out[.ellipsis, 0 ..< (C - s)], runSeq(conv2, out[.ellipsis, (C - s) ..< C])], axis: -1))
        out = conv5(concatenated([out[.ellipsis, 0 ..< (C - s)], runSeq(conv4, out[.ellipsis, (C - s) ..< C])], axis: -1))
        return prelu(x + out)
    }
}

/// fi_components.BasicUpdateBlock.
final class AMTUpdateBlock: Module {
    let scaleFactor: Double?
    @ModuleInfo var convc1: Conv
    @ModuleInfo var convc2: Conv
    @ModuleInfo var convf1: Conv
    @ModuleInfo var convf2: Conv
    @ModuleInfo var conv: Conv
    @ModuleInfo var gru: [Module]
    @ModuleInfo(key: "feat_head") var featHead: [Module]
    @ModuleInfo(key: "flow_head") var flowHead: [Module]
    init(cdim: Int, scaleFactor: Double?) {
        self.scaleFactor = scaleFactor
        let hidden = 192, flowDim = 64, corrDim = 256, corrDim2 = 192, fcDim = 188, corPlanes = 4 * 81
        _convc1.wrappedValue = Conv(2 * corPlanes, corrDim, 1, cinTo: 656)
        _convc2.wrappedValue = Conv(corrDim, corrDim2, 3, padding: 1)
        _convf1.wrappedValue = Conv(4, flowDim * 2, 7, padding: 3)
        _convf2.wrappedValue = Conv(flowDim * 2, flowDim, 3, padding: 1)
        _conv.wrappedValue = Conv(flowDim + corrDim2, fcDim, 3, padding: 1, coutTo: 192)
        _gru.wrappedValue = [Conv(fcDim + 4 + cdim, hidden, 3, padding: 1), Fn(lrelu), Conv(hidden, hidden, 3, padding: 1)]
        _featHead.wrappedValue = [Conv(hidden, hidden, 3, padding: 1), Fn(lrelu), Conv(hidden, cdim, 3, padding: 1)]
        _flowHead.wrappedValue = [Conv(hidden, hidden, 3, padding: 1), Fn(lrelu), Conv(hidden, 4, 3, padding: 1)]
    }
    func callAsFunction(_ net0: MLXArray, _ flow: MLXArray, _ corr: MLXArray) -> (MLXArray, MLXArray) {
        var net = net0
        if let sf = scaleFactor { net = Ops.resize(net, scale: 1 / sf) }
        let cor = lrelu(convc2(lrelu(convc1(corr))))
        let flo = lrelu(convf2(lrelu(convf1(flow))))
        let inp = lrelu(conv(concatenated([cor, flo], axis: -1)))
        let out = runSeq(gru, concatenated([inp, flow, net], axis: -1))
        var dNet = runSeq(featHead, out), dFlow = runSeq(flowHead, out)
        if let sf = scaleFactor {
            dNet = Ops.resize(dNet, scale: sf)
            dFlow = Float(sf) * Ops.resize(dFlow, scale: sf)
        }
        return (dNet, dFlow)
    }
}

private func upsampler(_ inCh: Int, shuffles: Int) -> [Any] {
    let c0 = inCh / Int(pow(4.0, Double(shuffles)))
    var l: [Any] = (0 ..< shuffles).map { _ in PixelShuffleLayer(2) }
    l.append(convrelu(c0, inCh / 4, k: 5, s: 1, p: 2))
    for _ in 0 ..< 3 { l.append(convrelu(inCh / 4, inCh / 4)) }
    l += [convrelu(inCh / 4, inCh / 2), Conv(inCh / 2, inCh / 2, 1), BatchNorm(featureCount: inCh / 2), Fn(relu)]
    return l
}

final class NewInitDecoder: Module {
    let upsample: [Any]
    let convblock: [Any]
    init(inCh: Int = 256, skip: Int = 64) {
        let c = inCh / 2
        upsample = upsampler(inCh, shuffles: 1)
        convblock = [convrelu(c * 2 + 16, c, k: 1, s: 1, p: 0), ResBlock(c, skip), ResBlock(c, skip),
                                   ResBlock(c, skip), Conv(c, c + 5, 3, padding: 1, coutTo: 160)]
    }
    func callAsFunction(_ f0in: MLXArray, _ f1in: MLXArray, _ flow0: MLXArray, _ flow1: MLXArray,
                        _ img0in: MLXArray, _ img1in: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let f0 = runSeq(upsample, f0in), f1 = runSeq(upsample, f1in)
        let sf = Double(f0.dim(1)) / Double(img0in.dim(1))
        let img0 = Ops.resize(img0in, scale: sf), img1 = Ops.resize(img1in, scale: sf)
        let fin = concatenated([Kernels.warp(f0, flow0), Kernels.warp(f1, flow1), flow0, flow1,
                                img0, img1, Kernels.warp(img0, flow0), Kernels.warp(img1, flow1)], axis: -1)
        let out = runSeq(convblock, fin)
        let C = out.dim(3)
        return (flow0 + out[.ellipsis, 0 ..< 2], flow1 + out[.ellipsis, 2 ..< 4], out[.ellipsis, 4 ..< C])
    }
}

/// Applies a stack of convolutions to horizontal strips of `x` and stitches the results; identical
/// to `f(x)` as long as `halo` covers the stack's reach (17 stacked 3x3 convolutions reach 17 rows).
///
/// Why: MLX's convolution needs temporary buffers of several times its output for wide layers (a
/// 288->256 channel 3x3 at 1280x768 takes ~6 GB). The final decoder runs eleven of those at full
/// motion resolution, which dominated memory use; per strip, the temporaries scale with the strip.
final class NewMultiFlowDecoder: Module {
    let n = 3
    let upsample: [Any]
    let convblock: [Any]
    init(inCh: Int = 128, skip: Int = 64) {
        let c = inCh * 2
        upsample = upsampler(inCh, shuffles: 2)
        convblock = [convrelu(c + 17, c, cinTo: 288), ResBlock(c, skip), ResBlock(c, skip),
                                   ResBlock(c, skip), Conv(c, 8 * 3, 3, padding: 1)]
    }
    func callAsFunction(_ ftIn: MLXArray, _ f0in: MLXArray, _ f1in: MLXArray, _ flow0in: MLXArray, _ flow1in: MLXArray,
                        _ maskIn: MLXArray, _ img0: MLXArray, _ img1: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let f0 = runSeq(upsample, f0in), f1 = runSeq(upsample, f1in)
        let flow0 = 4 * Ops.resize(flow0in, scale: 4), flow1 = 4 * Ops.resize(flow1in, scale: 4)
        let ft = Ops.resize(ftIn, scale: 4), mask = Ops.resize(maskIn, scale: 4)
        let fin = concatenated([ft, Kernels.warp(f0, flow0), Kernels.warp(f1, flow1), flow0, flow1, mask,
                                img0, img1, Kernels.warp(img0, flow0), Kernels.warp(img1, flow1)], axis: -1)
        let out = runSeq(convblock, fin)
        let d0 = out[.ellipsis, 0 ..< (2 * n)], d1 = out[.ellipsis, (2 * n) ..< (4 * n)]
        let dMask = out[.ellipsis, (4 * n) ..< (5 * n)], imgRes = out[.ellipsis, (5 * n) ..< (8 * n)]
        let m = sigmoid(dMask + tiled(mask, repetitions: [1, 1, 1, n]))
        return (d0 + tiled(flow0, repetitions: [1, 1, 1, n]), d1 + tiled(flow1, repetitions: [1, 1, 1, n]), m, imgRes)
    }
}

/// Coordinate MLP (sine activation); weight normalisation is folded in by gimm_mlx/convert.py.
final class HypoNet: Module {
    let layers: [Linear]
    override init() {
        let dims = [35, 128, 128, 128, 128, 2]
        layers = (0 ..< 5).map { Linear(dims[$0], dims[$0 + 1]) }
    }
    func callAsFunction(_ coord: MLXArray, _ pixelLatent: MLXArray) -> MLXArray {
        let H = coord.dim(1), W = coord.dim(2)
        var h = concatenated([Ops.resize(pixelLatent, size: (H, W)), coord], axis: -1)
        for (i, l) in layers.enumerated() {
            h = l(h)
            if i < layers.count - 1 { h = sin(h) }
        }
        return h + 0.5
    }
}

// MARK: - correlation

struct BidirCorr {
    var pyr: [MLXArray], pyrT: [MLXArray]
    let radius = 4

    init(pyr: [MLXArray], pyrT: [MLXArray]) { self.pyr = pyr; self.pyrT = pyrT }

    init(_ fmap1: MLXArray, _ fmap2: MLXArray, levels: Int = 4) {
        let B = fmap1.dim(0), H = fmap1.dim(1), W = fmap1.dim(2), C = fmap1.dim(3)
        let corr = matmul(fmap1.reshaped([B, H * W, C]), fmap2.reshaped([B, H * W, C]).transposed(0, 2, 1)) / sqrt(Float(C))
        var c = corr.reshaped([B * H * W, H, W, 1]), cT = corr.transposed(0, 2, 1).reshaped([B * H * W, H, W, 1])
        pyr = [c]; pyrT = [cT]
        for _ in 1 ..< levels {
            c = Ops.avgPool2(c); cT = Ops.avgPool2(cT)
            pyr.append(c); pyrT.append(cT)
        }
    }

    func callAsFunction(_ coords0: MLXArray, _ coords1: MLXArray) -> (MLXArray, MLXArray) {
        let B = coords0.dim(0), H = coords0.dim(1), W = coords0.dim(2)
        let c0 = coords0.reshaped([-1, 2]), c1 = coords1.reshaped([-1, 2])
        var out = [MLXArray](), outT = [MLXArray]()
        for i in 0 ..< pyr.count {
            let s = Float(1 << i)
            out.append(Kernels.lookupWindow(pyr[i].squeezed(axis: -1), c0 / s, r: radius))
            outT.append(Kernels.lookupWindow(pyrT[i].squeezed(axis: -1), c1 / s, r: radius))
        }
        return (concatenated(out, axis: -1).reshaped([B, H, W, -1]), concatenated(outT, axis: -1).reshaped([B, H, W, -1]))
    }
}

private func blur3x3(_ x: MLXArray) -> MLXArray {
    let k = MLXArray([1, 2, 1, 2, 4, 2, 1, 2, 1] as [Float]).reshaped([1, 3, 3, 1]) / 16
    let C = x.dim(3)
    return conv2d(Ops.reflectPad1(x), broadcast(k, to: [C, 3, 3, 1]), groups: C)
}

// MARK: - model

public enum GIMMVariant: String, Sendable {
    case f = "F", r = "R"   // FlowFormer / RAFT flow estimator

    /// Detected from the weight names (R's checkpoint holds RAFT's fnet/cnet).
    static func detect(_ weights: [String: MLXArray]) -> GIMMVariant {
        weights.keys.contains { $0.hasPrefix("flow_estimator.fnet.") } ? .r : .f
    }
}

final class GIMMVFI: Module {
    let variant: GIMMVariant
    @ModuleInfo(key: "flow_estimator") var flowEstimatorModule: Module
    // R only: RAFT's features projected to the widths the synthesis decoders expect
    @ModuleInfo(key: "amt_last_cproj") var amtLastCproj: Conv?
    @ModuleInfo(key: "amt_second_last_cproj") var amtSecondLastCproj: Conv?
    @ModuleInfo(key: "amt_fproj") var amtFproj: Conv?
    @ModuleInfo(key: "amt_init_decoder") var amtInitDecoder: NewInitDecoder
    @ModuleInfo(key: "amt_final_decoder") var amtFinalDecoder: NewMultiFlowDecoder
    @ModuleInfo(key: "amt_update4_low") var amtUpdate4Low: AMTUpdateBlock
    @ModuleInfo(key: "amt_update4_high") var amtUpdate4High: AMTUpdateBlock
    @ModuleInfo(key: "amt_comb_block") var amtCombBlock: [Module]
    @ParameterInfo(key: "alpha_v") var alphaV: MLXArray
    @ParameterInfo(key: "alpha_fe") var alphaFE: MLXArray
    @ModuleInfo(key: "cnn_encoder") var cnnEncoder: [Module]
    @ModuleInfo(key: "res_conv") var resConv: [Module]
    @ModuleInfo var hyponet: HypoNet

    var flowEstimator: FlowEstimator { flowEstimatorModule as! FlowEstimator }

    func projectFeats(_ f: [MLXArray]) -> [MLXArray] {
        guard let a = amtSecondLastCproj, let b = amtLastCproj else { return f }
        return [a(f[0]), b(f[1])]
    }

    func projectFmap(_ f: MLXArray) -> MLXArray { amtFproj.map { $0(f) } ?? f }

    init(variant: GIMMVariant) {
        self.variant = variant
        switch variant {
        case .f:
            _flowEstimatorModule.wrappedValue = FlowFormer()
        case .r:
            _flowEstimatorModule.wrappedValue = RAFT()
            _amtLastCproj.wrappedValue = Conv(128, 256, 1)
            _amtSecondLastCproj.wrappedValue = Conv(96, 128, 1)
            _amtFproj.wrappedValue = Conv(256, 256, 1)
        }
        _amtInitDecoder.wrappedValue = NewInitDecoder()
        _amtFinalDecoder.wrappedValue = NewMultiFlowDecoder()
        _amtUpdate4Low.wrappedValue = AMTUpdateBlock(cdim: 128, scaleFactor: 2.0)
        _amtUpdate4High.wrappedValue = AMTUpdateBlock(cdim: 128, scaleFactor: nil)
        _amtCombBlock.wrappedValue = [Conv(9, 18, 7, padding: 3, cinTo: 16, coutTo: 32), PReLU(count: 18),
                                      Conv(18, 3, 7, padding: 3, cinTo: 32)]
        _alphaV.wrappedValue = MLXArray.ones([1]); _alphaFE.wrappedValue = MLXArray.ones([1])
        _cnnEncoder.wrappedValue = [Conv(2, 16, 3, padding: 1), Conv(16, 32, 3, padding: 1), Fn(lrelu),
                                    LateralBlock(32), LateralBlock(32), LateralBlock(32), Fn(lrelu), ReflectConv(32, 16)]
        _resConv.wrappedValue = [Conv(64, 32, 3, padding: 1), Conv(32, 64, 3, padding: 1), Fn(lrelu),
                                 LateralBlock(64), Fn(lrelu), ReflectConv(64, 32)]
        _hyponet.wrappedValue = HypoNet()
    }

    // motion field

    func splattingWeights(_ f01: MLXArray, _ f10: MLXArray) -> (MLXArray, MLXArray) {
        let f = concatenated([f01, f10], axis: 0)
        let b = blur3x3(concatenated([f * f, f], axis: -1))
        let sq = b[.ellipsis, 0 ..< 2], mn = b[.ellipsis, 2 ..< 4]
        let v = sqrt(maximum(sq - mn * mn, MLXArray(Float(1e-9)))).mean(axis: -1, keepDims: true)
        let B = f01.dim(0)
        let var01 = v[0 ..< B], var10 = v[B ..< (2 * B)]
        let err01 = abs(-Kernels.warp(f10, f01) - f01).mean(axis: -1, keepDims: true)
        let err10 = abs(-Kernels.warp(f01, f10) - f10).mean(axis: -1, keepDims: true)
        let w1 = 1 / (1 + err01 * alphaFE) + 1 / (1 + var01 * alphaV)
        let w2 = 1 / (1 + err10 * alphaFE) + 1 / (1 + var10 * alphaV)
        return (w1, w2)
    }

    /// t: scalar MLXArray (a runtime input, so one compiled graph serves every t).
    func motion(_ f01: MLXArray, _ f10: MLXArray, t: MLXArray, outHW: (Int, Int)) -> MLXArray {
        let B = f01.dim(0)
        let both = concatenated([f01, -f10], axis: -1)
        let scaler = abs(both.reshaped([B, -1])).max(axis: -1).reshaped([B, 1, 1, 1])
        let nf01 = (f01 / scaler + 1) / 2, nf10 = (-f10 / scaler + 1) / 2
        let (w1, w2) = splattingWeights(f01, f10)
        let pl0 = runSeq(cnnEncoder, nf01), pl1 = runSeq(cnnEncoder, nf10)
        let s0 = Ops.softsplatLinearZeroEps(pl0, f01 * t, w1)
        let s1 = Ops.softsplatLinearZeroEps(pl1, f10 * (1 - t), w2)
        var lat = concatenated([s0, s1], axis: -1)
        lat = lat + runSeq(resConv, concatenated([pl0, pl1, lat], axis: -1))
        let (H, W) = outHW
        let ys = -1 + 2 * (0.5 + MLXArray(0 ..< H).asType(.float32)) / Float(H)
        let xs = -1 + 2 * (0.5 + MLXArray(0 ..< W).asType(.float32)) / Float(W)
        let g = meshGrid([ys, xs], indexing: .ij)
        let coord = broadcast(stacked([broadcast(t.reshaped([1, 1]), to: [H, W]), g[0], g[1]], axis: -1)
            .expandedDimensions(axis: 0), to: [B, H, W, 3])
        return (hyponet(coord, lat) * 2 - 1) * scaler
    }

    // frame synthesis

    func synthesize(img0: MLXArray, img1: MLXArray, flowT: MLXArray, feats0: [MLXArray], feats1: [MLXArray],
                    corr: BidirCorr, t: MLXArray, full: (MLXArray, MLXArray)?) -> MLXArray {
        let B = img0.dim(0), H = img0.dim(1), W = img0.dim(2)
        var i0 = 2 * img0 - 1, i1 = 2 * img1 - 1
        let lookup = Ops.coordsGrid(B, H / 8, W / 8)
        let ft04 = 0.25 * Ops.resize(flowT * (-t), scale: 0.25)
        let ft14 = 0.25 * Ops.resize(flowT * (1 - t), scale: 0.25)

        var (flowt04, flowt14, ft) = amtInitDecoder(feats0[1], feats1[1], ft04, ft14, i0, i1)
        let C = ft.dim(3)
        let mask4 = ft[.ellipsis, 0 ..< 1]
        var ft4 = ft[.ellipsis, 1 ..< C]

        let f08 = 0.5 * Ops.resize(flowt04, scale: 0.5), f18 = 0.5 * Ops.resize(flowt14, scale: 0.5)
        let (c0, c1) = corr(lookup + f18 * (1 / (1 - t)), lookup + f08 * (1 / t))
        var corr4 = concatenated([c0, c1], axis: -1)
        var (dft, dflow) = amtUpdate4Low(ft4, concatenated([f08, f18], axis: -1), corr4)
        flowt04 = flowt04 + dflow[.ellipsis, 0 ..< 2]; flowt14 = flowt14 + dflow[.ellipsis, 2 ..< 4]; ft4 = ft4 + dft

        corr4 = Ops.resize(corr4, scale: 2.0)
        (dft, dflow) = amtUpdate4High(ft4, concatenated([flowt04, flowt14], axis: -1), corr4)
        flowt04 = flowt04 + dflow[.ellipsis, 0 ..< 2]; flowt14 = flowt14 + dflow[.ellipsis, 2 ..< 4]; ft4 = ft4 + dft

        var (flowt01, flowt11, mask, imgRes) = amtFinalDecoder(ft4, feats0[0], feats1[0], flowt04, flowt14, mask4, i0, i1)

        if let (a, b) = full {
            i0 = 2 * a - 1; i1 = 2 * b - 1
            // up to full resolution; flows scale per axis (equal for 1/2 and 1/4, slightly different otherwise)
            let size = (i1.dim(1), i1.dim(2))
            let rw = Float(size.1) / Float(flowt01.dim(2)), rh = Float(size.0) / Float(flowt01.dim(1))
            let perAxis = MLXArray([rw, rh, rw, rh, rw, rh])
            flowt01 = perAxis * Ops.resize(flowt01, size: size)
            flowt11 = perAxis * Ops.resize(flowt11, size: size)
            mask = Ops.resize(mask, size: size); imgRes = Ops.resize(imgRes, size: size)
        }
        return combine(i0, i1, flowt01, flowt11, mask, imgRes)
    }

    func combine(_ i0: MLXArray, _ i1: MLXArray, _ flow0: MLXArray, _ flow1: MLXArray, _ mask: MLXArray,
                 _ imgRes: MLXArray, n: Int = 3) -> MLXArray {
        var warps = [MLXArray]()
        for k in 0 ..< n {
            let m = mask[.ellipsis, k ..< (k + 1)]
            let w = m * Kernels.warp(i0, flow0[.ellipsis, (2 * k) ..< (2 * k + 2)])
                + (1 - m) * Kernels.warp(i1, flow1[.ellipsis, (2 * k) ..< (2 * k + 2)])
            warps.append(w + imgRes[.ellipsis, (3 * k) ..< (3 * k + 3)])
        }
        let res = runSeq(amtCombBlock, concatenated(warps, axis: -1))
        let mean = warps.dropFirst().reduce(warps[0], +) / Float(n)
        return clip((mean + res + 1) / 2, min: 0, max: 1)
    }
}
