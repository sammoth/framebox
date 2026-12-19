// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// RAFT, the R variant's flow estimator. Mirrors gimm_mlx/raft.py; NHWC, (x, y) coordinates.
// Parameter names match the PyTorch state dict under `flow_estimator.` (the GIMM-VFI R
// checkpoints carry their own fine-tuned RAFT weights).

import Foundation
import MLX
import MLXNN

enum RAFTConfig {
    static let iters = 20       // GIMMVFI_R.raft_iter
    static let radius = 4, levels = 4
}

/// nn.InstanceNorm2d defaults: per sample and channel over H, W; no affine, eps 1e-5.
final class InstanceNorm: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let mean = x.mean(axes: [1, 2], keepDims: true)
        let d = x - mean
        let variance = (d * d).mean(axes: [1, 2], keepDims: true)
        return d * rsqrt(variance + 1e-5)
    }
}

private func norm(_ batch: Bool, _ c: Int) -> Module & UnaryLayer {
    batch ? BatchNorm(featureCount: c) : InstanceNorm()
}

/// Residual block. In a strided block PyTorch registers the shortcut's norm twice
/// (norm3 and downsample.1); convert.py keeps norm3 only.
final class RAFTResidualBlock: Module, UnaryLayer {
    @ModuleInfo var conv1: Conv
    @ModuleInfo var conv2: Conv
    @ModuleInfo var norm1: Module & UnaryLayer
    @ModuleInfo var norm2: Module & UnaryLayer
    @ModuleInfo var norm3: (Module & UnaryLayer)?
    @ModuleInfo var downsample: [Conv]?

    init(_ cin: Int, _ c: Int, batchNorm: Bool, stride: Int = 1) {
        _conv1.wrappedValue = Conv(cin, c, 3, stride: IntOrPair(stride), padding: 1)
        _conv2.wrappedValue = Conv(c, c, 3, padding: 1)
        _norm1.wrappedValue = norm(batchNorm, c)
        _norm2.wrappedValue = norm(batchNorm, c)
        if stride != 1 {
            _norm3.wrappedValue = norm(batchNorm, c)
            _downsample.wrappedValue = [Conv(cin, c, 1, stride: IntOrPair(stride))]
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = relu(norm1(conv1(x)))
        y = relu(norm2(conv2(y)))
        var s = x
        if let ds = downsample, let n3 = norm3 { s = n3(ds[0](x)) }
        return relu(s + y)
    }
}

final class RAFTEncoder: Module {
    @ModuleInfo var conv1: Conv
    @ModuleInfo var norm1: Module & UnaryLayer
    @ModuleInfo var layer1: [RAFTResidualBlock]
    @ModuleInfo var layer2: [RAFTResidualBlock]
    @ModuleInfo var layer3: [RAFTResidualBlock]
    @ModuleInfo var conv2: Conv

    init(outDim: Int, batchNorm bn: Bool) {
        _conv1.wrappedValue = Conv(3, 64, 7, stride: 2, padding: 3)
        _norm1.wrappedValue = norm(bn, 64)
        _layer1.wrappedValue = [RAFTResidualBlock(64, 64, batchNorm: bn), RAFTResidualBlock(64, 64, batchNorm: bn)]
        _layer2.wrappedValue = [RAFTResidualBlock(64, 96, batchNorm: bn, stride: 2), RAFTResidualBlock(96, 96, batchNorm: bn)]
        _layer3.wrappedValue = [RAFTResidualBlock(96, 128, batchNorm: bn, stride: 2), RAFTResidualBlock(128, 128, batchNorm: bn)]
        _conv2.wrappedValue = Conv(128, outDim, 1)
    }

    /// -> (output, [1/4, 1/8 features]) (the 1/2 features are unused).
    func callAsFunction(_ x: MLXArray) -> (MLXArray, [MLXArray]) {
        var h = relu(norm1(conv1(x)))
        for b in layer1 { h = b(h) }
        var f2 = h
        for b in layer2 { f2 = b(f2) }
        var f3 = f2
        for b in layer3 { f3 = b(f3) }
        return (conv2(f3), [f2, f3])
    }
}

final class RAFTUpdateBlock: Module {
    @ModuleInfo var encoder: BasicMotionEncoder
    @ModuleInfo var gru: SepConvGRU
    @ModuleInfo(key: "flow_head") var flowHead: FlowHead
    @ModuleInfo var mask: [Module]

    override init() {
        _encoder.wrappedValue = BasicMotionEncoder(corPlanes: RAFTConfig.levels * 81, corPad: nil)
        _gru.wrappedValue = SepConvGRU(hidden: 128, input: 256)
        _flowHead.wrappedValue = FlowHead(128, 256)
        _mask.wrappedValue = [Conv(128, 256, 3, padding: 1), Fn(relu), Conv(256, 64 * 9, 1)]
    }

    func callAsFunction(_ net: MLXArray, _ inp: MLXArray, _ corr: MLXArray, _ flow: MLXArray) -> (MLXArray, MLXArray) {
        let motion = encoder(flow, corr)
        let n = gru(net, concatenated([inp, motion], axis: -1))
        return (n, flowHead(n))
    }
}

final class RAFT: Module, FlowEstimator {
    @ModuleInfo var fnet: RAFTEncoder
    @ModuleInfo var cnet: RAFTEncoder
    @ModuleInfo(key: "update_block") var updateBlock: RAFTUpdateBlock
    var compiledStep: (([MLXArray]) -> [MLXArray])?
    var useCompile = true

    override init() {
        _fnet.wrappedValue = RAFTEncoder(outDim: 256, batchNorm: false)
        _cnet.wrappedValue = RAFTEncoder(outDim: 256, batchNorm: true)
        _updateBlock.wrappedValue = RAFTUpdateBlock()
    }

    /// One refinement iteration. Inputs: [inp, coords0, coords1, net, pyr0, pyr1, pyr2, pyr3].
    func step(_ a: [MLXArray]) -> [MLXArray] {
        let (inp, coords0, coords1, net) = (a[0], a[1], a[2], a[3])
        let B = coords1.dim(0), H = coords1.dim(1), W = coords1.dim(2)
        let c = coords1.reshaped([-1, 2])
        var out = [MLXArray]()
        for i in 0 ..< RAFTConfig.levels {
            out.append(Kernels.lookupWindow(a[4 + i], c / Float(1 << i), r: RAFTConfig.radius))
        }
        let corr = concatenated(out, axis: -1).reshaped([B, H, W, -1])
        let (n, delta) = updateBlock(net, inp, corr, coords1 - coords0)
        return [coords1 + delta, n]
    }

    /// Flow from each image in `f1` to the matching one in `f2` (batched), given the context
    /// network output of the `f1` images. Returns (B, 8H, 8W, 2).
    func flow(cnetOut: MLXArray, f1: MLXArray, f2: MLXArray) -> MLXArray {
        let B = f1.dim(0), H = f1.dim(1), W = f1.dim(2), C = f1.dim(3)
        let corr = matmul(f1.reshaped([B, H * W, C]), f2.reshaped([B, H * W, C]).transposed(0, 2, 1)) / sqrt(Float(C))
        var c = corr.reshaped([B * H * W, H, W, 1])
        var pyr = [c.squeezed(axis: -1)]
        for _ in 1 ..< RAFTConfig.levels {
            c = Ops.avgPool2(c)
            pyr.append(c.squeezed(axis: -1))
        }
        var net = tanh(cnetOut[.ellipsis, 0 ..< 128])
        let inp = relu(cnetOut[.ellipsis, 128 ..< 256])
        let coords0 = Ops.coordsGrid(B, H, W)
        var coords1 = coords0
        if useCompile && compiledStep == nil { compiledStep = compile(inputs: [], outputs: []) { [unowned self] in self.step($0) } }
        let stepFn = useCompile ? compiledStep! : step
        for _ in 0 ..< RAFTConfig.iters {
            let r = stepFn([inp, coords0, coords1, net] + pyr)
            coords1 = r[0]; net = r[1]
        }
        let mask = 0.25 * runSeq(updateBlock.mask, net)     // only the final GRU state matters
        return Ops.convexUpsample8(coords1 - coords0, mask)
    }

    // FlowEstimator: images (2, H, W, 3) in [-1, 1] -> flows [0->1, 1->0], cnet feats, fnet map
    func encodeAndFlow(_ imgs: MLXArray) -> (flows: MLXArray, feats: [MLXArray], fmap: MLXArray) {
        let (fmap, _) = fnet(imgs)
        let (cout, feats) = cnet(imgs)
        let rev = concatenated([fmap[1 ..< 2], fmap[0 ..< 1]], axis: 0)
        return (flow(cnetOut: cout, f1: fmap, f2: rev), feats, fmap)
    }

    var compileLoop: Bool {
        get { useCompile }
        set { useCompile = newValue }
    }
}
