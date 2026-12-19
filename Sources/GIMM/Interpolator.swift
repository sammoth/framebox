// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// Public API: load weights, prepare a frame pair once, interpolate any number of t in (0, 1).

import Foundation
import MLX
import MLXNN

/// Per-pair results reused for every interpolated time t.
public struct PreparedPair {
    let img0: MLXArray, img1: MLXArray            // at motion resolution
    let full: (MLXArray, MLXArray)?               // full-resolution pair when dsFactor != 1
    let ds: Double
    let f01: MLXArray, f10: MLXArray
    let feats0: [MLXArray], feats1: [MLXArray]
    let corr: BidirCorr

    /// Every array the pair holds (e.g. to evaluate them all).
    public var arrays: [MLXArray] { [f01, f10] + feats0 + feats1 + corr.pyr + corr.pyrT }
}

public final class GIMMInterpolator {
    let model: GIMMVFI
    public var variant: GIMMVariant { model.variant }
    public var useCompile = true
    private var encodeFn: (([MLXArray]) -> [MLXArray])?
    /// Padded frame sizes + motion resolutions whose compiled graphs and GPU kernels are already built.
    private var setUpKeys = Set<String>()

    private static func setUpKey(height: Int, width: Int, dsFactor: Double) -> String {
        "\((height + 31) / 32 * 32)x\((width + 31) / 32 * 32)@\(dsFactor)"
    }

    /// Whether the first frame pair at this size and motion resolution will need one-off setup: MLX
    /// traces and compiles the graphs, and Metal builds its kernels (a second or more at 2K).
    public func needsSetUp(height: Int, width: Int, dsFactor: Double) -> Bool {
        !setUpKeys.contains(Self.setUpKey(height: height, width: width, dsFactor: dsFactor))
    }

    /// Call after a frame at this size has been evaluated.
    public func markSetUp(height: Int, width: Int, dsFactor: Double) {
        setUpKeys.insert(Self.setUpKey(height: height, width: width, dsFactor: dsFactor))
    }
    private var interpFns = [String: ([MLXArray]) -> [MLXArray]]()

    /// Loads weights converted by gimm_mlx/convert.py (PyTorch key names).
    /// cacheLimit: cap on MLX's buffer cache (freed GPU buffers kept for reuse). Uncapped it grows to
    /// tens of GB; a small cap costs speed (big per-frame tensors get reallocated). Default: 1/4 of RAM.
    public init(weightsURL: URL, cacheLimit: Int = Int(ProcessInfo.processInfo.physicalMemory / 4)) throws {
        Memory.cacheLimit = cacheLimit
        let raw = try loadArrays(url: weightsURL)
        model = GIMMVFI(variant: GIMMVariant.detect(raw))
        // loadArrays runs on the CPU stream; arrays used straight from it are markedly slower
        // in GPU kernels, so materialise a GPU-side copy of every weight once.
        let prepared = WeightPrep.prepare(raw).mapValues { $0 * 1 }
        eval(Array(prepared.values))
        try model.update(parameters: ModuleParameters.unflattened(prepared), verify: [.all])
        model.train(false)
        eval(model)
    }

    var compileDecoder: Bool {
        get { model.flowEstimator.compileLoop }
        set { model.flowEstimator.compileLoop = newValue }
    }

    /// img0/img1: (1, H, W, 3) float32 in [0, 1], H and W multiples of 32 (see `padTo32`).
    public func prepare(_ img0: MLXArray, _ img1: MLXArray, dsFactor: Double = 1.0) -> PreparedPair {
        let m = Self.motionSize(height: img0.dim(1), width: img0.dim(2), dsFactor: dsFactor)
        let full = (m.height, m.width) != (img0.dim(1), img0.dim(2)) ? (img0, img1) : nil
        let i0 = full != nil ? Ops.resize(img0, size: (m.height, m.width)) : img0
        let i1 = full != nil ? Ops.resize(img1, size: (m.height, m.width)) : img1
        if useCompile && encodeFn == nil { encodeFn = compile(inputs: [], outputs: []) { [unowned self] in self.encodePair($0) } }
        let r = (useCompile ? encodeFn! : encodePair)([i0, i1])
        return PreparedPair(img0: i0, img1: i1, full: full, ds: dsFactor, f01: r[0], f10: r[1],
                            feats0: [r[2], r[3]], feats1: [r[4], r[5]], corr: BidirCorr(r[6], r[7]))
    }

    /// Both frames encoded as one batch; both flow directions decoded as one batch.
    private func encodePair(_ a: [MLXArray]) -> [MLXArray] {
        let (flows, rawFeats, rawFmap) = model.flowEstimator.encodeAndFlow(2 * concatenated([a[0], a[1]], axis: 0) - 1)
        let cfeat = model.projectFeats(rawFeats), feat = model.projectFmap(rawFmap)
        return [flows[0 ..< 1], flows[1 ..< 2], cfeat[0][0 ..< 1], cfeat[1][0 ..< 1],
                cfeat[0][1 ..< 2], cfeat[1][1 ..< 2], feat[0 ..< 1], feat[1 ..< 2]]
    }

    /// Frame at time t in (0, 1) -> (1, H, W, 3) in [0, 1] at the input (padded) resolution.
    public func interpolate(_ p: PreparedPair, t: Double) -> MLXArray {
        let ds = p.ds, hasFull = p.full != nil
        let body: ([MLXArray]) -> [MLXArray] = { [unowned self] a in
            let full = hasFull ? (a[12], a[13]) : nil
            let tArr = a[18]
            let flowT = self.model.motion(a[2], a[3], t: tArr, outHW: (a[0].dim(1), a[0].dim(2)))   // motion resolution
            let corr = BidirCorr(pyr: Array(a[8 ..< 10]) + Array(a[14 ..< 16]), pyrT: Array(a[10 ..< 12]) + Array(a[16 ..< 18]))
            return [self.model.synthesize(img0: a[0], img1: a[1], flowT: flowT, feats0: [a[4], a[5]],
                                          feats1: [a[6], a[7]], corr: corr, t: tArr, full: full)]
        }
        // argument layout: 0 img0, 1 img1, 2 f01, 3 f10, 4-5 feats0, 6-7 feats1, 8-9 pyr[0,1], 10-11 pyrT[0,1],
        // 12-13 full pair (or dummies), 14-15 pyr[2,3], 16-17 pyrT[2,3], 18 t (scalar: a runtime input)
        let dummy = MLXArray(Float(0))
        let args: [MLXArray] = [p.img0, p.img1, p.f01, p.f10, p.feats0[0], p.feats0[1], p.feats1[0], p.feats1[1],
                                p.corr.pyr[0], p.corr.pyr[1], p.corr.pyrT[0], p.corr.pyrT[1],
                                p.full?.0 ?? dummy, p.full?.1 ?? dummy,
                                p.corr.pyr[2], p.corr.pyr[3], p.corr.pyrT[2], p.corr.pyrT[3], MLXArray(Float(t))]
        guard useCompile else { return body(args)[0] }
        let key = "\(ds)|\(hasFull)"
        if interpFns[key] == nil { interpFns[key] = compile(inputs: [], outputs: [], body) }
        return interpFns[key]!(args)[0]
    }

    public func callAsFunction(_ img0: MLXArray, _ img1: MLXArray, t: Double = 0.5, dsFactor: Double = 1.0) -> MLXArray {
        interpolate(prepare(img0, img1, dsFactor: dsFactor), t: t)
    }

    /// Size motion is estimated at for a frame of this size: padded to multiples of 32, scaled by
    /// dsFactor, each side rounded to a multiple of 8 (the motion networks work at 1/8 scale). Exact for
    /// 1, 1/2 and 1/4; any other factor works too, with the two axes scaled very slightly differently.
    public static func motionSize(height: Int, width: Int, dsFactor: Double) -> (height: Int, width: Int) {
        let hp = (height + 31) / 32 * 32, wp = (width + 31) / 32 * 32
        if dsFactor >= 1 { return (hp, wp) }
        func r8(_ v: Double) -> Int { max(64, Int((v / 8).rounded()) * 8) }
        return (r8(Double(hp) * dsFactor), r8(Double(wp) * dsFactor))
    }

    /// (top, left) offsets padTo32 uses for an image of this size.
    public static func padOffsets(height: Int, width: Int) -> (Int, Int) {
        ((32 - height % 32) % 32 / 2, (32 - width % 32) % 32 / 2)
    }

    /// GIMM-VFI's InputPadder(divisor: 32): symmetric edge padding. Returns padded image and (top, left).
    public static func padTo32(_ img: MLXArray) -> (MLXArray, (Int, Int)) {
        let H = img.dim(1), W = img.dim(2)
        let ph = (32 - H % 32) % 32, pw = (32 - W % 32) % 32
        let p = padded(img, widths: [0, [ph / 2, ph - ph / 2], [pw / 2, pw - pw / 2], 0], mode: .edge)
        return (p, (ph / 2, pw / 2))
    }
}
