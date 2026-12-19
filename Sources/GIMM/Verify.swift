// Stage-by-stage parity check against fixtures exported from the Python MLX port
// (gimm_mlx/tests/export_fixtures.py), plus a timing run on the real 2K pair.

import Foundation
import MLX
import MLXNN

public enum GIMMVerify {
    /// Per-stage timing on the real 2K fixture, with and without mx.compile.
    public static func bench(fixtures: URL, weights: URL) throws {
        let gi = try GIMMInterpolator(weightsURL: weights)
        let r = try loadArrays(url: fixtures.appendingPathComponent("real.safetensors"))
        let a = r["img0"]!, b = r["img1"]!, ds = Double(r["ds"]!.item(Float.self))
        eval(a, b)
        func best(_ n: Int = 4, _ f: () -> [MLXArray]) -> Double {
            var ts = [Double]()
            for _ in 0 ..< n { let t0 = Date(); eval(f()); ts.append(Date().timeIntervalSince(t0)) }
            return ts.min()!
        }
        for compiled in [true, false] {
            gi.useCompile = compiled; gi.compileDecoder = compiled
            let tPrep = best { let p = gi.prepare(a, b, dsFactor: ds); return [p.f01, p.f10] + p.feats0 + p.feats1 + p.corr.pyr + p.corr.pyrT }
            let p = gi.prepare(a, b, dsFactor: ds)
            eval([p.f01, p.f10] + p.feats0 + p.feats1 + p.corr.pyr + p.corr.pyrT)
            let tInterp = best { [gi.interpolate(p, t: 0.5)] }
            print("compile=\(compiled): flows \(String(format: "%.3f", tPrep))s | motion+synthesis \(String(format: "%.3f", tInterp))s")
        }
    }

    /// Peak GPU memory of each part of one interpolated frame (uncompiled), for memory investigations.
    /// Most of the per-frame memory is MLX's Winograd 3x3 convolutions (the 256-channel layers of the
    /// synthesis decoders at motion resolution): each needs temporaries several times its output,
    /// kept until its Metal command buffer completes, so several convolutions' worth pile up.
    public static func memoryProfile(weights: URL, img0: MLXArray, img1: MLXArray, dsFactor: Double) throws {
        let gi = try GIMMInterpolator(weightsURL: weights)
        gi.useCompile = false; gi.compileDecoder = false
        func gb(_ v: Int) -> String { String(format: "%.2f GB", Double(v) / 1e9) }
        func measure<T>(_ name: String, _ f: () -> T, _ arrays: (T) -> [MLXArray]) -> T {
            Memory.peakMemory = 0
            let before = Memory.activeMemory
            let r = f(); eval(arrays(r))
            print("\(name): peak \(gb(Memory.peakMemory)) (active before \(gb(before)))")
            return r
        }
        let (a, _) = GIMMInterpolator.padTo32(img0), (b, _) = GIMMInterpolator.padTo32(img1)
        let p = measure("prepare", { gi.prepare(a, b, dsFactor: dsFactor) }, { $0.arrays })
        let m = gi.model, t = MLXArray(Float(0.5))
        let H = a.dim(1), W = a.dim(2)
        let outHW = (p.img0.dim(1), p.img0.dim(2))   // motion resolution
        _ = measure("splatting weights", { m.splattingWeights(p.f01, p.f10) }, { [$0.0, $0.1] })
        let flowT = measure("motion (GIMM)", { m.motion(p.f01, p.f10, t: t, outHW: outHW) }, { [$0] })
        _ = measure("synthesis", { m.synthesize(img0: p.img0, img1: p.img1, flowT: flowT, feats0: p.feats0, feats1: p.feats1,
                                                corr: p.corr, t: t, full: p.full) }, { [$0] })
    }

    nonisolated(unsafe) static var failures = [String]()

    static func check(_ name: String, _ mine: MLXArray, _ ref: MLXArray, rtol: Float = 1e-3) {
        guard mine.shape == ref.shape else {
            print("FAIL \(name): shape \(mine.shape) != ref \(ref.shape)"); failures.append(name); return
        }
        let err = abs(mine - ref).max().item(Float.self)
        let refMax = abs(ref).max().item(Float.self)
        let ok = err <= rtol * Swift.max(refMax, 1)
        print("\(ok ? "ok  " : "FAIL") \(name): shape \(mine.shape) max err \(String(format: "%.2e", err)) (ref max \(String(format: "%.2e", refMax)))")
        if !ok { failures.append(name) }
    }

    static func tag(_ t: Float) -> String {
        var s = String(format: "%g", t); s = s.replacingOccurrences(of: ".", with: "_"); return s
    }

    /// Returns true if every stage matches.
    public static func run(fixtures: URL, weights: URL) throws -> Bool {
        failures = []
        let gi = try GIMMInterpolator(weightsURL: weights)
        let m = gi.model
        print("variant \(m.variant.rawValue)")

        // ---- small fixture: every stage
        let s = try loadArrays(url: fixtures.appendingPathComponent("small.safetensors"))
        let ds = Double(s["ds"]!.item(Float.self))
        let i0 = Ops.resize(s["img0"]!, scale: ds), i1 = Ops.resize(s["img1"]!, scale: ds)
        let imgs = 2 * concatenated([i0, i1], axis: 0) - 1
        if let ff = m.flowEstimatorModule as? FlowFormer {
            let (ctx, cfeat, feat) = ff.encodeImages(imgs)
            check("context", ctx, s["context"]!)
            check("cfeat0", cfeat[0], s["cfeat0"]!)
            check("cfeat1", cfeat[1], s["cfeat1"]!)
            check("feat", feat, s["feat"]!)
            let B = feat.dim(0), H1 = feat.dim(1), W1 = feat.dim(2), C = feat.dim(3)
            let rev = concatenated([feat[1 ..< 2], feat[0 ..< 1]], axis: 0)
            let corr = matmul(feat.reshaped([B, H1 * W1, C]), rev.reshaped([B, H1 * W1, C]).transposed(0, 2, 1))
            let mem = ff.memoryEncoder.costPerceiverEncoder(corr.reshaped([B * H1 * W1, H1, W1, 1]), size1: (H1, W1), context: ctx)
            check("cost memory", mem, s["cost_memory"]!)
        } else if let raft = m.flowEstimatorModule as? RAFT {
            let (fmap, _) = raft.fnet(imgs)
            let (cout, feats) = raft.cnet(imgs)
            check("cnet output", cout, s["context"]!)
            check("fnet map", fmap, s["feat"]!)
            let pf = m.projectFeats(feats)
            check("projected feats 1/4", pf[0], s["cfeat0"]!)
            check("projected feats 1/8", pf[1], s["cfeat1"]!)
            check("projected fmap", m.projectFmap(fmap), s["pfeat"]!)
        }

        let p = gi.prepare(s["img0"]!, s["img1"]!, dsFactor: ds)
        check("flow 0->1", p.f01, s["f01"]!)
        check("flow 1->0", p.f10, s["f10"]!)
        let H = s["img0"]!.dim(1), W = s["img0"]!.dim(2)
        for t in s["ts"]!.asArray(Float.self) {
            let ft = m.motion(p.f01, p.f10, t: MLXArray(t), outHW: (p.img0.dim(1), p.img0.dim(2)))
            check("GIMM motion t=\(t)", ft, s["flow_t_\(tag(t))"]!)
            check("frame t=\(t)", gi.interpolate(p, t: Double(t)), s["frame_\(tag(t))"]!, rtol: 2e-3)
        }

        // ---- real 2K pair: flows, frame, timing
        let r = try loadArrays(url: fixtures.appendingPathComponent("real.safetensors"))
        let rds = Double(r["ds"]!.item(Float.self))
        let rp = gi.prepare(r["img0"]!, r["img1"]!, dsFactor: rds)
        check("real flow 0->1", rp.f01, r["f01"]!)
        check("real flow 1->0", rp.f10, r["f10"]!)
        let frame = gi.interpolate(rp, t: 0.5)
        check("real frame t=0.5", frame, r["frame_0_5"]!, rtol: 2e-3)
        let d = frame - r["frame_0_5"]!
        let mse = (d * d).mean().item(Float.self)
        print("   real frame vs Python: PSNR \(String(format: "%.1f", 10 * log10(1 / Swift.max(mse, 1e-20)))) dB, "
              + "max diff \(String(format: "%.3f", abs(d).max().item(Float.self) * 255))/255")

        var times = [Double]()
        for _ in 0 ..< 4 {
            let t0 = Date()
            let out = gi(r["img0"]!, r["img1"]!, t: 0.5, dsFactor: rds)
            eval(out)
            times.append(Date().timeIntervalSince(t0))
        }
        print("timing 2K pair (ds \(rds)): first \(String(format: "%.3f", times[0]))s, best \(String(format: "%.3f", times.min()!))s")
        print(failures.isEmpty ? "\nALL MATCH" : "\nFAILED: \(failures)")
        return failures.isEmpty
    }
}
