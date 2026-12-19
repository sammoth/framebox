// gimm-cli: run or verify the GIMM-VFI MLX Swift port.
//   gimm-cli verify <fixtures-dir> <weights.safetensors>
//   gimm-cli bench  <fixtures-dir> <weights.safetensors>
//   gimm-cli pair   <img0> <img1> <out.png> <weights.safetensors> [--t 0.5] [--ds 0.25]
//   gimm-cli video  <in> <out.mov|.mp4> <weights.safetensors> [--fps 60 | --factor 2] [--ds X]
//                   [--scene 10] [--quality 0.9] [--preview preview.jpg] [--cancel-after N] [--kill-after N]

import CoreGraphics
import Foundation
import GIMM
import ImageIO
import MLX
import UniformTypeIdentifiers

func usage() -> Never {
    print("""
        usage:
          gimm-cli verify <fixtures-dir> <weights.safetensors>
          gimm-cli bench <fixtures-dir> <weights.safetensors>
          gimm-cli pair <img0> <img1> <out.png> <weights.safetensors> [--t 0.5] [--ds 0.25]
          gimm-cli video <in> <out.mov|.mp4> <weights.safetensors> [--fps 60 | --factor 2] [--ds X]
                         [--scene 10] [--quality 0.9] [--preview preview.jpg] [--cancel-after N] [--kill-after N]
        """)
    exit(2)
}

func option(_ name: String, _ args: [String]) -> String? {
    if let i = args.firstIndex(of: name), i + 1 < args.count { return args[i + 1] }
    return nil
}
func option(_ name: String, _ args: [String], _ def: Double) -> Double { option(name, args).flatMap(Double.init) ?? def }

func writeJPEG(_ img: CGImage, to url: URL) {
    guard let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
    CGImageDestinationAddImage(d, img, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
    CGImageDestinationFinalize(d)
}

func fmt(_ s: Double) -> String { s.isFinite ? String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) : "--:--" }

/// --denoise S (0-1), --upscale, --in WxH (upscaler input size), --out WxH (final size)
func enhanceOptions(_ args: [String]) -> EnhanceOptions {
    func size(_ s: String?) -> PixelSize? {
        guard let p = s?.split(separator: "x").compactMap({ Int($0) }), p.count == 2 else { return nil }
        return PixelSize(width: p[0], height: p[1])
    }
    var e = EnhanceOptions()
    e.denoise = option("--denoise", args).flatMap(Double.init) ?? 0
    e.upscale = args.contains("--upscale")
    e.inputSize = size(option("--in", args)); e.outputSize = size(option("--out", args))
    return e
}

let args = Array(CommandLine.arguments.dropFirst())
guard let cmd = args.first else { usage() }
FFTools.configure(ffmpeg: option("--ffmpeg", args), ffprobe: option("--ffprobe", args))   // nil = automatic
do {
    switch cmd {
    case "verify":
        guard args.count >= 3 else { usage() }
        let ok = try GIMMVerify.run(fixtures: URL(fileURLWithPath: args[1]), weights: URL(fileURLWithPath: args[2]))
        exit(ok ? 0 : 1)
    case "bench":
        guard args.count >= 3 else { usage() }
        try GIMMVerify.bench(fixtures: URL(fileURLWithPath: args[1]), weights: URL(fileURLWithPath: args[2]))
    case "ffstatus":
        // gimm-cli ffstatus [--ffmpeg PATH] [--ffprobe PATH]: which ffmpeg/ffprobe would be used
        let st = FFTools.status()
        if let p = st.problem { print("problem: \(p)") } else {
            print("ffmpeg: \(st.ffmpeg ?? "-")\nffprobe: \(st.ffprobe ?? "-")\n\(st.version ?? "")\nrubberband: \(st.hasRubberband)")
        }
    case "pair":
        guard args.count >= 5 else { usage() }
        let t = option("--t", args, 0.5), ds = option("--ds", args, 1.0)
        let gi = try GIMMInterpolator(weightsURL: URL(fileURLWithPath: args[4]))
        let a = try GIMMImageIO.load(URL(fileURLWithPath: args[1]))
        let b = try GIMMImageIO.load(URL(fileURLWithPath: args[2]))
        let H = a.dim(1), W = a.dim(2)
        let (pa, (top, left)) = GIMMInterpolator.padTo32(a)
        let (pb, _) = GIMMInterpolator.padTo32(b)
        let t0 = Date()
        if ProcessInfo.processInfo.environment["GIMM_MEM_PROFILE"] != nil {   // per-stage peak GPU memory
            try GIMMVerify.memoryProfile(weights: URL(fileURLWithPath: args[4]), img0: a, img1: b, dsFactor: ds)
            exit(0)
        }
        let out = gi(pa, pb, t: t, dsFactor: ds)[0..., top ..< (top + H), left ..< (left + W)]
        eval(out)
        print(String(format: "interpolated t=%.3f in %.2fs", t, Date().timeIntervalSince(t0)))
        try GIMMImageIO.save(out, to: URL(fileURLWithPath: args[3]))
    case "video":
        guard args.count >= 4 else { usage() }
        var opts = RenderOptions()
        if let f = option("--fps", args).flatMap(Double.init) { opts.timing = .fps(f) }
        if let n = option("--factor", args).flatMap(Int.init) { opts.timing = .factor(n) }
        opts.dsFactor = option("--ds", args).flatMap(Double.init)
        opts.memoryLimitBytes = option("--mem-limit", args).flatMap(Double.init).map { $0 * 1e9 }   // GB
        opts.enhance = enhanceOptions(args)
        opts.replaceExistingOutput = true
        opts.processMemoryLimitBytes = option("--process-limit", args).flatMap(Double.init).map { $0 * 1e9 }   // GB
        opts.sceneThreshold = option("--scene", args, opts.sceneThreshold)
        opts.quality = option("--quality", args, opts.quality)
        opts.slowdown = option("--slowdown", args, 1)
        if args.contains("--no-audio") { opts.audio = .none }
        let previewURL = option("--preview", args).map { URL(fileURLWithPath: $0) }
        let cancelAfter = option("--cancel-after", args).flatMap(Int.init)
        let killAfter = option("--kill-after", args).flatMap(Int.init)

        let cacheGB = option("--cache-gb", args, Double(ProcessInfo.processInfo.physicalMemory) / 4 / Double(1 << 30))
        let gi = try GIMMInterpolator(weightsURL: URL(fileURLWithPath: args[3]), cacheLimit: Int(cacheGB * Double(1 << 30)))
        let renderer = VideoRenderer(interpolator: gi, options: opts)
        let input = URL(fileURLWithPath: args[1]), output = URL(fileURLWithPath: args[2])
        let info = try renderer.probe(input)
        print("input: \(info.width)x\(info.height) \(String(format: "%.3f", info.frameRate)) fps, \(String(format: "%.2f", info.duration))s, "
            + "\(info.pixelFormat) (\(info.bitsPerComponent)-bit), matrix \(info.matrix.rawValue) \(info.fullRange ? "full" : "limited") range, "
            + "primaries \(info.colorPrimaries ?? "untagged"), transfer \(info.colorTransfer ?? "untagged"), "
            + "rotation \(info.rotation), SAR \(info.sampleAspect.0):\(info.sampleAspect.1), "
            + "\(info.interlaced ? "interlaced" : "progressive"), audio \(info.audioCodec ?? "none")")
        var previews = 0
        let summary = try renderer.render(input: input, output: output) { p in
            if let img = p.preview, let url = previewURL { writeJPEG(img, to: url); previews += 1 }
            let kind = switch p.kind {
            case .source: "source"
            case .interpolated: String(format: "interp t=%.3f", p.interpolationT ?? 0)
            case .sceneCutHold: "scene-cut hold"
            case .endHold: "end hold"
            }
            print("\r[\(p.outputFrame + 1)/\(p.estimatedTotal)] \(String(format: "%7.3f", p.outputTime))s \(kind.padding(toLength: 16, withPad: " ", startingAt: 0)) "
                + "\(String(format: "%.2f", p.framesPerSecond)) fps, ETA \(fmt(p.eta)), mem \(String(format: "%.2f", Double(p.memory.process) / 1e9)) GB"
                + "\(p.preview != nil ? " [preview]" : "         ")",
                terminator: "")
            fflush(stdout)
            if args.contains("--mem-log"), p.outputFrame % 50 == 0 {
                FileHandle.standardError.write(String(format: "\nmem frame %d %.3f GB active %.3f cache %.3f other %.3f\n", p.outputFrame, Double(p.memory.process) / 1e9,
                                                   Double(p.memory.gpuActive) / 1e9, Double(p.memory.gpuCache) / 1e9,
                                                   (Double(p.memory.process) - Double(p.memory.gpuActive) - Double(p.memory.gpuCache)) / 1e9).data(using: .utf8)!)
            }
            if let n = killAfter, p.outputFrame + 1 >= n { kill(getpid(), SIGKILL) }   // crash-safety test: dies like a jetsam kill
            if let n = cancelAfter, p.outputFrame + 1 >= n { renderer.cancel() }
        }
        let peak = Double(MemorySnapshot.now().gpuPeak) / 1e9
        print(String(format: "\nGPU peak %.1f GB, process %.1f GB", peak, Double(MemorySnapshot.now().process) / 1e9), terminator: "")
        print("\n\(summary.cancelled ? "CANCELLED, partial file written" : "done"): \(summary.outputFrames) frames "
            + "(\(summary.sourceFrames) source, \(summary.interpolatedFrames) interpolated, \(summary.heldFrames) held, "
            + "\(summary.sceneCuts) scene cuts, \(summary.skippedFrames) skipped), ds \(summary.dsFactor), audio \(summary.audio ? "yes" : "no"), "
            + "\(String(format: "%.1f", summary.seconds))s, \(previews) previews -> \(output.path)")
    case "enhloop":
        // gimm-cli enhloop <in> [--n 40] [--denoise S]: repeated enhance previews at varying sizes (memory check)
        let input = URL(fileURLWithPath: args[1])
        let info = try probeMedia(input)
        let window = try Enhance.previewWindow(url: input, info: info, near: 1.5)
        let cache: Enhance.ScalerCache? = args.contains("--nocache") ? nil : Enhance.previewSessions
        let n = Int(option("--n", args, 40.0)), dn = option("--denoise", args, 0.0)
        for i in 0 ..< n {
            var e = EnhanceOptions()
            e.denoise = dn; e.upscale = !args.contains("--no-upscale")
            let fi = args.contains("--fixed-in") ? 1.0 : [1.0, 0.8, 0.6, 0.5, 0.7][i % 5], fo = [1.0, 1.5, 2.0, 2.5][i % 4]
            e.inputSize = Enhance.even(Double(info.width) * fi, Double(info.height) * fi)
            e.outputSize = Enhance.even(Double(info.width) * fo, Double(info.height) * fo)
            let t0 = Date()
            let useCache = args.contains("--interleave") && i % 3 == 2 ? nil : cache   // like a render starting between previews
            let img = try autoreleasepool { try Enhance.previewFrame(window: window, options: e, cache: useCache) }
            print(img.map { "\($0.width)x\($0.height)" } ?? "nil", String(format: "%.2fs", Date().timeIntervalSince(t0)), terminator: " ")
            print(String(format: "%3d in %@ out %@  process %.0f MB", i, e.inputSize?.description ?? "-", e.outputSize?.description ?? "-",
                         Double(MemorySnapshot.now().process) / 1e6))
        }
    case "frame":
        // gimm-cli frame <in> <out.png> <weights> --at <output seconds> [--fps R | --factor N] [--slowdown S]
        guard args.count >= 4 else { usage() }
        var opts = RenderOptions()
        if let f = option("--fps", args).flatMap(Double.init) { opts.timing = .fps(f) }
        if let n = option("--factor", args).flatMap(Int.init) { opts.timing = .factor(n) }
        opts.slowdown = option("--slowdown", args, 1)
        opts.dsFactor = option("--ds", args).flatMap(Double.init)
        opts.memoryLimitBytes = option("--mem-limit", args).flatMap(Double.init).map { $0 * 1e9 }   // GB
        opts.enhance = enhanceOptions(args)
        let gi = try GIMMInterpolator(weightsURL: URL(fileURLWithPath: args[3]))
        let renderer = VideoRenderer(interpolator: gi, options: opts)
        let input = URL(fileURLWithPath: args[1])
        let info = try renderer.probe(input)
        let sched = OutputSchedule(info: info, timing: opts.timing, slowdown: opts.slowdown)
        print("frames \(info.frameCount)\(info.isVFR ? " (VFR)" : ""), output \(sched.counts.total) frames "
            + "(\(sched.counts.interpolated) new) at \(String(format: "%.3f", sched.outputFrameRate)) fps, "
            + "\(String(format: "%.2f", sched.outputDuration))s")
        guard let p = try renderer.previewInterpolatedFrame(input: input, info: info, near: option("--at", args, 0)) else {
            print("no interpolated frame near that time"); exit(1)
        }
        print(String(format: "output %.4fs = source %.4f..%.4f at t=%.3f%@ in %.2fs", p.outputTime, p.sourceTimes.0,
                     p.sourceTimes.1, p.t, p.isSceneCut ? " (scene cut: held)" : "", p.seconds))
        let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[2]) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, p.image, nil); CGImageDestinationFinalize(dst)
        let d = GPU.deviceInfo()
        print(String(format: "GPU peak %.2f GB (device: max buffer %.1f GB, recommended working set %.1f GB, RAM %.1f GB)",
                     Double(MemorySnapshot.now().gpuPeak) / 1e9, Double(d.maxBufferSize) / 1e9,
                     Double(d.maxRecommendedWorkingSetSize) / 1e9, Double(d.memorySize) / 1e9))
    default:
        usage()
    }
} catch {
    print("\nerror: \(error)")
    exit(1)
}
