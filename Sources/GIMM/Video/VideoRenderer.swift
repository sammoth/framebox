// Video frame-rate conversion / slow motion with GIMM-VFI: ffmpeg in, AVAssetWriter out,
// exact-time interpolation from real timestamps, scene-cut handling, audio copy or
// pitch-preserving stretch, progress + live preview callbacks, single-frame previews.

import CoreGraphics
import Darwin
import Foundation
import MLX

public struct RenderOptions: Sendable {
    public enum Timing: Sendable, Equatable {
        /// Constant output rate: frames at exact multiples of 1/fps on the output timeline.
        case fps(Double)
        /// Keep every source frame (and its timing) and add factor-1 evenly spaced frames between each pair.
        case factor(Int)
    }
    public enum Audio: Sendable, Equatable {
        /// Copy the audio at 1x; at other speeds stretch it to the new duration keeping its pitch
        /// (Rubber Band, highest-quality settings).
        case auto
        case none
    }
    public var timing: Timing = .factor(2)
    /// Output plays this many times slower than the source (fractional allowed; 1 = real time).
    public var slowdown: Double = 1
    public var audio: Audio = .auto
    /// Resolution for motion estimation (GIMM-VFI ds_factor); nil = automatic from the frame size.
    public var dsFactor: Double? = nil
    /// ffmpeg scdet score (0-100) at or above which a pair is treated as a cut; 0 disables.
    public var sceneThreshold: Double = 10
    /// HEVC quality 0-1 (VideoToolbox).
    public var quality: Double = 0.9
    public var previewMaxSize = 640
    /// Denoising / upscaling of source frames before interpolation (Apple VideoToolbox, macOS 26+).
    public var enhance = EnhanceOptions()
    /// GPU memory a render may use; a frame that goes over stops it. nil = MotionMemory.defaultLimitBytes.
    public var memoryLimitBytes: Double? = nil
    public var memoryLimit: Double { memoryLimitBytes ?? MotionMemory.defaultLimitBytes }
    /// Minimum time between preview images in progress callbacks; 0 = every frame.
    public var previewInterval: TimeInterval = 0.25
    /// Delete a file already at the output path; otherwise the render refuses to start rather than replace it.
    public var replaceExistingOutput = false
    /// The whole process's memory (phys_footprint) a render may reach before it stops cleanly (a backstop:
    /// usually critical system memory pressure stops it first). nil = 90% of physical memory.
    public var processMemoryLimitBytes: Double? = nil
    public var processMemoryLimit: Double { processMemoryLimitBytes ?? 0.9 * MotionMemory.physicalMemoryBytes }
    public var ffmpegPath: String? = nil
    public var ffprobePath: String? = nil
    public init() {}

    /// Motion estimated at about 540 px on the short side (or full size if the video is smaller): how
    /// large movements look relative to the frame doesn't depend on the video's resolution, so a fixed
    /// motion resolution works across sizes. (Gives the GIMM-VFI authors' 1/2 for 1080p and 1/4 for 4K.)
    public static let autoShortSide = 540

    public static func autoDS(width: Int, height: Int) -> Double {
        dsFactor(shortSide: autoShortSide, width: width, height: height)
    }

    /// The scale that puts the short side at `shortSide` pixels (never above full size).
    public static func dsFactor(shortSide: Int, width: Int, height: Int) -> Double {
        min(1.0, Double(shortSide) / Double(max(min(width, height), 1)))
    }

    /// autoDS, or if that is estimated not to fit the memory limit, the largest motion resolution below it
    /// that does (any scale, not just halves; the motion size is rounded to multiples of 8).
    public static func autoDS(width: Int, height: Int, variant: GIMMVariant, limit: Double, enhanced: Bool = false) -> Double {
        let preferred = autoDS(width: width, height: height)
        func fits(_ ds: Double) -> Bool { MotionMemory.fits(width: width, height: height, ds: ds, variant: variant, limit: limit, enhanced: enhanced) }
        if fits(preferred) { return preferred }
        var lo = 0.0, hi = preferred          // largest fitting scale, to within 1% of the preferred one
        while hi - lo > preferred / 100 {
            let mid = (lo + hi) / 2
            if fits(mid) { lo = mid } else { hi = mid }
        }
        return max(lo, 64.0 / Double(max(width, height)))   // floor: the smallest motion size there is
    }
}

public enum OutputFrameKind: Sendable { case source, interpolated, sceneCutHold, endHold }

/// GPU memory needed to interpolate a frame pair, by size, motion resolution and model.
///
/// Two terms grow with the motion resolution:
/// - the synthesis decoders run 256-channel 3x3 convolutions at motion resolution, and MLX's Winograd
///   convolutions need temporaries several times their output that are only freed when their Metal
///   command buffer completes, so several pile up: ~22 KB per motion-resolution pixel;
/// - the motion networks build all-pairs correlations at 1/8 of the motion resolution: memory grows with
///   the square of the number of 1/8-scale positions (RAFT ~8 bytes per pair; FlowFormer ~55, its cost
///   encoder works on every correlation map).
/// Fitted to measured MLX peak memory (2210x2158 at 540p, 720p and 1/2; 640x360 and 1280x720 at full).
/// Repeated runs vary by up to ~2.5 GB, hence the 20% margin; with it the estimate is at or above every
/// measurement.
public enum MotionMemory {
    /// Apple's denoiser/upscaler sessions, which MLX doesn't count (measured ~1.7 GB at 1080p -> 4K).
    public static let enhanceOverheadBytes = 2e9

    /// `width`/`height` are the processing size (after any upscale). Measured 1080p and 4K output with
    /// 540p motion: 15.4 and 15.7 GB, so full-size frames add little; motion size dominates.
    public static func estimatedPeakBytes(width: Int, height: Int, ds: Double, variant: GIMMVariant, enhanced: Bool = false) -> Double {
        let (mh, mw) = GIMMInterpolator.motionSize(height: height, width: width, dsFactor: ds)
        let positions = Double(mh / 8) * Double(mw / 8)
        let perPair: Double = variant == .r ? 7.6 : 55
        return 1.2 * (2.3e9 + 21_600 * Double(mh * mw) + perPair * positions * positions) + (enhanced ? enhanceOverheadBytes : 0)
    }

    /// Default limit: 80% of Metal's recommended working set (~45 GB on a 64 GB Mac).
    public static var defaultLimitBytes: Double { 0.8 * recommendedWorkingSetBytes }
    /// What macOS recommends a process keeps on the GPU at most (roughly 65-80% of RAM).
    public static var recommendedWorkingSetBytes: Double { Double(GPU.deviceInfo().maxRecommendedWorkingSetSize) }
    public static var physicalMemoryBytes: Double { Double(ProcessInfo.processInfo.physicalMemory) }

    public static func fits(width: Int, height: Int, ds: Double, variant: GIMMVariant, limit: Double, enhanced: Bool = false) -> Bool {
        estimatedPeakBytes(width: width, height: height, ds: ds, variant: variant, enhanced: enhanced) <= limit
    }
}

/// The system's memory pressure as macOS reports it. Critical is when it starts killing processes
/// (largest first) to free memory.
public final class MemoryPressure: @unchecked Sendable {
    public static let shared = MemoryPressure()
    /// How long pressure may stay critical (after MLX's cache is given back) before a render stops.
    static let graceSeconds: TimeInterval = 10
    private let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .global(qos: .utility))
    private let lock = NSLock()
    private var critical: Date?

    private init() {
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let isCritical = self.source.data.contains(.critical)
            self.lock.lock(); defer { self.lock.unlock() }
            self.critical = isCritical ? (self.critical ?? Date()) : nil
        }
        source.activate()
    }

    /// When pressure became critical, if it still is.
    public var criticalSince: Date? { lock.lock(); defer { lock.unlock() }; return critical }
}

/// Process and MLX (GPU) memory use.
public struct MemorySnapshot: Sendable {
    /// Physical footprint of the whole process (what Activity Monitor's "Memory" shows).
    public let process: UInt64
    public let gpuActive: Int, gpuCache: Int, gpuPeak: Int

    public static func now() -> MemorySnapshot {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return MemorySnapshot(process: kr == KERN_SUCCESS ? info.phys_footprint : 0,
                              gpuActive: Memory.activeMemory, gpuCache: Memory.cacheMemory, gpuPeak: Memory.peakMemory)
    }
}

public struct RenderProgress: @unchecked Sendable {
    public let outputFrame: Int            // 0-based index of the frame just written
    public let estimatedTotal: Int
    public let outputTime: Double          // its timestamp in the output (s)
    public let sourceTime: Double          // the source media time it shows (s)
    public let outputDuration: Double
    public let kind: OutputFrameKind
    public let interpolationT: Double?     // t within its source pair, for interpolated frames
    public let elapsed: TimeInterval
    public let framesPerSecond: Double
    public let eta: TimeInterval
    public let memory: MemorySnapshot
    /// Downscaled image of this frame (at most every `previewInterval`; every frame when 0).
    public let preview: CGImage?
}

/// Work a render does before or between frames that can take noticeable time.
public enum RenderStage: Sendable, Equatable {
    /// Stretching (or re-encoding) the audio track to the slowed duration, before the first frame.
    case preparingAudio(stretching: Bool)
    /// macOS is downloading Apple's upscaling model (first use only).
    case downloadingUpscaleModel
    /// One-off setup of the model for this frame size and motion resolution (motion size in pixels).
    case settingUpModel(motionWidth: Int, motionHeight: Int)
}

public struct RenderSummary: Sendable {
    public let info: MediaInfo
    public let dsFactor: Double
    public let outputFrames: Int, sourceFrames: Int, interpolatedFrames: Int, heldFrames: Int, sceneCuts: Int
    /// Frames dropped because their timestamp did not advance (duplicate source timestamps).
    public let skippedFrames: Int
    public let seconds: TimeInterval
    public let cancelled: Bool
    public let audio: Bool
}

/// Output-frame schedule shared by the renderer, settings summaries and single-frame previews.
public struct OutputSchedule: Sendable {
    public let timing: RenderOptions.Timing
    public let slowdown: Double
    public let frameTimes: [Double]

    public let isVFR: Bool
    private let nominalRate: Double

    public init(info: MediaInfo, timing: RenderOptions.Timing, slowdown: Double) {
        self.timing = timing; self.slowdown = max(slowdown, 1e-3); frameTimes = info.frameTimes
        isVFR = info.isVFR; nominalRate = info.frameRate
    }

    /// Output frame rate (for VFR sources in multiple mode: the average).
    public var outputFrameRate: Double {
        switch timing {
        case .fps(let r): return r
        case .factor(let n):
            if !isVFR && nominalRate > 0 { return Double(n) * nominalRate / slowdown }
            guard frameTimes.count > 1 else { return 0 }
            return Double(n) * Double(frameTimes.count - 1) / (frameTimes.last! - frameTimes.first!) / slowdown
        }
    }
    /// True when the output keeps the source's variable timing (multiple mode on a VFR source).
    public var outputIsVFR: Bool { if case .factor = timing { return isVFR }; return false }
    public var outputDuration: Double { (frameTimes.last ?? 0) * slowdown }

    /// (total output frames, how many are new/interpolated)
    public var counts: (total: Int, interpolated: Int) {
        let n = frameTimes.count
        guard n > 0 else { return (0, 0) }
        switch timing {
        case .factor(let f):
            let pairs = zip(frameTimes.dropFirst(), frameTimes).filter { $0 - $1 > 1e-9 }.count
            return (n + pairs * max(f - 1, 0), pairs * max(f - 1, 0))
        case .fps(let r):
            let total = Int((frameTimes.last! * slowdown * r + 1e-6).rounded(.down)) + 1
            var onSource = 0, i = 0
            for k in 0 ..< total {
                let tau = Double(k) / (r * slowdown)
                while i + 1 < n && frameTimes[i + 1] <= tau + 1e-4 { i += 1 }
                if abs(tau - frameTimes[i]) < 1e-4 { onSource += 1 }
            }
            return (total, total - onSource)
        }
    }

    /// The interpolated output frame nearest an output time: (output time, pair index, t).
    public func nearestInterpolated(to outputTime: Double) -> (time: Double, pair: Int, t: Double)? {
        let n = frameTimes.count
        guard n > 1 else { return nil }
        func pair(for tau: Double) -> Int {
            var lo = 0, hi = n - 2
            while lo < hi { let mid = (lo + hi + 1) / 2; if frameTimes[mid] <= tau + 1e-9 { lo = mid } else { hi = mid - 1 } }
            return lo
        }
        switch timing {
        case .factor(let f):
            guard f > 1 else { return nil }
            let i = pair(for: outputTime / slowdown)
            var best: (Double, Int, Double)?
            for pi in [i, min(i + 1, n - 2), max(i - 1, 0)] {
                let a = frameTimes[pi], span = frameTimes[pi + 1] - a
                guard span > 1e-9 else { continue }
                for j in 1 ..< f {
                    let t = Double(j) / Double(f), T = (a + t * span) * slowdown
                    if best == nil || abs(T - outputTime) < abs(best!.0 - outputTime) { best = (T, pi, t) }
                }
            }
            return best.map { (time: $0.0, pair: $0.1, t: $0.2) }
        case .fps(let r):
            let k0 = Int((outputTime * r).rounded())
            for d in [0, 1, -1, 2, -2, 3, -3, 4, -4] {
                let k = k0 + d
                guard k >= 0 else { continue }
                let tau = Double(k) / (r * slowdown)
                guard tau <= frameTimes[n - 1] else { continue }
                let i = pair(for: tau)
                let span = frameTimes[i + 1] - frameTimes[i]
                let t = span > 0 ? (tau - frameTimes[i]) / span : 0
                if t > 1e-4 && t < 1 - 1e-4 { return (Double(k) / r, i, t) }
            }
            return nil
        }
    }
}

/// A single interpolated frame for previewing quality before a full render.
public struct InterpolatedFramePreview: @unchecked Sendable {
    public let image: CGImage
    public let outputTime: Double
    public let sourceTimes: (Double, Double)
    public let t: Double
    public let isSceneCut: Bool
    public let seconds: TimeInterval
}

public final class VideoRenderer: @unchecked Sendable {
    let interpolator: GIMMInterpolator
    public let options: RenderOptions
    private let cancelLock = NSLock()
    private var cancelled = false

    public init(interpolator: GIMMInterpolator, options: RenderOptions = RenderOptions()) {
        self.interpolator = interpolator; self.options = options
    }

    /// Safe to call from any thread; the render stops after the current frame and the file is finalised.
    public func cancel() { cancelLock.lock(); cancelled = true; cancelLock.unlock() }
    private var isCancelled: Bool { cancelLock.lock(); defer { cancelLock.unlock() }; return cancelled }

    public func probe(_ url: URL) throws -> MediaInfo {
        try MediaProbe.probe(url, ffprobe: FFTools.locate("ffprobe", explicit: options.ffprobePath))
    }

    /// Audio for the output: a temporary .m4a (copied, or stretched to the slowed duration keeping pitch).
    private func prepareAudio(input: URL, info: MediaInfo, ffmpeg: String) -> URL? {
        guard options.audio == .auto, let codec = info.audioCodec else { return nil }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("framebox-audio-\(UUID().uuidString).m4a")
        // start the audio where the first video frame is (media time 0)
        var args = ["-v", "error", "-nostdin", "-y", "-ss", String(format: "%.6f", info.seekPosition(0)),
                    "-i", input.path, "-map", "0:a:0", "-vn", "-sn", "-dn"]
        let s = options.slowdown
        if abs(s - 1) < 1e-6 {
            args += ["aac", "alac"].contains(codec) ? ["-c:a", "copy"] : ["-c:a", "aac", "-b:a", "320k"]
        } else if let filter = FFTools.stretchFilter(slowdown: s) {
            args += ["-af", filter, "-c:a", "aac", "-b:a", "320k"]
        }
        args.append(tmp.path)
        do { _ = try FFTools.capture(ffmpeg, args); return tmp }
        catch { FileHandle.standardError.write("audio preparation failed: \(error) (ffmpeg \(args.joined(separator: " ")))\n".data(using: .utf8)!); return nil }
    }

    /// Renders `input` to `output`. MLX errors (e.g. a GPU allocation failing) end the render with a
    /// thrown error instead of MLX's default fatalError.
    /// `stage` reports set-up work as it starts (nil once it is done), so a UI can say what is happening
    /// before the first frame.
    public func render(input: URL, output: URL, info probed: MediaInfo? = nil,
                       progress: (RenderProgress) -> Void,
                       stage: (RenderStage?) -> Void = { _ in }) throws -> RenderSummary {
        do {
            return try withError { errors in
                try renderBody(input: input, output: output, info: probed, errors: errors, progress: progress, stage: stage)
            }
        } catch {
            // a failed render leaves no half-written file (a cancelled one returns normally and keeps it)
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    private func renderBody(input: URL, output: URL, info probed: MediaInfo?, errors: ErrorBox,
                            progress: (RenderProgress) -> Void, stage: (RenderStage?) -> Void) throws -> RenderSummary {
        let ffmpeg = try FFTools.locate("ffmpeg", explicit: options.ffmpegPath)
        let info = try probed ?? probe(input)
        // everything after the enhancement stage works at its output size
        let size = options.enhance.isActive ? Enhance.processingSize(options.enhance, width: info.width, height: info.height)
                                            : PixelSize(width: info.width, height: info.height)
        let W = size.width, H = size.height
        let outW = W + W % 2, outH = H + H % 2                       // 4:2:0 needs even sizes
        let ds = options.dsFactor ?? RenderOptions.autoDS(width: W, height: H, variant: interpolator.variant, limit: options.memoryLimit, enhanced: options.enhance.isActive)
        let S = max(options.slowdown, 1e-3)
        let schedule = OutputSchedule(info: info, timing: options.timing, slowdown: S)
        let estTotal = max(schedule.counts.total, 1)
        let outRate = max(schedule.outputFrameRate, 1)

        let hasAudio = options.audio == .auto && info.audioCodec != nil
        if hasAudio { stage(.preparingAudio(stretching: abs(S - 1) > 1e-6)) }
        let audioFile = prepareAudio(input: input, info: info, ffmpeg: ffmpeg)
        if hasAudio { stage(nil) }
        defer { if let a = audioFile { try? FileManager.default.removeItem(at: a) } }

        _ = MemoryPressure.shared   // watching from the start, so pressure that builds up during the render is seen
        let decoder = try FrameDecoder(url: input, info: info, ffmpeg: ffmpeg)
        defer { decoder.stop() }
        let frames = try frameSource(decoder, info: info, stage: stage)
        let writer = try VideoWriter(url: output, width: outW, height: outH, info: info,
                                     quality: options.quality, frameRate: outRate, audioFile: audioFile,
                                     replaceExisting: options.replaceExistingOutput)
        Memory.peakMemory = 0   // resets the peak counter

        let start = Date()
        var lastPreview = Date.distantPast
        var written = 0, nSource = 0, nInterp = 0, nHeld = 0, nCuts = 0, nSkipped = 0
        var lastTime = -Double.infinity

        func toArray(_ f: DecodedFrame) -> MLXArray {
            f.pixels.withUnsafeBytes { raw in MLXArray(raw.bindMemory(to: UInt16.self), [1, H, W, 3]) }
                .asType(.float32) / 65535
        }
        var settingUp = false
        func emit(_ rgb: MLXArray, time: Double, source: Double, kind: OutputFrameKind, t: Double?, force: Bool = false) throws {
            // timestamps must strictly increase (sources can repeat a timestamp, e.g. at splice points)
            if time <= lastTime + 1e-6 { nSkipped += 1; return }
            lastTime = time
            var frame = rgb
            if outW != W || outH != H { frame = padded(frame, widths: [0, [0, outH - H], [0, outW - W], 0], mode: .edge) }
            // evaluate first: an MLX error or a frame over the memory limit stops the render before the
            // writer sees a broken frame (the first interpolated frame is the largest, so it shows at once)
            eval(frame)
            try checkGPU(errors)
            try writer.append(frame, time: time)
            if settingUp {   // that frame was the first at this size: the model is set up now
                interpolator.markSetUp(height: H, width: W, dsFactor: ds)
                settingUp = false
                stage(nil)
            }
            var preview: CGImage?
            if force || options.previewInterval <= 0 || Date().timeIntervalSince(lastPreview) >= options.previewInterval {
                preview = makePreview(rgb, maxSize: options.previewMaxSize); lastPreview = Date()
            }
            let elapsed = Date().timeIntervalSince(start)
            let fps = Double(written + 1) / max(elapsed, 1e-6)
            progress(RenderProgress(outputFrame: written, estimatedTotal: max(estTotal, written + 1), outputTime: time,
                                    sourceTime: source, outputDuration: schedule.outputDuration, kind: kind,
                                    interpolationT: t, elapsed: elapsed, framesPerSecond: fps,
                                    eta: Double(max(estTotal - written - 1, 0)) / fps, memory: .now(), preview: preview))
            written += 1
        }

        guard let first = try frames.next() else { throw RenderError.decode("no frames decoded") }
        var a = first, aRGB = toArray(first)
        var k = 0                                        // fps mode: next output index (output time k / rate)
        var stop = false
        var memoryStop: Error?   // ran low on memory: stop, but finish the file first
        // Each pair in its own autorelease pool: the render is one long block on a dispatch queue, which
        // only drains its pool when the block ends, so per-frame Objective-C objects (VideoToolbox frames
        // and parameters holding pixel buffers, writer buffers, preview images) piled up for the whole
        // render: ~0.7 MB a frame, enough over a long queue for macOS to kill the app for memory.
        while !stop {
            let more: Bool = try autoreleasepool {
                guard let b = try frames.next() else { return false }
                if isCancelled { stop = true; return false }
                let bRGB = toArray(b)
                let span = b.time - a.time
                let cut = options.sceneThreshold > 0 && b.sceneScore >= options.sceneThreshold
                if cut { nCuts += 1 }
                var prepared: PreparedPair?
                func frameAt(_ t: Double) -> (MLXArray, OutputFrameKind) {
                    if cut { return (t < 0.5 ? aRGB : bRGB, .sceneCutHold) }
                    if prepared == nil {
                        if interpolator.needsSetUp(height: H, width: W, dsFactor: ds) {
                            settingUp = true
                            let m = GIMMInterpolator.motionSize(height: H, width: W, dsFactor: ds)
                            stage(.settingUpModel(motionWidth: m.width, motionHeight: m.height))
                        }
                        prepared = interpolator.prepare(GIMMInterpolator.padTo32(aRGB).0, GIMMInterpolator.padTo32(bRGB).0, dsFactor: ds)
                    }
                    let (top, left) = GIMMInterpolator.padOffsets(height: H, width: W)
                    return (interpolator.interpolate(prepared!, t: t)[0..., top ..< (top + H), left ..< (left + W)], .interpolated)
                }

                switch options.timing {
                case .factor(let n):
                    try emit(aRGB, time: a.time * S, source: a.time, kind: .source, t: nil, force: written == 0); nSource += 1
                    if span > 1e-9 {
                        for i in 1 ..< max(n, 1) {
                            if isCancelled { stop = true; break }
                            let t = Double(i) / Double(n)
                            let (img, kind) = frameAt(t)
                            try emit(img, time: (a.time + t * span) * S, source: a.time + t * span, kind: kind, t: t)
                            if kind == .interpolated { nInterp += 1 } else { nHeld += 1 }
                        }
                    }
                case .fps(let rate):
                    while Double(k) / (rate * S) < b.time - 1e-6 {
                        if isCancelled { stop = true; break }
                        let T = Double(k) / rate, tau = T / S
                        let t = span > 0 ? (tau - a.time) / span : 0
                        if abs(tau - a.time) < 1e-4 || t <= 0 {
                            try emit(aRGB, time: T, source: tau, kind: .source, t: nil, force: written == 0); nSource += 1
                        } else {
                            let (img, kind) = frameAt(t)
                            try emit(img, time: T, source: tau, kind: kind, t: t)
                            if kind == .interpolated { nInterp += 1 } else { nHeld += 1 }
                        }
                        k += 1
                    }
                }
                a = b; aRGB = bRGB
                do { try checkProcessMemory() } catch { memoryStop = error; stop = true; return false }
                return true
            }
            if !more { break }
        }
        // the last source frame (and, at a fixed rate, any output times that land on it)
        if !isCancelled && memoryStop == nil {
            switch options.timing {
            case .factor:
                try emit(aRGB, time: a.time * S, source: a.time, kind: .source, t: nil, force: true); nSource += 1
            case .fps(let rate):
                var first = true
                while Double(k) / (rate * S) <= a.time + 1e-4 {
                    try emit(aRGB, time: Double(k) / rate, source: a.time, kind: first ? .source : .endHold, t: nil, force: true)
                    if first { nSource += 1 } else { nHeld += 1 }
                    first = false; k += 1
                }
            }
        }
        decoder.stop()
        try writer.finish(audioUpTo: isCancelled || memoryStop != nil ? max(lastTime, 0) + 1.0 / outRate : nil)
        if let memoryStop { throw memoryStop }
        return RenderSummary(info: info, dsFactor: ds, outputFrames: written, sourceFrames: nSource,
                             interpolatedFrames: nInterp, heldFrames: nHeld, sceneCuts: nCuts, skippedFrames: nSkipped,
                             seconds: Date().timeIntervalSince(start), cancelled: isCancelled, audio: audioFile != nil)
    }

    /// Generates the interpolated output frame nearest `outputTime` (full resolution, or capped at maxSize).
    public func previewInterpolatedFrame(input: URL, info: MediaInfo, near outputTime: Double,
                                         maxSize: Int = .max) throws -> InterpolatedFramePreview? {
        try withError { errors in
            try previewBody(input: input, info: info, near: outputTime, maxSize: maxSize, errors: errors)
        }
    }

    private func previewBody(input: URL, info: MediaInfo, near outputTime: Double,
                             maxSize: Int, errors: ErrorBox) throws -> InterpolatedFramePreview? {
        let start = Date()
        let S = max(options.slowdown, 1e-3)
        let schedule = OutputSchedule(info: info, timing: options.timing, slowdown: S)
        guard let target = schedule.nearestInterpolated(to: outputTime) else { return nil }
        let ta = info.frameTimes[target.pair], tb = info.frameTimes[target.pair + 1]
        let ffmpeg = try FFTools.locate("ffmpeg", explicit: options.ffmpegPath)
        let decoder = try FrameDecoder(url: input, info: info, ffmpeg: ffmpeg,
                                       options: DecodeOptions(start: max(ta - 0.001, 0), maxFrames: 8, queueDepth: 8))
        defer { decoder.stop() }
        let frames = try frameSource(decoder, info: info, stage: { _ in })
        var a: DecodedFrame?, b: DecodedFrame?
        while let f = try frames.next() {
            if f.time < ta - 1e-3 { continue }
            if a == nil { a = f } else { b = f; break }
        }
        guard let a, let b else { return nil }
        let size = options.enhance.isActive ? Enhance.processingSize(options.enhance, width: info.width, height: info.height)
                                            : PixelSize(width: info.width, height: info.height)
        let W = size.width, H = size.height
        func toArray(_ f: DecodedFrame) -> MLXArray {
            f.pixels.withUnsafeBytes { raw in MLXArray(raw.bindMemory(to: UInt16.self), [1, H, W, 3]) }
                .asType(.float32) / 65535
        }
        let cut = options.sceneThreshold > 0 && b.sceneScore >= options.sceneThreshold
        let img: MLXArray
        if cut {
            img = toArray(target.t < 0.5 ? a : b)
        } else {
            let ds = options.dsFactor ?? RenderOptions.autoDS(width: W, height: H, variant: interpolator.variant, limit: options.memoryLimit, enhanced: options.enhance.isActive)
            let p = interpolator.prepare(GIMMInterpolator.padTo32(toArray(a)).0, GIMMInterpolator.padTo32(toArray(b)).0, dsFactor: ds)
            let (top, left) = GIMMInterpolator.padOffsets(height: H, width: W)
            Memory.peakMemory = 0
            img = interpolator.interpolate(p, t: target.t)[0..., top ..< (top + H), left ..< (left + W)]
            eval(img)
            try checkGPU(errors)
            interpolator.markSetUp(height: H, width: W, dsFactor: ds)
        }
        guard let cg = makePreview(img, maxSize: maxSize) else { return nil }
        return InterpolatedFramePreview(image: cg, outputTime: target.time, sourceTimes: (ta, tb), t: target.t,
                                        isSceneCut: cut, seconds: Date().timeIntervalSince(start))
    }

    /// The decoder, or the enhancement stage reading from it when denoising/upscaling is on.
    private func frameSource(_ decoder: FrameDecoder, info: MediaInfo, stage: (RenderStage?) -> Void) throws -> FrameSource {
        guard options.enhance.isActive else { return decoder }
        guard #available(macOS 26.0, *) else { throw RenderError.enhanceUnavailable }
        if options.enhance.upscale && !Enhance.upscaleModelReady {
            stage(.downloadingUpscaleModel)
            try Enhance.downloadUpscaleModel()
            stage(nil)
        }
        return try EnhancedFrames(source: decoder, width: info.width, height: info.height, options: options.enhance,
                                  sceneThreshold: options.sceneThreshold)
    }

    /// Throws if the whole process is running out of memory. MLX's own memory is checked per frame against
    /// the GPU limit (checkGPU), but everything else (VideoToolbox, CoreVideo, the writer, a leak) is only
    /// seen here. macOS kills the largest process outright once memory pressure is critical, leaving
    /// nothing usable, so: on critical pressure, first give back MLX's buffer cache, and stop if it stays
    /// critical; and stop at a hard limit on the footprint whatever the pressure.
    private func checkProcessMemory() throws {
        let used = Double(MemorySnapshot.now().process), limit = options.processMemoryLimit
        if used > limit { throw RenderError.processMemory(used: used, limit: limit, pressure: false) }
        if let since = MemoryPressure.shared.criticalSince {
            Memory.clearCache()
            if Date().timeIntervalSince(since) > MemoryPressure.graceSeconds {
                throw RenderError.processMemory(used: used, limit: limit, pressure: true)
            }
        }
    }

    /// Throws if MLX reported an error, or GPU memory went over the limit since the peak was last reset.
    private func checkGPU(_ errors: ErrorBox) throws {
        if let e = errors.firstError { throw RenderError.fromMLX(e.localizedDescription) }
        let peak = Double(Memory.peakMemory), limit = options.memoryLimit
        if peak > limit { throw RenderError.memoryLimitExceeded(used: peak, limit: limit) }
    }

    /// Downscaled RGBA8 CGImage of a (1,H,W,3) frame.
    func makePreview(_ rgb: MLXArray, maxSize: Int) -> CGImage? {
        let H = rgb.dim(1), W = rgb.dim(2)
        let s = min(1.0, Double(maxSize) / Double(max(H, W)))
        let small = s < 1 ? Ops.resize(rgb, scale: s) : rgb
        let h = small.dim(1), w = small.dim(2)
        let rgba = concatenated([clip(small[0], min: 0, max: 1) * 255, MLXArray.full([h, w, 1], values: MLXArray(Float(255)))], axis: -1)
            .round().asType(.uint8)
        let bytes = rgba.asArray(UInt8.self)
        guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
