// Optional enhancement of source frames before interpolation, with Apple's VideoToolbox processors
// (macOS 26+): temporal denoising, and super resolution (4x) between an input and an output scale.
//
//   frame (16-bit RGB) -> [denoise at source size] -> [scale to input size -> Apple 4x -> scale to output size]
//
// The input scale lets a source be reduced first (when its real detail is lower than its pixel size, or to
// give the upscaler less to work from, for a smoother, simpler result); the output scale sets the final
// size (by default the source size, so upscaling then acts as a detail-preserving clean-up).
//
// Apple's scaler takes landscape input up to 1920x1080 only: portrait frames are turned 90 degrees for it
// and back. Its denoiser takes compressed-memory YUV ('&xv0'), its scaler half-float RGBA ('RGhA'); the
// stage converts with VTPixelTransferSession (which also does the scaling) and hands the renderer 16-bit RGB
// again, so everything after it just sees frames of a different size.

import Accelerate
import CoreGraphics
import CoreVideo
import Foundation
import VideoToolbox

public struct PixelSize: Sendable, Hashable, CustomStringConvertible {
    public var width: Int, height: Int
    public init(width: Int, height: Int) { self.width = width; self.height = height }
    public var description: String { "\(width)×\(height)" }
}

public struct EnhanceOptions: Sendable, Equatable {
    /// Temporal noise filter strength, 0 (off) to 1.
    public var denoise: Double = 0
    /// Run Apple's 4x super resolution between `inputSize` and `outputSize`.
    public var upscale = false
    /// Size fed to the upscaler; nil = the source size, reduced to fit the upscaler's limit.
    public var inputSize: PixelSize? = nil
    /// Final size; nil = the source size.
    public var outputSize: PixelSize? = nil
    public init() {}
    public var isActive: Bool { denoise > 0 || upscale }
}

public enum Enhance {
    public static let upscaleFactor = 4
    /// Apple's scaler accepts landscape frames up to this size (portrait frames are rotated for it).
    public static let maxInput = PixelSize(width: 1920, height: 1080)

    /// Whether this Mac can run the enhancement processors (macOS 26+ with a supported GPU).
    public static var isAvailable: Bool {
        guard #available(macOS 26.0, *) else { return false }
        return VTSuperResolutionScalerConfiguration.isSupported && VTTemporalNoiseFilterConfiguration.isSupported
    }

    /// Even size (4:2:0 output) closest to w x h, at least 16.
    public static func even(_ w: Double, _ h: Double) -> PixelSize {
        PixelSize(width: max(16, Int((w / 2).rounded()) * 2), height: max(16, Int((h / 2).rounded()) * 2))
    }

    /// The largest input the upscaler takes for a frame of this shape (aspect kept), or the frame itself.
    public static func maxInputSize(width: Int, height: Int) -> PixelSize {
        let long = Double(max(width, height)), short = Double(min(width, height))
        let s = min(1, Double(maxInput.width) / long, Double(maxInput.height) / short)
        return s >= 1 ? PixelSize(width: width, height: height)
                      : PixelSize(width: Int(Double(width) * s) / 2 * 2, height: Int(Double(height) * s) / 2 * 2)
    }

    /// Input and output sizes the options resolve to for a source of this size.
    public static func sizes(_ o: EnhanceOptions, width: Int, height: Int) -> (input: PixelSize, output: PixelSize) {
        let src = PixelSize(width: width, height: height)
        guard o.upscale else { return (src, src) }
        let cap = maxInputSize(width: width, height: height)
        var input = o.inputSize ?? cap
        input = PixelSize(width: min(input.width, cap.width), height: min(input.height, cap.height))
        return (input, o.outputSize ?? src)
    }

    /// Frame size after enhancement (what interpolation and the output work at).
    public static func processingSize(_ o: EnhanceOptions, width: Int, height: Int) -> PixelSize {
        sizes(o, width: width, height: height).output
    }

    /// Whether Apple's upscaling model is on this Mac (macOS downloads it on first use).
    public static var upscaleModelReady: Bool {
        guard #available(macOS 26.0, *), isAvailable,
              let c = VTSuperResolutionScalerConfiguration(frameWidth: 64, frameHeight: 64, scaleFactor: upscaleFactor, inputType: .video,
                                                           usePrecomputedFlow: false, qualityPrioritization: .normal,
                                                           revision: VTSuperResolutionScalerConfiguration.defaultRevision)
        else { return false }
        return c.configurationModelStatus == .ready
    }

    /// Downloads Apple's upscaling model if needed (blocking; call off the main thread).
    public static func downloadUpscaleModel() throws {
        guard #available(macOS 26.0, *) else { throw RenderError.enhanceUnavailable }
        guard let c = VTSuperResolutionScalerConfiguration(frameWidth: 64, frameHeight: 64, scaleFactor: upscaleFactor, inputType: .video,
                                                           usePrecomputedFlow: false, qualityPrioritization: .normal,
                                                           revision: VTSuperResolutionScalerConfiguration.defaultRevision)
        else { throw RenderError.enhanceUnavailable }
        guard c.configurationModelStatus != .ready else { return }
        let done = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        c.downloadConfigurationModel { e in failure = e; done.signal() }
        done.wait()
        if let failure { throw failure }
    }

    /// Decoded frames around a time (the frame and its neighbours), reusable for previews while only the
    /// enhancement settings change.
    public final class PreviewWindow: @unchecked Sendable {
        public let time: Double
        let frames: [DecodedFrame]
        let width: Int, height: Int
        init(time: Double, frames: [DecodedFrame], width: Int, height: Int) {
            self.time = time; self.frames = frames; self.width = width; self.height = height
        }
    }

    /// Decodes the frames a preview at `time` needs. Blocking.
    public static func previewWindow(url: URL, info: MediaInfo, near time: Double, ffmpegPath: String? = nil) throws -> PreviewWindow {
        let ffmpeg = try FFTools.locate("ffmpeg", explicit: ffmpegPath)
        let fps = max(info.frameRate, 1)
        let decoder = try FrameDecoder(url: url, info: info, ffmpeg: ffmpeg,
                                       options: DecodeOptions(start: max(time - 1.5 / fps, 0), maxFrames: 5, queueDepth: 5))
        defer { decoder.stop() }
        var frames = [DecodedFrame]()
        while let f = try decoder.next() { frames.append(f) }
        return PreviewWindow(time: time, frames: frames, width: info.width, height: info.height)
    }

    /// One enhanced frame near `time` (with its neighbours for the denoiser), as a CGImage. Blocking.
    public static func previewFrame(url: URL, info: MediaInfo, near time: Double, options: EnhanceOptions,
                                    ffmpegPath: String? = nil) throws -> CGImage? {
        try previewFrame(window: previewWindow(url: url, info: info, near: time, ffmpegPath: ffmpegPath), options: options)
    }

    /// The upscaler session kept between previews (`previewSessions`): starting one takes ~0.5 s, so
    /// while only the output size or denoising changes, the session for the same input size is reused.
    ///
    /// Only one upscaler session may run at a time. VideoToolbox's memory grows by ~300 MB, for good,
    /// with every session started while another is running (measured on macOS 26: 21 previews cycling
    /// input sizes with two cached sessions went 1.3 -> 7 GB; with one, ended before the next starts,
    /// it stays at 1.3 GB). So the cache holds one, and any other upscaler session (a render, an
    /// interpolated-frame preview) ends it first with `clear()`.
    public final class ScalerCache: @unchecked Sendable {
        /// Held while a preview uses the session, so `clear()` waits for it.
        let lock = NSRecursiveLock()
        var session: (key: String, processor: AnyObject)?
        public init() {}

        func session(_ key: String, make: () throws -> AnyObject) rethrows -> AnyObject {
            lock.lock(); defer { lock.unlock() }
            if let s = session, s.key == key { return s.processor }
            clearLocked()
            let p = try make()
            session = (key, p)
            return p
        }

        /// Ends the kept session (waits for a preview using it). Blocking.
        public func clear() {
            lock.lock(); defer { lock.unlock() }
            clearLocked()
        }

        private func clearLocked() {
            if let s = session { Self.end(s.processor) }
            session = nil
        }

        static func end(_ processor: AnyObject) {
            if #available(macOS 26.0, *) { (processor as? VTFrameProcessor)?.endSession() }
        }

        deinit { clearLocked() }
    }

    /// The enhanced frame nearest the window's time. Blocking.
    /// The app-wide preview session (see ScalerCache).
    public static let previewSessions = ScalerCache()

    public static func previewFrame(window: PreviewWindow, options: EnhanceOptions, cache: ScalerCache? = nil) throws -> CGImage? {
        guard #available(macOS 26.0, *) else { throw RenderError.enhanceUnavailable }
        cache?.lock.lock(); defer { cache?.lock.unlock() }   // a clear() waits until this frame is done
        guard let target = window.frames.min(by: { abs($0.time - window.time) < abs($1.time - window.time) }) else { return nil }
        let source = try EnhancedFrames(source: ArrayFrames(window.frames), width: window.width, height: window.height,
                                        options: options, sceneThreshold: 0, cache: cache)
        source.onlyIndex = target.index   // the neighbours are only references for the denoiser
        var result: DecodedFrame?
        while let f = try source.next() { if f.index == target.index { result = f } }
        guard let f = result else { return nil }
        let size = source.outputSize
        return image(rgb48: f.pixels, width: size.width, height: size.height)
    }

    /// 16-bit RGB (little-endian) -> CGImage.
    static func image(rgb48: Data, width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: rgb48 as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: width * 6,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.none.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

/// Where the renderer gets frames from: the decoder, or the enhancement stage wrapping it.
protocol FrameSource: AnyObject {
    func next() throws -> DecodedFrame?
}

extension FrameDecoder: FrameSource {}

/// Frames already in memory.
final class ArrayFrames: FrameSource {
    private var frames: [DecodedFrame]
    init(_ frames: [DecodedFrame]) { self.frames = frames }
    func next() throws -> DecodedFrame? { frames.isEmpty ? nil : frames.removeFirst() }
}

/// The enhancement stage: pulls decoded frames, returns enhanced ones (16-bit RGB at `outputSize`).
@available(macOS 26.0, *)
final class EnhancedFrames: FrameSource {
    let outputSize: PixelSize
    private let source: FrameSource
    private let W: Int, H: Int
    private let options: EnhanceOptions
    private let sceneThreshold: Double
    private let input: PixelSize
    private let rotate: Bool                  // tall portrait: turned 90 degrees for the scaler
    private let transfer: VTPixelTransferSession
    private var rotateIn: VTPixelRotationSession?, rotateOut: VTPixelRotationSession?
    private var pools = [String: CVPixelBufferPool]()

    // denoiser
    private var noise: VTFrameProcessor?
    private var prevCount = 0, nextCount = 0
    private var history = [VTFrameProcessorFrame]()            // previous source frames (YUV)
    private var ahead = [(DecodedFrame, VTFrameProcessorFrame)]() // this frame and the ones after it
    private var sourceDone = false

    // scaler
    private var scaler: VTFrameProcessor?
    private var scalerShared = false          // from a ScalerCache: not ended here
    /// Previews: process only this frame (others pass through unprocessed, as denoiser references).
    var onlyIndex: Int?
    private var prevIn: VTFrameProcessorFrame?, prevOut: VTFrameProcessorFrame?

    static let yuv: OSType = 0x2678_7630   // '&xv0': lossless compressed 10-bit 4:2:0
    static let rgbaHalf = kCVPixelFormatType_64RGBAHalf
    static let rgba16 = kCVPixelFormatType_64RGBALE

    init(source: FrameSource, width: Int, height: Int, options: EnhanceOptions, sceneThreshold: Double,
         cache: Enhance.ScalerCache? = nil) throws {
        guard Enhance.isAvailable else { throw RenderError.enhanceUnavailable }
        self.source = source; W = width; H = height; self.options = options; self.sceneThreshold = sceneThreshold
        let sizes = Enhance.sizes(options, width: width, height: height)
        input = sizes.input; outputSize = sizes.output
        // only frames that don't fit the scaler's landscape limit as they are (portrait taller than 1080)
        rotate = options.upscale && (input.width > Enhance.maxInput.width || input.height > Enhance.maxInput.height)

        var t: VTPixelTransferSession?
        VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &t)
        guard let t else { throw RenderError.enhance("couldn't create a pixel transfer session") }
        transfer = t
        // good-quality scaling for downscales
        VTSessionSetProperty(t, key: kVTPixelTransferPropertyKey_DownsamplingMode, value: kVTDownsamplingMode_Average)

        if options.denoise > 0 {
            guard let c = VTTemporalNoiseFilterConfiguration(frameWidth: W, frameHeight: H, sourcePixelFormat: Self.yuv) else {
                throw RenderError.enhance("the denoiser doesn't accept \(W)×\(H)")
            }
            let p = VTFrameProcessor()
            try p.startSession(configuration: c)
            noise = p
            prevCount = Int(c.previousFrameCount ?? 1); nextCount = Int(c.nextFrameCount ?? 2)
        }
        if options.upscale {
            try Enhance.downloadUpscaleModel()   // a configuration made before the model is present stays inert
            let w = rotate ? input.height : input.width, h = rotate ? input.width : input.height
            func make() throws -> VTFrameProcessor {
                guard let c = VTSuperResolutionScalerConfiguration(frameWidth: w, frameHeight: h, scaleFactor: Enhance.upscaleFactor,
                                                                   inputType: .video, usePrecomputedFlow: false, qualityPrioritization: .normal,
                                                                   revision: VTSuperResolutionScalerConfiguration.defaultRevision) else {
                    throw RenderError.enhance("the upscaler doesn't accept \(w)×\(h)")
                }
                let p = VTFrameProcessor()
                try p.startSession(configuration: c)
                return p
            }
            if let cache {
                scaler = try cache.session("\(w)x\(h)", make: make) as? VTFrameProcessor
                scalerShared = true
            } else {
                Enhance.previewSessions.clear()   // one upscaler session at a time (see ScalerCache)
                scaler = try make()
            }
            if rotate {
                var a: VTPixelRotationSession?, b: VTPixelRotationSession?
                VTPixelRotationSessionCreate(nil, &a); VTPixelRotationSessionCreate(nil, &b)
                guard let a, let b else { throw RenderError.enhance("couldn't create a pixel rotation session") }
                VTSessionSetProperty(a, key: kVTPixelRotationPropertyKey_Rotation, value: kVTRotation_CW90)
                VTSessionSetProperty(b, key: kVTPixelRotationPropertyKey_Rotation, value: kVTRotation_CCW90)
                rotateIn = a; rotateOut = b
            }
        }
    }

    deinit {
        noise?.endSession()
        if !scalerShared { scaler?.endSession() }
    }

    // MARK: buffers

    private func buffer(_ w: Int, _ h: Int, _ format: OSType) throws -> CVPixelBuffer {
        let key = "\(w)x\(h)/\(format)"
        if pools[key] == nil {
            var pool: CVPixelBufferPool?
            CVPixelBufferPoolCreate(nil, nil, [kCVPixelBufferPixelFormatTypeKey as String: format, kCVPixelBufferWidthKey as String: w,
                                               kCVPixelBufferHeightKey as String: h,
                                               kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]] as CFDictionary, &pool)
            pools[key] = pool
        }
        var pb: CVPixelBuffer?
        guard let pool = pools[key], CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb) == kCVReturnSuccess, let pb else {
            throw RenderError.enhance("couldn't allocate a \(w)×\(h) frame")
        }
        // same matrix both ways, so RGB -> YUV -> RGB round-trips (the values are already display RGB)
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        return pb
    }

    private func convert(_ from: CVPixelBuffer, _ w: Int, _ h: Int, _ format: OSType) throws -> CVPixelBuffer {
        let to = try buffer(w, h, format)
        let r = VTPixelTransferSessionTransferImage(transfer, from: from, to: to)
        guard r == noErr else { throw RenderError.enhance("pixel conversion failed (\(r))") }
        return to
    }

    /// 16-bit RGB frame -> 16-bit RGBA pixel buffer (opaque alpha).
    private func rgba(_ f: DecodedFrame) throws -> CVPixelBuffer {
        let pb = try buffer(W, H, Self.rgba16)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        var dst = vImage_Buffer(data: CVPixelBufferGetBaseAddress(pb), height: vImagePixelCount(H), width: vImagePixelCount(W),
                                rowBytes: CVPixelBufferGetBytesPerRow(pb))
        let err = f.pixels.withUnsafeBytes { raw -> vImage_Error in
            var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: raw.baseAddress!), height: vImagePixelCount(H),
                                    width: vImagePixelCount(W), rowBytes: W * 6)
            return vImageConvert_RGB16UtoRGBA16U(&src, nil, 65535, &dst, false, vImage_Flags(kvImageNoFlags))
        }
        guard err == kvImageNoError else { throw RenderError.enhance("RGB to RGBA failed (\(err))") }
        return pb
    }

    /// 16-bit RGBA pixel buffer -> 16-bit RGB data.
    private func rgb48(_ pb: CVPixelBuffer) throws -> Data {
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        var out = Data(count: w * h * 6)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        var src = vImage_Buffer(data: CVPixelBufferGetBaseAddress(pb), height: vImagePixelCount(h), width: vImagePixelCount(w),
                                rowBytes: CVPixelBufferGetBytesPerRow(pb))
        let err = out.withUnsafeMutableBytes { raw -> vImage_Error in
            var dst = vImage_Buffer(data: raw.baseAddress!, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 6)
            return vImageConvert_RGBA16UtoRGB16U(&src, &dst, vImage_Flags(kvImageNoFlags))
        }
        guard err == kvImageNoError else { throw RenderError.enhance("RGBA to RGB failed (\(err))") }
        return out
    }

    private func run(_ p: VTFrameProcessor, _ params: VTFrameProcessorParameters) throws {
        let done = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var failure: Error?
        p.process(parameters: params) { _, e in failure = e; done.signal() }
        done.wait()
        if let failure { throw failure }
    }

    private func isCut(_ f: DecodedFrame) -> Bool { sceneThreshold > 0 && f.sceneScore >= sceneThreshold }

    // MARK: frames

    func next() throws -> DecodedFrame? {
        if let only = onlyIndex, noise == nil {   // preview without denoising: skip straight past other frames
            while let f = try source.next() {
                if f.index == only { return try upscaled(f, rgba(f)) }
                _ = f
            }
            return nil
        }
        guard let (frame, rgbSource) = try nextDenoised() else { return nil }
        if let only = onlyIndex, frame.index != only { return frame }
        return try upscaled(frame, rgbSource)
    }

    private func upscaled(_ frame: DecodedFrame, _ rgbSource: CVPixelBuffer) throws -> DecodedFrame {
        guard options.upscale, let scaler else {   // denoise only: already 16-bit RGBA at the source size
            return DecodedFrame(index: frame.index, time: frame.time, sceneScore: frame.sceneScore, pixels: try rgb48(rgbSource))
        }
        // to the input size (and landscape), Apple 4x, back to portrait, to the output size
        var inBuf = try convert(rgbSource, input.width, input.height, Self.rgbaHalf)
        if let r = rotateIn {
            let turned = try buffer(input.height, input.width, Self.rgbaHalf)
            guard VTPixelRotationSessionRotateImage(r, inBuf, turned) == noErr else { throw RenderError.enhance("rotation failed") }
            inBuf = turned
        }
        let sw = CVPixelBufferGetWidth(inBuf) * Enhance.upscaleFactor, sh = CVPixelBufferGetHeight(inBuf) * Enhance.upscaleFactor
        let pts = CMTime(seconds: frame.time, preferredTimescale: 90000)
        let outBuf = try buffer(sw, sh, Self.rgbaHalf)
        guard let src = VTFrameProcessorFrame(buffer: inBuf, presentationTimeStamp: pts),
              let dst = VTFrameProcessorFrame(buffer: outBuf, presentationTimeStamp: pts) else { throw RenderError.enhance("bad frame") }
        if isCut(frame) { prevIn = nil; prevOut = nil }   // the scaler's temporal context would bleed across a cut
        guard let params = VTSuperResolutionScalerParameters(sourceFrame: src, previousFrame: prevIn, previousOutputFrame: prevOut,
                                                             opticalFlow: nil, submissionMode: .sequential, destinationFrame: dst) else {
            throw RenderError.enhance("upscaler parameters rejected")
        }
        try run(scaler, params)
        prevIn = src; prevOut = dst
        var up = outBuf
        if let r = rotateOut {
            let turned = try buffer(sh, sw, Self.rgbaHalf)
            guard VTPixelRotationSessionRotateImage(r, up, turned) == noErr else { throw RenderError.enhance("rotation failed") }
            up = turned
        }
        let final = try convert(up, outputSize.width, outputSize.height, Self.rgba16)
        return DecodedFrame(index: frame.index, time: frame.time, sceneScore: frame.sceneScore, pixels: try rgb48(final))
    }

    /// The next frame and its (denoised, if on) pixels as a pixel buffer at the source size.
    private func nextDenoised() throws -> (DecodedFrame, CVPixelBuffer)? {
        guard let noise else {
            guard let f = try source.next() else { return nil }
            return (f, try rgba(f))
        }
        // keep this frame plus `nextCount` after it buffered
        while !sourceDone && ahead.count <= nextCount {
            if let f = try source.next() {
                let yuv = try convert(rgba(f), W, H, Self.yuv)
                let pts = CMTime(seconds: f.time, preferredTimescale: 90000)
                guard let vf = VTFrameProcessorFrame(buffer: yuv, presentationTimeStamp: pts) else { throw RenderError.enhance("bad frame") }
                ahead.append((f, vf))
            } else { sourceDone = true }
        }
        guard !ahead.isEmpty else { return nil }
        let (frame, cur) = ahead.removeFirst()
        if let only = onlyIndex, frame.index != only {   // just a reference for the frame being previewed
            history.append(cur)
            if history.count > prevCount { history.removeFirst(history.count - prevCount) }
            return (frame, try rgba(frame))
        }
        let cut = isCut(frame)
        if cut { history.removeAll() }
        // references stop at the next scene cut
        var next = [VTFrameProcessorFrame]()
        for (f, vf) in ahead.prefix(nextCount) { if isCut(f) { break }; next.append(vf) }
        let out = try buffer(W, H, Self.yuv)
        guard let dst = VTFrameProcessorFrame(buffer: out, presentationTimeStamp: cur.presentationTimeStamp),
              let params = VTTemporalNoiseFilterParameters(sourceFrame: cur, nextFrames: next, previousFrames: Array(history.suffix(prevCount)),
                                                           destinationFrame: dst, filterStrength: Float(options.denoise),
                                                           hasDiscontinuity: cut || history.isEmpty) else {
            throw RenderError.enhance("denoiser parameters rejected")
        }
        try run(noise, params)
        history.append(cur)
        if history.count > prevCount { history.removeFirst(history.count - prevCount) }
        return (frame, try convert(out, W, H, options.upscale ? Self.rgbaHalf : Self.rgba16))
    }
}
