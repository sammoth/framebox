// Plays any ffmpeg-readable video at a slowdown factor without processing.
//
// Video: decoded by ffmpeg at display size into IOSurface-backed pixel buffers, timestamped with
// their source media time, and enqueued to a sink (an AVSampleBufferDisplayLayer in the app) that
// presents each frame on the right display refresh according to a CMTimebase running at 1/slowdown.
// Audio: decoded by a second ffmpeg and stretched with the same Rubber Band settings the renderer
// uses, played through AVAudioEngine. Both start at one scheduled host time, so they stay in sync.
// The slowdown can change mid-play (setSlowdown): the video clock changes rate at once; the audio,
// stretched at a fixed rate by ffmpeg, stops and restarts at the new rate once changes settle.

import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation

/// Where the player sends its frames. Implemented by the app around an AVSampleBufferDisplayLayer.
public protocol PreviewVideoSink: AnyObject {
    /// Drop pending frames and present according to this timebase from now on.
    func begin(timebase: CMTimebase)
    var isReadyForMoreMediaData: Bool { get }
    func enqueue(_ sampleBuffer: CMSampleBuffer)
}

public final class MediaPreviewPlayer: @unchecked Sendable {
    public let url: URL
    public let info: MediaInfo
    private let ffmpeg: String
    private let lock = NSLock()
    private var session: Session?

    /// Called on the main queue when playback reaches the end.
    public var onEnded: (@MainActor () -> Void)?

    public init(url: URL, info: MediaInfo, ffmpegPath: String? = nil) throws {
        self.url = url; self.info = info
        ffmpeg = try FFTools.locate("ffmpeg", explicit: ffmpegPath)
    }

    public var isPlaying: Bool { lock.lock(); defer { lock.unlock() }; return session?.isRunning ?? false }

    /// Source media time now being presented (nil when not playing).
    public var currentTime: Double? {
        lock.lock(); let s = session; lock.unlock()
        return s?.isRunning == true ? s?.presentedTime() : nil
    }

    public func play(from time: Double, slowdown: Double, size: (width: Int, height: Int), sink: PreviewVideoSink,
                     audio: Bool = true) {
        stop()
        let s = Session(player: self, start: time, slowdown: max(slowdown, 1e-3), size: size, sink: sink,
                        audio: audio && info.audioCodec != nil)
        lock.lock(); session = s; lock.unlock()
        s.begin()
    }

    /// Changes the slowdown of the current playback without restarting it (see the file comment).
    public func setSlowdown(_ slowdown: Double) {
        lock.lock(); let s = session; lock.unlock()
        s?.setSlowdown(max(slowdown, 1e-3))
    }

    /// Stops playback; the sink keeps showing the last presented frame.
    public func stop() {
        lock.lock(); let s = session; session = nil; lock.unlock()
        s?.stop()
    }

    /// One frame at (or just after) a media time, at the given size. Blocking; call off the main thread.
    public func frame(at time: Double, size: (width: Int, height: Int)) throws -> CGImage? {
        let dec = try FrameDecoder(url: url, info: info, ffmpeg: ffmpeg,
                                   options: DecodeOptions(start: time, size: size, bgra: true, maxFrames: 1, queueDepth: 1))
        defer { dec.stop() }
        guard let f = try dec.next() else { return nil }
        return Self.image(bgra: f.pixels, width: size.width, height: size.height)
    }

    static func image(bgra: Data, width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: bgra as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    // MARK: - one playback run

    private final class Session: @unchecked Sendable {
        weak var player: MediaPreviewPlayer?
        let start: Double, size: (width: Int, height: Int), audio: Bool
        let sink: PreviewVideoSink
        private let lock = NSLock()
        private var stopped = false
        private(set) var isRunning = true
        private var decoder: FrameDecoder?
        private var slowdown: Double          // guarded by lock
        private var clockStarted = false      // guarded by lock
        private var audioOut: AudioOut?       // guarded by lock
        private var audioGeneration = 0       // guarded by lock: bumps on every slowdown change
        private let timebase: CMTimebase
        private var pool: CVPixelBufferPool?
        private var format: CMVideoFormatDescription?

        init(player: MediaPreviewPlayer, start: Double, slowdown: Double, size: (width: Int, height: Int),
             sink: PreviewVideoSink, audio: Bool) {
            self.player = player; self.start = start; self.slowdown = slowdown; self.size = size
            self.sink = sink; self.audio = audio
            var tb: CMTimebase?
            CMTimebaseCreateWithSourceClock(allocator: kCFAllocatorDefault, sourceClock: CMClockGetHostTimeClock(), timebaseOut: &tb)
            timebase = tb!
            CMTimebaseSetTime(timebase, time: Self.cmTime(start))
            CMTimebaseSetRate(timebase, rate: 0)
            let attrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: size.width, kCVPixelBufferHeightKey as String: size.height,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            ]
            CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &pool)
        }

        static func cmTime(_ s: Double) -> CMTime { CMTime(seconds: s, preferredTimescale: 90000) }

        private var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

        func presentedTime() -> Double { CMTimebaseGetTime(timebase).seconds }

        func begin() { Thread.detachNewThread { [self] in run() } }

        func stop() {
            lock.lock(); stopped = true; isRunning = false; let a = audioOut; audioOut = nil; lock.unlock()
            CMTimebaseSetRate(timebase, rate: 0)
            decoder?.stop()
            a?.stop()
        }

        /// New slowdown mid-play: the video clock changes rate now; the audio (stretched at a fixed rate)
        /// stops now and restarts at the new rate from the then-current position once changes settle.
        func setSlowdown(_ s: Double) {
            lock.lock()
            guard !stopped, s != slowdown else { lock.unlock(); return }
            slowdown = s
            audioGeneration += 1
            let gen = audioGeneration, started = clockStarted, old = audioOut
            audioOut = nil
            lock.unlock()
            guard started else { return }   // still pre-rolling: startClock picks up the new rate
            old?.stop()
            CMTimebaseSetRate(timebase, rate: 1 / s)   // continuous: media time carries on from here
            guard audio else { return }
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.15) { [weak self] in
                self?.restartAudio(generation: gen)
            }
        }

        /// Starts audio at the current slowdown, aligned with the running video clock.
        private func restartAudio(generation gen: Int) {
            guard let player else { return }
            lock.lock()
            let current = !stopped && gen == audioGeneration
            let s = slowdown
            lock.unlock()
            guard current else { return }
            // aim to start a little ahead (ffmpeg needs a moment to produce the first samples)
            let planned = mach_absolute_time() + Self.hostUnits(0.15)
            let mediaAt = CMSyncConvertTime(CMClockMakeHostTimeFromSystemUnits(planned), from: CMClockGetHostTimeClock(), to: timebase).seconds
            guard mediaAt < player.info.lastFrameTime else { return }
            guard let a = AudioOut(player: player, start: mediaAt, slowdown: s) else { return }
            lock.lock()
            let still = !stopped && gen == audioGeneration
            if still { audioOut = a }
            lock.unlock()
            guard still else { a.stop(); return }
            // if preparing took longer than planned, start now and pull the video back to match
            let startHost = max(planned, mach_absolute_time() + Self.hostUnits(0.02))
            let latency = a.play(at: startHost)
            CMTimebaseSetRateAndAnchorTime(timebase, rate: 1 / s, anchorTime: Self.cmTime(mediaAt),
                                           immediateSourceTime: CMClockMakeHostTimeFromSystemUnits(startHost + Self.hostUnits(latency)))
        }

        /// BGRA bytes -> timestamped sample buffer (IOSurface-backed, tagged sRGB like the stills).
        private func sampleBuffer(_ f: DecodedFrame) -> CMSampleBuffer? {
            guard let pool else { return nil }
            var pbOut: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut)
            guard let pb = pbOut else { return nil }
            CVPixelBufferLockBaseAddress(pb, [])
            let dst = CVPixelBufferGetBaseAddress(pb)!, stride = CVPixelBufferGetBytesPerRow(pb), row = size.width * 4
            f.pixels.withUnsafeBytes { src in
                for y in 0 ..< size.height { memcpy(dst + y * stride, src.baseAddress! + y * row, row) }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            CVBufferSetAttachment(pb, kCVImageBufferCGColorSpaceKey, CGColorSpace(name: CGColorSpace.sRGB)!, .shouldPropagate)
            if format == nil {
                CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pb, formatDescriptionOut: &format)
            }
            guard let format else { return nil }
            var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: Self.cmTime(f.time), decodeTimeStamp: .invalid)
            var sb: CMSampleBuffer?
            CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pb, formatDescription: format,
                                                     sampleTiming: &timing, sampleBufferOut: &sb)
            return sb
        }

        private func run() {
            guard let player else { return }
            var lastTime = start
            do {
                let dec = try FrameDecoder(url: player.url, info: player.info, ffmpeg: player.ffmpeg,
                                           options: DecodeOptions(start: start, size: size, bgra: true, queueDepth: 6))
                lock.lock(); decoder = dec; let s = stopped; lock.unlock()
                if s { dec.stop(); return }
                sink.begin(timebase: timebase)
                // pre-roll a few frames, then start audio and the timebase together
                var started = false
                var preroll = 0
                // a pool per frame: this thread's own pool only drains when playback ends
                while !isStopped, let f = try autoreleasepool(invoking: { try dec.next() }) {
                    while !isStopped && !sink.isReadyForMoreMediaData { usleep(2000) }
                    if isStopped { break }
                    autoreleasepool { if let sb = sampleBuffer(f) { sink.enqueue(sb) } }
                    lastTime = f.time
                    preroll += 1
                    if !started && preroll >= 3 { startClock(player); started = true }
                }
                if !started && !isStopped { startClock(player) }
            } catch {}
            // let the last frame's time pass, then report the end
            while !isStopped && presentedTime() < lastTime + 0.05 { usleep(5000) }
            let ended = !isStopped
            lock.lock(); isRunning = false; lock.unlock()
            if ended {
                DispatchQueue.main.async { [weak player] in
                    guard let player, let cb = player.onEnded else { return }
                    MainActor.assumeIsolated { cb() }
                }
            }
        }

        /// Starts audio (if any) and the video timebase together: audio is prepared first (ffmpeg has
        /// produced its first buffers), then both start at one host time shortly after.
        private func startClock(_ player: MediaPreviewPlayer) {
            lock.lock(); let s = slowdown, gen = audioGeneration; lock.unlock()
            var a = audio ? AudioOut(player: player, start: start, slowdown: s) : nil
            lock.lock()
            let changed = gen != audioGeneration   // slowdown changed while preparing: that audio is stale
            if stopped || changed { a?.stop(); a = nil }
            audioOut = a
            let rate = 1 / slowdown, current = audioGeneration
            clockStarted = true
            lock.unlock()
            var startHost = mach_absolute_time() + Self.hostUnits(0.03)
            if let a { startHost += Self.hostUnits(a.play(at: startHost)) }
            CMTimebaseSetRateAndAnchorTime(timebase, rate: rate, anchorTime: Self.cmTime(start),
                                           immediateSourceTime: CMClockMakeHostTimeFromSystemUnits(startHost))
            if audio && changed {
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in self?.restartAudio(generation: current) }
            }
        }

        static func hostUnits(_ seconds: Double) -> UInt64 {
            var tb = mach_timebase_info_data_t()
            mach_timebase_info(&tb)
            return UInt64(seconds * 1e9 * Double(tb.denom) / Double(tb.numer))
        }

    }

    // MARK: - one audio stream

    /// ffmpeg-decoded, Rubber Band-stretched audio from `start` at a fixed slowdown, played through
    /// its own AVAudioEngine. init prepares (ffmpeg running, first buffers scheduled); play starts it.
    private final class AudioOut: @unchecked Sendable {
        private let process = Process()
        private let engine = AVAudioEngine()
        private let node = AVAudioPlayerNode()
        private let sampleRate = 48000.0
        private let queued = DispatchSemaphore(value: 12)   // ~1.2 s of 0.1 s buffers
        private let lock = NSLock()
        private var stopped = false
        private let fh: FileHandle
        private let format: AVAudioFormat

        private var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }

        init?(player: MediaPreviewPlayer, start: Double, slowdown: Double) {
            process.executableURL = URL(fileURLWithPath: player.ffmpeg)
            var filters = [String]()
            if let f = FFTools.stretchFilter(slowdown: slowdown) { filters.append(f) }
            filters.append("aresample=\(Int(sampleRate))")
            process.arguments = ["-v", "error", "-nostdin", "-ss", String(format: "%.6f", player.info.seekPosition(start)),
                                 "-i", player.url.path, "-map", "0:a:0", "-vn", "-af", filters.joined(separator: ","),
                                 "-ac", "2", "-f", "f32le", "-"]
            let out = Pipe()
            process.standardOutput = out
            process.standardError = FileHandle.nullDevice
            fh = out.fileHandleForReading
            format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2)!
            guard (try? process.run()) != nil else { return nil }
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            for _ in 0 ..< 3 {
                guard let b = readBuffer() else { break }
                queued.wait()
                node.scheduleBuffer(b) { [weak self] in self?.queued.signal() }
            }
        }

        /// Starts playing at a host time (mach units); returns the output latency in seconds (when the
        /// sound is actually heard after that host time), or 0 if the engine failed to start.
        func play(at hostTime: UInt64) -> Double {
            do { try engine.start() } catch { return 0 }
            node.play(at: AVAudioTime(hostTime: hostTime))
            Thread.detachNewThread { [weak self] in
                while let self, !self.isStopped, let b = autoreleasepool(invoking: { self.readBuffer() }) {
                    self.queued.wait()
                    if self.isStopped { break }
                    self.node.scheduleBuffer(b) { [weak self] in self?.queued.signal() }
                }
            }
            return engine.outputNode.presentationLatency
        }

        func stop() {
            lock.lock(); stopped = true; lock.unlock()
            // SIGKILL: ffmpeg blocked writing to a pipe nobody reads any more ignores a polite SIGTERM
            if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            node.stop(); engine.stop()
            for _ in 0 ..< 12 { queued.signal() }
        }

        private func readBuffer() -> AVAudioPCMBuffer? {
            let frames = Int(sampleRate / 10)
            var data = Data()
            while data.count < frames * 8 {
                guard let c = try? fh.read(upToCount: frames * 8 - data.count), !c.isEmpty else { break }
                data.append(c)
            }
            let n = data.count / 8
            guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return nil }
            buf.frameLength = AVAudioFrameCount(n)
            data.withUnsafeBytes { raw in
                let s = raw.bindMemory(to: Float.self)
                let l = buf.floatChannelData![0], r = buf.floatChannelData![1]
                for i in 0 ..< n { l[i] = s[2 * i]; r[i] = s[2 * i + 1] }
            }
            return buf
        }
    }
}
