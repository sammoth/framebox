// Decodes video with ffmpeg, with exact per-frame timestamps and scene-change scores
// (scdet + metadata=print on stderr, aligned 1:1 with frames on stdout).
//
// Timestamps are media times: seconds since the file's first frame (MediaInfo.firstPTS),
// so full decodes and seeks (-ss with -copyts) share one time base.

import Foundation

struct DecodedFrame {
    let index: Int
    let time: Double          // media time (s)
    let sceneScore: Double    // scdet score vs the previous decoded frame (0-100)
    let pixels: Data          // RGB48LE (H*W*3 UInt16) or BGRA8 (H*W*4)
}

struct DecodeOptions {
    /// Media time to start at (accurate seek); nil = from the beginning.
    var start: Double? = nil
    /// Output size (scaled); nil = the display size.
    var size: (width: Int, height: Int)? = nil
    /// 8-bit BGRA (for display) instead of 16-bit RGB (for processing).
    var bgra = false
    var maxFrames: Int? = nil
    var queueDepth = 3
}

final class FrameDecoder: @unchecked Sendable {
    let width: Int, height: Int
    private let process = Process()
    private let frameBytes: Int
    private let cond = NSCondition()
    private var frames = [Int: Data]()          // decoded, not yet consumed
    private var times = [Double](), scores = [Double]()
    private var stdoutDone = false, stderrDone = false
    private var nextIndex = 0
    private let capacity: Int
    private var stopped = false
    private let firstPTS: Double

    init(url: URL, info: MediaInfo, ffmpeg: String, options: DecodeOptions = DecodeOptions()) throws {
        width = options.size?.width ?? info.width
        height = options.size?.height ?? info.height
        frameBytes = width * height * (options.bgra ? 4 : 6)
        capacity = options.queueDepth
        firstPTS = info.firstPTS

        var chain = [String]()
        if info.interlaced { chain.append("bwdif=mode=send_frame") }
        chain.append("scdet=threshold=100:sc_pass=0")   // also guarantees a metadata line per frame
        chain.append("metadata=mode=print")
        let fmt = options.bgra ? "bgra" : "rgb48le"
        let size = options.size.map { "\($0.width):\($0.height):" } ?? ""
        let flags = options.bgra ? "bicubic+full_chroma_int" : "bicubic+accurate_rnd+full_chroma_int"
        if info.isRGBSource {
            chain.append(size.isEmpty ? "format=\(fmt)" : "scale=\(size)flags=\(flags),format=\(fmt)")
        } else {
            chain.append("scale=\(size)in_color_matrix=\(info.matrix.ffmpegName):in_range=\(info.fullRange ? "pc" : "tv")"
                + ":flags=\(flags),format=\(fmt)")
        }
        var args = ["-hide_banner", "-nostats", "-nostdin", "-v", "info"]
        if let s = options.start, s > 0 { args += ["-ss", String(format: "%.6f", info.seekPosition(s))] }
        args += ["-copyts", "-i", url.path, "-map", "0:v:0", "-vf", chain.joined(separator: ","), "-fps_mode", "passthrough"]
        if let n = options.maxFrames { args += ["-frames:v", String(n)] }
        args += ["-f", "rawvideo", "-"]
        process.executableURL = URL(fileURLWithPath: ffmpeg)
        process.arguments = args
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        try process.run()

        Thread.detachNewThread { [self] in readFrames(out.fileHandleForReading) }
        Thread.detachNewThread { [self] in readMetadata(err.fileHandleForReading) }
    }

    // Both readers run on threads of their own, whose autorelease pool only drains when the thread ends:
    // each read goes in a pool of its own, or every chunk read (autoreleased NSData) is kept until the
    // stream ends, i.e. every decoded frame for the whole render: a 1080p frame is 12 MB, so a long
    // render grew by gigabytes an hour until macOS killed the app.

    private func readFrames(_ fh: FileHandle) {
        var idx = 0
        while true {
            var buf = Data(capacity: frameBytes)
            while buf.count < frameBytes {
                let more: Bool = autoreleasepool {
                    guard let chunk = try? fh.read(upToCount: frameBytes - buf.count), !chunk.isEmpty else { return false }
                    buf.append(chunk)
                    return true
                }
                if !more { break }
            }
            if buf.count < frameBytes { break }
            cond.lock()
            while frames.count >= capacity && !stopped { cond.wait() }
            if stopped { cond.unlock(); break }
            frames[idx] = buf
            cond.broadcast(); cond.unlock()
            idx += 1
        }
        cond.lock(); stdoutDone = true; cond.broadcast(); cond.unlock()
    }

    private func readMetadata(_ fh: FileHandle) {
        var pending = Data()
        func handle(_ line: Substring) {
            guard line.contains("Parsed_metadata") else { return }
            if let r = line.range(of: "pts_time:") {
                let v = Double(line[r.upperBound...].split(separator: " ").first ?? "") ?? Double.nan
                cond.lock(); times.append(v); scores.append(0); cond.broadcast(); cond.unlock()
            } else if let r = line.range(of: "lavfi.scd.score=") {
                let v = Double(line[r.upperBound...].trimmingCharacters(in: .whitespaces)) ?? 0
                cond.lock(); if !scores.isEmpty { scores[scores.count - 1] = v }; cond.unlock()
            }
        }
        // availableData returns whatever is in the pipe (read(upToCount:) would block until the full
        // count arrives, deadlocking against ffmpeg once the frame queue is full)
        while case let chunk = autoreleasepool(invoking: { fh.availableData }), !chunk.isEmpty {
            pending.append(chunk)
            while let nl = pending.firstIndex(where: { $0 == 10 || $0 == 13 }) {
                let line = String(decoding: pending[pending.startIndex ..< nl], as: UTF8.self)
                pending.removeSubrange(pending.startIndex ... nl)
                handle(Substring(line))
            }
        }
        cond.lock(); stderrDone = true; cond.broadcast(); cond.unlock()
    }

    /// Next frame in decode order, or nil at the end of the stream (or after stop()).
    func next() throws -> DecodedFrame? {
        cond.lock(); defer { cond.unlock() }
        let i = nextIndex
        // frame i is ready once its pixels are in and its metadata has been parsed; its scores are
        // complete once frame i+1's header appears or stderr ends
        while !stopped && !(frames[i] != nil && (times.count > i + 1 || stderrDone)) && !(stdoutDone && frames[i] == nil) {
            cond.wait()
        }
        guard !stopped, let data = frames.removeValue(forKey: i) else {
            if !stopped {
                cond.unlock(); process.waitUntilExit(); cond.lock()
                if process.terminationStatus != 0 && i == 0 { throw RenderError.decode("ffmpeg exited with \(process.terminationStatus)") }
            }
            return nil
        }
        cond.broadcast()
        nextIndex += 1
        let raw = i < times.count && times[i].isFinite ? times[i] - firstPTS : Double(i)
        return DecodedFrame(index: i, time: raw, sceneScore: i < scores.count ? scores[i] : 0, pixels: data)
    }

    func stop() {
        cond.lock(); stopped = true; cond.broadcast(); cond.unlock()
        if process.isRunning { process.terminate() }
    }
}
