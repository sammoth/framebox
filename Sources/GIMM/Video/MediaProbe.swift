// Source inspection via ffprobe: dimensions, rotation, colour tags, aspect, interlacing, audio.

import Foundation

public struct MediaInfo: Sendable {
    public var codedWidth: Int, codedHeight: Int
    /// Display size after applying rotation (ffmpeg autorotates decoded frames).
    public var width: Int, height: Int
    public var rotation: Int
    public var frameRate: Double          // average, for estimates only (timing uses real timestamps)
    public var duration: Double
    public var pixelFormat: String
    public var bitsPerComponent: Int
    public var colorSpace: String?, colorRange: String?, colorTransfer: String?, colorPrimaries: String?
    public var sampleAspect: (Int, Int)
    public var interlaced: Bool
    public var audioCodec: String?
    /// Presentation time of the first frame in the file's time base; media times are relative to it.
    public var firstPTS: Double = 0
    /// The container's start time; ffmpeg's input -ss positions are relative to it.
    public var containerStart: Double = 0
    /// ffmpeg -ss position for a media time.
    public func seekPosition(_ mediaTime: Double) -> Double { max(mediaTime + firstPTS - containerStart, 0) }
    /// Every frame's media time (s), sorted. From a packet scan; evenly spaced if the container has no timestamps.
    public var frameTimes: [Double] = []
    /// Frame intervals vary by more than 5% of the median (variable frame rate).
    public var isVFR = false
    public var frameCount: Int { frameTimes.count }
    /// Media time of the last frame.
    public var lastFrameTime: Double { frameTimes.last ?? duration }

    /// Colour matrix for decoding/encoding: the tag, or a guess from the frame size when untagged.
    public var matrix: ColorMatrix { ColorMatrix(tag: colorSpace, height: height) }
    public var fullRange: Bool { colorRange == "pc" || colorRange == "jpeg" }
    public var isRGBSource: Bool { pixelFormat.hasPrefix("rgb") || pixelFormat.hasPrefix("bgr") || pixelFormat.hasPrefix("gbr") }
}

public enum ColorMatrix: String, Sendable {
    case bt601, bt709, bt2020

    init(tag: String?, height: Int) {
        switch tag {
        case "bt709": self = .bt709
        case "smpte170m", "bt470bg", "bt601": self = .bt601
        case "bt2020nc", "bt2020c", "bt2020_ncl": self = .bt2020
        default: self = height <= 576 ? .bt601 : .bt709   // untagged: SD -> 601, HD+ -> 709
        }
    }
    /// Name for ffmpeg's scale filter (in_color_matrix / out_color_matrix).
    var ffmpegName: String { self == .bt2020 ? "bt2020" : rawValue }
    /// Luma coefficients (Kr, Kb).
    var kr: Float { switch self { case .bt601: 0.299; case .bt709: 0.2126; case .bt2020: 0.2627 } }
    var kb: Float { switch self { case .bt601: 0.114; case .bt709: 0.0722; case .bt2020: 0.0593 } }
}

public enum FFTools {
    /// The ffmpeg installation in use and whether its ffmpeg has Rubber Band.
    struct Install { let ffmpeg: String; let ffprobe: String; let hasRubberband: Bool }
    nonisolated(unsafe) private static var cached: Install?
    nonisolated(unsafe) private static var override: (ffmpeg: String?, ffprobe: String?) = (nil, nil)
    private static let lock = NSLock()

    /// Use these executables instead of searching (nil or empty = automatic). An ffmpeg without an ffprobe
    /// takes the ffprobe next to it if there is one.
    public static func configure(ffmpeg: String?, ffprobe: String?) {
        func clean(_ s: String?) -> String? {
            guard let t = s?.trimmingCharacters(in: .whitespaces), !t.isEmpty else { return nil }
            return (t as NSString).expandingTildeInPath
        }
        lock.lock(); defer { lock.unlock() }
        override = (clean(ffmpeg), clean(ffprobe))
        cached = nil
    }

    /// Well-known install locations first (GUI apps get a minimal PATH); Homebrew's ffmpeg-full (with
    /// Rubber Band) before plain ffmpeg.
    private static var searchDirs: [String] {
        let env = (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map(String.init)
        var seen = Set<String>()
        return (["/opt/homebrew/opt/ffmpeg-full/bin", "/usr/local/opt/ffmpeg-full/bin", "/opt/homebrew/bin", "/usr/local/bin",
                 "/opt/local/bin"] + env).filter { seen.insert($0).inserted }
    }

    private static func executable(_ path: String) -> Bool { FileManager.default.isExecutableFile(atPath: path) }

    private static func hasRubberband(_ ffmpeg: String) -> Bool {
        guard let d = try? capture(ffmpeg, ["-hide_banner", "-filters"]) else { return false }
        return String(decoding: d, as: UTF8.self).contains(" rubberband ")
    }

    static func install() throws -> Install {
        lock.lock(); defer { lock.unlock() }
        if let c = cached { return c }
        let dirs = searchDirs
        let ffmpeg: String, rubberband: Bool
        if let o = override.ffmpeg {
            guard executable(o) else { throw RenderError.toolUnusable("ffmpeg", o) }
            ffmpeg = o; rubberband = hasRubberband(o)
        } else {
            let found = dirs.map { "\($0)/ffmpeg" }.filter(executable)
            guard let first = found.first else { throw RenderError.toolNotFound("ffmpeg") }
            let withRB = found.first(where: hasRubberband)
            ffmpeg = withRB ?? first; rubberband = withRB != nil
        }
        let ffprobe: String
        if let o = override.ffprobe {
            guard executable(o) else { throw RenderError.toolUnusable("ffprobe", o) }
            ffprobe = o
        } else {
            // next to the ffmpeg in use, else anywhere on the search path
            let sibling = ((ffmpeg as NSString).deletingLastPathComponent as NSString).appendingPathComponent("ffprobe")
            guard let p = ([sibling] + dirs.map { "\($0)/ffprobe" }).first(where: executable) else {
                throw RenderError.toolNotFound("ffprobe")
            }
            ffprobe = p
        }
        let i = Install(ffmpeg: ffmpeg, ffprobe: ffprobe, hasRubberband: rubberband)
        cached = i
        return i
    }

    /// Path of ffmpeg or ffprobe.
    static func locate(_ name: String, explicit: String? = nil) throws -> String {
        if let e = explicit { return e }
        let i = try install()
        return name == "ffprobe" ? i.ffprobe : i.ffmpeg
    }

    /// What is in use, for display: paths, ffmpeg's version line and Rubber Band support, or the problem.
    public struct Status: Sendable {
        public let ffmpeg: String?, ffprobe: String?, version: String?, hasRubberband: Bool, problem: String?
    }

    /// Runs ffmpeg -version; call off the main thread.
    public static func status() -> Status {
        do {
            let i = try install()
            let v = (try? capture(i.ffmpeg, ["-hide_banner", "-version"])).map { String(decoding: $0, as: UTF8.self) }
            let line = v?.split(separator: "\n").first.map(String.init)
            return Status(ffmpeg: i.ffmpeg, ffprobe: i.ffprobe, version: line, hasRubberband: i.hasRubberband,
                          problem: line == nil ? "\(i.ffmpeg) didn't run as ffmpeg" : nil)
        } catch {
            return Status(ffmpeg: nil, ffprobe: nil, version: nil, hasRubberband: false, problem: "\(error)")
        }
    }

    /// Pitch-preserving time stretch to `slowdown` times the duration: Rubber Band at its
    /// highest-quality settings when available, else ffmpeg's atempo (chained within its range).
    public static func stretchFilter(slowdown: Double) -> String? {
        guard abs(slowdown - 1) > 1e-6 else { return nil }
        let tempo = 1 / slowdown
        if (try? install().hasRubberband) == true {
            return "rubberband=tempo=\(String(format: "%.8f", tempo)):pitch=1:pitchq=quality:formant=preserved"
                + ":channels=together:transients=mixed:detector=compound:window=standard"
        }
        var stages = [String](), rest = tempo
        while rest < 0.5 { stages.append("atempo=0.5"); rest /= 0.5 }
        while rest > 2 { stages.append("atempo=2"); rest /= 2 }
        stages.append("atempo=\(String(format: "%.8f", rest))")
        return stages.joined(separator: ",")
    }

    /// Whether the ffmpeg in use has Rubber Band (otherwise audio stretching uses atempo).
    public static var hasRubberband: Bool { (try? install().hasRubberband) ?? false }

    static func capture(_ tool: String, _ args: [String]) throws -> Data {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: tool)
        p.arguments = args
        let out = Pipe()
        // stderr to a file: a second pipe could fill up and block the tool while we read stdout
        let errURL = FileManager.default.temporaryDirectory.appendingPathComponent("framebox-stderr-\(UUID().uuidString).txt")
        FileManager.default.createFile(atPath: errURL.path, contents: nil)
        let errFile = try FileHandle(forWritingTo: errURL)
        defer { try? errFile.close(); try? FileManager.default.removeItem(at: errURL) }
        p.standardOutput = out
        p.standardError = errFile
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            let msg = (try? String(contentsOf: errURL, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw RenderError.toolFailed("\((tool as NSString).lastPathComponent): \(msg.suffix(600))", Int(p.terminationStatus))
        }
        return data
    }
}

public enum RenderError: LocalizedError, CustomStringConvertible {
    case toolNotFound(String), toolFailed(String, Int), noVideoStream, decode(String), writer(String)
    /// A tool path chosen in settings that can't be run (tool name, path).
    case toolUnusable(String, String)
    /// Denoising/upscaling isn't supported on this Mac.
    case enhanceUnavailable
    case enhance(String)
    /// A frame used more GPU memory than the limit (bytes used, limit).
    case memoryLimitExceeded(used: Double, limit: Double)
    /// An allocation the GPU can't make at all (larger than any Metal buffer, or out of memory).
    case outOfMemory(String)
    /// The process ran low on memory (bytes it used, the limit; `pressure`: macOS reported critical memory
    /// pressure rather than the limit being reached). The render stopped cleanly, its output finished.
    case processMemory(used: Double, limit: Double, pressure: Bool)
    case gpu(String)

    /// Classifies an MLX error message.
    public static func fromMLX(_ message: String) -> RenderError {
        let m = message.lowercased()
        return m.contains("allocate") || m.contains("maximum allowed buffer") || m.contains("out of memory")
            || m.contains("insufficient memory") ? .outOfMemory(message) : .gpu(message)
    }
    public var errorDescription: String? { description }
    public var description: String {
        switch self {
        case .memoryLimitExceeded(let used, let limit):
            String(format: "Stopped: a frame used %.1f GB of GPU memory, over the %.0f GB limit. Choose a lower motion resolution, or raise the limit in Settings.", used / 1e9, limit / 1e9)
        case .outOfMemory:
            "Stopped: this motion resolution needs more GPU memory than this Mac can allocate. Choose a lower one."
        case .processMemory(let used, let limit, let pressure):
            pressure
            ? String(format: "Stopped before macOS ran out of memory (Framebox was using %.1f GB). The output so far was kept, marked [incomplete].", used / 1e9)
            : String(format: "Stopped: Framebox was using %.1f GB of memory, over its %.0f GB limit. The output so far was kept, marked [incomplete].", used / 1e9, limit / 1e9)
        case .gpu(let m): "GPU error: \(m)"
        case .enhanceUnavailable: "Denoising and upscaling aren't supported on this Mac."
        case .enhance(let m): "Enhancement failed: \(m)"
        case .toolUnusable(let n, let p): "The \(n) chosen in Settings (\(p)) can't be run. Choose another, or clear it to find \(n) automatically."
        case .toolNotFound(let n): "\(n) not found. Framebox needs ffmpeg and ffprobe: install them (e.g. brew install ffmpeg-full) or choose them in Framebox Settings."
        case .toolFailed(let t, let c): "\(t) exited with status \(c)"
        case .noVideoStream: "no video stream in input"
        case .decode(let m): "decode error: \(m)"
        case .writer(let m): "writer error: \(m)"
        }
    }
}

enum MediaProbe {
    static func probe(_ url: URL, ffprobe: String) throws -> MediaInfo {
        let data = try FFTools.capture(ffprobe, ["-v", "error", "-print_format", "json", "-show_streams", "-show_format", url.path])
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        let streams = json["streams"] as? [[String: Any]] ?? []
        guard let v = streams.first(where: { $0["codec_type"] as? String == "video" && ($0["disposition"] as? [String: Any])?["attached_pic"] as? Int != 1 })
        else { throw RenderError.noVideoStream }
        let a = streams.first(where: { $0["codec_type"] as? String == "audio" })

        func rate(_ s: Any?) -> Double {
            guard let s = s as? String else { return 0 }
            let p = s.split(separator: "/").compactMap { Double($0) }
            return p.count == 2 && p[1] != 0 ? p[0] / p[1] : (p.first ?? 0)
        }
        var rotation = 0
        for sd in v["side_data_list"] as? [[String: Any]] ?? [] {
            if let r = sd["rotation"] as? Int { rotation = r } else if let r = sd["rotation"] as? Double { rotation = Int(r) }
        }
        let cw = v["width"] as? Int ?? 0, ch = v["height"] as? Int ?? 0
        let swap = abs(rotation) % 180 == 90
        let pixFmt = v["pix_fmt"] as? String ?? "yuv420p"
        let bits = Int(v["bits_per_raw_sample"] as? String ?? "") ?? (pixFmt.contains("10") ? 10 : pixFmt.contains("12") ? 12 : pixFmt.contains("16") ? 16 : 8)
        var sar = (1, 1)
        if let s = v["sample_aspect_ratio"] as? String {
            let p = s.split(separator: ":").compactMap { Int($0) }
            if p.count == 2, p[0] > 0, p[1] > 0 { sar = (p[0], p[1]) }
        }
        let field = v["field_order"] as? String
        let format = json["format"] as? [String: Any] ?? [:]
        let duration = Double(v["duration"] as? String ?? "") ?? Double(format["duration"] as? String ?? "") ?? 0
        var info = MediaInfo(
            codedWidth: cw, codedHeight: ch, width: swap ? ch : cw, height: swap ? cw : ch, rotation: rotation,
            frameRate: rate(v["avg_frame_rate"]) > 0 ? rate(v["avg_frame_rate"]) : rate(v["r_frame_rate"]),
            duration: duration, pixelFormat: pixFmt, bitsPerComponent: bits,
            colorSpace: v["color_space"] as? String, colorRange: v["color_range"] as? String,
            colorTransfer: v["color_transfer"] as? String, colorPrimaries: v["color_primaries"] as? String,
            sampleAspect: sar, interlaced: field != nil && field != "progressive" && field != "unknown",
            audioCodec: a?["codec_name"] as? String)
        info.containerStart = Double(format["start_time"] as? String ?? "") ?? 0
        try scanFrames(url, ffprobe: ffprobe, into: &info)
        return info
    }

    /// First decoded frame's timestamp, plus all frame timestamps from a demux-only packet scan.
    static func scanFrames(_ url: URL, ffprobe: String, into info: inout MediaInfo) throws {
        let first = try FFTools.capture(ffprobe, ["-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
                                                  "-show_entries", "frame=pts_time,best_effort_timestamp_time",
                                                  "-of", "csv=p=0", url.path])
        let firstFields = String(decoding: first, as: UTF8.self).split(whereSeparator: { $0 == "," || $0 == "\n" })
        let firstPTS = firstFields.compactMap { Double($0) }.first
        let packets = try FFTools.capture(ffprobe, ["-v", "error", "-select_streams", "v:0", "-show_entries",
                                                    "packet=pts_time", "-of", "csv=p=0", url.path])
        var pts = String(decoding: packets, as: UTF8.self).split(separator: "\n").compactMap { Double($0) }.sorted()
        if pts.isEmpty {   // no timestamps in the container: assume a constant rate
            let n = max(Int((info.duration * info.frameRate).rounded()), 1)
            pts = (0 ..< n).map { Double($0) / max(info.frameRate, 1) }
        }
        let origin = firstPTS ?? pts[0]
        info.firstPTS = origin
        info.frameTimes = pts.map { $0 - origin }.filter { $0 > -1e-6 }
        let d = zip(info.frameTimes.dropFirst(), info.frameTimes).map { $0 - $1 }.filter { $0 > 1e-6 }.sorted()
        if let median = d.isEmpty ? nil : d[d.count / 2], median > 0 {
            info.isVFR = d.contains { abs($0 - median) > 0.05 * median }
            if info.frameRate <= 0 { info.frameRate = 1 / median }
        }
    }
}

/// Inspects a media file (ffprobe): size, rotation, colour, timing (every frame's timestamp), audio.
public func probeMedia(_ url: URL, ffprobePath: String? = nil) throws -> MediaInfo {
    try MediaProbe.probe(url, ffprobe: FFTools.locate("ffprobe", explicit: ffprobePath))
}
