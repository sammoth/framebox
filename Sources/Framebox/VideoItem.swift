// One opened video: its source info, per-video output settings, render state, and what the
// main view is showing for it (source playback, live render, finished output, or a preview frame).

import AppKit
import GIMM
import SwiftUI

struct OutputSettings: Equatable {
    enum RateMode: String, CaseIterable, Identifiable { case multiple = "Multiple", fixed = "Fixed"; var id: Self { self } }
    /// How the resolution motion is estimated at is chosen: automatically, a custom short side (like
    /// "540p", the same whatever the video's size), or the video's full size.
    enum MotionMode: String, CaseIterable, Identifiable {
        case auto = "Auto", custom = "Custom", full = "Full"
        var id: Self { self }
    }
    /// Custom motion resolutions: low values suit very large movements (the model copes better with motion
    /// that is small in pixels); high ones follow fine motion.
    static let customShortSides = 120 ... 2160
    enum SceneCuts: String, CaseIterable, Identifiable {
        case off = "Off", low = "Low", normal = "Normal", high = "High"
        var id: Self { self }
        /// ffmpeg scdet score threshold (lower = more sensitive).
        var threshold: Double { switch self { case .off: 0; case .low: 20; case .normal: 10; case .high: 5 } }
    }
    enum Container: String, CaseIterable, Identifiable { case mov = "MOV", mp4 = "MP4"; var id: Self { self } }

    var rateMode = RateMode.fixed
    var multiple = 2
    var fixedFPS: Double = 60
    var slowdown: Double = 1
    var includeAudio = true
    var model = InterpolationModel.flowFormer
    var motionMode = MotionMode.auto
    var motionShortSide = 540              // for .custom

    /// Scale factor for motion estimation for a video of this size; nil = automatic.
    func motionDS(width: Int, height: Int) -> Double? {
        switch motionMode {
        case .auto: nil
        case .full: 1
        case .custom: RenderOptions.dsFactor(shortSide: motionShortSide, width: width, height: height)
        }
    }
    // Enhance: Apple VideoToolbox denoising and 4x super resolution before interpolation
    var denoise: Double = 0                 // 0 = off
    var upscale = false
    /// Upscaler input, as a fraction of the source size; nil = as large as the upscaler takes (at most 1).
    var inputScale: Double? = nil
    /// Final size, as a multiple of the source size (1 = the source size: upscaling then just cleans up).
    var outputScale: Double = 1

    /// The largest input fraction the upscaler takes for this source (1 if the source fits).
    static func maxInputScale(width: Int, height: Int) -> Double {
        Double(Enhance.maxInputSize(width: width, height: height).width) / Double(max(width, 1))
    }

    func enhance(width: Int, height: Int) -> EnhanceOptions {
        var e = EnhanceOptions()
        guard Enhance.isAvailable else { return e }
        e.denoise = denoise
        e.upscale = upscale
        if upscale {
            let f = min(inputScale ?? 1, Self.maxInputScale(width: width, height: height))
            e.inputSize = Enhance.even(Double(width) * f, Double(height) * f)
            e.outputSize = Enhance.even(Double(width) * outputScale, Double(height) * outputScale)
        }
        return e
    }

    /// These settings with Enhance off (for comparing what a frame made without it depends on).
    var withoutEnhance: OutputSettings {
        var s = self
        s.denoise = 0; s.upscale = false; s.inputScale = nil; s.outputScale = 1
        return s
    }

    /// Frame size after enhancement: what interpolation, motion estimation and the output work at.
    func processingSize(width: Int, height: Int) -> PixelSize {
        let e = enhance(width: width, height: height)
        return e.isActive ? Enhance.processingSize(e, width: width, height: height) : PixelSize(width: width, height: height)
    }

    var sceneCuts = SceneCuts.normal
    var quality: Double = 0.83   // matches enc -q 83 (hevc_videotoolbox -q:v 83)
    var container = Container.mov
    /// Where the output goes: next to the source, the default location (Settings), or a chosen file.
    enum OutputLocation: String, CaseIterable, Identifiable {
        case source = "Source", defaultLocation = "Default", custom = "Custom"
        var id: Self { self }
    }
    var outputLocation = OutputLocation.defaultLocation
    var customOutput: URL?                 // for .custom (chosen with Choose…)

    var timing: RenderOptions.Timing { rateMode == .multiple ? .factor(max(multiple, 1)) : .fps(max(fixedFPS, 1)) }

    /// `enhanced: false` leaves the Enhance stage out (previewing an interpolated frame without it).
    func renderOptions(info: MediaInfo, enhanced: Bool = true) -> RenderOptions {
        var o = RenderOptions()
        o.timing = timing
        o.slowdown = max(slowdown, 1)
        o.audio = includeAudio ? .auto : .none
        if enhanced { o.enhance = enhance(width: info.width, height: info.height) }
        let p = enhanced ? processingSize(width: info.width, height: info.height) : PixelSize(width: info.width, height: info.height)
        o.dsFactor = motionDS(width: p.width, height: p.height)
        o.sceneThreshold = sceneCuts.threshold
        o.quality = quality
        return o
    }

    /// The folder automatic names go in: the source's, or for Default the location set in Settings.
    func outputFolder(for source: URL) -> URL {
        outputLocation == .source ? source.deletingLastPathComponent() : AppPreferences.defaultOutputFolder(for: source)
    }

    /// The output file. A file chosen with Choose… is used as is (the save panel already asked about
    /// replacing); an automatic name never replaces an existing file, nor one a queued or running render
    /// will write (`reserved`, standardized paths): it gets " 2", " 3"… instead.
    func outputURL(for source: URL, info: MediaInfo?, reserved: Set<String> = []) -> URL {
        if outputLocation == .custom, let c = customOutput { return c }
        return freeURL(in: outputFolder(for: source), stem: automaticName(for: source, info: info), reserved: reserved)
    }

    /// "<stem>.<ext>", or "<stem> 2.<ext>", "<stem> 3.<ext>"… : the first that neither exists nor is reserved.
    func freeURL(in dir: URL, stem: String, reserved: Set<String>) -> URL {
        let ext = container == .mov ? "mov" : "mp4"
        var url = dir.appendingPathComponent("\(stem).\(ext)")
        var n = 2
        while FileManager.default.fileExists(atPath: url.path) || reserved.contains(url.standardizedFileURL.path) {
            url = dir.appendingPathComponent("\(stem) \(n).\(ext)")
            n += 1
        }
        return url
    }

    /// e.g. "clip 60fps 2x slow R": rate, slowdown, and the model (R = RAFT, F = FlowFormer).
    func automaticName(for source: URL, info: MediaInfo?) -> String {
        let base = source.deletingPathExtension().lastPathComponent
        let rate: String
        switch rateMode {
        case .multiple:
            let r = (info?.frameRate ?? 0) * Double(multiple) / max(slowdown, 1)
            rate = r > 0 ? "\(Self.number(r))fps" : "x\(multiple)"
        case .fixed: rate = "\(Self.number(fixedFPS))fps"
        }
        let slow = slowdown > 1.0001 ? " \(Self.number(slowdown))x slow" : ""
        // a different output size goes in the name, by its short side ("1600p")
        var size = ""
        if let i = info {
            let p = processingSize(width: i.width, height: i.height)
            if p.width != i.width || p.height != i.height { size = " \(min(p.width, p.height))p" }
        }
        let clean = denoise > 0 && Enhance.isAvailable ? " dn" : ""
        return "\(base) \(rate)\(slow)\(size)\(clean) \(model.abbreviation)"
    }

    static func number(_ v: Double) -> String {
        abs(v - v.rounded()) < 0.005 ? String(Int(v.rounded())) : String(format: "%.2f", v)
            .replacingOccurrences(of: #"0+$"#, with: "", options: .regularExpression)
    }
}

struct RenderStatus: Equatable {
    var frame = 0, total = 0
    var fps = 0.0, eta = 0.0, elapsed = 0.0
    var sourceTime = 0.0
    var process: UInt64 = 0, gpuActive = 0, gpuCache = 0, gpuPeak = 0
    var fraction: Double { total > 0 ? Double(frame) / Double(total) : 0 }
}

enum RenderState: Equatable {
    case idle
    case queued
    case rendering(RenderStatus)
    case finished(URL, frames: Int, interpolated: Int, seconds: Double, peakMemory: UInt64, peakGPU: Int)
    case cancelled(URL)
    case failed(String)

    var isActive: Bool { if case .queued = self { return true }; if case .rendering = self { return true }; return false }
}

enum ViewMode: Equatable { case source, live, output, frame }

@MainActor
@Observable
final class VideoItem: Identifiable {
    let id = UUID()
    let url: URL
    private(set) var info: MediaInfo?
    private(set) var loadError: String?
    private(set) var thumbnail: CGImage?
    /// Timeline thumbnails: a fixed number of slots (each covers 1/n of the duration), filled as they load.
    static let filmstripSlots = 14
    private(set) var filmstrip = [CGImage?](repeating: nil, count: VideoItem.filmstripSlots)
    var settings = OutputSettings() {
        didSet {
            if settings.slowdown != oldValue.slowdown { slowdownChanged() }   // playback follows the slider
            if settings.denoise != oldValue.denoise || settings.upscale != oldValue.upscale
                || settings.inputScale != oldValue.inputScale || settings.outputScale != oldValue.outputScale {
                enhanceChanged()   // live preview of the enhancement, if it's on
            }
        }
    }
    var renderState = RenderState.idle
    /// What the render is doing when it is not simply producing frames (loading, setting up…).
    private(set) var renderStage: String?
    /// Orders queued renders: renders run in the order they were queued (see AppModel.renderQueue).
    var queueSequence = 0
    /// The engine has taken up the current render (it may still be loading or setting up).
    private(set) var renderBegan = false
    /// Queued, and the engine hasn't got to it yet.
    var isWaitingToRender: Bool { if case .queued = renderState { return !renderBegan }; return false }
    /// The file the queued or running render writes (fixed when it starts, whatever settings change later).
    var activeOutput: URL?
    /// The file the running render writes ("<name> [incomplete].<ext>"): renamed to `activeOutput` once complete.
    var activeWorkingFile: URL?

    // what the main view shows
    /// The layer everything for this video is shown in.
    @ObservationIgnored let surface = DisplaySurface()
    /// Something has been shown (until then the view shows a spinner).
    var hasFrame = false
    var caption: String?
    var viewMode = ViewMode.source
    /// Playhead in source media time (s), whatever is being shown.
    var playhead = 0.0
    var isPlaying = false
    /// Restart from the beginning when playback reaches the end (timeline toggle; remembered).
    static let loopDefaultsKey = "loopPlayback"
    var isScrubbing = false
    var isGeneratingFrame = false
    private(set) var outputInfo: MediaInfo?
    private(set) var outputURL: URL?

    @ObservationIgnored private var player: MediaPreviewPlayer?
    @ObservationIgnored private var outputPlayer: MediaPreviewPlayer?
    @ObservationIgnored var job: RenderJob?
    /// Highest process memory seen during the current render.
    @ObservationIgnored private var peakProcessMemory: UInt64 = 0
    @ObservationIgnored private var lastGPUPeak = 0
    @ObservationIgnored private var scrubGeneration = 0
    @ObservationIgnored private var playGeneration = 0
    /// Enhance live preview (toggle, stays on until turned off): while paused in Source view, the frame
    /// at the playhead is shown denoised/upscaled.
    var enhancePreview = false {
        didSet {
            guard enhancePreview != oldValue else { return }
            if viewMode == .frame { showFrameVariant() } else { refreshEnhance() }
            // the kept upscaler session holds ~1 GB: let it go when no preview is on
            if !enhancePreview, !AppModel.shared.items.contains(where: { $0.enhancePreview }) {
                DispatchQueue.global(qos: .utility).async { Enhance.previewSessions.clear() }
            }
        }
    }
    /// The view is showing the enhanced frame (not the plain source frame).
    private(set) var showingEnhanced = false
    @ObservationIgnored private var enhanceGeneration = 0
    @ObservationIgnored private var enhanceBusy = false
    @ObservationIgnored private var enhancePending = false
    /// Last plain and enhanced frames shown, so toggling the preview switches between them at once.
    @ObservationIgnored private var lastSource: (time: Double, image: CGImage)?
    /// The generated interpolated frame, with and without enhancement (whichever have been made), for
    /// the settings and output time it was asked for: toggling the enhance preview switches between them.
    @ObservationIgnored private var frameVariants: [Bool: InterpolatedFramePreview] = [:]
    @ObservationIgnored private var frameRequest: (outputTime: Double, settings: OutputSettings)?
    @ObservationIgnored private var lastEnhanced: (time: Double, options: EnhanceOptions, image: CGImage, caption: String)?
    /// Frames decoded for the last enhance preview: reused while only the settings change.
    @ObservationIgnored private var enhanceWindow: Enhance.PreviewWindow?
    @ObservationIgnored private var scrubBusy = false
    @ObservationIgnored private var pendingScrub: Double?

    init(url: URL) {
        self.url = url
        load()
    }

    var name: String { url.lastPathComponent }
    var duration: Double { info?.lastFrameTime ?? 0 }
    var schedule: OutputSchedule? { info.map { OutputSchedule(info: $0, timing: settings.timing, slowdown: max(settings.slowdown, 1)) } }
    /// Frame size after enhancement (the source size when it's off).
    var processingSize: PixelSize? { info.map { settings.processingSize(width: $0.width, height: $0.height) } }

    var plannedOutputURL: URL { settings.outputURL(for: url, info: info, reserved: AppModel.shared.reservedOutputs(except: self)) }
    var hasOutput: Bool { outputInfo != nil }

    /// Pixel size for preview decoding: fits 1280 px, honours non-square pixels, even dimensions.
    func previewSize(maxSide: Int = 1280) -> (width: Int, height: Int) {
        guard let i = info else { return (2, 2) }
        let w = Double(i.width) * Double(i.sampleAspect.0) / Double(i.sampleAspect.1), h = Double(i.height)
        let s = min(1, Double(maxSide) / max(w, h))
        func even(_ v: Double) -> Int { max(2, Int((v * s / 2).rounded()) * 2) }
        return (even(w), even(h))
    }

    // MARK: loading

    /// Tries again to open a video that failed to (e.g. after ffmpeg was set up in Settings).
    func retryLoadIfFailed() {
        guard loadError != nil else { return }
        loadError = nil
        load()
    }

    private func load() {
        let url = url
        Task {
            do {
                let info = try await Task.detached(priority: .userInitiated) { try probeMedia(url) }.value
                self.info = info
                self.player = try MediaPreviewPlayer(url: url, info: info)
                self.player?.onEnded = { [weak self] in self?.playbackEnded() }
                await self.loadImages()
            } catch {
                loadError = error.localizedDescription
            }
        }
    }

    private func loadImages() async {
        guard let player, let info else { return }
        let size = previewSize(maxSide: 360)
        let thumbAt = min(info.lastFrameTime * 0.1, 1.0)
        let first = await Task.detached(priority: .userInitiated) { try? player.frame(at: thumbAt, size: size) }.value
        thumbnail = first
        if !hasFrame, viewMode == .source,
           let img = await Task.detached(priority: .userInitiated, operation: { [s = previewSize()] in try? player.frame(at: 0, size: s) }).value {
            show(img)
            lastSource = (0, img)
        }
        // filmstrip for the timeline
        let n = Self.filmstripSlots, small = previewSize(maxSide: 120), dur = info.lastFrameTime
        for i in 0 ..< n {
            let t = dur * (Double(i) + 0.5) / Double(n)
            if let img = await Task.detached(priority: .utility, operation: { try? player.frame(at: t, size: small) }).value {
                filmstrip[i] = img
            }
        }
    }

    func show(_ image: CGImage) {
        surface.show(image)
        hasFrame = true
    }

    // MARK: playback

    func togglePlay() {
        if isPlaying { pause(); enhanceChanged() } else { play() }
    }

    func play() {
        guard info != nil else { return }
        if viewMode == .frame || viewMode == .live && !renderState.isActive { viewMode = .source }
        if viewMode == .live { return }   // the live render drives the view
        caption = nil
        showingEnhanced = false
        frameVariants = [:]; frameRequest = nil
        enhanceGeneration += 1   // drop any pending preview
        let S = max(settings.slowdown, 1)
        if playhead >= duration - 1e-3 { playhead = 0 }
        if viewMode == .output, let op = outputPlayer {
            op.play(from: playhead * S, slowdown: 1, size: previewSize(), sink: surface)
        } else {
            player?.play(from: playhead, slowdown: S, size: previewSize(), sink: surface)
        }
        isPlaying = true
        followPlayhead()
    }

    // MARK: enhance preview

    /// Enhancement settings changed, or the frame did: once things settle (150 ms), refresh the preview.
    private func enhanceChanged() {
        guard enhancePreview else { return }
        enhanceGeneration += 1
        let gen = enhanceGeneration
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(150))
            guard let self, gen == self.enhanceGeneration else { return }
            self.refreshEnhance()
        }
    }

    /// Media time of the source frame showing at playhead time `t`: the last one at or before it.
    func sourceFrameTime(_ t: Double) -> Double {
        guard let times = info?.frameTimes, !times.isEmpty else { return t }
        return times.last { $0 <= t + 1e-4 } ?? times[0]
    }

    /// Whether a generated interpolated frame should include the enhancement: the preview toggle is on
    /// and Enhance does something.
    var wantsEnhancedFrame: Bool { enhancePreview && currentEnhance != nil }

    private var currentEnhance: EnhanceOptions? {
        info.map { settings.enhance(width: $0.width, height: $0.height) }.flatMap { $0.isActive ? $0 : nil }
    }

    /// The enhance preview can be shown now: paused on a source frame.
    private var enhanceApplies: Bool { viewMode == .source && !isPlaying && !renderState.isActive && hasFrame }

    /// Shows the enhanced or the plain frame at the playhead, as the toggle and settings say; reuses the
    /// last frame of each when it still matches, so toggling compares instantly.
    private func refreshEnhance() {
        guard let info, enhanceApplies else { return }
        guard enhancePreview, let opts = currentEnhance else {
            if showingEnhanced {
                showingEnhanced = false
                caption = nil
                if let s = lastSource, abs(s.time - sourceFrameTime(playhead)) < 1e-6 { show(s.image) }
                else { pendingScrub = playhead; pumpScrub() }
            } else if caption == "Enhancing…" { caption = nil }
            return
        }
        let t = sourceFrameTime(playhead)
        if let e = lastEnhanced, abs(e.time - t) < 1e-6, e.options == opts {
            show(e.image); showingEnhanced = true; caption = e.caption
            return
        }
        if enhanceBusy { enhancePending = true; return }   // one at a time; the latest state runs next
        enhanceBusy = true
        caption = opts.upscale && !Enhance.upscaleModelReady ? "Downloading Apple's upscaling model (first use only)…" : "Enhancing…"
        let url = url
        let cached = enhanceWindow.flatMap { abs($0.time - t) < 1e-6 ? $0 : nil }
        let cache = Enhance.previewSessions
        let sizes = Enhance.sizes(opts, width: info.width, height: info.height)
        var parts = [String]()
        if opts.denoise > 0 { parts.append(String(format: "denoise %.2f", opts.denoise)) }
        if opts.upscale {
            parts.append("\(info.width)×\(info.height) → \(sizes.input) → Apple 4× → \(sizes.output)")
        }
        let description = parts.joined(separator: " · ")
        Task {
            let result = await Task.detached(priority: .userInitiated) {
                Result { () throws -> (CGImage?, Enhance.PreviewWindow) in
                    let window = try cached ?? Enhance.previewWindow(url: url, info: info, near: t)
                    return (try Enhance.previewFrame(window: window, options: opts, cache: cache), window)
                }
            }.value
            self.enhanceBusy = false
            if case .success(let (_, window)) = result { self.enhanceWindow = window }
            if case .success(let (img?, _)) = result { self.lastEnhanced = (t, opts, img, description) }
            // still wanted for this frame and these settings?
            if self.enhancePreview, self.enhanceApplies, abs(self.sourceFrameTime(self.playhead) - t) < 1e-6, self.currentEnhance == opts {
                switch result {
                case .success(let (img?, _)): self.show(img); self.showingEnhanced = true; self.caption = description
                case .success((nil, _)): self.caption = "Enhance preview: no frame here"
                case .failure(let e): self.caption = "Enhance preview failed: \(e.localizedDescription)"
                }
            }
            if self.enhancePending { self.enhancePending = false; self.refreshEnhance() }
        }
    }

    /// The player reached the end: start again from the beginning if looping, else stop.
    private func playbackEnded() {
        guard isPlaying else { return }   // paused or scrubbed meanwhile
        if UserDefaults.standard.bool(forKey: Self.loopDefaultsKey) && (viewMode == .source || viewMode == .output) {
            playhead = 0
            play()
        } else {
            isPlaying = false
            enhanceChanged()
        }
    }

    /// While playing, move the playhead with what the display is actually presenting (~30 Hz).
    private func followPlayhead() {
        playGeneration += 1
        let generation = playGeneration   // a restart (loop) replaces this follower
        Task { [weak self] in
            while let self, self.isPlaying, self.playGeneration == generation {
                let S = max(self.settings.slowdown, 1)
                if self.viewMode == .output, let t = self.outputPlayer?.currentTime { self.playhead = min(t / S, self.duration) }
                else if self.viewMode == .source, let t = self.player?.currentTime { self.playhead = min(t, self.duration) }
                try? await Task.sleep(for: .milliseconds(33))
            }
        }
    }

    /// The slowdown setting changed: playing source video follows it at once (the rendered output
    /// plays at its own fixed speed).
    private func slowdownChanged() {
        guard isPlaying, viewMode == .source else { return }
        player?.setSlowdown(max(settings.slowdown, 1))
    }

    /// Steps one frame back or forward: source frames, or the rendered output's frames in Output view.
    func step(by delta: Int) {
        guard info != nil else { return }
        pause()
        if viewMode == .frame || (viewMode == .live && !renderState.isActive) { viewMode = .source }
        guard viewMode != .live else { return }
        let S = max(settings.slowdown, 1)
        let output = viewMode == .output
        guard let times = (output ? outputInfo : info)?.frameTimes, !times.isEmpty else { return }
        let now = output ? playhead * S : playhead
        // the frame showing now: the last one at or before the playhead
        let current = (times.lastIndex { $0 <= now + 1e-4 }) ?? 0
        let next = min(max(current + delta, 0), times.count - 1)
        scrub(to: output ? times[next] / S : times[next])
    }

    func pause() {
        player?.stop(); outputPlayer?.stop()
        isPlaying = false
    }

    /// Move the playhead (source time) and show that frame; rapid calls coalesce.
    func scrub(to t: Double) {
        pause()
        if viewMode == .frame || (viewMode == .live && !renderState.isActive) { viewMode = .source }
        if viewMode == .live { return }
        caption = nil
        showingEnhanced = false
        frameVariants = [:]; frameRequest = nil
        playhead = min(max(t, 0), duration)
        pendingScrub = playhead
        pumpScrub()
    }

    private func pumpScrub() {
        guard !scrubBusy, let t = pendingScrub else { return }
        pendingScrub = nil
        scrubBusy = true
        let useOutput = viewMode == .output
        let p = useOutput ? outputPlayer : player
        // source: the frame at or before the playhead (as playback and stepping show it); the decoder
        // starts at the first frame at or after its start time, so start a little before that frame
        let frameTime = sourceFrameTime(t)
        let time = useOutput ? t * max(settings.slowdown, 1) : max(frameTime - 0.4 / max(info?.frameRate ?? 30, 1), 0)
        let size = previewSize()
        Task {
            let img = await Task.detached(priority: .userInitiated) { try? p?.frame(at: time, size: size) }.value
            if let img, !self.isPlaying, (self.viewMode == .source || self.viewMode == .output) {
                self.show(img)
                if !useOutput { self.lastSource = (frameTime, img) }
            }
            self.scrubBusy = false
            if self.pendingScrub == nil { self.enhanceChanged() }   // settled: enhance this frame if the preview is on
            self.pumpScrub()
        }
    }

    func setViewMode(_ m: ViewMode) {
        pause()
        viewMode = m
        caption = nil
        scrub(to: playhead)
    }

    // MARK: render callbacks

    func setRenderStage(_ s: String?) {
        guard renderState.isActive else { return }
        if s != nil { renderBegan = true }   // the engine reports a stage as soon as it starts a render
        renderStage = s
        if let s, case .queued = renderState { caption = s }   // no frames yet: say why in the info bar too
    }

    func applyProgress(_ p: RenderProgress) {
        if renderStage == "Starting…" { renderStage = nil }   // frames are flowing
        var s = RenderStatus()
        s.frame = p.outputFrame + 1; s.total = p.estimatedTotal
        s.fps = p.framesPerSecond; s.eta = p.eta; s.elapsed = p.elapsed; s.sourceTime = p.sourceTime
        s.process = p.memory.process; s.gpuActive = p.memory.gpuActive; s.gpuCache = p.memory.gpuCache; s.gpuPeak = p.memory.gpuPeak
        renderBegan = true
        renderState = .rendering(s)
        peakProcessMemory = max(peakProcessMemory, s.process)
        lastGPUPeak = max(lastGPUPeak, s.gpuPeak)
        if viewMode == .live {
            if let img = p.preview { show(img) }
            playhead = p.sourceTime
            let kind = switch p.kind {
            case .source: "source frame"
            case .interpolated: String(format: "interpolated, t = %.2f", p.interpolationT ?? 0)
            case .sceneCutHold: "scene cut (held)"
            case .endHold: "end (held)"
            }
            caption = "Rendering · \(formatTimecode(p.outputTime)) · \(kind)"
        }
    }

    func renderStarted() {
        pause()
        peakProcessMemory = 0; lastGPUPeak = 0
        renderStage = nil
        renderBegan = false
        showingEnhanced = false
        viewMode = .live
        caption = "Waiting to start…"
    }

    func renderFinished(_ result: Result<RenderSummary, Error>, output: URL) {
        job = nil
        activeOutput = nil
        activeWorkingFile = nil
        renderStage = nil
        switch result {
        case .success(let s):
            renderState = s.cancelled ? .cancelled(output)
                : .finished(output, frames: s.outputFrames, interpolated: s.interpolatedFrames, seconds: s.seconds,
                            peakMemory: peakProcessMemory, peakGPU: lastGPUPeak)
            loadOutput(output)
        case .failure(let e) where e is CancellationError:
            renderState = .idle
            if viewMode == .live { setViewMode(.source) }
        case .failure(let e):
            renderState = .failed(e.localizedDescription)
            if viewMode == .live { setViewMode(.source) }
        }
    }

    /// Where a render to `url` writes until it is complete: "<name> [incomplete].<ext>" (or
    /// "… [incomplete] 2.<ext>"…), never an existing file or one another render will write.
    static func incompleteURL(for url: URL, reserved: Set<String>) -> URL {
        let dir = url.deletingLastPathComponent(), ext = url.pathExtension
        let stem = url.deletingPathExtension().lastPathComponent + " [incomplete]"
        for n in 1 ... 9999 {
            let dest = dir.appendingPathComponent(n == 1 ? stem : "\(stem) \(n)").appendingPathExtension(ext)
            if !FileManager.default.fileExists(atPath: dest.path) && !reserved.contains(dest.standardizedFileURL.path) { return dest }
        }
        return dir.appendingPathComponent("\(stem) \(UUID().uuidString)").appendingPathExtension(ext)
    }

    /// "<name> 2.<ext>", "<name> 3.<ext>"…: the first that is free.
    static func numberedFreeURL(_ url: URL, reserved: Set<String>) -> URL {
        let dir = url.deletingLastPathComponent(), ext = url.pathExtension, stem = url.deletingPathExtension().lastPathComponent
        var n = 2
        while true {
            let dest = dir.appendingPathComponent("\(stem) \(n)").appendingPathExtension(ext)
            if !FileManager.default.fileExists(atPath: dest.path) && !reserved.contains(dest.standardizedFileURL.path) { return dest }
            n += 1
        }
    }

    private func loadOutput(_ url: URL) {
        Task {
            if let oi = try? await Task.detached(priority: .userInitiated, operation: { try probeMedia(url) }).value {
                outputInfo = oi
                outputURL = url
                outputPlayer = try? MediaPreviewPlayer(url: url, info: oi)
                outputPlayer?.onEnded = { [weak self] in self?.playbackEnded() }
                playhead = 0
                setViewMode(.output)
            } else if viewMode == .live {
                setViewMode(.source)
            }
        }
    }

    /// A new interpolated-frame request (the wand): forget the variants of the previous one.
    func beginFrameRequest(outputTime: Double) {
        frameVariants = [:]
        frameRequest = (outputTime, settings)
    }

    var frameRequestTime: Double? { frameRequest?.outputTime }

    func showPreviewFrame(_ p: InterpolatedFramePreview, enhanced: Bool) {
        guard frameRequest != nil else { return }
        pause()
        frameVariants[enhanced] = p
        viewMode = .frame
        display(p, enhanced: enhanced)
        if enhanced != wantsEnhancedFrame { showFrameVariant() }   // toggled while it was generating
    }

    private func display(_ p: InterpolatedFramePreview, enhanced: Bool) {
        show(p.image)
        showingEnhanced = enhanced
        playhead = p.outputTime / max(settings.slowdown, 1)
        caption = p.isSceneCut
            ? String(format: "Scene cut between %.3f s and %.3f s: this frame is held, not interpolated", p.sourceTimes.0, p.sourceTimes.1)
            : String(format: "Interpolated frame · t = %.2f between source frames at %.3f s and %.3f s · %.1f s to generate",
                     p.t, p.sourceTimes.0, p.sourceTimes.1, p.seconds)
    }

    /// Showing a generated frame and the enhance preview was toggled: show the matching variant, made
    /// now if needed (or again, with the new settings, if they changed since).
    private func showFrameVariant() {
        guard viewMode == .frame, let req = frameRequest, !isGeneratingFrame else { return }
        let want = wantsEnhancedFrame
        // the unenhanced frame doesn't depend on the Enhance settings
        func same(_ a: OutputSettings, _ b: OutputSettings, enhanced: Bool) -> Bool {
            enhanced ? a == b : a.withoutEnhance == b.withoutEnhance
        }
        if same(req.settings, settings, enhanced: want), let v = frameVariants[want] { display(v, enhanced: want); return }
        if req.settings != settings {   // keep what is still valid for the new settings
            let keep = frameVariants.filter { same(req.settings, settings, enhanced: $0.key) }
            beginFrameRequest(outputTime: req.outputTime)
            frameVariants = keep
        }
        AppModel.shared.previewFrame(self, outputTime: req.outputTime, enhanced: want)
    }

    func close() {
        enhancePreview = false   // lets the kept upscaler session go if no other video previews
        pause()
        job?.cancel()
    }
}
