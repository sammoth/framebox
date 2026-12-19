// The single GPU worker: loads GIMM-VFI (each checkpoint once, on first use) and runs renders and single-frame previews one at a
// time on a serial queue (two jobs sharing the GPU would just slow each other down).

import CoreGraphics
import Foundation
import GIMM

/// Handle for a queued or running render; cancel() works at any point.
final class RenderJob: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var renderer: VideoRenderer?

    var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }

    func attach(_ r: VideoRenderer) -> Bool {
        lock.lock(); defer { lock.unlock() }
        renderer = r
        return !cancelled
    }

    func cancel() {
        lock.lock(); cancelled = true; let r = renderer; lock.unlock()
        r?.cancel()
    }
}

/// Which GIMM-VFI model to interpolate with: both are the authors' perceptual (LPIPS) fine-tunes,
/// differing in the flow network that estimates motion (FlowFormer = GIMM-VFI-F, RAFT = GIMM-VFI-R).
enum InterpolationModel: String, CaseIterable, Identifiable {
    case flowFormer = "FlowFormer", raft = "RAFT"   // picker order: default first
    var id: Self { self }
    var resourceName: String { self == .flowFormer ? "gimmvfi_f_arb_lpips" : "gimmvfi_r_arb_lpips" }
    var variant: GIMMVariant { self == .flowFormer ? .f : .r }
    /// For output file names.
    var abbreviation: String { self == .flowFormer ? "F" : "R" }
}

enum EngineError: LocalizedError {
    case weightsMissing(String)
    var errorDescription: String? {
        switch self {
        case .weightsMissing(let name): "The GIMM-VFI weights (\(name).safetensors) weren't found in the app bundle."
        }
    }
}

final class Engine: @unchecked Sendable {
    static let shared = Engine()
    private let queue = DispatchQueue(label: "framebox.gpu", qos: .userInitiated)
    // only touched on the GPU queue
    private var interpolators: [InterpolationModel: GIMMInterpolator] = [:]

    /// Bundled weights, or for development builds FRAMEBOX_WEIGHTS (the default model) and
    /// FRAMEBOX_WEIGHTS_DIR (a folder holding both .safetensors files).
    static func weightsURL(_ model: InterpolationModel) throws -> URL {
        let name = model.resourceName
        if let u = Bundle.main.url(forResource: name, withExtension: "safetensors") { return u }
        let env = ProcessInfo.processInfo.environment
        if model == OutputSettings().model, let p = env["FRAMEBOX_WEIGHTS"] { return URL(fileURLWithPath: p) }
        if let d = env["FRAMEBOX_WEIGHTS_DIR"] {
            let u = URL(fileURLWithPath: d).appendingPathComponent("\(name).safetensors")
            if FileManager.default.fileExists(atPath: u.path) { return u }
        }
        throw EngineError.weightsMissing(name)
    }

    /// GPU queue only. Loads the checkpoint the first time it's asked for (a second or two).
    private func interpolator(_ model: InterpolationModel) throws -> GIMMInterpolator {
        if let gi = interpolators[model] { return gi }
        let gi = try GIMMInterpolator(weightsURL: Self.weightsURL(model))
        interpolators[model] = gi
        return gi
    }

    /// Loads the default model up front; the other loads when first used.
    func load(completion: @escaping @MainActor (Error?) -> Void) {
        queue.async { [self] in
            var e: Error?
            do { _ = try interpolator(OutputSettings().model) } catch { e = error }
            DispatchQueue.main.async { MainActor.assumeIsolated { completion(e) } }
        }
    }

    /// Runs after any earlier job. progress is called on the GPU queue; completion on the main actor.
    /// `stage` describes set-up work before frames flow (nil when it is done); called on the GPU queue.
    /// `output` is asked for the destination when the render actually starts (it may have been queued
    /// long before), so it can make sure nothing is overwritten that shouldn't be; it may throw to refuse.
    func render(input: URL, output: @escaping () throws -> URL, info: MediaInfo, model: InterpolationModel, options: RenderOptions, job: RenderJob,
                progress: @escaping (RenderProgress) -> Void, stage: @escaping (String?) -> Void,
                completion: @escaping @MainActor (Result<RenderSummary, Error>) -> Void) {
        queue.async { [self] in
            let result: Result<RenderSummary, Error>
            if job.isCancelled {
                result = .failure(CancellationError())
            } else {
                do {
                    if interpolators[model] == nil { stage("Loading the \(model.rawValue) model…") }
                    let r = VideoRenderer(interpolator: try interpolator(model), options: options)
                    stage("Starting…")
                    let destination = try output()
                    if job.attach(r) {
                        result = Result {
                            try r.render(input: input, output: destination, info: info, progress: progress, stage: { s in
                                switch s {
                                case .preparingAudio(let stretching)?:
                                    stage(stretching ? "Stretching the audio to the new length…" : "Preparing the audio…")
                                case .downloadingUpscaleModel?:
                                    stage("Downloading Apple's upscaling model (first use only)…")
                                case .settingUpModel(let w, let h)?:
                                    stage("Setting up the model for this frame size (motion at \(w)×\(h)). Only the first frame takes this long.")
                                case nil:
                                    stage(nil)
                                }
                            })
                        }
                    } else {
                        result = .failure(CancellationError())
                    }
                } catch { result = .failure(error) }
            }
            DispatchQueue.main.async { MainActor.assumeIsolated { completion(result) } }
        }
    }

    func previewFrame(input: URL, info: MediaInfo, model: InterpolationModel, options: RenderOptions, outputTime: Double, maxSize: Int,
                      completion: @escaping @MainActor (Result<InterpolatedFramePreview?, Error>) -> Void) {
        queue.async { [self] in
            let result: Result<InterpolatedFramePreview?, Error>
            result = Result {
                let r = VideoRenderer(interpolator: try interpolator(model), options: options)
                return try r.previewInterpolatedFrame(input: input, info: info, near: outputTime, maxSize: maxSize)
            }
            DispatchQueue.main.async { MainActor.assumeIsolated { completion(result) } }
        }
    }
}
