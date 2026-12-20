// App state: opened videos, selection, the render queue (one render at a time), model loading.

import AppKit
import GIMM
import UniformTypeIdentifiers

@MainActor
@Observable
final class AppModel {
    static let shared = AppModel()

    enum ModelState: Equatable { case loading, ready, failed(String) }

    private(set) var items = [VideoItem]()
    var selectedID: UUID? {
        didSet { if oldValue != selectedID { items.first { $0.id == oldValue }?.pause() } }
    }
    private(set) var modelState = ModelState.loading
    /// The item whose render is running (others may be queued behind it).
    private(set) var renderingID: UUID?

    var selected: VideoItem? { items.first { $0.id == selectedID } }
    var hasActiveRenders: Bool { items.contains { $0.renderState.isActive } }
    /// Unfinished renders in the order they run (the engine runs one at a time, first queued first):
    /// the first may already be running, the rest wait.
    var renderQueue: [VideoItem] {
        items.filter { $0.renderState.isActive }.sorted { $0.queueSequence < $1.queueSequence }
    }
    /// Renders that haven't started yet, in the order they will run.
    var waitingRenders: [VideoItem] { renderQueue.filter(\.isWaitingToRender) }
    /// 1 = the next to start; nil if `item` isn't waiting.
    func queuePosition(of item: VideoItem) -> Int? {
        waitingRenders.firstIndex { $0 === item }.map { $0 + 1 }
    }
    private var queueCounter = 0

    static let videoTypes: [UTType] = [.movie, .video, .mpeg4Movie, .quickTimeMovie, .avi, .mpeg, .mpeg2Video]
        + ["mkv", "webm", "flv", "ts", "m2ts", "mts", "wmv", "vob", "mxf", "3gp", "ogv", "y4m"]
            .compactMap { UTType(filenameExtension: $0) }

    init() {
        AppPreferences.applyFFmpegPaths()
        Engine.shared.load { [weak self] error in
            self?.modelState = error.map { .failed($0.localizedDescription) } ?? .ready
        }
        DispatchQueue.main.async { MainActor.assumeIsolated { TestHooks.runIfRequested(self) } }
    }

    // MARK: opening and closing

    func showOpenPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = Self.videoTypes
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.message = "Choose videos"
        guard panel.runModal() == .OK else { return }
        open(panel.urls)
    }

    func open(_ urls: [URL]) {
        var first: UUID?
        for url in urls.map(\.standardizedFileURL) {
            if let existing = items.first(where: { $0.url == url }) { first = first ?? existing.id; continue }
            let item = VideoItem(url: url)
            items.append(item)
            first = first ?? item.id
        }
        if let first { selectedID = first }
    }

    func close(_ item: VideoItem) {
        if item.renderState.isActive {
            let alert = NSAlert()
            alert.messageText = "“\(item.name)” is being rendered."
            alert.informativeText = "Closing it cancels the render. The part rendered so far is kept."
            alert.addButton(withTitle: "Cancel Render and Close")
            alert.addButton(withTitle: "Keep Rendering")
            guard alert.runModal() == .alertFirstButtonReturn else { return }
        }
        item.close()
        let index = items.firstIndex { $0.id == item.id }
        items.removeAll { $0.id == item.id }
        if selectedID == item.id, let index {
            selectedID = items.isEmpty ? nil : items[min(index, items.count - 1)].id
        }
    }

    func selectNext() { moveSelection(by: 1) }
    func selectPrevious() { moveSelection(by: -1) }
    private func moveSelection(by offset: Int) {
        guard !items.isEmpty else { return }
        let i = items.firstIndex { $0.id == selectedID } ?? -offset
        selectedID = items[min(max(i + offset, 0), items.count - 1)].id
    }

    // MARK: rendering

    /// Files that queued or running renders will write (other than `item`'s own).
    func reservedOutputs(except item: VideoItem? = nil) -> Set<String> {
        Set(items.filter { $0 !== item }.flatMap { [$0.activeOutput, $0.activeWorkingFile].compactMap { $0?.standardizedFileURL.path } })
    }

    func startRender(_ item: VideoItem) {
        guard let info = item.info, !item.renderState.isActive else { return }
        let output = item.plannedOutputURL
        // a chosen file another queued or running render already writes: say so rather than collide
        if reservedOutputs(except: item).contains(output.standardizedFileURL.path) {
            let alert = NSAlert()
            alert.messageText = "Another render is already writing “\(output.lastPathComponent)”."
            alert.informativeText = "Choose a different output file for this video, or wait for that render to finish."
            alert.addButton(withTitle: "OK")
            alert.runModal()
            return
        }
        // automatic names are always new files; only a file picked with Choose… can already exist
        let isCustom = item.settings.outputLocation == .custom && item.settings.customOutput != nil
        var replaceConfirmed = false
        var confirmedFile: (any NSObjectProtocol)?   // the file confirmed for replacing: only that one is replaced
        if isCustom, FileManager.default.fileExists(atPath: output.path) {
            let alert = NSAlert()
            alert.messageText = "“\(output.lastPathComponent)” already exists."
            alert.informativeText = "Rendering replaces it."
            alert.addButton(withTitle: "Replace")
            alert.addButton(withTitle: "Cancel")
            guard alert.runModal() == .alertFirstButtonReturn else { return }
            replaceConfirmed = true
            confirmedFile = Self.fileIdentity(output)
        }
        var options = item.settings.renderOptions(info: info)
        options.memoryLimitBytes = AppPreferences.memoryLimitBytes
        options.previewInterval = 0          // every frame, so the view plays through as it renders
        options.previewMaxSize = 1280
        let job = RenderJob()
        item.job = job
        item.activeOutput = output
        queueCounter += 1
        item.queueSequence = queueCounter
        item.renderState = .queued
        item.renderStarted()
        // Checked again when the render actually starts: a file may have appeared at that path since it was
        // queued. An automatic name then moves on to the next free one (same folder); a chosen file is only
        // replaced if that was confirmed above.
        // The render writes "<name> [incomplete].<ext>" next to the destination and is renamed to it only
        // once complete, so a render that stops for any reason (even the app being killed) never leaves a
        // partial file under the real name, and a file being replaced stays until the new one is done.
        let stem = item.settings.automaticName(for: item.url, info: info)
        let resolveOutput: () throws -> URL = { [weak self, weak item] in
            try DispatchQueue.main.sync {
                try MainActor.assumeIsolated {
                    // cancelled while it waited (and already taken out of the queue): nothing to resolve
                    if job.isCancelled { throw CancellationError() }
                    guard let self, let item else { return output }
                    let reserved = self.reservedOutputs(except: item)
                    var destination = output
                    let taken = FileManager.default.fileExists(atPath: output.path) || reserved.contains(output.standardizedFileURL.path)
                    if taken {
                        if isCustom {
                            guard replaceConfirmed && !reserved.contains(output.standardizedFileURL.path) else {
                                throw OutputError.appeared(output.lastPathComponent)
                            }
                        } else {
                            destination = item.settings.freeURL(in: output.deletingLastPathComponent(), stem: stem, reserved: reserved)
                        }
                    }
                    item.activeOutput = destination
                    let working = VideoItem.incompleteURL(for: destination, reserved: reserved.union([destination.standardizedFileURL.path]))
                    item.activeWorkingFile = working
                    return working
                }
            }
        }
        Engine.shared.render(input: item.url, output: resolveOutput, info: info, model: item.settings.model, options: options, job: job,
                             progress: { [weak self, weak item] p in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let item, !job.isCancelled || p.outputFrame == 0 else { return }
                    self?.renderingID = item.id
                    item.applyProgress(p)
                }
            }
        }, stage: { [weak item] s in
            DispatchQueue.main.async {
                MainActor.assumeIsolated { if let item, item.job === job { item.setRenderStage(s) } }
            }
        }, completion: { [weak self, weak item] result in
            guard let self, let item else { return }
            if self.renderingID == item.id { self.renderingID = nil }
            // a render cancelled before it started was finished then; the item may have been queued again since
            guard item.job === job else { return }
            let destination = item.activeOutput ?? output, working = item.activeWorkingFile
            var file = working ?? destination
            if case .success(let s) = result, !s.cancelled, let working {
                file = self.finishOutput(working, to: destination, item: item, stem: isCustom ? nil : stem,
                                         replacing: isCustom && replaceConfirmed ? confirmedFile : nil)
            }
            item.renderFinished(result, output: file)
        })
    }

    /// A complete render: its "[incomplete]" file renamed to the destination, never over another file.
    /// The rename is atomic and refuses if anything is there (RENAME_EXCL), so nothing is clobbered even
    /// if a file appears at the last moment; then an automatic name (`stem`) moves on to the next free one
    /// and a chosen file gets a numbered name. A chosen file is replaced only if replacing it was confirmed
    /// (`replacing`) and it is still that same file. Returns where the file ended up (the "[incomplete]"
    /// file itself if renaming fails).
    private func finishOutput(_ working: URL, to destination: URL, item: VideoItem, stem: String?, replacing: (any NSObjectProtocol)?) -> URL {
        let fm = FileManager.default
        guard fm.fileExists(atPath: working.path) else { return working }
        let reserved = reservedOutputs(except: item)
        if let confirmed = replacing, !reserved.contains(destination.standardizedFileURL.path),
           let current = Self.fileIdentity(destination), current.isEqual(confirmed) {
            if let url = try? fm.replaceItemAt(destination, withItemAt: working) { return url }
        }
        let dir = destination.deletingLastPathComponent()
        var dest = destination
        for _ in 0 ..< 100 {
            if fm.fileExists(atPath: dest.path) || reserved.contains(dest.standardizedFileURL.path) {
                dest = stem.map { item.settings.freeURL(in: dir, stem: $0, reserved: reserved) }
                    ?? VideoItem.numberedFreeURL(destination, reserved: reserved)
            }
            let err = Self.renameExclusive(working, to: dest)
            if err == 0 { return dest }
            if err != EEXIST { return working }   // appeared meanwhile: try the next free name
        }
        return working
    }

    /// Renames, failing (EEXIST) rather than replacing anything at `to`; atomic. Returns 0 or an errno.
    nonisolated static func renameExclusive(_ from: URL, to: URL) -> Int32 {
        from.withUnsafeFileSystemRepresentation { f in
            to.withUnsafeFileSystemRepresentation { t in
                guard let f, let t else { return EINVAL }
                return renamex_np(f, t, UInt32(RENAME_EXCL)) == 0 ? 0 : errno
            }
        }
    }

    /// Identifies the file at `url` (not its path): a different file put there compares unequal.
    nonisolated static func fileIdentity(_ url: URL) -> (any NSObjectProtocol)? {
        var u = url; u.removeAllCachedResourceValues()
        return (try? u.resourceValues(forKeys: [.fileResourceIdentifierKey]))?.fileResourceIdentifier
    }

    func cancelRender(_ item: VideoItem) {
        guard let job = item.job else { return }
        job.cancel()
        // Not started yet: take it out of the queue now rather than when its turn comes (the engine then
        // skips it). A running render stops at its next frame and finishes through its completion.
        if item.isWaitingToRender {
            item.renderFinished(.failure(CancellationError()), output: item.plannedOutputURL)
        }
    }

    /// Generates the interpolated frame nearest the playhead (with the item's current settings), with
    /// the enhancement if the enhance preview is on. `outputTime`/`enhanced` are for the other variant
    /// of a frame already shown.
    func previewFrame(_ item: VideoItem, outputTime: Double? = nil, enhanced: Bool? = nil) {
        guard let info = item.info, !hasActiveRenders, !item.isGeneratingFrame else { return }
        item.pause()
        let S = max(item.settings.slowdown, 1)
        let time = outputTime ?? item.playhead * S
        if outputTime == nil { item.beginFrameRequest(outputTime: time) }
        let enhanced = enhanced ?? item.wantsEnhancedFrame
        item.isGeneratingFrame = true
        item.caption = enhanced ? "Generating interpolated frame, enhanced…" : "Generating interpolated frame…"
        var options = item.settings.renderOptions(info: info, enhanced: enhanced)
        options.memoryLimitBytes = AppPreferences.memoryLimitBytes
        Engine.shared.previewFrame(input: item.url, info: info, model: item.settings.model, options: options,
                                   outputTime: time, maxSize: 2048) { [weak item] result in
            guard let item else { return }
            item.isGeneratingFrame = false
            guard item.frameRequestTime == time else { return }   // moved away meanwhile
            switch result {
            case .success(let p?): item.showPreviewFrame(p, enhanced: enhanced)
            case .success(nil): item.caption = "No interpolated frame at this point with these settings"
            case .failure(let e): item.caption = "Couldn't generate a frame: \(e.localizedDescription)"
            }
        }
    }

    /// Cancels every render and calls back once they have all finalised their files.
    func cancelAllRenders(then done: @escaping @MainActor () -> Void) {
        for item in items { item.job?.cancel() }
        func poll() {
            if hasActiveRenders {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { MainActor.assumeIsolated { poll() } }
            } else { done() }
        }
        poll()
    }
}

/// Why a queued render didn't start writing its output.
enum OutputError: LocalizedError {
    case appeared(String)
    var errorDescription: String? {
        switch self {
        case .appeared(let name):
            "“\(name)” was created after this render was queued, so it wasn't replaced. Choose another file, or render again to confirm replacing it."
        }
    }
}
