// Scripted UI actions for automated testing without touching the user's mouse/keyboard.
// FRAMEBOX_TEST_ACTIONS="select:0;slowdown:2.5;fixed:60;multiple:3;play;wait:2;pause;scrub:1.2;
//                        frame;render;output;cancel;log"
// Each step runs after the previous one (steps that start work wait for it where sensible).

import AppKit
import Foundation
import GIMM

@MainActor
enum TestHooks {
    static func runIfRequested(_ model: AppModel) {
        guard let script = ProcessInfo.processInfo.environment["FRAMEBOX_TEST_ACTIONS"] else { return }
        let steps = script.split(separator: ";").map { $0.trimmingCharacters(in: .whitespaces) }
        // FRAMEBOX_OFFSCREEN: keep the windows off the screen (with FRAMEBOX_NO_ACTIVATE, a test run
        // doesn't get in the way of someone using the Mac)
        if ProcessInfo.processInfo.environment["FRAMEBOX_OFFSCREEN"] != nil {
            Task {
                while true {
                    for w in NSApp.windows where w.frame.origin.x > -10000 { w.setFrameOrigin(NSPoint(x: -20000, y: -20000)) }
                    try? await Task.sleep(for: .milliseconds(100))
                }
            }
        }
        Task {
            // wait for the model and the opened items to load
            while model.modelState == .loading || model.items.contains(where: { $0.info == nil && $0.loadError == nil }) {
                try? await Task.sleep(for: .milliseconds(100))
            }
            // scripted runs render next to their (test) source, never into the user's default output folder
            for item in model.items { item.settings.outputLocation = .source }
            for step in steps {
                let parts = step.split(separator: ":", maxSplits: 1).map(String.init)
                let arg = parts.count > 1 ? parts[1] : ""
                let item = model.selected
                log("step \(step)")
                switch parts[0] {
                case "select": if let i = Int(arg), i < model.items.count { model.selectedID = model.items[i].id }
                case "slowdown": item?.settings.slowdown = Double(arg) ?? 1
                case "fixed": item?.settings.rateMode = .fixed; item?.settings.fixedFPS = Double(arg) ?? 60
                case "multiple": item?.settings.rateMode = .multiple; item?.settings.multiple = Int(arg) ?? 2
                case "model": item?.settings.model = arg.lowercased().hasPrefix("r") ? .raft : .flowFormer
                case "motion":   // auto | full | <short side>
                    if let n = Int(arg) { item?.settings.motionMode = .custom; item?.settings.motionShortSide = n }
                    else { item?.settings.motionMode = arg == "full" ? .full : .auto }
                case "advanced": NotificationCenter.default.post(name: .init("FrameboxShowAdvanced"), object: nil)
                case "play": item?.play()
                case "denoise": item?.settings.denoise = Double(arg) ?? 0
                case "upscale": item?.settings.upscale = arg != "0"
                case "inscale": item?.settings.inputScale = Double(arg)
                case "outscale": item?.settings.outputScale = Double(arg) ?? 1
                case "outfolder": UserDefaults.standard.set(arg, forKey: AppPreferences.outputFolderKey)   // "" = source folder
                case "outloc": item?.settings.outputLocation = arg == "source" ? .source : .defaultLocation
                case "logout": log("output \(item?.plannedOutputURL.path ?? "-") active \(item?.activeOutput?.lastPathComponent ?? "-") writing \(item?.activeWorkingFile?.lastPathComponent ?? "-")")
                case "memlimit": UserDefaults.standard.set(Double(arg) ?? 0, forKey: AppPreferences.memoryLimitKey)   // GB; 0 = default
                case "enhpreview": item?.enhancePreview = arg != "0"
                case "step": item?.step(by: Int(arg) ?? 1)
                case "loop": UserDefaults.standard.set(arg != "0", forKey: VideoItem.loopDefaultsKey)
                case "pause": item?.pause()
                case "scrub": item?.scrub(to: Double(arg) ?? 0)
                case "frame":
                    if let item {
                        model.previewFrame(item)
                        while item.isGeneratingFrame { try? await Task.sleep(for: .milliseconds(100)) }
                    }
                case "render": item.map(model.startRender)
                case "waitrender":
                    while item?.renderState.isActive == true { try? await Task.sleep(for: .milliseconds(200)) }
                case "output": item?.setViewMode(.output)
                case "source": item?.setViewMode(.source)
                case "cancel": item.map(model.cancelRender)
                case "ls":   // the files next to the source (where scripted renders write)
                    if let dir = item?.url.deletingLastPathComponent() {
                        log("ls " + ((try? FileManager.default.contentsOfDirectory(atPath: dir.path))?.sorted().joined(separator: " | ") ?? "-"))
                    }
                case "wait": try? await Task.sleep(for: .seconds(Double(arg) ?? 1))
                case "log":
                    if let item {
                        log("stage \(item.renderStage ?? "-") | state \(item.renderState) mode \(item.viewMode) playhead \(item.playhead) playing \(item.isPlaying) enh \(item.enhancePreview ? 1 : 0)/\(item.showingEnhanced ? 1 : 0) caption \(item.caption ?? "-")")
                    }
                case "mem": log(String(format: "process %.0f MB", Double(MemorySnapshot.now().process) / 1e6))
                case "snap": snapshot(name: arg)
                case "queue":   // the render queue in order, with each video's state
                    log("queue " + model.renderQueue.map { i in
                        "\(i.name)=\(model.queuePosition(of: i).map { ordinal($0) } ?? "running")"
                    }.joined(separator: ", ") + " | waiting \(model.waitingRenders.count) | states " + model.items.map { "\($0.renderState)".prefix(12) }.joined(separator: ", "))
                case "quit": NSApp.terminate(nil)
                default: log("unknown step \(step)")
                }
            }
        }
    }

    /// Renders the window's views to <FRAMEBOX_SNAP_DIR>/<name>.png (works while the window is invisible).
    static func snapshot(name: String) {
        guard let window = NSApp.windows.first(where: { $0.contentView != nil && $0.frame.width > 400 }),
              let view = window.contentView?.superview ?? window.contentView,   // the frame view: includes the titlebar
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { log("snap failed"); return }
        view.cacheDisplay(in: view.bounds, to: rep)
        let dir = ProcessInfo.processInfo.environment["FRAMEBOX_SNAP_DIR"] ?? NSTemporaryDirectory()
        let url = URL(fileURLWithPath: dir).appendingPathComponent("\(name).png")
        try? rep.representation(using: .png, properties: [:])?.write(to: url)
        log("snap \(url.path)")
    }

    static func log(_ s: String) {
        FileHandle.standardError.write("[test] \(s)\n".data(using: .utf8)!)
    }
}
