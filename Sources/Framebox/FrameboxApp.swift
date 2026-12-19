// Framebox: video frame interpolation and slow motion (GIMM-VFI on MLX).

import AppKit
import SwiftUI

/// Files handed to the app by Finder ("Open With", drag onto the Dock icon), buffered until the
/// window is ready.
@MainActor
@Observable
final class OpenedFiles {
    static let shared = OpenedFiles()
    var pending = [URL]()
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func application(_ application: NSApplication, open urls: [URL]) {
        MainActor.assumeIsolated { OpenedFiles.shared.pending.append(contentsOf: urls) }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSAppleEventManager.shared().setEventHandler(
            self, andSelector: #selector(handleOpenDocuments(_:withReplyEvent:)),
            forEventClass: AEEventClass(kCoreEventClass), andEventID: AEEventID(kAEOpenDocuments))
        // test hook: open files given in FRAMEBOX_OPEN (colon-separated paths)
        if let paths = ProcessInfo.processInfo.environment["FRAMEBOX_OPEN"] {
            MainActor.assumeIsolated {
                OpenedFiles.shared.pending.append(contentsOf: paths.split(separator: ":").map { URL(fileURLWithPath: String($0)) })
            }
        }
    }

    @objc private func handleOpenDocuments(_ event: NSAppleEventDescriptor, withReplyEvent reply: NSAppleEventDescriptor) {
        guard let files = event.paramDescriptor(forKeyword: keyDirectObject) else { return }
        let descriptors = files.numberOfItems == 0 ? [files] : (1 ... files.numberOfItems).compactMap(files.atIndex)
        let urls = descriptors.compactMap(\.fileURLValue)
        MainActor.assumeIsolated { OpenedFiles.shared.pending.append(contentsOf: urls) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            let model = AppModel.shared
            guard model.hasActiveRenders else { return .terminateNow }
            let alert = NSAlert()
            alert.messageText = "A render is in progress."
            alert.informativeText = "Quitting cancels it. The part rendered so far is kept."
            alert.addButton(withTitle: "Cancel Render and Quit")
            alert.addButton(withTitle: "Keep Rendering")
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            model.cancelAllRenders { sender.reply(toApplicationShouldTerminate: true) }
            return .terminateLater
        }
    }
}

@main
struct FrameboxApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: AppDelegate
    @State private var model = AppModel.shared

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.appearance = NSAppearance(named: .darkAqua)
        // FRAMEBOX_NO_ACTIVATE (testing): don't take focus from whatever the user is doing
        if ProcessInfo.processInfo.environment["FRAMEBOX_NO_ACTIVATE"] == nil {
            DispatchQueue.main.async { NSApplication.shared.activate() }
        }
    }

    var body: some Scene {
        Window("Framebox", id: "main") {
            ContentView()
                .frame(minWidth: 1100, minHeight: 640)
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open…", action: model.showOpenPanel).keyboardShortcut("o")
            }
            CommandGroup(replacing: .saveItem) {
                if model.items.isEmpty {
                    Button("Close Window") { NSApp.keyWindow?.performClose(nil) }.keyboardShortcut("w")
                } else {
                    Button("Close Video") { model.selected.map(model.close) }
                        .keyboardShortcut("w")
                        .disabled(model.selected == nil)
                }
            }
            CommandMenu("Video") {
                Button("Play / Pause") { model.selected?.togglePlay() }
                    .disabled(model.selected?.info == nil)
                Button("Preview Interpolated Frame") { model.selected.map { model.previewFrame($0) } }
                    .disabled(model.selected?.info == nil || model.hasActiveRenders || model.modelState != .ready)
                Button(model.selected?.enhancePreview == true ? "Hide Enhance Preview" : "Show Enhance Preview") { model.selected?.enhancePreview.toggle() }
                    .disabled(model.selected?.info == nil)
                Divider()
                Button("Render") { model.selected.map(model.startRender) }
                    .disabled(model.selected?.info == nil || model.selected?.renderState.isActive == true || model.modelState != .ready)
                Button("Cancel Render") { model.selected.map(model.cancelRender) }
                    .disabled(model.selected?.renderState.isActive != true)
                Divider()
                Button("Previous Video", action: model.selectPrevious).keyboardShortcut("[").disabled(model.items.count < 2)
                Button("Next Video", action: model.selectNext).keyboardShortcut("]").disabled(model.items.count < 2)
            }
        }

        Settings {   // Framebox > Settings… (⌘,)
            PreferencesView()
        }
    }
}
